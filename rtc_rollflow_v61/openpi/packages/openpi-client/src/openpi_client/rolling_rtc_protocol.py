"""V5 wire/data contract. Pure NumPy; copied unchanged to the RAIL client.

Indices are half-open logical *policy* steps, never servo calls. A step is the
command held during [T_i,T_{i+1}). Observation O_i precedes action i.
"""
from dataclasses import dataclass
from collections import OrderedDict
from threading import RLock
import copy
import json
import hashlib
import numpy as np

H, C, K, VERSION = 50, 10, 4, 5
LAYOUT = "teleavatar_v2_interleaved_effort"


def checkpoint_contract(data_config):
    return {'version': VERSION, 'horizon': H, 'chunk_size': C, 'refinements': K,
            'policy_hz': float(data_config.rolling_policy_hz), 'layout': LAYOUT,
            'absolute_joint_actions': True, 'asset_id': data_config.asset_id,
            'use_quantile_norm': bool(data_config.use_quantile_norm),
            'physical_time': 'boundary_offset_v1', 'scheduler': 'staircase_v1'}


def validate_checkpoint_contract(assets, data_config):
    path = assets / 'rolling_rtc_contract.json'
    if not path.exists():
        raise ValueError('V5 requires an actual V5-trained checkpoint with timing contract; base weights are initialization only')
    if json.loads(path.read_text()) != checkpoint_contract(data_config):
        raise ValueError('checkpoint timing/action/normalization contract mismatch')


def action_timestamps(data_config, horizon, fps):
    """Single timestamp contract for data loading and normalization stats."""
    if data_config.action_rtc_max_delay and not np.isclose(fps, data_config.rolling_policy_hz, rtol=0, atol=1e-6):
        raise ValueError(f"Dataset FPS {fps} != configured rolling policy FPS {data_config.rolling_policy_hz}")
    return {key: [(i-data_config.action_history_steps)/fps
                  for i in range(horizon+data_config.action_rtc_max_delay)]
            for key in data_config.action_sequence_keys}


def sample_training_window(raw, valid, *, rng=None, delay=None):
    """Raw indices [-10,50) relative to O; return [d-10,d+40).
    Only choose d for which all committed actions and first generated action exist.
    Dataset histories may be padded, but committed future must never be padded.
    """
    raw, valid = np.asarray(raw), np.asarray(valid, dtype=bool)
    if raw.ndim != 2 or raw.shape[0] != H+C or valid.shape != (H+C,):
        raise ValueError("expected 60 aligned actions and padding bits")
    legal = [d for d in range(C+1) if valid[C:C+d+1].all()]
    if not legal:
        raise ValueError("current action missing; cannot condition on this observation")
    if delay is None:
        rng = np.random if rng is None else rng
        # 25% sync, 30% short, 30% medium, 15% full, renormalized for legal delays.
        weights = np.array([.25]+[.30/5]*5+[.30/4]*4+[.15])[legal]
        delay = int(rng.choice(legal, p=weights/weights.sum()))
    if delay not in legal:
        raise ValueError("delay exceeds valid committed/target actions")
    return raw[delay:delay+H].copy(), valid[delay:delay+H].copy(), int(delay)


@dataclass(frozen=True)
class Request:
    episode_id: str
    request_id: str
    parent_plan_id: int
    target_start_step: int
    observation_step: int
    applied_until: int
    issued_until: int
    prefix_valid: tuple[bool, ...]
    policy_hz: float

    @classmethod
    def from_dict(cls, data):
        if data.get("version") != VERSION:
            raise ValueError("rolling RTC protocol version mismatch")
        # Do not silently truncate floats or accept bool as a step.
        ints = [data[k] for k in ('parent_plan_id','target_start_step','observation_step','applied_until','issued_until')]
        if any(type(x) is not int for x in ints):
            raise ValueError("indices must be integers")
        valid = data['prefix_valid']
        if len(valid) != C or any(type(v) is not bool for v in valid):
            raise ValueError("invalid prefix mask")
        req = cls(data['episode_id'], data['request_id'], *ints, tuple(valid), float(data['policy_hz']))
        req.validate()
        return req

    @property
    def delay(self):
        return self.target_start_step-self.observation_step

    def validate(self):
        if not isinstance(self.episode_id,str) or not self.episode_id or not isinstance(self.request_id,str) or not self.request_id:
            raise ValueError("missing IDs")
        if any(type(x) is not int for x in (self.parent_plan_id,self.target_start_step,self.observation_step,self.applied_until,self.issued_until)):
            raise ValueError('indices must be integers')
        if len(self.prefix_valid)!=C or any(type(v) is not bool for v in self.prefix_valid):
            raise ValueError('invalid prefix mask')
        if self.parent_plan_id < 0 or self.target_start_step != self.parent_plan_id*C:
            raise ValueError("invalid plan boundary")
        if not np.isfinite(self.policy_hz) or self.policy_hz <= 0:
            raise ValueError("invalid policy frequency")
        if not 0 <= self.delay <= C:
            raise ValueError("observation outside context")
        if not 0 <= self.observation_step <= self.applied_until <= self.issued_until <= self.target_start_step:
            raise ValueError("invalid execution indices")
        if self.parent_plan_id == 0:
            if self.delay or any(self.prefix_valid):
                raise ValueError("cold reset has no previous plan or history")
        elif not all(self.prefix_valid):
            # Warm first implementation uses exact model-space previous block.
            # Any lost/mutated/unconfirmed command requires safe reinitialization.
            raise ValueError("warm context requires an intact active plan")

    def to_dict(self):
        from dataclasses import asdict
        return {**asdict(self), 'prefix_valid':list(self.prefix_valid), 'version':VERSION}



def observation_digest(observation):
    """Bind retries to the exact observation, without keeping image arrays in cache."""
    h = hashlib.sha256()
    def add(value):
        if isinstance(value, dict):
            h.update(b"dict")
            for key in sorted(value):
                add(key); add(value[key])
        elif isinstance(value, (list, tuple)):
            h.update(b"seq" + str(len(value)).encode() + b":")
            for item in value: add(item)
        elif isinstance(value, (np.ndarray, np.generic)):
            a = np.asarray(value)
            if a.dtype.hasobject: raise ValueError("object arrays are not observation inputs")
            add(a.dtype.str); add(list(a.shape)); h.update(np.ascontiguousarray(a).tobytes())
        elif isinstance(value, (str, int, float, bool)) or value is None:
            b = json.dumps(value, allow_nan=False).encode(); h.update(str(len(b)).encode()+b":"+b)
        else:
            raise TypeError(f"unsupported observation field: {type(value)}")
    add(observation)
    return h.hexdigest()

@dataclass
class Candidate:
    request: Request
    response: dict
    latent: np.ndarray
    observation_digest: str | None = None


class SessionStore:
    """Per-episode, single pending transition, ACK via parent plan of next request.
    Generation is serialized per store. A retry returns the identical candidate.
    A failed generation does not mutate the last cache. Distinct episodes isolated.
    """
    def __init__(self, max_sessions=32, *, action_layout=LAYOUT, action_dim=16):
        if type(max_sessions) is not int or max_sessions<1 or not isinstance(action_layout,str) or not action_layout or type(action_dim) is not int or action_dim<1:
            raise ValueError('invalid session/action schema')
        self._action_layout=action_layout; self._action_dim=action_dim
        self._sessions = OrderedDict()
        self._lock = RLock()
        self._max_sessions = max_sessions

    def clear(self):
        with self._lock:
            self._sessions.clear()

    def transact(self, request, generate, *, observation_digest=None):
        request.validate()
        with self._lock:
            old = self._sessions.get(request.episode_id)
            if old is not None and request.request_id == old.request.request_id:
                if request != old.request or observation_digest != old.observation_digest:
                    raise ValueError("request ID reused with changed metadata or observation")
                return copy.deepcopy(old.response)
            if request.parent_plan_id == 0:
                if old is not None:
                    raise ValueError("duplicate cold episode")
                prev = None
            else:
                if old is None or old.response['roll/plan_id'] != request.parent_plan_id or old.request.target_start_step + C != request.target_start_step:
                    raise ValueError("unconfirmed/stale latent parent")
                # Client asserts that previous candidate became Active. The model
                # has not advanced since returning it; shift exactly once here.
                prev = old.latent.copy()
            response, latent = generate(prev)
            actions = np.asarray(response['actions'])
            latent = np.asarray(latent)
            if actions.shape != (C,self._action_dim) or latent.ndim != 2 or latent.shape[0] != H or not np.isfinite(actions).all() or not np.isfinite(latent).all():
                raise ValueError("invalid generated action/cache")
            response = {**response, 'roll/episode_id': request.episode_id,
                        'roll/request_id':request.request_id,'roll/parent_plan_id':request.parent_plan_id,
                        'roll/plan_id':request.parent_plan_id+1,'roll/start_step':request.target_start_step,
                        'roll/end_step':request.target_start_step+C,'roll/nfe':K if prev is None else 1,
                        'roll/version':VERSION, 'action_layout':self._action_layout}
            self._sessions[request.episode_id] = Candidate(request,copy.deepcopy(response),latent.copy(),observation_digest)
            self._sessions.move_to_end(request.episode_id)
            while len(self._sessions)>self._max_sessions:
                self._sessions.popitem(last=False)
            return copy.deepcopy(response)
