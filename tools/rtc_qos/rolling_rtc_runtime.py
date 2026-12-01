"""Strict policy-rate scheduler for Open-RAIL. No legacy crop/fuser, no fake ACK.

The robot driver must report a true applied-command receipt. The inner servo and
all safety limits remain the driver's responsibility. No catch-up playback.
"""
from dataclasses import dataclass
from collections import deque
from threading import RLock
import math
import json
from pathlib import Path
import time
import uuid
import numpy as np

from .rolling_rtc_protocol import Request, C, VERSION, LAYOUT


def decode_actions(req, payload, layout, dim):
    """Validate the identity, schedule and action schema before accepting a plan."""
    if not isinstance(payload, dict):
        raise RuntimeError("inference timed out or malformed response")
    expected = {"roll/version": VERSION, "roll/episode_id": req.episode_id,
                "roll/request_id": req.request_id, "roll/parent_plan_id": req.parent_plan_id,
                "roll/plan_id": req.parent_plan_id + 1, "roll/start_step": req.target_start_step,
                "roll/end_step": req.target_start_step + C, "roll/nfe": 4 if not req.parent_plan_id else 1}
    if any(payload.get(key) != value for key, value in expected.items()):
        raise RuntimeError("response identity/boundary mismatch")
    if payload.get("action_layout") != layout:
        raise RuntimeError("robot action layout mismatch")
    try:
        actions = np.asarray(payload["actions"], dtype=np.float32)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError("invalid command block") from exc
    if actions.shape != (C, dim) or not np.isfinite(actions).all():
        raise RuntimeError("invalid command block")
    return actions


@dataclass(frozen=True)
class Receipt:
    episode_id: str
    plan_id: int
    policy_step: int
    applied_ns: int
    applied_action: np.ndarray
    tracking_ok: bool


@dataclass(frozen=True)
class Record:
    episode_id: str
    plan_id: int
    policy_step: int
    scheduled_ns: int
    issued_ns: int
    applied_ns: int
    action: np.ndarray


@dataclass
class Plan:
    request: Request
    actions: np.ndarray
    capture_ns: int
    installed_ns: int
    start_ns: int | None = None

    @property
    def plan_id(self): return self.request.parent_plan_id+1
    @property
    def start(self): return self.request.target_start_step
    @property
    def end(self): return self.start+C


class Runtime:
    def __init__(self, *, policy_hz, mode, clock=time.monotonic_ns,
                 timing_tolerance_ms=4., install_margin_ms=5., hold_max_age_ms=1000.,
                 initial_lead_steps=10, action_atol=1e-6, action_layout=LAYOUT, action_dim=16,
                 observation_tolerance_ms=None, max_observation_age_ms=None):
        if mode not in ('sync','async') or not np.isfinite(policy_hz) or policy_hz<=0:
            raise ValueError('invalid mode/FPS')
        self.hz=float(policy_hz)
        self.period=round(1e9/self.hz)
        self.tol=round(timing_tolerance_ms*1e6)
        self.margin=round(install_margin_ms*1e6)
        self.hold_max_age=round(hold_max_age_ms*1e6)
        if not (0<self.tol<self.period/2 and 0<=self.margin<self.period and self.hold_max_age>0 and 1<=initial_lead_steps<=C and 0<=action_atol<=1e-5):
            raise ValueError('invalid timing/receipt settings')
        if not isinstance(action_layout,str) or not action_layout or type(action_dim) is not int or action_dim<1:
            raise ValueError('invalid action schema')
        self.action_layout=action_layout; self.action_dim=action_dim
        self.obs_tol=self.tol if observation_tolerance_ms is None else round(observation_tolerance_ms*1e6)
        self.obs_age=self.period if max_observation_age_ms is None else round(max_observation_age_ms*1e6)
        # This is an explicit phase approximation, NOT a substitute for synchronized data.
        if not 0<self.obs_tol<self.period or not self.obs_age>=self.obs_tol:
            raise ValueError('invalid observation timing tolerance')
        self.mode=mode; self.clock=clock; self.atol=action_atol
        self.initial_lead_steps=initial_lead_steps
        self._lock=RLock(); self.latencies=deque(maxlen=64)
        self.reset()

    def reset(self):
        with self._lock:
            self.episode_id=uuid.uuid4().hex
            self.epoch_ns=self.clock()
            self.active=None; self.pending=None; self.inflight=None
            self.issued_until=0; self.applied_until=0
            self.records=deque(maxlen=4096)
            self.error=None; self._fault_completed=None
            self.last_observation_rejection=None; self.last_observation_phase_ns=None
            self.latencies.clear()
            # QoS counters: stale/expired blocks are dropped, not fatal. Only a
            # sustained run of drops faults the chain (never just give up).
            self.drops=0; self.consec_drops=0; self.max_consecutive_drops=10

    def invalidate(self,reason):
        with self._lock:
            if self.error is None: self._fault_completed=self.completed_until()
            self.error=str(reason); self.pending=None; self.inflight=None

    def _require(self,ok,msg):
        if not ok:
            self.invalidate(msg)
            raise RuntimeError(msg)

    @property
    def lead_steps(self):
        if len(self.latencies)<4: return self.initial_lead_steps
        return max(1, math.ceil((np.quantile(self.latencies,.95)+self.margin)/self.period))

    def request_timeout(self, request):
        """Remaining local budget; network and install share the same clock."""
        with self._lock:
            if self.inflight is None or self.inflight[0] != request:
                raise RuntimeError("no matching inflight request")
            _, capture, _, deadline = self.inflight
            end = capture + self.hold_max_age if deadline is None else deadline
            return max(0., (end-self.clock())/1e9)

    def status(self):
        with self._lock:
            return {'episode_id':self.episode_id,'issued_until':self.issued_until,
                    'applied_until':self.applied_until,'active_plan_id':self.active.plan_id if self.active else 0,
                    'pending_plan_id':self.pending.plan_id if self.pending else 0,
                    'lead_steps':self.lead_steps,'fault':self.error,
                    'mode':self.mode,'policy_hz':self.hz,
                    'completed_until':self.completed_until(),
                    'observation_rejection':self.last_observation_rejection,
                    'observation_phase_ns':self.last_observation_phase_ns,
                    'action_layout':self.action_layout,'action_dim':self.action_dim}

    def completed_until(self):
        """Nominal intervals elapsed, NOT measured target attainment."""
        with self._lock:
            if self._fault_completed is not None: return self._fault_completed
            if self.active is None: return 0
            elapsed=max(0,(self.clock()-self.active.start_ns)//self.period)
            return min(self.applied_until,self.active.start+elapsed)

    def snapshot(self):
        """Read-only detached view: visualization must never consume a policy token."""
        with self._lock:
            last=self.records[-1] if self.records else None
            return {**self.status(), 'last_applied':None if last is None else last.action.copy(),
                    'active_actions':None if self.active is None else self.active.actions.copy(),
                    'pending_actions':None if self.pending is None else self.pending.actions.copy()}

    def observation_step_at(self,capture_ns):
        """Use the acquisition clock, not the later encoding/receive cursor."""
        with self._lock:
            if type(capture_ns) is not int or not self.epoch_ns<=capture_ns<=self.clock():
                raise ValueError('capture is outside this episode clock')
            if self.records and self.records[0].policy_step>0 and capture_ns<=self.records[0].applied_ns:
                raise ValueError('capture older than retained receipts')
            return self._applied_at(capture_ns)

    def _reject_observation(self,reason):
        self.last_observation_rejection=reason
        return None

    def _drop_block(self,reason):
        """QoS: discard an expired/invalid block and wait for a fresh one.

        The episode stays alive; only >=max_consecutive_drops in a row faults.
        """
        self.drops+=1; self.consec_drops+=1
        self.last_observation_rejection=reason
        if self.consec_drops>=self.max_consecutive_drops:
            self.invalidate(f'persistent block loss: {reason} x{self.consec_drops}')
            raise RuntimeError(self.error)
        return False

    def dump_ledger(self, path):
        with self._lock:
            path=Path(path)
            path.parent.mkdir(parents=True,exist_ok=True)
            payload={'status':self.status(), 'records':[
                {**vars(r), 'action':r.action.tolist()} for r in self.records]}
            path.write_text(json.dumps(payload,indent=2))

    def boundary_ns(self):
        return None if self.active is None else self.active.start_ns+C*self.period

    def _applied_at(self,capture_ns):
        # The ledger is ordered and only contains verified receipts.
        for rec in reversed(self.records):
            if rec.applied_ns < capture_ns:
                return rec.policy_step+1
        return 0

    def begin(self, capture_ns, observation_step):
        """Return Request or None (not yet time / stale obs); no network under lock.

        capture_ns is acquisition time in the client monotonic clock domain.
        observation_step is the index of the next command at acquisition;
        it must be stamped by the synchronized driver, not at JPEG completion.
        """
        with self._lock:
            if self.error or self.pending is not None or self.inflight is not None:
                return None
            now=self.clock()
            if type(capture_ns) is not int or type(observation_step) is not int:
                raise ValueError('driver must provide integer acquisition time and step')
            if not self.epoch_ns<=capture_ns<=now:
                return self._reject_observation('capture_clock_or_episode')
            if self.records and self.records[0].policy_step>0 and capture_ns<=self.records[0].applied_ns:
                return self._reject_observation('capture_older_than_ledger')
            if observation_step!=self._applied_at(capture_ns):
                return self._reject_observation('capture_cursor_mismatch')
            active=self.active
            if active is None:
                if observation_step!=0 or now-capture_ns>self.hold_max_age: return None
                k=0; parent=0; valid=(False,)*C; deadline=None
            else:
                k=active.end; parent=active.plan_id; valid=(True,)*C
                boundary=self.boundary_ns()
                if self.mode=='sync':
                    # Last command must have covered its full nominal interval.
                    if self.applied_until!=k or capture_ns<boundary or observation_step!=k or now-capture_ns>self.hold_max_age:
                        return None
                    deadline=None
                else:
                    if now>=boundary-self.margin:
                        # Pipelining window closed. Inside the grace we are just
                        # waiting for the boundary to roll (normal case); beyond
                        # it a block expired or was dropped -> re-anchor a fresh
                        # plan on the current cursor so control resumes.
                        if now<boundary+2*self.period: return None
                        if observation_step!=k: return None
                        if now-capture_ns>self.hold_max_age: return None
                        deadline=None
                    else:
                        lead=self.lead_steps
                        if lead>C:
                            self._require(False,'latency budget exceeds one committed block')
                        # A valid pre-action frame arrives slightly BEFORE its nominal
                        # node. Do not discard it simply because the wall-clock launch
                        # threshold has not yet been crossed (common camera/control race).
                        if observation_step<k-lead: return None
                        # Observation age is checked separately from request/installation latency.
                        if now-capture_ns>self.obs_age: return self._reject_observation('stale_observation')
                        if not active.start<=observation_step<=k: return None
                        # Strict discrete-time first version: capture must be near
                        # the pre-action grid node, not an arbitrary old image.
                        expected=active.start_ns+(observation_step-active.start)*self.period
                        phase=capture_ns-expected
                        if abs(phase)>self.obs_tol: return self._reject_observation('observation_phase_outside_contract')
                        self.last_observation_phase_ns=phase
                        deadline=boundary-self.margin
            req=Request(self.episode_id,f'{self.episode_id}:{k}',parent,k,observation_step,
                        self.applied_until,self.issued_until,valid,self.hz)
            req.validate()
            self.last_observation_rejection=None
            self.inflight=(req,capture_ns,now,deadline)
            return req

    def accept(self, req, payload):
        """Validate reply and enqueue Pending; never advance execution on return."""
        with self._lock:
            if self.error or self.inflight is None or self.inflight[0]!=req:
                return False  # late/duplicate/previous reset
            _,capture_ns,sent,deadline=self.inflight
            now=self.clock()
            self.inflight=None
            try:
                a = decode_actions(req, payload, self.action_layout, self.action_dim)
            except RuntimeError as exc:
                return self._drop_block(f'bad response: {exc}')
            if deadline is not None:
                if now>deadline:
                    return self._drop_block('late_response')
                self.latencies.append(now-sent)
            else:
                if now-capture_ns>self.hold_max_age:
                    return self._drop_block('held_observation_too_old')
            self.consec_drops=0
            self.pending=Plan(req,a.copy(),capture_ns,now)
            return True

    def tick(self, apply, validate):
        """Run from existing RAIL control timer. At most one policy command.

        apply(episode_id,plan_id,step,action,due_ns) -> Receipt, after actual
        controller application. validate(plan, capture_ns) must verify tracking,
        limits, state drift, and safety before activation; not a dummy True.
        """
        with self._lock:
            if self.error: raise RuntimeError(self.error)
            now=self.clock()
            if self.active is None or (self.applied_until==self.active.end and now>=self.boundary_ns()):
                if self.pending is None:
                    # QoS: hold the last commanded pose and wait for a fresh
                    # block. begin() re-anchors once the gap exceeds the grace.
                    return None
                p=self.pending
                self._require(p.start==self.applied_until,'activation boundary mismatch')
                if self.active is not None and self.mode=='async':
                    due=self.boundary_ns()
                    if now-due>self.tol:
                        # QoS: a dropped/expired block left the grid behind;
                        # re-anchor the nominal boundary at activation time.
                        due=now
                else:
                    self._require(now-p.capture_ns<=self.hold_max_age,'stale held observation at activation')
                    due=now
                self._require(bool(validate(p,p.capture_ns)), 'robot refused activation (tracking/safety)')
                p.start_ns=due; self.active=p; self.pending=None
            p=self.active
            if self.applied_until==p.end: return None # final interval still active
            i=self.applied_until
            due=p.start_ns+(i-p.start)*self.period
            if now<due: return None
            # QoS: a late node publishes late (no catch-up playback, no fault).
            self._require(self.issued_until==i,'unconfirmed outstanding command')
            action=p.actions[i-p.start].copy()
            issued=self.clock()
            self.issued_until=i+1
            try:
                receipt=apply(self.episode_id,p.plan_id,i,action.copy(),due)
            except Exception as exc:
                self.invalidate(f'controller application failed: {exc}')
                raise
            self._require(isinstance(receipt,Receipt),'missing hardware receipt (enqueue is not ACK)')
            self._require((receipt.episode_id,receipt.plan_id,receipt.policy_step)==(self.episode_id,p.plan_id,i),'receipt identity mismatch')
            self._require(type(receipt.applied_ns) is int and issued<=receipt.applied_ns<=self.clock() and 0<=receipt.applied_ns-due<=self.tol,'application timing violation')
            got=np.asarray(receipt.applied_action)
            self._require(receipt.tracking_ok is True and got.shape==action.shape and np.isfinite(got).all() and np.allclose(got,action,atol=self.atol,rtol=0),'applied action changed or tracking fault')
            self.applied_until=i+1
            immutable=got.copy(); immutable.setflags(write=False)
            record=Record(self.episode_id,p.plan_id,i,due,issued,receipt.applied_ns,immutable)
            self.records.append(record)
            return record
