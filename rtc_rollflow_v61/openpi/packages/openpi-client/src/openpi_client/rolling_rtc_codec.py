"""Explicit reversible boundary codec. Never infer units or fabricate a receipt.

A policy's trained action layout is fixed; this converts to a robot's native
layout. Different action semantics (EEF, delta, velocity, effort vs position)
require their own codec and compatible checkpoint, not a dimension permutation.
"""
from dataclasses import dataclass, replace
import numpy as np
from .rolling_rtc_runtime import Receipt


@dataclass(frozen=True)
class ActionCodec:
    policy_layout: str
    native_layout: str
    policy_names: tuple[str, ...]
    native_names: tuple[str, ...]
    scale: tuple[float, ...]  # native units per policy unit, in native order
    offset: tuple[float, ...]
    lower: tuple[float, ...]  # native safe range (reject, do not silently clip)
    upper: tuple[float, ...]

    def __post_init__(self):
        n=len(self.policy_names)
        if (not self.policy_layout or not self.native_layout or n==0 or
            len(set(self.policy_names))!=n or len(self.native_names)!=n or set(self.native_names)!=set(self.policy_names)):
            raise ValueError('action channels must form an explicit bijection')
        a=np.asarray([self.scale,self.offset,self.lower,self.upper],dtype=np.float64)
        if a.shape!=(4,n) or not np.isfinite(a).all() or np.any(a[0]==0) or np.any(a[2]>=a[3]):
            raise ValueError('invalid action unit/range calibration')

    @property
    def dim(self): return len(self.policy_names)

    def _array(self, action):
        a=np.asarray(action,dtype=np.float64)
        if a.ndim<1 or a.shape[-1]!=self.dim or not np.isfinite(a).all():
            raise ValueError('wrong/nonfinite action schema')
        return a

    def encode(self, action):
        indices=[self.policy_names.index(x) for x in self.native_names]
        a=self._array(action)[...,indices]*self.scale+self.offset
        if np.any(a<self.lower) or np.any(a>self.upper):
            raise ValueError('action outside calibrated native bounds')
        return a

    def decode(self, action):
        a=(self._array(action)-self.offset)/self.scale
        indices=[self.native_names.index(x) for x in self.policy_names]
        return a[...,indices].astype(np.float32)


class CodecDriver:
    """Wrap a verified driver with a reversible action-space adapter.

    Native driver returns actual native controller Receipt and verifies a full
    native action plan. Measured state is a separate observation, never used as
    a command receipt. All time/identity fields are passed through unchanged.
    """
    def __init__(self, native, codec: ActionCodec):
        if getattr(native,'rolling_rtc_action_layout',None)!=codec.native_layout:
            raise ValueError('native driver layout mismatch')
        self.native=native; self.codec=codec
        self.rolling_rtc_action_layout=codec.policy_layout
        self.rolling_rtc_action_dim=codec.dim

    def __getattr__(self, name): return getattr(self.native,name)

    def rolling_rtc_validate(self, plan, capture_ns):
        return self.native.rolling_rtc_validate(replace(plan,actions=self.codec.encode(plan.actions)),capture_ns)

    def rolling_rtc_apply(self, episode, plan, step, action, due):
        receipt=self.native.rolling_rtc_apply(episode,plan,step,self.codec.encode(action),due)
        if not isinstance(receipt,Receipt):
            raise RuntimeError('native driver did not return a verified Receipt')
        # Do not repair an incorrect ID, timestamp, tracking flag or command.
        return replace(receipt, applied_action=self.codec.decode(receipt.applied_action))
