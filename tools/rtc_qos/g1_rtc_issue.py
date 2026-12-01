"""G1 SDK-sent cursor. All policy steps and timestamps belong to the robot worker."""
from collections import deque
from threading import Condition, Thread
from time import monotonic_ns
from uuid import uuid4

import numpy as np

from .rolling_rtc_protocol import C
from .rtc_boundary_blend import blend_block, clip_gripper


class Issuer:
    period = round(1e9 / 30)

    subdivisions = 4  # arm samples per 30 Hz policy interval

    def __init__(self, publish, publish_arm=None, blend_k=0, gripper_clip=True):
        self.publish = publish
        self.publish_arm = publish_arm
        # Block-boundary smoothing: blend_k steps of each new block towards the
        # velocity-continued tail of the active block (0 = off).  gripper_clip
        # clamps the two gripper columns to the trained [0, 1] range so a
        # stray regression value can never fault the whole RTC chain.
        self.blend_k = int(blend_k)
        self.gripper_clip = bool(gripper_clip)
        self.cv = Condition()
        self.episode = None
        self.active = self.pending = None
        self.issued = self.parent = 0
        self.ledger = deque(maxlen=128)
        self.fault = None
        self.late_pubs = 0
        self.closed = False
        self.worker = Thread(target=self._run, daemon=True)
        self.worker.start()

    def stop(self):
        with self.cv:
            self.episode = None
            self.pending = self.active = None
            self.cv.notify_all()

    def close(self):
        self.stop()
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        self.worker.join(timeout=1)

    def begin(self):
        with self.cv:
            if self.closed or self.episode:
                raise RuntimeError("RTC worker is closed or already armed")
            self.episode = uuid4().hex
            self.start = monotonic_ns()
            self.parent = self.issued = 0
            self.fault = None
            self.ledger.clear()
            return self.episode

    def snapshot(self, capture):
        with self.cv:
            if not self.episode or capture < self.start:
                return None
            # Count completed SDK publications strictly before acquisition.
            # An observation during a multi-publisher call has ambiguous progress.
            if any(lo <= capture <= hi for _, lo, hi in self.ledger):
                return None
            if self.ledger and self.ledger[0][0] and capture <= self.ledger[0][2]:
                return None
            step = next((i+1 for i, _, hi in reversed(self.ledger) if hi < capture), 0)
            return dict(episode=self.episode, parent=self.parent, observation_step=step,
                        issued_until=self.issued, pending=self.pending is not None,
                        fault=self.fault, capture_ns=capture)

    def install(self, episode, plan, capture, actions):
        with self.cv:
            if self.fault:
                raise RuntimeError(self.fault)
            if episode != self.episode or self.pending is not None or plan != self.parent+1:
                raise RuntimeError("stale or competing RTC plan")
            now = monotonic_ns()
            if self.parent and now >= self.origin + self.parent*C*self.period:
                # QoS: the successor arrived after a hold/drop gap -> re-anchor
                # the knot grid at arrival instead of faulting the chain.
                self.origin = now - self.parent*C*self.period
            if now-capture > (C*self.period if self.parent else 500_000_000) or now < capture:
                raise RuntimeError(f"stale RTC observation: plan={plan} age_ms={(now-capture)/1e6:.1f}")
            actions = np.asarray(actions, dtype=np.float32)
            if actions.shape != (C,20) or not np.isfinite(actions).all():
                raise ValueError("invalid Rail20 block")
            if self.gripper_clip:
                actions = clip_gripper(actions)
            if self.blend_k and self.parent and self.active is not None:
                actions = blend_block(self.active, actions, self.blend_k)
            self.pending = actions.copy()
            if not self.parent:
                self.origin = now
                self.tick = 0
            self.cv.notify_all()

    def _run(self):
        with self.cv:
            while not self.closed:
                if not self.episode or self.fault or (self.active is None and self.pending is None):
                    self.cv.wait()
                    continue
                now = monotonic_ns()
                n = self.subdivisions
                # Skip late intermediate samples. Always visit the next policy knot.
                elapsed_ticks = (now-self.origin)*n // self.period
                self.tick = max(self.tick, min(elapsed_ticks, self.issued*n))
                due = self.origin + self.tick*self.period//n
                remaining = due-now
                if remaining > 0:
                    self.cv.wait(remaining/1e9)
                    continue
                try:
                    phase = self.tick % n
                    if phase:
                        if -remaining > self.period//(2*n):
                            self.tick += 1
                            continue
                        i = self.issued % C
                        target = self.active[i] if i else (
                            self.pending[0] if self.pending is not None else None)
                        if target is None:
                            # No endpoint yet. Hold the last knot until its deadline.
                            self.tick = self.issued*n
                            continue
                        arm = self.active[i-1, :14]
                        endpoint = target[:14]
                        self.publish_arm(arm + (endpoint-arm)*(phase/n), endpoint)
                        self.tick += 1
                        continue
                    # QoS: a late knot publishes late; never fault the chain.
                    if self.issued % C == 0:
                        if self.pending is None:
                            # QoS: hold at the boundary and wait for a fresh
                            # successor block instead of faulting the chain.
                            self.cv.wait(0.05)
                            continue
                        self.active, self.pending = self.pending, None
                        self.parent += 1
                    start = monotonic_ns()
                    self.publish(self.active[self.issued % C])
                    end = monotonic_ns()
                    self.ledger.append((self.issued, start, end))
                    self.issued += 1
                    self.tick += 1 if self.publish_arm is not None else n
                    if end-due >= self.period//2:
                        self.late_pubs += 1
                except Exception as exc:
                    self.fault = str(exc)
                    self.active = self.pending = None
