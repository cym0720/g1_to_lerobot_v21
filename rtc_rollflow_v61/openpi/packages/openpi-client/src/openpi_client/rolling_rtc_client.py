"""Native OpenPI WebSocket adapter using the exact RAIL execution state machine.
Call inference from the observation/RPC thread and tick from the control thread.
Never wrap this in ActionChunkBroker or RTCActionBroker.
"""
from copy import deepcopy
from threading import Lock
import numpy as np
from .rolling_rtc_runtime import Runtime, Receipt
from .rolling_rtc_protocol import VERSION, H, C, LAYOUT


class RollingClient:
    def __init__(self, policy, driver, *, policy_hz, mode="async", action_layout=LAYOUT, action_dim=16, **timing):
        metadata = policy.get_server_metadata().get("rolling_rtc", {})
        expected = {"version": VERSION, "horizon": H, "chunk_size": C, "action_layout": action_layout}
        if any(metadata.get(k) != v for k, v in expected.items()) or not np.isclose(metadata.get("policy_hz", -1), policy_hz, rtol=0, atol=1e-6):
            raise ValueError("server/model/runtime contract mismatch")
        if metadata.get("action_dim", 16) != action_dim:
            raise ValueError("server/model action dimension mismatch")
        for name in ("rolling_rtc_apply", "rolling_rtc_validate", "rolling_rtc_stop", "rolling_rtc_reset"):
            if not callable(getattr(driver, name, None)):
                raise RuntimeError(f"verified driver hook required: {name}")
        if getattr(driver, "rolling_rtc_action_layout", None) != action_layout:
            raise ValueError("driver action layout mismatch")
        self.policy, self.driver = policy, driver
        self.runtime = Runtime(policy_hz=policy_hz, mode=mode, action_layout=action_layout, action_dim=action_dim, **timing)
        self._rpc_lock = Lock()
        self._lifecycle_lock = Lock()
        self._stop_lock = Lock()
        self._stopped = False
        self._prompt = None
        self.driver.rolling_rtc_reset(self.runtime.episode_id, self.runtime.epoch_ns, self.runtime.hz)

    def stop(self, reason):
        self.runtime.invalidate(reason)
        with self._stop_lock:
            if not self._stopped:
                self.driver.rolling_rtc_stop(reason)
                self._stopped = True

    def reset(self):
        # Do not reset while a blocking RPC or a driver application is outstanding.
        self.stop("reset")
        with self._rpc_lock, self._lifecycle_lock:
            # Keep the old episode faulted until the transport and driver reset succeed.
            try:
                if callable(getattr(self.policy, "reset", None)): self.policy.reset()
                self.runtime.reset()
                self.driver.rolling_rtc_reset(self.runtime.episode_id, self.runtime.epoch_ns, self.runtime.hz)
                self._prompt = None
                self._stopped = False
            except Exception as exc:
                self.runtime.invalidate(f"reset failed: {exc}")
                raise

    def infer(self, observation, *, capture_ns, observation_step):
        with self._rpc_lock:
            try:
                req = self.runtime.begin(capture_ns, observation_step)
                if req is None: return False
                obs = deepcopy(observation)
                if self._prompt is not None and obs.get("prompt") != self._prompt:
                    raise RuntimeError("instruction changed; stop/reset first")
                self._prompt = obs.get("prompt")
                budget = self.runtime.request_timeout(req)
                if budget <= 0: raise TimeoutError("no request budget")
                result = self.policy.infer({**obs, "rolling_rtc": req.to_dict()}, timeout=budget)
                return self.runtime.accept(req, result)
            except Exception as exc:
                self.stop(str(exc))
                raise

    def tick(self):
        try:
            with self._lifecycle_lock:
                return self.runtime.tick(self.driver.rolling_rtc_apply, self.driver.rolling_rtc_validate)
        except Exception as exc:
            self.stop(str(exc))
            raise
