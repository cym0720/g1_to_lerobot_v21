"""Block-boundary smoothing for the strict RTC install path.

The policy predicts each 10-step block independently, so consecutive blocks
can jump at their boundary (RollFlow v62: p95 0.030 rad / max 1.43 rad, and
command jerk ~4x the ground-truth trajectory).  This module reshapes only the
first ``k`` steps of a new block towards a velocity-continued extension of the
previous block's tail, giving position *and* velocity continuity at the
boundary while leaving every later step of the new block untouched.

Pure functions only: no I/O, no threads, no state.  Callers own the policy
schedule and the safety checks (envelope, gripper range); apply them after
blending.  ``k=0`` disables smoothing entirely.

Deployed as ``/data/open-rail/client/core/rtc_boundary_blend.py`` on the robot
and kept in-tree here for tests; ``Issuer.install`` consumes it via
``blend_k`` / ``gripper_clip`` constructor arguments (default: blend off,
gripper clip on).
"""
from __future__ import annotations

import numpy as np

__all__ = ["smoothstep", "extend_tail", "blend_block", "clip_gripper"]


def smoothstep(x: np.ndarray) -> np.ndarray:
    """C1 ramp from 0 to 1 on [0, 1] (clamped outside)."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def extend_tail(prev_block: np.ndarray, steps: int, hull_clip: bool = True) -> np.ndarray:
    """Velocity-continue the last knot of ``prev_block`` for ``steps`` steps.

    ``ext[i] = prev[-1] + (i+1) * v_tail`` where ``v_tail`` is the last policy
    step delta, so the extension is continuous with both position and velocity
    of the previous block.  With ``hull_clip`` the extension is clamped to the
    per-dimension range spanned by the previous block, so blending can never
    create extremes beyond what the two blocks already contain.
    """
    prev = np.asarray(prev_block, dtype=np.float32)
    if prev.ndim != 2 or prev.shape[0] < 2:
        raise ValueError("prev_block must be (C>=2, D)")
    if steps <= 0:
        return np.zeros((0, prev.shape[1]), dtype=np.float32)
    v_tail = prev[-1] - prev[-2]
    ext = prev[-1] + np.arange(1, steps + 1, dtype=np.float32)[:, None] * v_tail
    if hull_clip:
        lo, hi = prev.min(axis=0), prev.max(axis=0)
        ext = np.clip(ext, lo, hi)
    return ext.astype(np.float32)


def blend_block(prev_block: np.ndarray, new_block: np.ndarray, k: int,
                hull_clip: bool = True) -> np.ndarray:
    """Blend the first ``k`` steps of ``new_block`` towards ``prev_block``'s tail.

    ``out[i] = w_i * new[i] + (1 - w_i) * ext[i]`` for ``i < k`` with
    ``w_i = smoothstep((i+1)/k)``; steps ``k:`` are returned unchanged.  At
    ``k=0`` (or no previous block) the input is returned as a copy.
    """
    new = np.asarray(new_block, dtype=np.float32)
    if new.ndim != 2:
        raise ValueError("new_block must be (C, D)")
    prev = np.asarray(prev_block, dtype=np.float32)
    if k <= 0 or prev.size == 0:
        return new.copy()
    if prev.shape != new.shape:
        raise ValueError(f"block shape mismatch: prev {prev.shape} vs new {new.shape}")
    k = min(int(k), new.shape[0])
    ext = extend_tail(prev, k, hull_clip=hull_clip)
    # w_0 = 0 (exact C1 continuity with the previous tail), w_{k-1} = 1 (exact
    # convergence to the prediction before the untouched steps resume).
    w = smoothstep(np.arange(k, dtype=np.float32) / max(k - 1, 1))[:, None]
    out = new.copy()
    out[:k] = w * new[:k] + (1.0 - w) * ext
    return out


def clip_gripper(block: np.ndarray) -> np.ndarray:
    """Clamp the two gripper columns (14:16) to the trained [0, 1] range.

    The regression head is unbounded (RollFlow v62: 64% of replayed points
    stray outside [0, 1] by <= 0.03); the robot worker hard-fails the whole
    RTC chain on such a value, so the install path must never forward one.
    """
    out = np.asarray(block, dtype=np.float32).copy()
    if out.ndim != 2 or out.shape[1] < 16:
        raise ValueError("block must be (C, D>=16)")
    out[:, 14:16] = np.clip(out[:, 14:16], 0.0, 1.0)
    return out
