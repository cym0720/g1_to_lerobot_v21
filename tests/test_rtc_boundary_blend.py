"""Tests for the RTC block-boundary blend helpers (pure functions)."""
import numpy as np
import pytest

from tools.rtc_boundary_blend import blend_block, clip_gripper, extend_tail, smoothstep


def make_block(seed: int, c: int = 10, d: int = 20) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(c, d)).astype(np.float32)


def test_k0_is_noop():
    prev, new = make_block(0), make_block(1)
    assert np.array_equal(blend_block(prev, new, 0), new)


def test_no_previous_block_is_noop():
    new = make_block(2)
    assert np.array_equal(blend_block(np.zeros((0, 20), np.float32), new, 5), new)


def test_boundary_position_and_velocity_continuity():
    prev = make_block(3)
    new = prev + 0.5  # constant jump: new[0] - prev[-1] = 0.5
    out = blend_block(prev, new, 5, hull_clip=False)
    ext0 = prev[-1] + (prev[-1] - prev[-2])  # first extension step
    assert np.allclose(out[0], ext0, atol=1e-6)         # exact C1 at boundary
    # Blend must cut the raw jump at the boundary.
    assert np.abs(out[0] - prev[-1]).max() < np.abs(new[0] - prev[-1]).max()


def test_converges_and_leaves_tail_untouched():
    prev, new = make_block(4), make_block(5)
    out = blend_block(prev, new, 5)
    assert np.allclose(out[4], new[4], atol=1e-6)      # w=1 at i=k-1
    assert np.array_equal(out[5:], new[5:])            # later steps untouched


def test_hull_clip_bounds_output():
    prev = make_block(6)
    new = prev + 3.0
    out = blend_block(prev, new, 8, hull_clip=True)
    lo = np.minimum(prev.min(0), new.min(0))
    hi = np.maximum(prev.max(0), new.max(0))
    assert (out >= lo - 1e-6).all() and (out <= hi + 1e-6).all()


def test_extend_tail_velocity_continuation():
    prev = np.zeros((10, 20), np.float32)
    prev[:, 0] = np.arange(10)  # constant velocity 1 on dim 0
    ext = extend_tail(prev, 3, hull_clip=False)
    assert np.allclose(ext[:, 0], [10.0, 11.0, 12.0])


def test_smoothstep_endpoints():
    assert smoothstep(np.array([0.0, 1.0, -1.0, 2.0]))[0] == 0.0
    assert smoothstep(np.array([0.0, 1.0]))[1] == 1.0


def test_clip_gripper_clamps_and_idempotent():
    block = make_block(7)
    block[:, 14] = -0.05
    block[:, 15] = 1.2
    out = clip_gripper(block)
    assert out[:, 14].min() >= 0.0 and out[:, 15].max() <= 1.0
    assert np.array_equal(clip_gripper(out), out)


def test_invalid_shapes_raise():
    with pytest.raises(ValueError):
        blend_block(np.zeros((3, 20), np.float32), np.zeros((3, 19), np.float32), 2)
    with pytest.raises(ValueError):
        clip_gripper(np.zeros((3, 14), np.float32))
