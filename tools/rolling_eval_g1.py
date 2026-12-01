#!/usr/bin/env python3
"""G1 rail20 rolling/fresh evaluation (adapted from rtc_rollflow_v62 scripts/rolling_eval.py).

Builds episode observations on the fly from the LeRobot dataset (no intermediate NPZ),
runs the reference block loop, and reports smoothness metrics: boundary joint jump
error (excess discontinuity beyond GT), absolute boundary jump, per-block RMSE,
gripper/head-waist RMSE, and an optional second pass for run-to-run diff.

Modes:
  rolling  -> RollFlow checkpoint, Request loop (delay sweep), nfe cold=4/warm=1
  fresh    -> native pi0.5 checkpoint, no rolling_rtc input, delay must be 0

Example:
  source env.sh
  python rolling_eval_g1.py --config pi05_g1_rail20_rollflow_v62 \
      --checkpoint .../full_10k/9999 --split .../val --episodes 0 1 2 \
      --mode rolling --delay 6 --out /tmp/r_d6.json
"""
import argparse
import json
import time
import uuid
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

CAMS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]


def load_episode(split: Path, idx: int):
    info = json.loads((split / "meta/info.json").read_text())
    meta = [json.loads(l) for l in (split / "meta/episodes.jsonl").read_text().splitlines()]
    m = meta[idx]
    n = m["length"]
    fmt = dict(episode_chunk=idx // info["chunks_size"], episode_index=idx)
    t = pq.read_table(split / info["data_path"].format(**fmt))
    state = np.stack(t["observation.state"].to_pylist()).astype(np.float32)
    actions = np.stack(t["action"].to_pylist()).astype(np.float32)
    images = {}
    for c in CAMS:
        path = split / info["video_path"].format(**fmt, video_key="observation.images." + c)
        buf = np.empty((n, 224, 224, 3), np.uint8)
        with av.open(str(path)) as v:
            s = v.streams.video[0]
            s.codec_context.thread_count = 1
            j = -1
            for j, fr in enumerate(v.decode(s)):
                if j >= n:
                    break
                buf[j] = fr.to_ndarray(format="rgb24")
        assert j + 1 == n, (path, j + 1, n)
        assert buf[0].std() > 1, "blank first frame"
        images[c] = buf
    assert state.shape == (n, 20) and actions.shape == (n, 20)
    assert np.isfinite(state).all() and np.isfinite(actions).all()
    return state, actions, images, float(info["fps"])


def task_prompt(split: Path) -> str:
    lines = (split / "meta/tasks.jsonl").read_text().splitlines()
    return json.loads(lines[0])["task"]


def metrics(pred, target, chunk=10):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape or pred.ndim != 2 or pred.shape[1] != 20 or not len(pred) or len(pred) % chunk:
        raise ValueError(f"bad aligned blocks: pred {pred.shape} target {target.shape}")
    if not np.isfinite(pred).all():
        raise ValueError("nonfinite trajectory")
    err = pred - target
    arms, grips, lower = np.arange(14), [14, 15], np.arange(16, 20)
    bnd = np.arange(chunk, len(pred), chunk)
    rms = lambda x: float(np.sqrt(np.mean(x * x)))
    has = len(bnd) > 0
    jump = (pred[bnd] - pred[bnd - 1]) - (target[bnd] - target[bnd - 1]) if has else None
    pjump = (pred[bnd] - pred[bnd - 1]) if has else None
    return {
        "policy_steps": int(len(pred)),
        "joint_rmse_rad": rms(err[:, arms]),
        "gripper_rmse": rms(err[:, grips]),
        "head_waist_rmse_rad": rms(err[:, lower]),
        "per_block_joint_rmse_rad": [rms(v[:, arms]) for v in err.reshape(-1, chunk, 20)],
        "boundary_joint_jump_error_rad": rms(jump[:, arms]) if has else None,
        "boundary_joint_jump_abs_rad": rms(pjump[:, arms]) if has else None,
        "boundary_gripper_jump_error": rms(jump[:, grips]) if has else None,
        "boundary_lower_jump_error_rad": rms(jump[:, lower]) if has else None,
        "per_dim_rmse": np.sqrt(np.mean(err ** 2, axis=0)).tolist(),
    }


def seed_policy(policy, seed):
    if policy._is_pytorch_model:
        import torch
        torch.manual_seed(seed)
    else:
        import jax
        policy._rng = jax.random.key(seed)


def run_pass(policy, split, episodes, prompt, mode, delay, seed, max_blocks, rolling):
    seed_policy(policy, seed)
    preds, targets, lat, nfes = [], [], [], []
    for ei in episodes:
        eid = uuid.uuid4().hex  # one cold episode id per dataset episode
        state, actions, images, hz = load_episode(split, ei)
        blocks = min(len(state) // 10, max_blocks or len(state) // 10)
        for b in range(blocks):
            k = b * 10
            d = 0 if b == 0 else delay
            o = k - d
            # Both G1 configs are Aloha-family: state / images(CHW) / prompt
            # (g1_server.observation contract; AlohaInputs._decode_aloha).
            inp = {
                "images": {c: np.ascontiguousarray(images[c][o].transpose(2, 0, 1)) for c in CAMS},
                "state": state[o].astype(np.float32),
                "prompt": prompt,
            }
            if rolling:
                from openpi_client.rolling_rtc_protocol import Request
                req = Request(eid, f"{eid}:{b}", b, k, o, o, o, (b > 0,) * 10, hz)
                inp["rolling_rtc"] = req.to_dict()
            t0 = time.perf_counter()
            result = policy.infer(inp)
            lat.append((time.perf_counter() - t0) * 1000)
            nfes.append(result.get("roll/nfe"))
            y = np.asarray(result["actions"], np.float32)
            if y.ndim != 2 or y.shape[1] != 20 or len(y) < 10 or not np.isfinite(y).all():
                raise ValueError(f"unexpected model output {y.shape}")
            if rolling:
                if result.get("roll/start_step") != k:
                    raise ValueError(f"protocol mismatch start {result.get('roll/start_step')} != {k}")
                want = 4 if b == 0 else 1
                if result.get("roll/nfe") != want:
                    raise ValueError(f"nfe {result.get('roll/nfe')} != {want}")
                if len(y) != 10:
                    raise ValueError(f"rolling must return 10, got {len(y)}")
            preds.append(y[:10].copy())
            targets.append(actions[k:k + 10].copy())
        del state, actions, images
    pred = np.concatenate(preds)
    target = np.concatenate(targets)
    return pred, target, lat, nfes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", required=True, type=Path, help="LeRobot split dir (…/pi05_wrist_rail_20261124/val)")
    p.add_argument("--episodes", type=int, nargs="+", required=True)
    p.add_argument("--mode", choices=["rolling", "fresh"], required=True)
    p.add_argument("--delay", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--second-seed", type=int, default=None, help="also run this seed for run-to-run diff")
    p.add_argument("--max-blocks", type=int, default=None)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if not 0 <= a.delay <= 10:
        p.error("delay 0..10")
    if a.mode == "fresh" and a.delay:
        p.error("fresh baseline requires delay 0")

    from openpi.training import config as cfg_mod
    from openpi.policies.policy_config import create_trained_policy

    cfg = cfg_mod.get_config(a.config)
    rolling = bool(getattr(cfg.model, "rolling_prefix_steps", 0))
    if rolling != (a.mode == "rolling"):
        raise ValueError(f"recipe/mode mismatch: rolling={rolling} mode={a.mode}")
    prompt = task_prompt(a.split)
    print(f"prompt={prompt!r} episodes={a.episodes} mode={a.mode} delay={a.delay}", flush=True)
    policy = create_trained_policy(cfg, a.checkpoint)
    if rolling and not np.isclose(policy.metadata["rolling_rtc"]["policy_hz"], 30.0, rtol=0, atol=1e-6):
        raise ValueError("episode FPS mismatch (expect 30)")

    pred, target, lat, nfes = run_pass(
        policy, a.split, a.episodes, prompt, a.mode, a.delay, a.seed, a.max_blocks, rolling
    )
    report = metrics(pred, target)
    report.update(
        scope="offline heldout replay; recorded observations, not closed-loop",
        config=a.config, checkpoint=str(a.checkpoint), split=str(a.split),
        episodes=a.episodes, mode=a.mode, delay=a.delay, seed=a.seed,
        latency_ms={"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95))},
        nfe_values=sorted(set(int(x) for x in nfes if x is not None)),
        prompt=prompt,
    )
    if a.second_seed is not None:
        pred2, _, _, _ = run_pass(
            policy, a.split, a.episodes, prompt, a.mode, a.delay, a.second_seed, a.max_blocks, rolling
        )
        d = pred2 - pred
        arms = np.arange(14)
        report["run_to_run"] = {
            "seed_pair": [a.seed, a.second_seed],
            "arm_mae_rad": float(np.mean(np.abs(d[:, arms]))),
            "arm_p95_rad": float(np.percentile(np.abs(d[:, arms]), 95)),
            "arm_max_rad": float(np.max(np.abs(d[:, arms]))),
        }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "per_block_joint_rmse_rad"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
