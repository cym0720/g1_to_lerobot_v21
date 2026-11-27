#!/usr/bin/env python3
"""录制 RollFlow v6.2 模型在 val 20 集上的输出轨迹 — 抖动归因 M 层。

输出:
  trajectory.npz  每集拼接的模型轨迹 actions N x 20(供 replay_g1_dataset_rtc.py --replay-file)
  blocks.npz      pred 块 + rows[ep, k, delay, ms] + truth(对齐后的 GT)
  report.json     模型输出平滑度: 与 GT 的 jerk 对比、块边界跳变、推理耗时、运行间方差

运行(robot207):
  source /home/haichao/fengjungui/cym_ws/rollflow_rtc_openpi/g1_rail20_v62/env.sh
  $PY $E/record_model_trajectory.py [--passes 2] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

from openpi.training.config import get_config
from openpi.policies.policy_config import create_trained_policy
from openpi_client.rolling_rtc_protocol import Request

CONFIG_NAME = "pi05_g1_rail20_rollflow_v62"
CKPT = (Path(os.environ["OPENPI_DATA_HOME"])
        / "openpi-runs/g1_rail20_v62/checkpoints" / CONFIG_NAME / "full_10k/9999")
VAL = Path(os.environ["HF_LEROBOT_HOME"]) / "val"
CAMS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=2,
                        help="每集重复推理次数(测运行间方差)")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("jitter_model_record"))
    return parser.parse_args()


def jerk(x: np.ndarray) -> dict:
    """x: N x D 动作序列, 返回逐关节二阶差分统计(rad)。"""
    d2 = np.diff(x, n=2, axis=0)
    per_joint = np.abs(d2).max(axis=0)
    return dict(max=float(np.abs(d2).max()),
                p95=float(np.percentile(np.abs(d2), 95)),
                worst_joint=int(per_joint.argmax()),
                per_joint_max=[round(float(v), 5) for v in per_joint])


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    policy = create_trained_policy(get_config(CONFIG_NAME), CKPT)
    info = json.loads((VAL / "meta/info.json").read_text())
    prompt = json.loads((VAL / "meta/tasks.jsonl").read_text().splitlines()[0])["task"]
    n_ep = min(args.episodes, info["total_episodes"])

    all_pred, all_truth, all_rows = [], [], []
    traj_by_pass: dict[int, list[np.ndarray]] = {p: [] for p in range(args.passes)}
    for ep in range(n_ep):
        d = dict(episode_chunk=ep // info["chunks_size"], episode_index=ep)
        table = pq.read_table(VAL / info["data_path"].format(**d),
                              columns=["observation.state", "action"])
        state = np.array(table["observation.state"].to_pylist(), np.float32)
        gt = np.array(table["action"].to_pylist(), np.float32)
        ks = list(range(0, len(gt) - 9, 10))
        obs = [k - ([0, 2, 4, 6, 8, 10][(k // 10 - 1) % 6] if k else 0) for k in ks]
        needed = set(obs)
        images = {}
        for cam in CAMS:
            with av.open(str(VAL / info["video_path"].format(**d,
                         video_key="observation.images." + cam))) as f:
                images[cam] = {j: fr.to_ndarray(format="rgb24").transpose(2, 0, 1)
                               for j, fr in enumerate(f.decode(video=0)) if j in needed}
        for p in range(args.passes):
            policy.reset()
            eid = str(uuid.uuid4())
            blocks, rows = [], []
            for i, (k, o) in enumerate(zip(ks, obs)):
                q = Request(eid, str(i), i, k, o, o, o, (bool(i),) * 10, 30.)
                inp = dict(images={c: images[c][o] for c in CAMS}, state=state[o],
                           prompt=prompt, rolling_rtc=q.to_dict())
                t = time.perf_counter()
                out = policy.infer(inp)
                ms = (time.perf_counter() - t) * 1000
                a = np.asarray(out["actions"])
                assert a.shape == (10, 20) and np.isfinite(a).all()
                assert out["roll/start_step"] == k and out["roll/parent_plan_id"] == i
                blocks.append(a.copy())
                rows.append([ep, k, k - o, ms])
            model_traj = np.concatenate(blocks, axis=0)
            traj_by_pass[p].append(model_traj)
            if p == 0:
                all_pred.extend(blocks)
                all_truth.append(gt[:len(model_traj)])
                all_rows.extend(rows)
        print(f"episode {ep} done ({args.passes} passes)", flush=True)

    # 拼接轨迹与平滑度报告
    report = {"episodes": n_ep, "passes": args.passes,
              "checkpoint": str(CKPT), "config": CONFIG_NAME}
    for p in range(args.passes):
        tj = np.concatenate(traj_by_pass[p], axis=0)
        np.savez_compressed(args.out / f"trajectory_pass{p}.npz", actions=tj)
        report[f"pass{p}_jerk"] = jerk(tj)
    gt_all = np.concatenate(all_truth, axis=0)
    report["gt_jerk"] = jerk(gt_all)
    # 块边界跳变: 相邻 10 步块交界处的动作不连续
    model0 = np.concatenate(traj_by_pass[0], axis=0)
    bounds = np.arange(9, len(model0) - 1, 10)
    jump = np.abs(model0[bounds + 1] - model0[bounds])
    report["block_boundary_jump"] = dict(
        max=float(jump.max()), p95=float(np.percentile(jump, 95)),
        worst_joint=int(jump.max(axis=0).argmax()),
        per_joint_max=[round(float(v), 5) for v in jump.max(axis=0)])
    # 运行间方差(同观测两次推理的输出差)
    if args.passes >= 2:
        a0 = np.concatenate(traj_by_pass[0], axis=0)
        a1 = np.concatenate(traj_by_pass[1], axis=0)
        n = min(len(a0), len(a1))
        dv = np.abs(a0[:n] - a1[:n])
        report["run_to_run_diff"] = dict(
            mean=float(dv.mean()), p95=float(np.percentile(dv, 95)),
            max=float(dv.max()))
    rows_arr = np.array(all_rows)
    report["infer_ms"] = dict(p50=float(np.percentile(rows_arr[:, 3], 50)),
                              p95=float(np.percentile(rows_arr[:, 3], 95)),
                              max=float(rows_arr[:, 3].max()))
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(args.out / "blocks.npz", pred=np.array(all_pred, dtype=object),
                        truth=np.array(all_truth, dtype=object), rows=rows_arr)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
