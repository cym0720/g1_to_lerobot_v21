#!/usr/bin/env python3
"""Replay dataset G1 trajectories through the production RTC arm publisher.

抖动归因用的执行层(E)实验: 数据集 GT 轨迹开环回放, 走与闭环相同的生产路径
(Issuer -> RobotBody._rtc_publish_arm, 30Hz policy 块 / 120Hz arm 发布),
逐次发布记录 commanded vs measured, 输出执行层抖动指标。

对比对象(归因表):
  E = 本脚本(执行层, 无模型)
  M = 模型层离线: 同观测多次前向的动作平滑度/块边界跳变/运行间方差
  C = 闭环真机(见 验收与测试.md / memorix #61)
E 抖动小而 C 抖动大 -> 模型层; E 也抖 -> 执行层。

默认仅预检; 物理运动需 --execute, 且要求 develop 场景 + 空闲控制权限
(与 replay_g1_smooth_baseline.py 相同前置条件)。依赖同目录 replay_g1_dataset.py。
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import requests
import yaml

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_g1_dataset import (control_status, load_episodes, load_robot,
                               read_live, transition_duration)
from client.core.g1_rtc_issue import Issuer
from client.robots.agibot_g1.body_robot import RobotBody

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/1020_1026_1027/train"))
    parser.add_argument("--start-episode", type=int, default=0)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--policy-hz", type=float, default=30.0)
    parser.add_argument("--align-first", action="store_true",
                        help="允许从当前位姿平滑过渡到第一集起始位姿")
    parser.add_argument("--replay-file", type=Path, default=None,
                        help="回放 npz 中的 20D 动作序列(如录制的模型输出), 跳过数据集加载")
    parser.add_argument("--execute", action="store_true", help="真机执行; 默认仅预检")
    parser.add_argument("--output", type=Path,
                        default=ROOT/"output/diagnostics"/time.strftime("g1_dataset_rtc_%Y%m%d_%H%M%S"))
    return parser.parse_args()


def quintic_blend(count: int) -> np.ndarray:
    phase = np.linspace(0.0, 1.0, count)
    return (10*phase**3 - 15*phase**4 + 6*phase**5).astype(np.float32)


def build_sequence(episodes: list[dict], start_arm: np.ndarray, limits: dict,
                   transition_min_sec: float, transition_max_velocity: float,
                   transition_max_acceleration: float) -> tuple[np.ndarray, list[dict]]:
    """拼出整段回放序列: 集间 quintic 过渡帧 + 各集 GT 动作, 20D。"""
    seq_parts: list[np.ndarray] = []
    meta: list[dict] = []
    current_arm = start_arm.copy()
    args_like = SimpleNamespace(transition_min_sec=transition_min_sec,
                                transition_max_velocity=transition_max_velocity,
                                transition_max_acceleration=transition_max_acceleration)
    for position, episode in enumerate(episodes):
        target_arm = episode["states"][0, :14].copy()
        delta = target_arm - current_arm
        duration = transition_duration(delta, args_like)
        steps = max(1, int(round(duration * 30)))
        blend = quintic_blend(steps)[:, None]
        transition = np.zeros((steps, 20), np.float32)
        transition[:, :14] = current_arm + blend*delta
        transition[:, 14:16] = episode["actions"][0, 14:16]
        transition[:, 16:20] = episode["actions"][0, 16:20]
        if position or float(np.abs(delta).max()) > 1e-3:
            seq_parts.append(transition)
            meta.append({"kind": "transition", "to_episode": episode["index"], "steps": steps})
        seq_parts.append(episode["actions"].astype(np.float32))
        meta.append({"kind": "episode", "episode": episode["index"], "steps": len(episode["actions"])})
        current_arm = episode["actions"][-1, :14].copy()
    sequence = np.concatenate(seq_parts, axis=0)
    lower = np.asarray(limits["arm_lower"], dtype=np.float32)
    upper = np.asarray(limits["arm_upper"], dtype=np.float32)
    if np.any(sequence[:, :14] < lower) or np.any(sequence[:, :14] > upper):
        raise RuntimeError("Reference exceeds installed arm limits")
    if np.any(sequence[:, 14:16] < 0.0) or np.any(sequence[:, 14:16] > 1.0):
        raise RuntimeError("Gripper reference outside [0, 1]")
    return sequence, meta


def main() -> int:
    args = parse_args()
    if args.replay_file is not None:
        payload = np.load(args.replay_file)
        key = "actions" if "actions" in payload else payload.files[0]
        sequence = np.asarray(payload[key], dtype=np.float32)
        if sequence.ndim != 2 or sequence.shape[1] != 20:
            raise SystemExit(f"--replay-file must hold N x 20 actions; got {sequence.shape}")
        episodes = None
        print(f"Replaying recorded trajectory {args.replay_file}: "
              f"{len(sequence)} steps", flush=True)
    else:
        episodes, source_fps = load_episodes(args)
        frames = sum(len(e["actions"]) for e in episodes)
        print(f"Episodes {episodes[0]['index']}-{episodes[-1]['index']}, "
              f"{frames} frames, source fps {source_fps:g}", flush=True)
    if not args.execute:
        print("Preflight only; no SDK opened, no commands sent.")
        return 0

    # 与 smooth_baseline 相同的现场前置: web 空闲 + develop 场景 + 空闲控制权限
    status = requests.get("http://127.0.0.1:9000/api/client/status", timeout=3).json()["data"]
    if any(status.get(k) for k in ("control_running", "inference_running", "observe_running", "starting")):
        raise RuntimeError("Stop the Open-RAIL client before replay")
    authority = control_status("/run/a2d-control-manager/control.sock")
    if authority["scene"] != "develop" or authority.get("active"):
        raise RuntimeError("Replay requires develop scene and idle control authority")
    cfg = yaml.safe_load((ROOT/"conf/pi05_g1_wrist_rail_pro6000.yaml").read_text())
    limits = yaml.safe_load(Path("/data/deploy_g1/config/agi.yaml").read_text())["control"]
    sdk_args = SimpleNamespace(locator_ip=None, discovery_uri="http://10.42.0.101:2379")
    robot = load_robot(sdk_args)

    rows: list[tuple] = []
    worker = None
    summary: dict = {"executed": False, "episodes": [e["index"] for e in episodes]}
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        initial, _ = read_live(robot)
        if episodes is None:
            sequence = np.asarray(payload[key], dtype=np.float32)
            meta = [{"kind": "replay_file", "steps": len(sequence)}]
            lower = np.asarray(limits["arm_lower"], dtype=np.float32)
            upper = np.asarray(limits["arm_upper"], dtype=np.float32)
            if np.any(sequence[:, :14] < lower) or np.any(sequence[:, :14] > upper):
                raise RuntimeError("Reference exceeds installed arm limits")
        else:
            sequence, meta = build_sequence(episodes, initial.astype(np.float32), limits,
                                            2.0, 0.25, 0.5)
        summary.update(policy_hz=args.policy_hz, policy_steps=len(sequence),
                       sequence=meta, initial=initial.tolist())
        print(json.dumps({"policy_steps": len(sequence), "sequence": meta}), flush=True)

        body = SimpleNamespace(robot=robot, config=SimpleNamespace(
            rtc_max_joint_delta=cfg["teleop"]["teleop_outlier_max_arm_joint_delta"]))

        def publish_knot(action):
            RobotBody._rtc_publish(body, np.asarray(action, dtype=np.float32))
            measured, stamp = robot.arm_joint_states_nearest(time.time_ns())
            rows.append((time.monotonic_ns(), int(stamp), 1, np.asarray(action[:14], dtype=np.float64),
                         np.asarray(measured, dtype=np.float64)))

        def publish_sub(arm, endpoint):
            RobotBody._rtc_publish_arm(body, arm, endpoint)
            measured, stamp = robot.arm_joint_states_nearest(time.time_ns())
            rows.append((time.monotonic_ns(), int(stamp), 0, np.asarray(arm, dtype=np.float64),
                         np.asarray(measured, dtype=np.float64)))

        worker = Issuer(publish_knot, publish_sub)
        ep = worker.begin()
        worker.install(ep, 1, time.monotonic_ns(), sequence[:10])
        installed = 1
        deadline = time.monotonic() + len(sequence)/args.policy_hz + 10
        while True:
            with worker.cv:
                if worker.fault:
                    raise RuntimeError(worker.fault)
                if worker.issued >= len(sequence):
                    worker.stop()
                    break
                if installed*10 < len(sequence) and installed == worker.parent \
                        and worker.pending is None:
                    worker.install(ep, installed+1, time.monotonic_ns(),
                                   sequence[installed*10:(installed+1)*10])
                    installed += 1
            if time.monotonic() > deadline:
                raise RuntimeError("Replay deadline exceeded")
            time.sleep(.001)
        time.sleep(.4)
        final, _ = read_live(robot)

        t = np.array([r[0] for r in rows], dtype=np.int64)
        stamps = np.array([r[1] for r in rows], dtype=np.int64)
        kinds = np.array([r[2] for r in rows], dtype=np.int8)
        command = np.array([r[3] for r in rows], dtype=np.float64)
        actual = np.array([r[4] for r in rows], dtype=np.float64)
        np.savez_compressed(args.output/"trace.npz", time_ns=t, state_stamp_ns=stamps,
                            kind=kinds, command=command, actual=actual, reference=sequence)
        err = np.abs(command - actual)
        intervals = np.diff(t)/1e6
        knots = kinds == 1
        cmd_knots = command[knots]
        act_knots = actual[knots]
        # 抖动指标: 发布时序 + 跟踪 + 平滑度(knot 二阶差分)
        cmd_jerk = np.abs(np.diff(cmd_knots, n=2, axis=0)).max(axis=1)
        act_jerk = np.abs(np.diff(act_knots, n=2, axis=0)).max(axis=1)
        per_joint_p95 = np.percentile(err, 95, axis=0)
        summary.update(
            executed=True, success=True,
            arm_samples=len(rows), elapsed_s=float((t[-1]-t[0])/1e9),
            publish_interval_p50_ms=float(np.median(intervals)),
            publish_interval_p95_ms=float(np.percentile(intervals, 95)),
            publish_interval_p99_ms=float(np.percentile(intervals, 99)),
            tracking_error_max_rad=float(err.max()),
            tracking_error_p95_rad=float(np.percentile(err, 95)),
            worst_joint_p95_rad=float(per_joint_p95.max()),
            worst_joint=int(per_joint_p95.argmax()),
            command_jerk_max_rad=float(cmd_jerk.max()),
            command_jerk_p95_rad=float(np.percentile(cmd_jerk, 95)),
            measured_jerk_max_rad=float(act_jerk.max()),
            measured_jerk_p95_rad=float(np.percentile(act_jerk, 95)),
            unique_feedback_samples=len(np.unique(stamps)),
            final=final.tolist(),
        )
        print(json.dumps(summary, indent=2), flush=True)
    except BaseException as exc:
        summary.update(executed=bool(rows), success=False, error=str(exc))
        raise
    finally:
        if worker:
            worker.close()
        if rows and not (args.output/"trace.npz").exists():
            np.savez_compressed(args.output/"trace.npz",
                                time_ns=np.array([r[0] for r in rows]),
                                state_stamp_ns=np.array([r[1] for r in rows]),
                                command=np.array([r[2] for r in rows]),
                                actual=np.array([r[3] for r in rows]))
        (args.output/"report.json").write_text(json.dumps(summary, indent=2))
        robot.shutdown()
    return 0


def interrupted(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        sys.exit(130)
