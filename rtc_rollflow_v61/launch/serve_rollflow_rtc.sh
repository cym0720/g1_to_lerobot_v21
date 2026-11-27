#!/usr/bin/env bash
# 启动 Pro6000(192.168.168.117)上的 RollFlow G1 模型服务, 服务端口 5572。
#
# 证据(2026-11-26 现场):
#   output/diagnostics/g1_async_rtc_20261126/验收与测试.md — "Pro6000 的 RollFlow 服务运行在 5572, 加载 G1 Rail20 v62 的 step 9999"
#   memorix #61 — 模型端=Pro6000 g1_rollflow_v62_step9999/checkpoint
#   rtc_rollflow_v61/README.md §6 — serve_policy.py 文档命令(OpenPI WebSocket 部署方式)
#   rtc_rollflow_v61/RUNTIME.md §4 — RAIL server 配置契约: config=pi05_teleavatar_v2_rolling_rtc_torch, model_path=<checkpoint>
#   test_preview_wire.py — G1 web 客户端用 VLA ZMQ 连 5572(ZMQClient(vla_zmq))
#
# 注意: 若目标环境 5572 是 RAIL ZMQ 服务(而非 OpenPI WebSocket), 只需改下面 START_CMD 一行,
#       config/model_path 契约不变(RUNTIME.md §4)。本脚本只起服务, 不碰机器人。
set -euo pipefail

# ---- 固定配置 ----
PORT=${PORT:-5572}
CFG=${CFG:-pi05_teleavatar_v2_rolling_rtc_torch}
CKPT=${CKPT:-/data/open-rail/data/models/g1_rollflow_v62_step9999/checkpoint}   # 含 model.safetensors + assets/rolling_rtc_contract.json
OPENPI_HOME=${OPENPI_HOME:-/data/open-rail/source/openpi}                       # 服务端 openpi checkout(唯一需按目标环境核对的路径)
LOG_DIR=${LOG_DIR:-/tmp}
SESSION=${SESSION:-rollflow-rtc-server}
export PORT

# ---- 预检 ----
fail() { echo "[FAIL] $*" >&2; exit 1; }
[[ -f "$CKPT/model.safetensors" ]] || fail "CKPT 缺少 model.safetensors: $CKPT (用 CKPT=... 覆盖)"
[[ -f "$CKPT/assets/rolling_rtc_contract.json" ]] || echo "[WARN] 缺少 assets/rolling_rtc_contract.json — checkpoint 可能不是 rolling 训练产物"
[[ -d "$OPENPI_HOME" ]] || fail "缺少 OPENPI_HOME=$OPENPI_HOME (用 OPENPI_HOME=... 覆盖)"
python3 - <<'EOF' || fail "端口 ${PORT} 已被占用"
import socket, os
s = socket.socket(); port = int(os.environ.get("PORT", 5572))
exit(0 if s.connect_ex(("127.0.0.1", port)) else 1)
EOF
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=index,memory.used --format=csv,noheader || echo "[WARN] 未见 nvidia-smi"

# ---- 启动命令(按目标环境入口固定这一行; 默认=README §6 文档命令) ----
cd "$OPENPI_HOME"
START_CMD=(uv run --no-sync scripts/serve_policy.py policy:checkpoint
           --policy.config "$CFG" --policy.dir "$CKPT")
LOG=$LOG_DIR/serve_rollflow_rtc_$(date +%Y%m%d_%H%M%S).log
echo "[INFO] 启动命令: ${START_CMD[*]}"
echo "[INFO] 日志: $LOG"
if command -v tmux >/dev/null 2>&1; then
  tmux has-session -t "$SESSION" 2>/dev/null && fail "tmux 会话 $SESSION 已存在"
  tmux new-session -d -s "$SESSION" "cd $OPENPI_HOME && ${START_CMD[*]} 2>&1 | tee -a $LOG"
  echo "[INFO] tmux 会话: $SESSION (tail -f $LOG 查看)"
else
  nohup "${START_CMD[@]}" >>"$LOG" 2>&1 &
  echo "[INFO] PID=$!"
fi
echo "[NEXT] 服务就绪后, AGI 侧跑 launch_openrail_rollflow_rtc.sh 并在 9000 页面选 rollflow_rtc 验证 Rolling preview 连续递增。"
