#!/usr/bin/env bash
# 启动 Pro6000(192.168.168.117)上的 RollFlow G1 模型服务(5572)。
#
# 现场依据(2026-11-27 实探):
#   /home/yiming.chen/models/g1_rollflow_v62_step9999/serve.sh — 现成启动链:
#     G1_CHECKPOINT=$here/checkpoint → exec model_servers/g1_rollflow_v62_step2000/serve.sh
#     → .venv/bin/python -u g1_server.py --checkpoint $G1_CHECKPOINT --port 5572
#   历史日志 serve_5572.*.log: "READY args.port=5572 model=.../g1_rollflow_v62_step9999/checkpoint"
#   G1 web 客户端经 VLA ZMQ 连本机 5572(test_preview_wire.py: ZMQClient(vla_zmq))
#
# 只起模型服务, 不碰机器人; 5566 上的既有服务不动。
set -euo pipefail

# ---- 固定配置 ----
SERVE_SH=${SERVE_SH:-/home/yiming.chen/models/g1_rollflow_v62_step9999/serve.sh}
CKPT_DIR=${CKPT_DIR:-/home/yiming.chen/models/g1_rollflow_v62_step9999/checkpoint}
PORT=${PORT:-5572}
LOG_DIR=${LOG_DIR:-/home/yiming.chen/models/g1_rollflow_v62_step9999}

# ---- 预检 ----
fail() { echo "[FAIL] $*" >&2; exit 1; }
[[ -f "$SERVE_SH" ]] || fail "缺少 $SERVE_SH"
[[ -d "$CKPT_DIR" ]] || fail "缺少 checkpoint 目录 $CKPT_DIR"
timeout 2 bash -c "echo >/dev/tcp/127.0.0.1/$PORT" 2>/dev/null && fail "端口 $PORT 已被占用"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader 2>/dev/null | head -2 || echo "[WARN] 未见 nvidia-smi"

mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/serve_rollflow_rtc_$(date +%Y%m%d_%H%M%S).log

# ---- 启动(套用现场已验证的 serve.sh 链) ----
echo "[INFO] 启动: bash $SERVE_SH  (checkpoint=$CKPT_DIR, port=$PORT)"
echo "[INFO] 日志: $LOG"
nohup bash "$SERVE_SH" >>"$LOG" 2>&1 &
PID=$!
echo "[INFO] PID=$PID"

# 等待就绪: 预热约 14s + 模型加载, 上限 240s
for i in $(seq 1 120); do
  if timeout 2 bash -c "echo >/dev/tcp/127.0.0.1/$PORT" 2>/dev/null; then
    echo "[OK] 端口 $PORT 已监听 (用时 $((i*2))s)"
    grep -E "READY|Start to receive" "$LOG" | tail -2 || true
    exit 0
  fi
  kill -0 "$PID" 2>/dev/null || { echo "[FAIL] 进程退出, 查看日志: $LOG"; tail -30 "$LOG" >&2; exit 1; }
  sleep 2
done
echo "[FAIL] 240s 内端口 $PORT 未监听"; tail -30 "$LOG" >&2; exit 1
