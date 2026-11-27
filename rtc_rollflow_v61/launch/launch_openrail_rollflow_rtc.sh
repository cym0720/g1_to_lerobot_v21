#!/usr/bin/env bash
# 启动 AGI 192.168.168.197 上的 Open-RAIL web(9000), 供 RollFlow RTC(G1 async RTC) 使用。
#
# 现场依据(2026-11-27 实探):
#   /data/open-rail/run_web_client.py — 官方入口: python run_web_client.py [--host] [--port] [--conf]
#   /data/conda-envs/open-rail/bin/python — 现有桌面启动脚本使用的解释器
#   web_client/server.py:2554 uvicorn.run(..., port=9000); _execution_config 把 vla_zmq 指向 192.168.168.117:5572
#   client/core/rolling_rtc_* 已部署(V6.1 overlay + RTC 修复)
#   参考: /home/agi/Desktop/start_openrail_g1_full20k.sh(full20k 版启动惯例)
#
# 只起 web 服务, 不碰机器人、不改模型服务。真机流程在 9000 页面人工: 选 rollflow_rtc → Apply → Observe → Infer。
set -euo pipefail

# ---- 固定配置 ----
OPENRAIL_DIR=${OPENRAIL_DIR:-/data/open-rail}
OPENRAIL_PYTHON=${OPENRAIL_PYTHON:-/data/conda-envs/open-rail/bin/python}
WEB_SCRIPT=$OPENRAIL_DIR/run_web_client.py
WEB_HOST=${WEB_HOST:-0.0.0.0}
WEB_PORT=${WEB_PORT:-9000}
WEB_CONF=${WEB_CONF:-default_conf.yaml}
MODEL_IP=${MODEL_IP:-192.168.168.117}   # Pro6000
MODEL_PORT=${MODEL_PORT:-5572}          # RollFlow G1 Rail20 v62 step9999
LOG_DIR=${LOG_DIR:-/tmp/openrail_rollflow_rtc}

# ---- 预检(任一不满足即停) ----
fail() { echo "[FAIL] $*" >&2; exit 1; }
[[ -d "$OPENRAIL_DIR" ]] || fail "缺少 $OPENRAIL_DIR"
[[ -x "$OPENRAIL_PYTHON" ]] || fail "缺少解释器 $OPENRAIL_PYTHON"
[[ -f "$WEB_SCRIPT" ]] || fail "缺少 $WEB_SCRIPT"
grep -q "rolling_rtc" "$OPENRAIL_DIR/client/core/"*.py 2>/dev/null \
  || fail "client/core 未见 rolling_rtc — 确认 V6.1 overlay/RTC 修复已部署"
grep -q "$MODEL_IP" "$OPENRAIL_DIR/web_client/server.py" \
  || echo "[WARN] web_client/server.py 未见 $MODEL_IP — 确认 _execution_config 补丁已应用"
timeout 2 bash -c "echo >/dev/tcp/127.0.0.1/$WEB_PORT" 2>/dev/null && fail "端口 $WEB_PORT 已被占用"
mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/web_$(date +%Y%m%d_%H%M%S).log

# ---- 启动 ----
echo "[INFO] 启动: $OPENRAIL_PYTHON $WEB_SCRIPT --host $WEB_HOST --port $WEB_PORT --conf $WEB_CONF"
echo "[INFO] 日志: $LOG"
nohup "$OPENRAIL_PYTHON" "$WEB_SCRIPT" --host "$WEB_HOST" --port "$WEB_PORT" --conf "$WEB_CONF" >>"$LOG" 2>&1 &
PID=$!
echo "[INFO] PID=$PID"

for i in $(seq 1 30); do
  if timeout 2 bash -c "echo >/dev/tcp/127.0.0.1/$WEB_PORT" 2>/dev/null; then
    echo "[OK] web 已就绪 http://127.0.0.1:$WEB_PORT (用时 ${i}s)"
    break
  fi
  kill -0 "$PID" 2>/dev/null || { echo "[FAIL] 进程退出, 查看日志: $LOG"; tail -20 "$LOG" >&2; exit 1; }
  sleep 1
done
timeout 2 bash -c "echo >/dev/tcp/127.0.0.1/$WEB_PORT" 2>/dev/null || { echo "[FAIL] 30s 内端口 $WEB_PORT 未起来"; tail -20 "$LOG" >&2; exit 1; }

echo "[NEXT] 浏览器打开 http://<AGI>:$WEB_PORT → 执行模式选 rollflow_rtc → Apply → 等头/左腕/右腕三路新帧 → Observe → Infer。"
echo "[NEXT] Rolling preview 应显示 $MODEL_IP:$MODEL_PORT 计划连续递增(cursor_source=virtual)。Control 前按现场流程确认急停/清场。"
