#!/usr/bin/env bash
# 启动 AGI 197 上的 Open-RAIL web(9000),运行 RollFlow RTC(G1 async RTC)接入。
#
# 证据(2026-11-26 现场):
#   output/diagnostics/g1_async_rtc_20261126/验收与测试.md — 9000 网页, 模式选 rollflow_rtc → Apply → Observe → Infer
#   output/diagnostics/g1_async_rtc_20261126/agi.patch — web_client/server.py _execution_config 内存补丁:
#     vla_zmq.ip=192.168.168.117(Pro6000), vla_zmq.port=5572, rolling_rtc.mode=g1_async/observe_only
#   memorix #61/#62 — 模型端=Pro6000 g1_rollflow_v62_step9999; 5572 部署后停服过, 重启即用本脚本
#
# 本脚本只启动服务, 不下发任何机器人指令; 真机控制在 9000 页面人工走 Observe→Infer→Control。
set -euo pipefail

# ---- 固定配置 ----
OPENRAIL_HOME=${OPENRAIL_HOME:-/data/open-rail}
WEB_HOST=${WEB_HOST:-0.0.0.0}
WEB_PORT=${WEB_PORT:-9000}
MODEL_IP=${MODEL_IP:-192.168.168.117}   # Pro6000
MODEL_PORT=${MODEL_PORT:-5572}          # RollFlow G1 Rail20 v62 step9999
LOG_DIR=$OPENRAIL_HOME/logs
SESSION=${SESSION:-openrail-rollflow-rtc}
export WEB_PORT

# ---- 预检(任一不满足即停, 不做半启动) ----
fail() { echo "[FAIL] $*" >&2; exit 1; }
[[ -d "$OPENRAIL_HOME" ]] || fail "缺少 $OPENRAIL_HOME"
[[ -f "$OPENRAIL_HOME/web_client/server.py" ]] || fail "缺少 $OPENRAIL_HOME/web_client/server.py"
grep -q "rolling_rtc" "$OPENRAIL_HOME/client/core/"*.py 2>/dev/null \
  || fail "client/core 未见 rolling_rtc — 确认 V6.1 overlay/RTC 修复已部署(install_open_rail.py)"
grep -q "$MODEL_IP" "$OPENRAIL_HOME/web_client/server.py" \
  || echo "[WARN] web_client/server.py 未见 $MODEL_IP — 确认 _execution_config 补丁已应用(agi.patch)"
python3 - <<'EOF' || fail "端口 ${WEB_PORT} 已被占用"
import socket, os
s = socket.socket(); port = int(os.environ.get("WEB_PORT", 9000))
exit(0 if s.connect_ex(("127.0.0.1", port)) else 1)
EOF
mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/launch_rollflow_rtc_$(date +%Y%m%d_%H%M%S).log

# ---- 启动(入口自动判定: 模块自带 uvicorn.run 直跑, 否则 uvicorn module:app) ----
cd "$OPENRAIL_HOME"
if grep -q "uvicorn.run" web_client/server.py; then
  START=(python3 web_client/server.py)
else
  START=(python3 -m uvicorn web_client.server:app --host "$WEB_HOST" --port "$WEB_PORT")
fi
echo "[INFO] 启动命令: ${START[*]}"
echo "[INFO] 日志: $LOG"
if command -v tmux >/dev/null 2>&1; then
  tmux has-session -t "$SESSION" 2>/dev/null && fail "tmux 会话 $SESSION 已存在"
  tmux new-session -d -s "$SESSION" "cd $OPENRAIL_HOME && ${START[*]} 2>&1 | tee -a $LOG"
  echo "[INFO] tmux 会话: $SESSION (tail -f $LOG 查看)"
else
  nohup "${START[@]}" >>"$LOG" 2>&1 &
  echo "[INFO] PID=$!"
fi

echo "[NEXT] 打开 http://127.0.0.1:$WEB_PORT → 执行模式选 rollflow_rtc → Apply → 等三路相机新帧 → Observe → Infer。"
echo "[NEXT] Rolling preview 应显示 $MODEL_IP:$MODEL_PORT 计划连续递增(cursor_source=virtual)。真机 Control 前按验收文档现场流程确认急停与清场。"
