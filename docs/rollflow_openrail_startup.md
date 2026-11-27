# RollFlow + Open-RAIL 启动流程（G1 async RTC）

> 2026-11-27 固化。现场依据：`output/diagnostics/g1_async_rtc_20261126/验收与测试.md`、
> `agi.patch`（`_execution_config` 补丁）、Pro6000 `serve.sh` 链、memorix #61/#62/#63/#64。
> 本流程只起服务与网页，**不下发任何机器人指令**；真机动作一律在 9000 页面人工确认。

## 1. 拓扑

| 角色 | 机器 | 地址 | 端口 | 内容 |
|---|---|---|---|---|
| Open-RAIL web（客户端） | AGI 197 | 192.168.168.197 | **9000** | `run_web_client.py`，模式选择 rollflow_rtc |
| RollFlow 模型服务 | Pro6000 | 192.168.168.117 | **5572** | `g1_rollflow_v62_step9999/checkpoint`，VLA ZMQ |
| 普通 pi05 服务 | AGI 197 | — | 5566 | 既有服务，**不动** |

客户端经 `web_client/server.py` 的 `_execution_config` 把 `vla_zmq` 指向 192.168.168.117:5572；
`client/core/rolling_rtc_*`（V6.1 overlay + RTC 连续性修复）已在 AGI 部署。

## 2. 启动（先服务端，后客户端）

### 2.1 服务端（Pro6000）

```bash
ssh pro6000_magine
bash /home/yiming.chen/models/g1_rollflow_v62_step9999/serve_rollflow_rtc.sh
```

- 固定脚本：`/home/yiming.chen/models/g1_rollflow_v62_step9999/serve_rollflow_rtc.sh`
- 内部走已验证链：`step9999/serve.sh` → `model_servers/g1_rollflow_v62_step2000/serve.sh`
  → `.venv/bin/python -u g1_server.py --checkpoint .../step9999/checkpoint --port 5572`
- 预检：checkpoint 目录在、5572 空闲、GPU 余量；预热约 14s + 模型加载，**~26s 就绪**
- 成功标志（日志）：
  ```
  READY args.port=5572 model=/home/yiming.chen/models/g1_rollflow_v62_step9999/checkpoint
  Start to receive data and infer...
  ```

### 2.2 客户端（AGI 197）

```bash
ssh agi-192.168.168.197
bash /data/open-rail/launch/launch_openrail_rollflow_rtc.sh
```

- 固定脚本：`/data/open-rail/launch/launch_openrail_rollflow_rtc.sh`
- 实际命令：`/data/conda-envs/open-rail/bin/python /data/open-rail/run_web_client.py
  --host 0.0.0.0 --port 9000 --conf default_conf.yaml`
- 预检：`rolling_rtc` overlay 在、`_execution_config` 补丁含 192.168.168.117、9000 空闲
- **~4s 就绪**，日志 `/tmp/openrail_rollflow_rtc/web_<时间戳>.log`

### 2.3 验证

```bash
# Pro6000
ss -ltn | grep 5572
# AGI
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:9000/   # 期望 200
```

## 3. 页面操作（AGI 浏览器 → http://192.168.168.197:9000）

1. 刷新页面；需要回零时保持普通 async，单独开 Observe，点 Reset，确认回零后 Stop。
2. 执行模式选 **rollflow_rtc** → **Apply**。
3. 点 **Observe**，等头相机、左腕、右腕都有新帧 → 点 **Infer**。
4. 打开运行区 **Rolling preview**：确认 5572 的计划**连续递增**、`cursor_source` 为 `virtual`。
5. 现场确认 develop 场景、工作区清空、急停可用、VR 无人后，才点 **Control**：
   - 预览计划不会直接驱动手臂；`cursor_source` 变 `sdk_issued`，首块 nfe=4、后续 1，`start_step` 每次 +10
   - 首次先短程，用 **Control Stop / Pause** 停止；fault 时保留状态页的 error/episode_id/observation/latest
6. 结束：Stop → 可切回普通 async → Apply。

## 4. 关停

```bash
# 客户端: 杀 web 进程(或直接 Ctrl-C 日志前台)
pkill -f run_web_client.py
# 服务端: 找 PID 并停
pgrep -af g1_server.py && kill <PID>
```

停服务端前先停客户端，避免 web 侧连不上报 fault。

## 5. 排障

| 症状 | 处理 |
|---|---|
| 脚本报"端口已被占用" | 先 `ss -ltn \| grep <端口>` 查旧进程；昨天教训：**回放脚本卡 SDK shutdown 会留僵尸 PID**，确认退出后再起 |
| 客户端预检 fail：未见 rolling_rtc | overlay 未装：`python rtc_rollflow_v61/install_open_rail.py --repo /data/open-rail --dry-run` 后重装（干净 checkout，勿 `--reject`） |
| 客户端 WARN：未见 192.168.168.117 | `web_client/server.py` 的 `_execution_config` 补丁未应用（对照 `output/diagnostics/g1_async_rtc_20261126/agi.patch`） |
| 5572 起不来 / READY 不出 | 看 `serve_rollflow_rtc_<时间戳>.log` 尾部；预热 ~14s 属正常，240s 超时再查 |
| Rolling preview 计划不递增 | 5572 服务没 READY 或 web 没连上：回 2.3 验证两端 |
| 真机 Control 抖动 | 见 §6 抖动归因回放，先分清模型层/执行层再动参数 |

## 6. 抖动归因回放（模型层 vs 执行层）

对比设计（两条开环回放走**同一条生产发布路径** `Issuer → RobotBody._rtc_publish*`，30Hz knot + 120Hz 插值）：

| 实验 | 输入 | 测什么 | 判读 |
|---|---|---|---|
| **E 执行层** | 数据集 GT 轨迹（平滑）开环回放 | 发布间隔 p50/p95/p99、跟踪误差 p95/max、knot 二阶差分 | 跟踪好且发布稳 → 执行层无问题 |
| **M 模型层** | 录制的模型输出原样回放 | 同上 + 模型输出自身 jerk、块边界跳变、推理耗时方差 | 模型输出本身 jerk 大 → 模型层 |
| **C 闭环** | 真机 Control（现有观测） | 对比 E、M | C≈M → 模型层；C≈E → 执行层 |

工具：

- `scripts/replay_g1_dataset_rtc.py`（AGI）：数据集 GT 开环回放（默认预检，`--execute` 才动真机）；
  `--replay-file xxx.npz` 回放录制的模型输出。输出 `report.json` + `trace.npz`（逐次发布 commanded/measured）。
  **必须用 `/data/conda-envs/open-rail/bin/python` 运行**（系统 python3 缺 rich 等依赖）。
- `scripts/replay_g1_dataset.py`：旧版直接 SDK 回放（无反馈记录，仅作参考）。
- 模型输出录制：robot207 `g1_rail20_v62/env.sh` 环境下跑 eval 式离线推理（checkpoint
  `.../full_10k/9999`，val 20 集），拼接 10 步块成轨迹 npz 供 `--replay-file` 使用。

历史证据：`output/diagnostics/g1_smooth_replay_20261126_204823/`（0.08rad 平滑基准：
跟踪 p95 0.0044rad、发布 p50 8.4ms/p99 11.0ms —— 执行层跟平滑指令很好）、
`output/diagnostics/rollflow_rtc_audit_20261126/`（d0 右臂 MAE 普通 0.0210 vs RollFlow 0.0630）。
