# RollFlow G1 训练环境搬迁收据 — robot207 → zxlyg0452（2026-12-02）

任务：把 pi0.5 G1 rolling 训练环境搬到 zxlyg0452（8×A100-80G）并直接开训。
规格（用户拍板）：**冷启 pi05_base（不用中间产物 checkpoint）、10 轮（epoch）、horizon=50、慢一点没关系**；
实现为 **pi05_g1_rail20_rollflow_v64**：exact_schedule 0.10→0.40、83,300 步、cosine 铺满、batch16、
冻 PaliGemma 只训 llm_1 动作头、4×A100 FSDP。

## 1. 搬运清单（全部落地并验证）

| # | 件 | 源 | 目标（box） | 大小 | 验证 |
|---|---|---|---|---|---|
| 1 | 训练代码包 V6.2 | 用户提供 `pi05_rtc_rollflow_v62_openrail.zip` | `/data/users/cym/Projects/rollflow_rtc_openpi/package/`（`openpi` 软链）| 850K→解压 | `scripts/train.py`、rolling 模型、data_loader 齐 ✓ |
| 2 | G1 数据集 | 本机 `D:\go work\数据清洗\output\merged\rail\waist\0923+..._20261124.zip` | `$HF_HOME/lerobot/robot207/g1_pickapple_wrist_rail_20261124`（软链到 HF 缓存副本）| 240M | `info.json`: **307 集 / 133,280 帧 / fps30** ✓ |
| 3 | pi05_base | 魔搭 `heart6/openpi05_base`（openpi/orbax 原格式）| `/data/shared/PretrainedModel/openpi/pi05_base/params` | 12.44G | `DONE all_ok=True`（25 文件逐尺寸核对）+ 冒烟 strict 加载 8.45s ✓ |
| 4 | norm_stats | 从数据集 parquet 按 make_stats.py 算法重算 | `openpi/assets/pi05_g1_rail20_rollflow_v64/robot207/g1_pickapple_wrist_rail_20261124/norm_stats.json` | 4.9K | **与 LeRobot meta/stats.json 的 state mean 差 0.000e+00、std 差 1.5e-13** ✓ |
| 5 | 训练配置 | 本机 `tools/config_v62.py`（G1 类 + v62/v63/v64）| `openpi/src/openpi/training/config.py` | — | 门 3 注册：`steps=83300 exact_p=0.4 horizon=50 batch=16 fsdp=4 resume=False` ✓ |
| 6 | **`g1_rail20.py`（缺失件，逆向重建）** | 无源（207 VPN 断）→ subagent 从包内代码逆向 + 我逐条核证 | `openpi/src/openpi/policies/g1_rail20.py` | 17K | 门 4 全链通过：`rolling_delay (16,)`、`action_history_valid (16,50)`、`(obs,(16,50,32))` 批 ✓ |
| 7 | Python 环境 | box 重建（miniconda py3.11.18 + uv sync 锁文件）| `openpi/.venv`（7.8G）| — | `SYNC-OK`、torch 2.7.1+cu126、jax 0.5.3 ✓ |

## 2. 验收数字

**四关门禁（gates_g1.py，全过）**
- gate1 torch 2.7.1+cu126 / cuda n=4 / matmul ✓
- gate2 jax 0.5.3 / CudaDevice 0-3 / matmul ✓
- gate3 config v64 注册 ✓（上表）
- gate4 数据单批 **3.6s**：images 三路 (16,224,224,3)、state (16,32)、batch[1]=(16,50,32)、
  rolling_delay (16,) float32、action_history_valid (16,50) bool、image ∈[-1,1]（openpi 标准）✓

**2 步冒烟（smoke_v64）**
- pi05_base strict 恢复 8.45s ✓
- Step0 **loss=0.1612** / Step1 0.1725 —— 对照 207 上 v62 冷启 step0=**0.157**（跨机同带宽 ✓）
- 8.8G checkpoint 落盘无错（`smoke_v64/1/{params,train_state,assets}`）✓

**正式跑（cold10ep，pid 3285559）**
- Step110: **loss=0.0222**、grad_norm=0.2610（0.161→0.022 正常下降）
- rate 1.7–3.4 s/it（与同机邻居作业 `ue_flow_8gpu_train` 分卡；80G 卡 + `PREALLOCATE=false` 共存无 OOM）
- 日志 ETA 波动 36–77h，以 tqdm Progress 为准；目标 83,300 步

## 3. 坑与修法（本次实际踩到）

1. **box DNS 解析不了 github.com** → `/etc/hosts` 固定 IP（20.205.243.166，先备份 hosts）；但 **443 连接仍被墙** → 放弃直连。
2. **lock 里的 git 依赖 `huggingface/lerobot@0cf8648` 拉不动** → 用 `ghfast.top` 归档镜像拉源码 vendored 到 `/data/users/cym/vendor/lerobot`，pyproject 改 **path 依赖**（代码=锁定 commit 逐字节，零版本漂移），`uv lock` 重锁。
3. **USTC pypi 429 限流** → 换阿里源 + `UV_CONCURRENT_DOWNLOADS=4`；tuna 的 `/simple/uv/` 空响应也弃用。
4. **`av==14.4.0` 只有 sdist**（pypi 仅 tar.gz，源码编译要 ffmpeg7，Ubuntu22.04 只有 4.4）→ 查 lerobot 约束是 `av>=14.2.0`，**钉 `av==14.2.0`**（有 cp311 manylinux 轮子）→ 根依赖加 `"av==14.2.0"` 重锁。
5. **lerobot 寻根不是 HF hub 缓存**，是 **`$HF_HOME/lerobot/<repo_id>/`** → 软链数据集到该路径（离线 `HF_HUB_OFFLINE=1` 下 `load_info` 命中本地即不联网）。
6. **torchcodec 解码要 FFmpeg 共享库** → `apt-get install ffmpeg`（libavutil.so.56 在其支持列表）。
7. **同机另一操作员的 tmux（ue_flow_8gpu_train）把我的会话连带收走** → 长活改 `setsid nohup`（免疫 tmux server 被杀）。
8. **`pkill -f` 自匹配杀了自己的 shell**（同命令含真路径时 `[]` 不够）→ kill/launch 拆两个 ssh 会话。
9. **本地 shell 提前展开 `$VAR`**（tmux `$PY`、ssh 内联 `$HFH` 两次踩）→ 复杂远程命令一律落脚本文件再执行。
10. **ssh 重试风暴被 sshd 掐** → 断连先等 60s、1 次/分（记忆里早有这条，又犯）。

## 4. 未决项（待 207 恢复后核对）

1. **相机映射** `cam_high→base_0_rgb / cam_left_wrist→left_wrist_0_rgb / cam_right_wrist→right_wrist_0_rgb`
   是按 Teleavatar 参考实现重建的（左右腕若反会静默学错）——需与 207 原文件 diff。
2. `state` 用 o 时刻观测（仿 Teleavatar）、prompt fallback 字符串、`rolling_layout` 消费点推断——
   同上待 diff。`g1_rail_qpos20` 已证实为恒等布局。
3. **部署侧同批缺失文件**（`policy.py` 的 `action_np[:, self._rolling_dim:]=0.` 等 G1 改动）——
   只影响以后从本 box 重新部署闭环，不影响训练；现有 AGI/Pro6000 部署不受影响。
4. robot207 单机离线（cron 诊断：邻居 .41/.254 存活、.42/.43 死 = 需现场开机）；其 v63 续训状态未知，
   机器恢复后由巡检补报。
5. 训练 loss 与 207 无同 step 逐位对照（跨硬件不可位级一致）；已用 step0 loss 带宽（0.161 vs 0.157）
   + 数据/归一化/张量契约四关作为等价验收。正式验收仍按滚动平滑判决线（坏块率→0、rmse→0.0265）
   在闭环 eval 上判。

## 5. 监控

- cron `350fb50659fe` = **v64-train-watch**（每 30 分钟、∞、mimo-v2.6-flash/xiaomi、回原会话）：
  step/loss/ETA、进程与 4 卡显存、/data 磁盘、顺带探 207 是否复活；完成或确认死亡时自报终态并 remove 自己。
- 日志：`/data/users/cym/Projects/rollflow_rtc_openpi_runs/logs/train_v64_cold10ep.log`
- checkpoint：`/data/users/cym/Projects/rollflow_rtc_openpi_runs/checkpoints/pi05_g1_rail20_rollflow_v64/cold10ep/`
  （每 2000 步一存、约 8.8G、keep_period=10000 长留）
