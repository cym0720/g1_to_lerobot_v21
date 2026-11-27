# π0.5 · RTC RollFlow V6.1 / Open-RAIL — 时序与驱动接口参考

**V6.1 保留 wire version=5 和 V6 模型算法，更新双方共享运行时和接入层。先阅读 [RUNTIME_V61.md](RUNTIME_V61.md)（本轮新增接口、限制、录制说明）与 [ACCEPTANCE.md](ACCEPTANCE.md)。以下 V5/V6 内容是基础契约及历史说明；冲突处以 V6.1 为准。硬件和完整上游 RAIL 尚未验收。**

## 1. 源码与版本

- `openpi/`：基于本次用户上传的 `openpi-main.zip`（含 trained RTC 的 OpenPI 分支）与 V4 adapter 修改后的完整源码快照，不包含权重/依赖/第三方子模块内容。
- `openpi_v6.patch`：对原上传 ZIP 的增量（V6）；已在重新解压的原始快照上执行 `git apply --check` 和 `git apply`，均成功。原 V4 manifest 目标为 `dexteleop/openpi@b884818d0f678410b7164f05e541058a9a1efde6`。上传 ZIP 无 git 元数据，不能独立确认 commit 哈希；远程 fork patch 必须通过检查才可继续。
- `open-rail-overlay/`：执行调度、协议、接入桥与服务器适配器。`install_open_rail.py` 在本地 RAIL checkout 上检查所有 AST 方法/字符串锚点，编译通过后才写入，保留备份和 diff；默认不启用新模式。
- `clone_and_install.sh`：用户联网环境可执行的克隆与安装流程。默认只克隆 RTC-capable fork 和 RAIL；加 `--official-reference` 可额外克隆官方主仓库。
- `tests/test_v5.py`、`tests/test_v51.py`、`tests/test_v52_clients.py`、`tests/test_v6_torch.py`、`TEST_RESULTS.txt`：独立数值与模拟执行测试。

本环境 GitHub DNS/网络受限，未能实际克隆两个远程仓库。公开 RAIL 源码用于设计接入锚点；安装脚本尚未对完整真实 RAIL checkout 执行。未运行 native Flax π0.5、LeRobot 训练、完整 RAIL VLAClient/VLAServer 或硬件；已测试实际 OpenPI WebSocket 与本地 ZMQ 模拟上游框架，见 README.md、TEST_RESULTS.txt。以下命令是目标环境验收流程，不是声称已跑通的命令记录。

## 2. 唯一时序定义

H=50，C=10，K=4。模型窗口 W_k=[k−10,k+40)，观测 O_o 在动作 o 应用前采集，目标执行起点 k，d=k−o∈[0,10]。第一个块中的有效历史和已承诺未来动作都是干净条件；缺失的历史由 valid mask 屏蔽。只有 40 个未来 token 去噪并计算 FM loss。同步 d=0，异步 d=1…10。固定十步移窗，不因网络波动改变 latent 索引。H=50 不代表异步时仍保留完整十步历史；history 与 RTC 共享十步槽位。

训练读取观测相对的 60 步 [o−10,o+50)，采样合法 d 后取 [d:d+50]；承诺动作和首个待生成动作不允许 padding。历史 dropout 只屏蔽已发生历史。RTC 去噪时间复用原有 Time MLP；JAX 已支持逐 token adaRMSNorm，PyTorch 只改 Gemma 广播规则与时间 embedding，不新增参数。另外用 parameter-free sincos 注入观测到执行边界的物理时间偏移（d=0 时增量为零）；这与去噪时间不同。模型使用绝对动作，禁止 delta anchor/chassis 配置。

Cold/Warm 共用 `rolling_instant.schedule()`：

|阶段|Context|B1|B2|B3|B4|
|---|---:|---:|---:|---:|---:|
|Cold 1|0|1|1|1|1|
|Cold 2|0|.75|.75|.75|.75|
|Cold 3|0|.50|.50|.50|.75|
|Cold 4|0|.25|.25|.50|.75|
|更新后|0|0|.25|.50|.75|
|Warm 输入|0|.25|.50|.75|1|

V5 训练 50% warm、20% cold、20% grouped（40 个待生成 token 的所有合法分组数）、10% native time；这些是初始建议，不是最优结果。Warm 缓存是更新后的窗口，下一次合法请求才移窗 C，并追加新噪声。模型不输出未完成去噪的 latent。稳态每次请求 1 NFE，而单个新块共经历四次去噪。VLM prefix 仍然每次重新编码；不是跨观测持久 KV cache。专家加噪与实际滚动生成仍有分布差异，需要长闭环测试，不能由数学契约证明真实模型成功率或无振荡。

## 3. 安装

```bash
bash clone_and_install.sh /your/workspace/rtc_rollflow
```

默认不重复克隆官方参考仓库；如需官方参考，使用 `--official-reference`。不把缺少 RTC 的公开主分支当作当前 fork。若远程 fork 或 RAIL 的源码发生变化，脚本检查失败就停止，不要强行跳过检查。也可以用随包 `openpi/` 作为源码起点（需要按其 `.gitmodules` 初始化缺失依赖；优先使用匹配 fork 的完整 git checkout）。对于已有 RAIL checkout：

```bash
python install_open_rail.py --repo /your/open-rail --dry-run
python install_open_rail.py --repo /your/open-rail
```

服务器必须使用 `openpi-v6` 的 Python/UV 环境，且确认 `import openpi` 和 `openpi_client` 实际来自该源码，而不是 RAIL 原本安装的另一份 openpi。安装后保持 `rolling_rtc.enabled=false` 直到验收；需要手工合并到实际加载的 ConfigDict/YAML，并在启动日志检查配置。安装脚本只提供源码 hook，不自动覆盖用户本体/网络配置。

## 4. JAX 参考训练（PyTorch V6 见 README.md）

先编辑 `src/openpi/training/config.py` 底部 `_ROLLING_DATASET`、`_ROLLING_POLICY_HZ` 两个统一设置。全量、LoRA、训练、推理共享这些设置：

1. `_ROLLING_DATASET` 换成真实 LeRobot 数据集；若多数据集，设置一致的 assets.asset_id。
2. `_ROLLING_POLICY_HZ=50.0` 只是默认示例，必须等于真实数据 FPS，不能为了掩盖延迟改变频率。运行时也必须相同。
3. 本版复用上传源码 Teleavatar V2 数据映射，输入原始 state 48/62D，训练 action 至少 48D，输出左7、左夹爪 effort、右7、右夹爪 effort，16D；模型使用绝对关节目标，内部夹爪为 trigger。核实数据 action 确实是命令而非单纯测量值，观测确实在对应 action 前采集。不同本体必须重做明确的 codec 和数据配置。
4. 实际图像左右眼、RGB、朝向与采集链必须一致。`rotate_head_camera` 按训练数据确定；RAIL 客户端/服务器不要额外改变立体图长宽比，模型变换负责裁剪/resize。不能仅靠图像 shape 推断视角一致。

```bash
cd /your/workspace/rtc_rollflow/openpi-v6
GIT_LFS_SKIP_SMUDGE=1 uv sync
uv run scripts/rolling_preflight.py --load
uv run scripts/compute_norm_stats.py --config-name pi05_teleavatar_v2_rolling_rtc
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py \
  pi05_teleavatar_v2_rolling_rtc --exp-name=v5
# 选择实际已经保存的 step；不要直接拿 pi05_base 当 V5 训练完成权重
uv run scripts/v5_native_smoke.py --checkpoint checkpoints/pi05_teleavatar_v2_rolling_rtc/v5/20000
# 在显存允许时加入 --check-loss，检查完整模型梯度（高显存需求）
```

训练的 checkpoint 保存 `assets/rolling_rtc_contract.json`，加载与 resume 校验版本、horizon/chunk/refinements、FPS、动作 layout、归一化方式和 asset ID。必须使用匹配 checkpoint 中的 norm_stats。训练配置的 batch size 64、训练步数 20000、学习率等沿用上传代码的初始设置；按硬件和真实训练结果调整。

RAIL server 的 openpi/pi05 模型配置：`config: pi05_teleavatar_v2_rolling_rtc_torch`（PyTorch）或 `pi05_teleavatar_v2_rolling_rtc`（JAX），`model_path: <实际V5 checkpoint路径>`。设置 server `image_pad_and_resize: false`。适配器直接在现有 RAIL server 中调用 OpenPI Policy，绕过原 26→16 hand reshape，不增加 WebSocket Server。server 启动时用隔离的 offline episode 预热 Cold/Warm（JAX JIT 或 Torch eager）（无动作发送）；真实首轮仍需实测延迟。

## 5. RAIL 客户端配置与硬件接口（必须完成）

合并以下 opt-in 配置。初始保持 false：

```yaml
rolling_rtc:
  enabled: false
  mode: sync              # 先 sync、通过验收再 async
  policy_hz: 50.0         # 必须等于训练数据和 checkpoint
  timing_tolerance_ms: 4.0
  install_margin_ms: 5.0
  hold_max_age_ms: 1000.0
  initial_lead_steps: 10
  ledger_dir: ./rolling_rtc_logs
```

此版严格离散时间执行：观测需由驱动同步到 policy pre-action 节点，非整数时差超容差直接拒绝；控制 timer 周期必须不大于时序容差，实际 p99 抖动与应用回执也要达标。硬件 servo 频率独立于 policy_hz。20ms 是 50Hz 的一个 policy interval，不是硬件循环次数。10 步是 200ms 预算，必须包含观测处理、网络、模型与安装，不允许把已错过的步骤补播。对 Linux/非实时控制线程，该严格条件可能频繁触发停机；这属于必须实测的问题，不应通过无依据放大容差规避。

原 RAIL 的 latest-wins 下发没有可通用的硬件 ACK，不能冒充确认。因此 `Bridge` 要求真实机器人 driver/proxy 实现以下契约，否则明确报错、不能启用：

```python
# 这是接口定义，不是伪造回执的实现。
rolling_rtc_action_layout = 'teleavatar_v2_interleaved_effort'
rolling_rtc_apply(episode_id, plan_id, policy_step, action, due_ns) -> Receipt
rolling_rtc_validate(plan, capture_ns) -> bool
rolling_rtc_stop(reason) -> None
rolling_rtc_reset(episode_id, epoch_ns, policy_hz) -> None
```

`Receipt` 来自 `client.core.rolling_rtc_runtime`，包含 episode/plan/step、单调时钟域的实际 applied_ns、真实 applied_action、tracking_ok。`rolling_rtc_apply` 必须在真正控制器确认命令应用后返回，不能以队列 enqueue、ROS publish 或调用次数代替；跟踪验证需真实状态反馈、关节/力/速度/加速度限制等。若硬件只提供发布确认，必须先增加 SDK 级反馈接口，而不是返回虚假的 Receipt。`rolling_rtc_stop` 必须安全取消并保持/停止、可重复调用；`reset` 在明确安全保持后重新建立 episode。同步等待时仍需要硬件安全保持，物理世界可能变化，超出 hold_max_age 或状态漂移不得执行。

驱动 `retrieve_observation()` 除原 RAIL 字段外要提供：

```text
rolling_rtc_episode_id       当前 episode
rolling_rtc_capture_ns       真实采集时刻，客户端 monotonic_ns 域
rolling_rtc_observation_step 采集时下一待应用的 policy step（采集在动作前）
rolling_rtc_state            训练一致的原始 Teleavatar 状态
```

要求相机、state 与动作索引形成同一个快照。不可用图像压缩完成、网络接收、GPU 返回或循环次数填 capture_ns/step。驱动需实现触发/时间同步并保留实际硬件应用回执，`tracking_ok` 不是简单检查数组有限。高频插值/servo 只能保持原策略节点不变，安全校验优先；实际目标被安全限制改变时，V5 先安全停止再 Cold Start。不要直接部署到未知硬件。

本版 V5 模式绕过 RAIL 的旧延迟裁剪、轨迹位置搜索、fuser、gripper_offset、旧动作队列及原 OpenPI RTC Broker；并要求关闭 legacy record、teleop、auto_mode、history_frame 及额外视觉 resize。日志通过 runtime 的 `issued_until`, `applied_until`, active/pending ID、实际命令和纳秒时间戳记录，`ledger_dir` 在停止时写出最近 4096 条。V6.1 新增 opt-in 严格配对 recorder，仍未验证原生视频/Parquet 落盘和真实 driver SDK，不可将录制候选数据直接作为训练集；见 RUNTIME_V61.md。

## 6. P0 验收

```bash
# 独立测试（需要 numpy, jax, pytest）；在交付包根目录运行
JAX_PLATFORMS=cpu PYTHONPATH=openpi/src:openpi/packages/openpi-client/src:open-rail-overlay pytest -q tests/test_v5.py tests/test_v51.py
```

实际通过见 TEST_RESULTS.txt：24 项（原有 17 项与 V5.2 的 7 项），330 个时间窗组合、66 个合法 d/h mask、100 轮 JAX oracle 滚动、同步和异步各 1000 步确定性单调轨迹，错误 ACK、错位、超时、重复请求、丢失动作缓冲、checkpoint mismatch 等。独立测试使用仿真回执和理想速度场，不是硬件确认或真实模型学习结果。

目标环境顺序：先 clone 后运行安装 dry-run，真实数据 batch 验证 [obs/action/valid/d] 与记录时间；再原生 GPU 训练/推理、finite gradient、cold/warm 及相同快照的一致性；然后使用无机器人连接的 fake clock 和真实 ZMQ/RAIL 整条链路；再本体驱动低速单关节验证实际 command 和测量 state；最后运行连续异步操作和扰动/超时恢复。分别画 raw predicted、实际 applied、measured 三条曲线。如果同一输入的 native forward/cache 与训练不一致，不启动硬件。真实轨迹依旧可能因模型 rollout 分布差异、执行动力学或控制器产生振荡；不能以独立单元测试代替完整验收。

## 7. 文件定位

- 模型算法：`openpi/src/openpi/models/rolling_instant.py`、`pi0.py`、`pi0_config.py`
- 数据／归一化：`training/data_loader.py`、`training/config.py`、`policies/teleavatar_v2_policy.py`、`scripts/compute_norm_stats.py`
- 推理事务：`policies/policy.py`、`policies/policy_config.py`、`training/checkpoints.py`、`openpi-client/.../rolling_rtc_protocol.py`
- RAIL：`client/core/rolling_rtc_runtime.py`、`rolling_rtc_bridge.py`、`rolling_rtc_protocol.py`、`server/models/openpi/rolling_rtc_adapter.py`
- 安装：`install_open_rail.py`（备份在 RAIL `.rolling_rtc_v5_backup`）

V5.2 另增加严格预训练校验、共享 attention 布局、确定性归一化窗口和训练配置工厂。快速开始以 README.md 为准。原 V5 协议及运行时接口不变；V5.2 不代表已完成 native GPU / RAIL 真机验证。

参考源码： https://github.com/Physical-Intelligence/openpi ; https://github.com/dexteleop/openpi ; https://github.com/CMCC-TAO/open-rail/tree/main 。
