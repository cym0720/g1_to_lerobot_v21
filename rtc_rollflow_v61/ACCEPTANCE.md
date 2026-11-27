# V6.1 发布验收 — OpenPI × Open-RAIL

**状态：集成候选，禁止直接作为真机发布版。** 本轮实际 CPU 回归 102 项通过。完整上游仓库/真实模型/物理机器人未验收，不允许写成全部通过。模型算法和训练 recipe 不变，故障排查先按现有契约隔离运行时问题。

## 1. 本轮证据

| 用户关心的项目 | 当前证据 | 尚未验收 |
|---|---|---|
| 完整 Open-RAIL 源码 | 公开源码核对；接入模块、安装器的部分源码 hook 测试 | GitHub DNS 失败，缺实际完整 checkout；原生 VLAClient/VLAServer、依赖、测试套件未执行 |
| 确定性轨迹 | 原 2,000 步逻辑模拟、双传输回归；本轮额外实际单调时钟下双端 sync/async 各 40 步，实际反馈回到生成器 | 物理动力学和真实控制器不是此模拟件 |
| 通用动作 codec | 3/7/16/32 维可逆顺序/单位转换，越界/非有限值/错误回执拒绝；3D 自定义策略双端接口 | 目标机器人 joint names、单位、控制模式、关节范围、非仿射/冗余映射、SDK |
| 时间戳/应用进度 | 采集时刻从 receipt ledger 恢复步号、早到帧和错位拒绝、同步间隔、缓存确认、超时重连 | 多相机/关节硬件时钟标定与实际命令确认、时间容差测量 |
| 采集/可视化/普通策略 | 严格 step 配对、乱序/缺失/重复/跨 episode/非预动作帧拒绝；接到模拟原生 writer 和 chart；普通 WS 路径与 recorder 原方法保留 | 上游真正的视频/Parquet 落盘、重读训练集、UI、普通策略完整 RAIL 运行 |
| 同步异步真实闭环 | 真实本地网络通信 + 实际时钟控制线程 + 带一阶执行反馈的模拟对象；每种组合 40 步，单调轨迹 | 实际 RAIL 模拟器、真机安全及学习策略闭环 |
| 训练推理对齐 | 原 330 时间窗/66 mask/100 滚动对照；本轮直接执行 Teleavatar transform 源码，48/62D × 两种归一化 × 11 个 delay；保持 H50/C10/K4 | 真实 LeRobot loader、官方 pi05 checkpoint 和真实模型 forward/backward/微调 |
| 完整 OpenPI 原生测试 | 尝试运行，client 收集缺 dm-tree，model 收集缺 pynvml；安装依赖失败 | 目标 Python 3.11 / GPU 环境全套测试；公开官方 main 并非本 fork |

独立测试入口（有 numpy/JAX/Torch/pytest/websockets/pyzmq/einops 等）:

```bash
bash run_cpu_tests.sh
```

102 项不等于 102 个硬件试验。`evidence/` 保存测试输出、历史失败记录、依赖阻塞；TEST_RESULTS.txt 是本轮结论。

## 2. 两个真实 checkout 的 P0 验收

先获得 **完整** OpenPI RTC-capable 基座（与上传 `openpi-main.zip` 匹配）与 Open-RAIL checkout。固定 commit，不要对浮动 main 强行套补丁。部署环境安装各自原生依赖，Torch 的 transformers replacement 必须来自 V6（模型代码在 V6.1 不变）。先检查 baseline，避免把原生依赖故障误判为本次修改。

`validate_upstream.py` 对两个干净 git checkout 建临时副本，不修改原仓库。使用**已经准备好**的各自绝对 Python 可执行路径；必须在隔离的、未连接真实机器人的测试环境执行。它运行 baseline / patched 的原生非 manual pytest，保存 JUnit XML、退出码、日志、commit；运行实际完整源码 patch check / install。如提供已转换权重，执行实际 Torch preflight（含真实 batch）。默认不自动运行 manual/物理机器人测试；跳过、测试未收集和缺失环境都不是通过。硬件/原生 UI/数据落盘等未自动运行项目明确标记 NOT_RUN，所以整体退出非零是预期的，直至外部验收完成。它不是已经运行通过的报告。

```bash
python validate_upstream.py \
  --rail /abs/clean/open-rail \
  --openpi /abs/clean/openpi-base \
  --rail-python /abs/rail-env/bin/python \
  --openpi-python /abs/openpi-env/bin/python \
  --report-dir /abs/new-release-report
```

加 `--weights /abs/pi05_base_torch --config pi05_teleavatar_v2_rolling_rtc_torch` 才执行真实模型检查；首先按 README 配置真实数据路径、FPS、归一化资产。脚本使用干净源码副本中的默认 config；需要先对测试基座准备本地数据路径配置时，应记录单独配置及 hash，并确保不破坏补丁锚点。缺少数据则明确失败。依赖不能通过伪造模块补齐。若发现 RAIL 锚点漂移，记录 commit/差异，按源码修复并重新运行，不可强行套用。

## 3. 完整框架 P1 — 不使用学习模型

必须实际启动 Open-RAIL 的 VLAServer 和 VLAClient（非本包模拟替身），用目标 commit 提供的 Mock/模拟器或明确的 simulator driver 连接一个可确定输出的测试策略。OpenPI 原生 WebSocket 服务器和 RollingClient 也做同样测试。两者均先禁用 rolling，复测原生策略、数据记录、图表、任务 reset；再打开 rolling。保持相同的动作空间、策略 FPS、观测预处理、时序及 simulator 初始状态，记录运行参数。不能只比较平均成功率。

- 生成静止、单调 ramp、正弦以及多关节不等相位轨迹；先在 simulator 范围内执行。检查每个 episode 的已应用 step 必须为 0..N-1，计划 ID 每十步前进，未按时返回的块不安装。
- 扰动正常延迟、长尾、丢包、重复响应、重连、Reset、过期观测、错误 ACK、命令覆盖和控制超时；必须安全停/恢复，不得赶进度补播、复用旧 episode cache。
- 比较相同观测/相同 latent/相同种子时两端动作数值；真实反馈存在差异时不能强求两次异步/同步闭环动作完全相同。比较时序不变量、跟踪误差和完成结果。
- Native recorder：分别录制普通路径和 Rolling 路径。在关闭 writer 后检查视频帧数、Parquet 行数、policy_step、实际动作、观测、帧时间戳、episode 和 FPS；用实际 LeRobot loader 读取，检查 60→50 窗口的首尾、delay 0..10，缺失历史 mask，夹爪单位和归一化。
- Native UI：开启可视化并重复刷新/读取/停止，比较开启关闭时的消费索引完全一致，验证 chart 与 recorder 不会抢占控制线程；实测渲染负载下的抖动。
- 记录完整接入的源 commit、配置、原生日志、ledger、测试数据和断言结果；未取得这些不能标记 P1 PASS。

## 4. 真实模型 P2

严格转换并加载官方预训练参数（见 TRAINING_INFERENCE.md），真实前向/缓存等价与真实 batch 反向、短训练、保存/重载必须通过；预训练权重完整覆盖及已知不用的 expert vocabulary head 例外须有 provenance。先比较原生 π0.5 与 RTC-only，再比较同一个 Rolling checkpoint 的 Fresh 1/2/4/8 NFE 和 Rolling Warm 1 NFE。独立 episode，记录 B1 误差、全序列误差、块边界位置/速度、方向逆转、任务成功率、端到端延迟。专家加噪与 model-generated latent 的分布差异不是时序测试能消除的。真实 GPU 和真实数据未在本容器运行。

## 5. 物理机器人 P3（需要现场操作员和机器人 SDK）

必须先完成 P0–P2。确认 e-stop/限位/速度限制、机器人驱动确认语义、跟踪误差阈值、可靠传感器时间戳以及控制器安全 hold/stop。禁止用命令 enqueue 伪造应用回执；如果 SDK 不支持所需保证，则不启用此实现。不要为了通过时序测试关闭安全限制。

低速、安全范围静止和单调运动先验收；同步通过后再异步。记录实际控制器的命令应用 ID 和时间、实测关节状态、推理起止时间、观测时间、计划边界。若发现振荡，先比较模型输出 → 实际下发 → 实际应用 → 传感反馈，而不是盲目加 smoothing 或重新训练。最后在受控条件下测试网络抖动/断开与安全停机。真实物理结果和操作员确认单独保存，禁止以模拟件报告代替。

## 6. 提交给开发 Agent 的最少输入

1. `open-rail` 完整源码 ZIP 或实际 checkout，准确 commit、submodule 与环境信息；OpenPI 基座已上传。 
2. 目标机器人 SDK/driver（命令、硬件应用回执、时间戳、反馈、安全 stop/hold API）。
3. 原来振荡的原始日志（model output/command/feedback、FPS、配置），真实 LeRobot 数据样例及转换后的 pi05_base。

缺少 1 无法完成完整 RAIL 原生集成；缺少 2 无法证明真实执行确认；缺少 3 无法证明学习和振荡性能。代码是候选，不是免验证的部署许可。
