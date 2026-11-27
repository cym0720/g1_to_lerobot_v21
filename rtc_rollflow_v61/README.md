# π0.5 · RTC RollFlow V6.1 (PyTorch + JAX)

**最小侵入式 V6.1 集成候选实现：加载 π0.5 预训练，Training-time RTC + Instant RollFlow，统一同步 / 异步执行。**

> 证据边界：本包完成实际源码修改与独立 CPU 回归。当前容器不能克隆 GitHub，未安装目标版本 Transformers、Flax/Orbax，未获得官方权重或真实数据/硬件；不能将小型模拟宿主测试当作真实 π0.5 或完整 Open-RAIL 已验收。先完成 native preflight，再微调，再仿真，最后真机。

## 0. V6.1 发布硬化（必须先读）

- 不改变 V6 的模型、FM 训练、H=50/C=10/K=4、JAX/PyTorch sampler 或预训练结构；修改集中在共享运行时、动作 codec、录制、协议和接入层。
- `openpi_v61.patch` 是原上传 OpenPI → V6.1 完整补丁；`openpi_v6_to_v61.patch` 是现有 V6 → V6.1 增量。`openpi_v6.patch` 和 `openpi_v52_to_v6.patch` 是历史中间版本，不能单独用于 V6.1。
- **Open-RAIL 必须同步升级**：在匹配版本的干净 checkout 运行 `install_open_rail.py --repo PATH --dry-run` 后再安装。已安装 V6 的 RAIL 请用干净 checkout 重新部署；安装器拒绝重复覆盖，勿跳过检查。
- 实测 102 项 CPU 回归（71 原有 + 31 新增）；完整上游仓库、官方 checkpoint、GPU、真实 SDK、原生视频/Parquet 写入和物理闭环仍有阻塞。不能据此宣称真机无摆动。
- [ACCEPTANCE.md](ACCEPTANCE.md) 是发布验收总表和目标环境测试流程；[RUNTIME_V61.md](RUNTIME_V61.md) 是 codec、回执、观测与录制/可视化的接入细节。`validate_upstream.py` 在两个干净源码副本上分别跑原生基线/补丁后测试，保存日志，不会自动运行真机。

## 1. 先读这里

| 文件 | 用途 |
|---|---|
| `openpi/` | 用户提供的 RTC-capable OpenPI fork 的修改后完整源码快照（无权重、环境、子模块） |
| `openpi_v52_to_v6.patch` | 已有 V5.2 最小升级；原运行时、JAX scheduler 不动 |
| `openpi_v61.patch` | 原始 `openpi-main.zip` → V6.1 的完整 diff |
| `openpi_v6_to_v61.patch` | V6 → V6.1 增量 |
| `open-rail-overlay/`, `install_open_rail.py` | 共享运行时与薄接入层；V6.1 新增 codec 和严格配对录制，不新增第二个模型服务器或策略调度器 |
| [TRAINING_INFERENCE.md](TRAINING_INFERENCE.md) | 训练原理、代码接口、完整训练/推理命令、故障排查及评估 |
| [RUNTIME.md](RUNTIME.md) | 执行协议、观测同步、真实 SDK 回执、双客户端部署 |
| [PORTING.md](PORTING.md) | 其他模型与其他开发 Agent 的最小移植说明及验收门槛 |
| `TEST_RESULTS.txt` | 本次实测日志和 BLOCKED 项，不与计划混淆 |

V6 的核心仍是 H=50、D=32、C=10、K=4。10 个 Context 槽位是历史与 RTC 承诺动作**共享**，不是任意异步延迟下都保留十步过去。40 个未来 token 分四块，每次只输出 10 个干净动作。Cold 4 NFE，Warm 1 NFE，单个新块跨四次请求逐渐去噪。严格固定十步移窗，不随网络实际返回时间改变窗口索引。

## 2. 为什么这次改动较小？

核心新增 `models_pytorch/rolling_rtc.py`（纯 tensor 算法）与 `models_pytorch/rolling_pi05.py`（薄宿主子类）。原生 `PI0Pytorch` 仅扩展 sincos 时间形状和相应 dtype，Gemma RMSNorm 修复逐 token 条件广播；不更改任何主干权重 shape。`make_model()` 在 rolling 配置时才选择子类。原生时间分布、原生 optimizer/loader/codec、JAX 模型算法路径保留；运行时见 V6.1 补充说明。

`pretrained.py`、`rolling_torch_preflight.py` 及测试属于验收工具，不增加模型参数。额外增加严格 checkpoint 训练精度/归一化文件 hash 校验，避免部署时悄悄切换精度或资产。普通策略继续用原生路径；Torch standalone RTC-only 和 JAX LoRA recipe 不会被静默当成 Torch rolling 训练。Native Torch trainer 不支持 JAX LoRA、EMA，本版不额外实现；低显存可先用保留的 JAX LoRA 参考路线。

## 3. 安装（优先已有 V5.2）

已有 V5.2：

```bash
cd /path/to/openpi-v52
# 不要强行覆盖本地修改，先建自己的 git 分支并检查 diff。
git apply --check /path/to/bundle/openpi_v52_to_v6.patch
git apply /path/to/bundle/openpi_v52_to_v6.patch
git apply --check /path/to/bundle/openpi_v6_to_v61.patch
git apply /path/to/bundle/openpi_v6_to_v61.patch
```

V6.1 使用相同 wire version，但 Open-RAIL 接入代码已更新，必须在干净 checkout 安装本包 overlay。若新环境，先在联网机器执行：

```bash
bash clone_and_install.sh /your/workspace/rtc_rollflow
cd /your/workspace/rtc_rollflow/openpi-v6
```

实际 base 是 `dexteleop/openpi` 的 `b884818d0f678410b7164f05e541058a9a1efde6`，原上传 ZIP 注释为同一 commit，远端未能独立核实。**不是直接对官方 Physical-Intelligence/openpi main 写的 patch。** 安装器在 checkout 上检查，不匹配请停止、根据 PORTING.md 迁移，不要 `--reject` 强行套用。

Python 环境沿用该 fork：Python 3.11、Torch 2.7.1、Transformers 4.53.2。按原生 OpenPI README_openpi.md 的 PyTorch setup 安装 Transformers replacement（必须使用 V6 的版本）。建议独立环境并采用 copy link，防止污染 uv 全局硬链接缓存：

```bash
GIT_LFS_SKIP_SMUDGE=1 UV_LINK_MODE=copy uv sync
uv run --no-sync python -c 'import transformers; assert transformers.__version__ == "4.53.2"'
TF_DIR=$(uv run --no-sync python -c 'import pathlib,transformers; print(pathlib.Path(transformers.__file__).parent)')
cp -r src/openpi/models_pytorch/transformers_replace/. "$TF_DIR/"
```

如果之前 V5.2 已装过 replacement，仍需重新复制 V6 版本。重建虚拟环境后需重复该步骤。不要向共享 Python 环境覆盖第三方库；原生 patched Transformers 是 OpenPI 自身依赖，不是新增 RollFlow 框架。

## 4. 预训练权重：先转换、再验证、后训练

官方 JAX 权重根目录 `gs://openpi-assets/checkpoints/pi05_base`，目标本地目录需要有 `params/`。如果只有官方 JAX checkpoint，使用宿主转换器（V6 增加显式验证选项）：

```bash
CFG=pi05_teleavatar_v2_rolling_rtc_torch
BASE=/path/to/pi05_base
TORCH_BASE=/path/to/pi05_base_torch
uv run --no-sync examples/convert_jax_model_to_pytorch.py \
  --checkpoint-dir "$BASE" --config-name "$CFG" \
  --output-path "$TORCH_BASE" --precision float32 --verify-conversion
uv run --no-sync scripts/rolling_torch_preflight.py \
  --config "$CFG" --weights "$TORCH_BASE" --forward
```

`--checkpoint-dir` 是包含 `params/` 的根目录，不是 `params/` 本身。可先用 `uv run --no-sync python -c 'from openpi.shared.download import maybe_download; print(maybe_download("gs://openpi-assets/checkpoints/pi05_base"))'` 获取本地路径。转换为 float32 占用更多 RAM/磁盘，但避免转换器先降精度再升精度；训练时仍可使用原生 BF16 约定。若已有可靠 PyTorch `model.safetensors` 可直接预检，不必重复转换。`conversion_audit.json` 证明实际转换时的键映射覆盖；严格 reload 本身不能证明来源确实是预训练权重。

H 变动不改变原投影参数，且官方 Pi0Config 默认就是 H=50、D=32。本版 `--verify-conversion` 仅接受真实同一 parameter 的 tied aliases；对宿主独有且动作前向未使用的 `gemma_expert.lm_head.weight` 明确记录为无 JAX 对应项、确定性置零。其余缺失/额外/shape mismatch 均拒绝。**不要宣称 JAX→Torch 每个宿主 tensor 都来自 JAX；共享、实际用于动作前向的参数必须全部继承。** 原始转换器未开启该参数时的 `strict=False` 历史路径保留；V6 推荐只使用带审计的路径。若严格转换失败，必须定位 mapper 或 checkpoint 版本，不得降低为宽泛 strict=False。

当前真实 checkpoint 转换、严格加载、前向尚未在容器执行；上面的命令是用户服务器上的必做验收步骤。预检脚本会实例化原生与 rolling 网络（先后而非同时）并比较全部 state-dict keys/shapes，再严格加载。`--forward` 比较 full / cached、scalar / token-time；`--backward --real-batch --optimizer-step` 验证真实训练路径（显存/内存开销大，按需分步）。

## 5. 快速微调

修改 `src/openpi/training/config.py` 底部两个公共值（训练、归一化、服务都用同一 recipe）：

```python
_ROLLING_DATASET = "your-lerobot-dataset"
_ROLLING_POLICY_HZ = 50.0  # 必须替换为真实动作 FPS
```

原生数据映射当前只验证源码层面的 Teleavatar V2 16D 绝对动作：左7、左夹爪 effort、右7、右夹爪 effort，模型内部 pad 到 32D。其他机器人先移植 codec，不能仅因为 D=16 就复用。见 TRAINING_INFERENCE.md。

```bash
CFG=pi05_teleavatar_v2_rolling_rtc_torch
uv run --no-sync scripts/compute_norm_stats.py --config-name "$CFG"
uv run --no-sync scripts/rolling_torch_preflight.py --config "$CFG" \
  --weights "$TORCH_BASE" --backward --real-batch
# 初次实验可用小 batch，实际按显存和数据量调整；非最优超参。
uv run --no-sync scripts/train_pytorch.py "$CFG" --exp-name=v6-smoke \
  --pytorch-weight-path "$TORCH_BASE" --batch-size 2 \
  --num-train-steps 20 --save-interval 10
```

新训练拒绝缺少 `--pytorch-weight-path` 的 rolling 配置。Resume 使用训练 checkpoint 而非重复初始化 base；必须保持相同数据归一化、精度及模型配置。原生 Torch trainer 没有 EMA，`_torch` recipe 显式关闭。正式训练需要根据训练规模调整学习率/warmup（20 step smoke 不是有意义的微调效果验证），不自动宣称 LoRA/Full FT 同等性能。

## 6. 推理和部署

```bash
CKPT=/path/to/openpi-v6/checkpoints/$CFG/v6-smoke/20
# 离线真实模型 smoke，确认输出与缓存；不连接机器人。
uv run --no-sync scripts/v5_native_smoke.py --config "$CFG" --checkpoint "$CKPT" --cycles 12
# OpenPI WebSocket Server（与 V5.2 客户端协议相同）
uv run --no-sync scripts/serve_policy.py policy:checkpoint \
  --policy.config "$CFG" --policy.dir "$CKPT"
```

Open-RAIL server 仍直接调用同一个 `create_trained_policy`；选择 `_torch` recipe 且路径包含 `model.safetensors` 即选择 Torch。没有再套 OpenPI WebSocket；两种部署方式二选一。老 V5.2 客户端可以继续使用，wire version 保持 5。必须用训练完成的 rolling checkpoint；不能直接拿 pi05_base 驱动机器人。

开启 `rolling_rtc.enabled` 前，完成完整 RAIL dry-run/原生测试、真实驱动的命令应用回执、同步观测及安全保护。严格 driver hooks 在 [RUNTIME.md](RUNTIME.md)。`RollingClient` 不是原 Teleavatar ROS publish 示例的即插即用替代；没有真实 ACK 时仍拒绝启动。

## 7. 先跑回归，再验收模型

在 bundle 根目录：

```bash
bash run_cpu_tests.sh
```

V6.1 本次实际运行 102 项独立测试（原 V6 71 项 + 31 项新增），详见 TEST_RESULTS。原 V6 包括 V5.2 41 项回归，另有 30 项 Torch 专项。验证 JAX/Torch 时间与 mask parity、全部合法分组、干净 context 梯度、实际源代码抽取的 norm/时间 embedding、tiny coupled host forward/backward/AdamW/checkpoint reload、100 轮理想速度场、两种真实本地网络传输和故障拒绝。完整 HF/PaliGemma、正式预训练权重、真实数据、上游 RAIL 和硬件未测。

在正式数据上运行 `scripts/rolling_eval.py` 的 held-out episode 回放：`rolling`、`conditional-fresh --fresh-nfe 1/2/4/8`、原生 `fresh` 分别比较。评价近端、远端、块边界与长期误差。真实闭环性能必须另做，不能用离线 Loss 或 synthetic oracle 保证不摆动。

**V6 首要目标是最小改动的训练/推理/执行结构对齐；不把学到的速度场质量与真实控制稳定性混为一谈。**
