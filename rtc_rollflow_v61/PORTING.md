# 给其他模型与开发 Agent 的移植手册

## 1. 不要重写宿主策略

V6 的可复用算法在 `openpi/src/openpi/models_pytorch/rolling_rtc.py`，薄宿主实现 `rolling_pi05.py` 是 π0.5 示例。前者不依赖 JAX、Flax、Transformers 或机器人，但依赖 `openpi_client.rolling_rtc_protocol` 的 H,C,K 常量；当前只验证 H=50/C=10/K=4。若迁移到其他 H/C，先参数化这些常量及所有 shape 检查、数据窗口、时间网格与 wire contract，更新 checkpoint 契约；不能只修改一个 config。不要把当前 Teleavatar codec 当成通用跨本体 codec。

原始 RollFlow Skill 要求按实际宿主 time direction、native noise prior、normalizer、action coordinate、mask 与 reduction 迁移。V6 的核心适用于 noise-at-one、instantaneous velocity、独立标准高斯 tail；其他方向须重新推导 dt 和排序。不得将 M 个去噪分组拆成 M 次独立专家 forward 再拼装。这里是 parameter-free instant 版本，不包含 LSD/MeanFlow。除非明确要蒸馏，不添加 teacher、JVP 或额外分支。

## 2. 核心接口（Torch）

```python
from openpi.models_pytorch import rolling_rtc as roll

# H=50, C=10, K=4, D由宿主决定；模型 batch 始终 B。
warm, target, cold = roll.schedule(device)
t = roll.training_times(host.sample_time, B, device)
prefix_valid = roll.context_valid(valid[:, :10], delay, history_lengths)
attention_valid = torch.cat([prefix_valid, valid[:, 10:]], dim=1)
z, target_velocity = roll.training_input(actions, noise, t, attention_valid)
velocity = host.velocity(obs, z, t, attention_valid) # [B,50,D]
loss = roll.masked_velocity_mse(velocity, target_velocity, valid, t).mean()

# 推理（调用者负责 model.eval()、no_grad、会话状态和执行边界）
# 每次用新观测创建 prefix context/KV，不保存过期 suffix hidden。
def predict(z, t):
    return host.velocity(obs, z, t, attention_valid)
next_actions, candidate = roll.update(
    predict, noise, prev_latent=confirmed_parent_latent,
    prefix_valid=prefix_valid,
)
# 注意：Cold noise[B,50,D]、prefix_valid全False、parent=None。
# Warm noise[B,10,D]、parent[B,50,D]、接管确认之后才调用。
# Runtime校验/接管；candidate不可提前作为正式下一轮缓存。
```

以上是接口示意，不是完整网络或可直接驱动机器人的脚本。实际 `RollingPI05` 使用 `rolling_velocity(...,prefix=...)` 或 `prefix_cache=...`。其他模型只需实现一个真正 token-wise 的 velocity forward，复用其原始数据预处理、vision/language encoder、action projections、time embedding、attention、output head，尽量通过 shape 修改而不改变参数。训练采用 `loss_mask`，有效 history/commit 仍影响 future gradient。检查模型原始 loss reducer，不能机械复制 H 缩放（V6 缩放针对 native Torch `.mean()`）。

## 3. 严格移植步骤

- 锁定目标 repo commit、依赖、预训练来源；保留 baseline recipe/路径。读取实际权重参数、动作 H/D/codec 和时间方向，不猜测。先用固定 noise/time/obs 验证原模型输出、loss、梯度。
- 找到每层 AdaLN/AdaRMS（含最终 norm/gate），将 scalar `[B,E]` 扩展为 `[B,H,E]`，保证 G=1 扩展与原 scalar 路径数值及参数梯度一致。不得增加 B 维。原模型已支持 token-time 时不改它。native torch norm 若 FP32，保留 dtype。检查所有 G 而非只验两种。
- 建立数据时间契约 `[o−C,o+H)` 读取，按 d 截取 H；O 必须对应动作前的观测。History 与 committed future 共享 C。已有 prefix 已知不能重写，未来目标无 padding 约束。将 noise time 与 physical offset 分离。用真实数据核对数值。
- 将训练全序列与 cached inference 共用 layout 和 action expert forward；固定 slot 位置、mask 含义、KV 生命周期。检查是否原模型的 cache 会被 suffix forward 原地扩展；必须避免跨 NFE 或跨请求污染。
- 继承预训练：对原生和新模型 `state_dict` 比较 key/shape；严格加载，不使用宽泛 `strict=False`；新增/无对应 tensor 必须明确白名单、解释是否实际用于动作。JAX→Torch 转换检查 tied parameters 与 mapper 来源。真实前向/反向、优化器 step、保存重载通过后才正式训练。
- 统一 Runtime，不把推理次数、RPC 返回次数或读取动作次数当执行确认。同步/异步只改变发起请求时刻；保持固定 C 移窗、真实 observation_step、parent/episode/request id。支持 deadline、重复/迟到/乱序回包、reset 和安全停止。使用现有宿主执行框架薄适配；不得额外堆一层 RTC broker 或延迟裁剪。
- 多本体/不同 codec：先用绝对动作的固定坐标；若必须使用相对动作，重新推导带噪 latent 的 reference-frame 变换，包含噪声与 normalizer；未证明则 reset，不直接复用。用户原有低层限位/急停、安全跟踪不能删除。

## 4. Agent 工作流与验收交付

1. 先执行 `run_cpu_tests.sh`，检查当前基线通过，不修改原文件。定位特定测试失败的层，再进行小 diff。
2. 对改动后的 host 进行原生 G1 output/loss/gradient parity、全部 G forward/backward、实际 checkpoint load、真实 dataset shape/padding、Joint vs cached、Cold/Warm、prefix 恒定、输出无别名、active NaN reject、reset/cache rollback 测试。
3. 在完整 OpenPI 和 Open-RAIL 仓库执行原有 test suite；使用同一个 fake driver 跑真实服务器/client，并注入网络延迟与异常，再做仿真/真机。V6 本包只跑了本地真实 WS/ZMQ + production bridge + synthetic driver/velocity，不可将其替代为上游全量原生测试。
4. 真实模型比较相同 checkpoint fresh / rolling、native baseline 与 RTC-only（如宿主支持）、固定训练数据和预算；长序列质量与真实 closed-loop 再分开。详见 TRAINING_INFERENCE.md。
5. 交付精确 diff、原始/修改 SHA256、依赖版本、实际运行命令和日志，区分 PASS、FAIL、BLOCKED、NOT RUN。参考上传 Skill 的证据等级；只运行过小型 synthetic 模型时标注 synthetic，不称完整原生模型。不得为通过测试伪造 SDK ACK 或改变模型任务语义。

建议外部 Agent 从 `README.md` 的配置、预检与命令进入，再读上述两个模型文件。只移植算法时不要把整个 OpenPI / RAIL 复制进新项目；维护单一时间与执行契约即可。
