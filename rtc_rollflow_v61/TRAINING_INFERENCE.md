# V6 训练与推理实现说明

## 1. 设计边界与来源

本实现是 π0.5 上的 **instantaneous Flow Matching + 边界对齐 RTC + rolling latent**，不是 original LSD/MeanFlow 蒸馏。参考：

- π0.5: https://arxiv.org/abs/2504.16054
- Training-Time Action Conditioning: https://arxiv.org/abs/2512.05964
- 用户上传的 `RollFlow_Skill_v1.0 (7).zip` 中 `SKILL.md`、`references/DATAFLOW_AND_CACHE.md`、`references/VALIDATION_PROTOCOL.md`。
- 用户提供的 RTC OpenPI fork、V4/V5.2 源码；Open-RAIL 适配复用 V5.2。

原论文 RTC 真机实验使用 π0.6，不是这里的 π0.5。Skill 默认 quick cold schedule 采用近端逐步激活；V6 明确沿用 V5.2 simultaneous-to-target cold schedule，最终阶梯相同，中间路径不同。不声称逐步复现 Skill quick cold 或 original LSD。没有新增 teacher、JVP、CFG、辅助 Transformer 或训练缓存。

## 2. 训练的完整时间契约

一个动作 token 对应一个策略周期，不是控制线程 tick。设 C=10，H=50，K=4，o 为 pre-action 观测索引，k 为下一固定执行边界，d=k−o。合法 0≤d≤10。窗口物理索引 `[k−10,k+40)`。训练从原 LeRobot dataset 读取 60 个动作 `[o−10,o+50)`，合法 d 下切片 `raw[d:d+50]`。

例如 o=104、k=110：窗口 `[100,150)`；[100,104) 是实际历史、[104,110) 是未来承诺动作，[110,150) 是需要生成的未来。历史可用长度 h≤10−d。缺失的旧历史从左侧遮蔽；RTC 承诺部分不允许 dropout 或 episode padding。episode 尾部无第一个真实未来动作时不能构造该训练窗口。归一化统计采用同一时间规则，固定 d=0 并忽略 padding，不因随机 delay 重新计算 normalizer。

实际张量：

| 名称 | 形状 | 语义 |
|---|---|---|
| `actions` | `[B,50,32]` | 固定绝对动作空间中的已归一化专家动作 |
| `rolling_delay` | `[B]` | 整数观测偏移，float32 容器；不等于 GPU 推理秒数 |
| `action_history_valid` | `[B,50]` | 非 padding 的物理有效性 |
| `prefix_valid` | `[B,10]` | dropout 后历史 + 承诺动作有效性 |
| `flow_time` | `[B,50]` | OpenPI τ=0 clean, τ=1 noise |
| `attention_valid` | `[B,50]` | 允许进入注意力的动作位置 |
| `loss_mask` | `[B,50]` | 仅非 padding、i≥10、τ>0 |

16 个真实机器人维度是经过原 Teleavatar codec 的 16D 模型动作，随后 pad 到 32D。保持 V5.2 和原 OpenPI 对 padded dimensions 的 FM 监督方式（训练目标 0；仍然包含噪声和监督），不把动作时间 padding 和 action-dim padding 混为一谈。服务输出只使用 16D，并把缓存中已生成块的 16:32 置零。关节用绝对目标，夹爪 effort/trigger 映射由宿主 codec 负责；不得混入相对坐标、状态反馈或 chassis 命令。

## 3. Flow Matching 目标及微调

沿用 OpenPI 的 `sample_time(B, device)`，Beta(1.5,1) 乘 .999 加 .001。随机分组只作用于 40 个待生成 token，G∈{1,2,4,5,8,10,20,40}。采样 B*G 个时间，恢复 `[B,G]`，从低到高排序，每组 repeat `40/G`；模型 batch 始终 B。Context 所有 τ 精确为 0；无效历史不进入 Attention，不让缺失历史变成生成任务。

默认混合采样：50% Warm、20% Cold 四个输入网格、20% 随机 G>1、10% G=1 的 native beta。概率沿用 V5.2 实验性配置；正式训练用验证集消融，不声称最优。G=1 的时间采样与宿主 scalar 完全相同；完整 conditional objective 并非原版无干净前缀 FM。

```
x_tau = (1 - tau) * action + tau * epsilon
v_target = epsilon - action
mask = valid & (position >= 10) & (tau > 0)
```

对每个样本按有效未来位置数量归一化；PyTorch 返回 `[B,H,D]` 的 masked loss×H/valid_count，使原 trainer `.mean()` 与 JAX 版等价。干净动作完全不加噪、不计算直接速度损失、不在推理更新，但其特征仍通过联合注意力参与未来损失反传。不是将 τ=0 截断到 .001，也不强制干净位置的预测速度为零。随机时间保留原生 .001 下限，明确的 schedule 可以到 0 和 1。

物理时间不是 FM time。复用 V5.2 无参数编码：`r=(arange(H)-C)/C`，动作 embedding 加 `0.1*(sincos(r+d/C)-sincos(r))`（周期 .5 至 8）。d=0 增量为零；不改位置相关参数树。保留物理 slot 位置：无效历史通过 attention mask 屏蔽，而不通过 cumsum 压缩掉物理位置。观测 prefix 使用原模型有效 token cumsum。全序列与 cached forward 共用 `attention_layout` 与 `rolling_velocity`。原 π0.5 VLM 不读取动作；动作间仍双向注意力，不增加 block-causal。

从 `PI0Pytorch` 的参数结构继承。原 sincos helper 支持 `[B]` 或 `[B,H]`；原 AdaRMSNorm 只在 scalar condition 时增加序列轴；per-token scale/shift/gate 保持 `[B,H,width]`。所有 layer 和最终 norm 都经过相同修改；没有新权重。原 Torch 宿主的 AdaRMSNorm 保持 FP32，主干可 BF16。对于任意自行 cast 全模型 BF16 的情况，不要求不同 GEMM 形状 bitwise equality；实测小型 CPU all-BF16 norm 曾产生 ~0.0122 绝对差异，因此按宿主实际混合精度做数值验收，不掩盖此结果。

## 4. 滚动生成与 Cold/Warm

统一 `schedule(device)`（与 JAX V5.2 逐元素 parity）：

| 调用输入 | Context | B1 | B2 | B3 | B4 |
|---|---:|---:|---:|---:|---:|
| Cold 1 | 0 | 1 | 1 | 1 | 1 |
| Cold 2 | 0 | .75 | .75 | .75 | .75 |
| Cold 3 | 0 | .50 | .50 | .50 | .75 |
| Cold 4 | 0 | .25 | .25 | .50 | .75 |
| post update | 0 | 0 | .25 | .50 | .75 |
| next Warm input | 0 | .25 | .50 | .75 | 1 |

Cold：空 context + H 噪声，缺失 history 置零，串行四次 expert 调用。初次启动或 reset 不保留未证明兼容的历史。Warm：仅在上轮计划已接管的 parent ACK 下，复用 `[10:50]` latent + 10 步独立标准高斯噪声。`dt = next_time - current_time` 为负；`where(dt != 0, z+dt*v, z)` 保护已知前缀及未激活位置，防止 0*NaN 污染。任何仍有效位置非有限都拒绝整个计划，不能向机器人返回部分有效结果。

返回 `next_actions = updated[:,10:20].clone()` 与 `candidate_latent=updated`。只有完全去噪的十步可执行；不能把后面未干净的 30 步拿去做应急备用轨迹。当前轮 VLM prefix cache 只构建一次，专家 use_cache=False，不允许 suffix KV 累积；跨观测重新计算 prefix。latent 保存于现有 SessionStore，按 episode、request、parent plan、边界、观测 hash 检查；重试返回相同已生成候选，拒绝重复移窗。生成失败不提交 latent，随机数本身不保证回滚；重试成功的候选由 SessionStore 缓存。

训练时专家加噪与推理时模型自生成 latent 的分布差异依然存在。时间契约正确不等于 learning distribution 一致；只有实际 heldout 多窗口与闭环测试才能确定是否需要 rollout-aware training。先保持简单 instantaneous FM，严禁对任意 self-generated latent 盲目套用旧专家速度标签。

## 5. Native 训练流程

1. 安装 V6 Transformers replacement；查看 `README.md`。
2. 下载 / 转换预训练 checkpoint，先 `--verify-conversion`，再 `rolling_torch_preflight.py --forward`。原生 shape、共享权重键、tied aliases、条件梯度与数据接口必须通过。
3. 设置数据集、真实动作 FPS、绝对动作 codec。核实真实 data 的 `action_is_pad`、观测与动作时序、joint order、camera/state 时间同步与 units。episode 划分 train/validation/test，避免同轨迹跨集合泄漏。
4. `compute_norm_stats.py --config-name pi05_teleavatar_v2_rolling_rtc_torch`。验证 data loader batch 的 `actions.shape`、delay/padding 和 pad dimensions；`rolling_torch_preflight.py --backward --real-batch`。
5. 先短 smoke：见 README.md。此过程检查 checkpoint 保存、重载、forward/backward、优化器 step 和正常 loss 数值；不能把 smoke loss 当作任务成功。原 trainer 没有 Torch LoRA/EMA/FSDP，V6 不另外增加。原 full FT 的 warmup=5000、peak_lr=5e-5、batch=64 仅继承旧配方。对少量数据或短训练应明确缩短 warmup、调整 batch/LR/步数，固定 validation set 选 checkpoint，不照搬所有默认值。`--batch-size` 指全局 batch，DDP/多节点须在目标环境独立验收。
6. 保存：`model.safetensors`、`optimizer.pt`、`metadata.pt`、`assets/<asset_id>/norm_stats.json`、`assets/rolling_rtc_contract.json`、`assets/rolling_torch_contract.json`。Torch contract 含 precision、variants、D 和 normalization 文件 SHA256；resume 还比较当前训练 normalizer 的实际 JSON。部署只加载 checkpoint norm assets；不能手动给普通 π0.5 checkpoint 写 contract 使其看似 trained rolling。
7. `scripts/v5_native_smoke.py` 的名称沿用 V5，但推理根据 checkpoint 自动选择 Torch/JAX；Torch 梯度检查使用 `rolling_torch_preflight.py --backward`，不能使用旧脚本 `--check-loss` 的 JAX 专用分支。

实际高精度 native forward/backward、预训练转换、DDP、真实数据、真实任务微调在本环境 BLOCKED。没有通过的门槛不得跳过。

## 6. 生成质量评估（同一 checkpoint 的 rolling / fresh）

记录 held-out episode 的 pre-action observations 与 canonical actions。NPZ 单 episode 字段：`state[N,48 or 62]`；`head,left,right[N,Himg,Wimg,3]` RGB uint8；`actions[N,16]` 绝对关节目标与实际夹爪 effort；`policy_hz` scalar。这里的 16D 是机器人命令，不是 raw dataset action 48D。不要将未来专家动作传给 policy；expert 只用于评估。真实观测回放仍不是闭环。

```bash
# 在同一 checkpoint、相同数据、相同 d 和 seed 上比较。
uv run --no-sync scripts/rolling_eval.py --config "$CFG" --checkpoint "$CKPT" \
  --episode heldout.npz --prompt 'pick up the cube' --delay 6 \
  --mode rolling --out results/rolling_d6.json
for N in 1 2 4 8; do
  uv run --no-sync scripts/rolling_eval.py --config "$CFG" --checkpoint "$CKPT" \
    --episode heldout.npz --prompt 'pick up the cube' --delay 6 \
    --mode conditional-fresh --fresh-nfe "$N" --out "results/fresh${N}_d6.json"
done
```

`conditional-fresh` 使用同一训练 checkpoint、同一已知动作语义、上一轮实际预测 clean block（不使用 GT），每轮重新生成全部未来，丢弃非执行部分；只用于离线算法对照，不进入机器人 runtime。其网络调用次数 1/2/4/8；NFE=1 可能严重欠细化，不能假定表现相同。`rolling` 冷启动4，稳定每轮1；对比总调用次数、实际端到端耗时、显存、质量，不把单块四次去噪与每轮 1NFE混淆。对 d=0/3/6/10、多个 episode、固定 seed 重复。

另建一个原生 π0.5 H=50,D=32 Full FT 对照 recipe（`rolling_prefix_steps=0`, `rtc_training_max_delay=0`, data 不读取历史/额外 delay，保持同数据/动作 codec/normalizer/微调预算）。原始 Teleavatar recipe H=30，不是唯一公平基线。native `--mode fresh --delay 0` 使用它的独立训练 checkpoint。单独 RTC-only 对照可用 fork 的 JAX trained RTC；V6 不声称支持 native Torch standalone RTC-only。报告各自 backend 及时间预算。

报告 joint RMSE、gripper effort RMSE、每块误差、boundary jump error、latency、NFE。也记录 held-out 多窗口后是否退化，随后在仿真闭环测成功率、真实执行轨迹、状态反馈跟踪误差、jerk、P50/P95/P99 latency、deadline miss 和 reset rate。真实数据和 real model quality 尚未执行；当前 `fresh` 核心通过解析速度场测试。

## 7. 来回摆动定位顺序

| 观测现象 | 优先排查 |
|---|---|
| 假模型单调轨迹出现回退 | 执行索引、二次 delay 裁剪、旧 fuser、重复回包、执行确认、重复 shift |
| 真实模型 raw output 已摆动 | dataset 窗口、delay embedding、时间方向、norm stats、模型自身分布偏移、RollFlow 微调效果 |
| raw output 平滑但 actual command 抖 | codec、joint order、gripper 单位、插值、驱动及队列 |
| raw command 平滑但 measured state 抖 | 控制器跟踪、机械反馈、安全约束；不能只改模型掩盖控制问题 |
| BF16 shape/forward mismatch | replacement 版本、adaRMSNorm 是否 FP32、joint/cached mask 和位置、精度配置 |
| 训练 loss 正常但长滚动退化 | same-checkpoint fresh 对照、多窗口 latent error，必要时增 rollout-aware 数据/目标 |

逐项测试，不通过即停在对应层。安全停机、真实硬件反馈和完整 RAIL 验收见 RUNTIME.md。当前不提供自动真机启动或伪造回执的实现。
