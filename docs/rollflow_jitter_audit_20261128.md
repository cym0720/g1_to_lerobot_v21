# RollFlow 抖动归因审计（训练方式 vs 推理偏差）

> 2026-11-28。基于本地备份 `D:\go work\open-rail\`（pro6000_source 训练+服务端、agi_tree 客户端）
> 与论文 arXiv 2512.05964（PI Training-Time RTC）逐点对照。两条并行审计线（训练侧/推理侧）汇总裁决。

## ⚠️ v17 论文对照修正（2026-11-28 补，以本节为准）

拿到真正的 RollFlow 论文 `rollflow_v17.pdf`（"RollFlow Policy: Rolling-Refined Flow Matching
for High-Frequency Robotic Control"，RA-L 投稿）后，以下定性被推翻/收窄：

1. **滚动缓存不是偏差，是论文核心方法**（Algorithm 2 staircase rolling refinement：每周期一次
   前向、t_j=1-min(j/NFE,1) 阶梯、缓存携带模型自身部分去噪态、尾部注新噪声）。warm 单步=
   正确实现；本文原稿中"推理方式偏离论文预定"的 S2 定性**撤回**。
2. **"训练没见过缓存态"是论文明说的设计**：原文 "Training uses interpolated states, not
   persistent caches"，并靠 **LSD 自蒸馏**补偿（stop-grad teacher 在网络自己预测的端点上评估，
   "incorporating model-generated states into consistency learning"）。T1 从"实现偏差"改为
   "论文设计如此，但依赖 LSD 补偿"。
3. **决定性发现：我们训的/跑的是论文的 FM-only 基线（RollFlow(Instant)/FM+Rolling），
   不是论文主打的 RollFlow(Mean)**——全仓 grep `lsd|self.?distill|vtan|central.?diff|hungarian|
   linear_sum_assignment` 在 openpi/src **为空**；推理 `update()` 的 `step()` 是单时刻瞬时速度
   查询 + Euler（rolling_rtc.py:86-91），无区间平均速度 uθ(x,s,t)。论文 Algorithm 1 的两大
   headline（LSD + OT 匹配）均未实现。这才是"训练方式的问题"的精确表述。
4. 论文自己的数据：NFE=4 时 Instant 98.7% ≈ Mean 98.3%（基线站得住）；NFE=2 时 93.7% vs
   97.7%（Mean 明显赢）。我们跑 NFE=4 属 Instant 可用区，但真机命令 jerk p95 3.8×GT 表明
   few-step 质量仍不足——**实现 LSD 重训是最高杠杆**。
5. 其他对齐差异：我们额外叠了 [33]=2512.05964 的 RTC 前缀层（policy.py 重写 cache[C:2C] +
   clip + 16:20 钉死观测状态）——论文 Algorithm 2 没有这层；参数也不同：论文 G1 部署
   H=64 / Chunk Size=32 / NFE=2 / 10Hz（"执行32"即论文的 Chunk Size），我们 H=50 / C=10 /
   NFE=4 / 30Hz。

以下为 v17 之前的原始审计（对照 2512.05964），机械核对（file:line 逐位对齐部分）仍有效，
定性以本节修正为准。

## 裁决（回答"是训练方式的问题还是 server 偏差"）

**严格的"server 实现写错"类偏差：没有。** 前缀 τ 约定（论文 τ=1 ≡ 代码 τ=0）、invalid 槽写 0+遮蔽、
staggered warm/cold 时间表、C:2C 切片、delay 语义——逐位核对全部对齐，无 off-by-one、无符号错。

**但 server 默认跑的推理方式（滚动缓存）本身偏离论文预定（每块从噪声重启、无跨块隐状态），
而训练从未为这个模式准备状态** → 主因在训练侧（约 60-70%）：server 是"忠实执行了一个训练覆盖不足的模式"。

## 训练侧发现（A 线）

| # | 发现 | 证据 | 抖动相关 |
|---|---|---|---|
| T1 | **滚动缓存训练/推理状态缺口（最本质）**：训练 future 块永远是 GT+噪声插值；推理携带模型自身跨 4 周期的部分去噪态。稳态唯一查询行 warm 只占 ~2% 监督，63% 样本是稳态永不出现的"四块同 t" | rolling_rtc.py:73-76,98-107；rolling_time.py GROUP_COUNTS | 块边界跳变（seam p95 0.087 vs 块内 0.037、seam 速度变化 4.8×GT）、run-to-run max 1.0116 |
| T2 | **训练配方劣化**：ema_decay=None（Torch trainer 强制无 EMA）；config.freeze_filter 被 train_pytorch.py 静默忽略（AdamW(model.parameters())，2.3B 全参 lr=5e-5）；全局 batch 16×10k 步 vs 论文 512×8k（样本少 ~25×） | config.py:808-809；train_pytorch.py:324,474 | 同观测 arm MAE 0.063 rad=原生 pi05 的 3×；快段 path_ratio 0.757（欠冲 24%） |
| T3 | **损失稀释+无输出约束**：32 维中仅 16 维对应受控关节；纯 MSE 无 [0,1]/限位项；clip 只在 sdk_issued 分支生效（容差 0.03 恰压线） | transforms.py:350；policy.py:289-296 | 夹爪 9638/14990 越界（max 0.0297）、限位 97 点（max 0.0587 rad）≈100% 归因 |
| T4 | delay/前缀有效位分布偏移：训练 d 均值≈4.65（d=10 仅 15%）、30% 样本前缀模式推理永不出现 | rolling_rtc_protocol.py:56-58 | 次要，削弱稳态场景监督密度 |
| — | 核心机制（前缀干净、per-token 时间表、损失只算 postfix、σ 参数化/积分方向）与 Algorithm 1 **完全对齐**，warm/cold 时间表数值推演首尾闭合 | rolling_rtc.py:40-103 | 不解释抖动 |

## 推理侧发现（B 线）

| # | 偏离 | 证据 | 抖动相关 |
|---|---|---|---|
| S1 | **前缀内容来源**：训练前缀=GT 轨迹；推理前缀=模型自产 4 步 Euler 近似，且被 gripper clip + 16:20 钉死观测状态改写。训练无 rollout/带噪前缀 | rolling_rtc.py:73-76 vs policy.py:279,289-296 | 块边界跳变 max 1.43 rad 首要嫌疑 |
| S2 | **跨观测潜变量**：warm 把在 O_{n-1..n-3} 下积分的 τ=0.25 潜变量接到 O_n 上单步到 0——训练只有"与当前观测同源"的插值；且 τ=1.0 新噪声组与可执行组在全双向注意力耦合，覆盖该行的样本仅 ~2% | rolling_rtc.py:15-20,61,101-103 | run-to-run max 1.0116、jerk p95 3.8×GT 首要嫌疑 |
| S3 | **delay 部署点**：推理恒 lead≈10（训练 15% 桶）；prewarm 用 delay=0 未覆盖生产几何 | g1_async_rtc.py:106-117；g1_server.py:72 | 放大 S1/S2 |
| — | 机械实现（切片/时间标签/遮蔽/协议校验）逐位对齐；今天加的 fresh 分支结构上落在训练 70% 单组族内 | rolling_rtc_protocol.py:192-207 | — |
| 附 | **pi05 分支不嵌入 observation.state**（训练与推理同样丢弃）→ 策略开环，放大上述后果 | pi0_pytorch.py:246；rolling_pi05.py:47 | 模型/训练侧问题 |

## 权重与修复方向（按性价比）

1. **配置级（不用重训，先试）**：切正常迭代 fresh 模式（`ROLLFLOW_WARM_NFE`）消除 S2 跨观测缺口
   （fresh 重启落在训练 70% 单组族）；推理 lead 从 ≈10 调向训练均值 ≈4-5（或混合分布）对齐 S3。
2. **重训配方**：恢复 EMA、让 freeze_filter 生效、batch/步数向论文靠、时间表补 warm 行与 d=10 桶、
   前缀纳入自产/带噪 rollout（治 S1/T1 根本）。
3. **部署侧输出约束**：生产链路补 clip+限位投影（replay 工具已有，policy.py 默认路径没有）。
4. **模型侧**：pi05 分支的 state 嵌入缺失需单独评估（开环放大器）。

E/M 开环归因背景：执行链一致、抖动随指令来源走 → 模型层为主因（命令 jerk p95 0.0269 vs GT 0.0071 rad，3.8×）。
