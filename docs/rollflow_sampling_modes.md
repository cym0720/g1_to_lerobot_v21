# RollFlow 模型服务采样模式（异步RTC vs 正常迭代）

> 2026-11-27 定稿。适用：Pro6000 `g1_rollflow_v62_step9999` 模型服务（5572）+ AGI G1 闭环。

## 两种模式

| | **异步RTC（滚动迭代）** —— 默认 | **正常迭代（正常异步）** —— `--normal-iter` |
|---|---|---|
| 热块（warm）采样 | 滚动单步：缓存按分组时间表跨块滚动，每块只推 1 步 Euler | 从噪声重新起发 → 4 步 Euler 去噪，仅保留上一块前缀作条件 |
| 冷启动（cold）采样 | cold 时间表 4 步（无缓存，等效迭代） | 同左 |
| 每块模型调用 | warm=1，cold=4 | warm=4，cold=4 |
| 时间平滑来源 | 缓存隐式携带部分去噪状态 | 仅靠前缀条件接续 |
| 环境变量 | `ROLLFLOW_WARM_NFE=0` | `ROLLFLOW_WARM_NFE=4` |
| 启动命令 | `bash serve_rollflow_rtc.sh` | `bash serve_rollflow_rtc.sh --normal-iter` |

命名口径（用户约定）：滚动迭代 = **异步RTC**；每块完整迭代去噪 = **正常异步**（正常迭代）。

## 启动/切换

```bash
# Pro6000(192.168.168.117)
bash /home/yiming.chen/models/g1_rollflow_v62_step9999/serve_rollflow_rtc.sh              # 异步RTC
bash /home/yiming.chen/models/g1_rollflow_v62_step9999/serve_rollflow_rtc.sh --normal-iter # 正常迭代
# 切换前先停旧进程: pkill -f g1_server.py (或 kill <pid>), 脚本自带端口占用预检
```

## 实现位置

- 开关：`source/openpi/src/openpi/policies/policy.py` 顶部 `WARM_NFE = int(os.environ.get("ROLLFLOW_WARM_NFE", "0"))`；`_infer_rolling.generate()` 中 `if WARM_NFE and previous is not None` 走 fresh 分支，否则走 `sample_actions_rolling`
- 正常迭代采样：`source/openpi/src/openpi/models_pytorch/rolling_pi05.py::sample_actions_fresh` → `models_pytorch/rolling_rtc.py::fresh`（前缀槽位覆写为已提交动作、τ=1，未来槽位从噪声积分 nfe 步）
- 滚动单步：`rolling_rtc.py::update` 的 warm 分支（`step(z, warm, target)` 单步）
- prewarm 断言已放宽接受 warm nfe ∈ {1,4}（`g1_server.py`、`policy.py::prewarm_rolling`）

## 遥测注意

`/api/rollflow/prediction` 的 `latest.nfe` 是上报侧写死的标签（cold=4/warm=1），**不代表实际调用次数**；正常迭代模式下 warm 实际为 4 次调用，以 `policy_timing.infer_ms`（warm≈4×cold）为准。

## 相关

- RTC 协议/调度（与采样模式正交）：AGI `client/core/g1_async_rtc.py`（派发）、`client/core/g1_rtc_issue.py`（Issuer 边界调度）
- 观测样本门槛（2026-11-27 放宽）：`client/robots/agibot_g1/body_robot.py` age<300ms、skew≤2×period（对齐协议 ≤C 步=333ms 的延迟预算）
