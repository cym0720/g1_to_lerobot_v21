# Proposal

## Why

腕部数据集需要与既有 Rail 训练集使用完全相同的 20D state/action 顺序。当前通用转换器默认的 EVA contract 将左右夹爪夹在左右臂之间，直接用于腕部 Rail 数据会造成模型输入语义错位。

## What Changes

- 新增腕部 Rail qpos20 contract，固定 state/action 名称与索引顺序。
- 转换器按 contract 名称将已命名的源分量写入目标顺序；腕部 pipeline 默认使用 Rail contract。
- 保留原 EVA contract 与其显式调用方式，不改变其既有输出。

## Capabilities

### New Capabilities
- `rail-qpos-conversion`: G1 Rail contract 下的 qpos20 state/action 语义顺序。

### Modified Capabilities

## Impact

影响 `packages/eva_qpos.py`、`tools/conversion/00_convert_618_to_lerobot.py`、`config/contracts/` 和腕部清洗入口；不改原始数据，不改变 EVA contract 的显式转换结果。
