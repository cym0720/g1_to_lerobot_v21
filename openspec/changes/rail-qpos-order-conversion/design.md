# Design

## Context

当前字段装配先产生 EVA 排列，转换器已有 contract 作为输出语义边界。腕部 Rail contract 的相机键与现有 wrist schema 一致，qpos 名称顺序不同。

## Goals / Non-Goals

**Goals:** 让腕部 pipeline 默认写入 Rail qpos20，并保持旧 EVA contract 的显式行为。

**Non-Goals:** 不改原始录制字段、夹爪单位、相机选择或既有数据集。

## Decisions

- 新增只声明腕部相机与 Rail qpos 名称的 contract。
- 在字段装配后按 contract 的关节名称生成索引映射，同时作用于 state 与 action；EVA contract 的名称顺序映射为恒等顺序。
- 腰部顺序检测仍使用目标 contract 最后两项，维持既有 `[waist_pitch, lift]` 处理。

## Risks / Trade-offs

- contract 名称写错会让数据语义错误；转换前校验源与目标关节集合相同，并用 Parquet 元数据声明目标名称。
- 旧 EVA 输出保持兼容，但腕部 pipeline 的默认 contract 改为 Rail；已有输出不迁移、不覆盖。
