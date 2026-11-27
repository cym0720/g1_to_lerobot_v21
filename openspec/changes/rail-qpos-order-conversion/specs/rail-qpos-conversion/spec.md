# Spec Delta

## Purpose

规定 G1 腕部数据转换结果与既有 Rail 训练数据采用相同的 qpos20 关节语义与顺序，避免相同维度下左右臂或夹爪索引错配。

## ADDED Requirements

### Requirement: G1 Rail qpos20 ordering

转换器在 Rail contract 下 MUST 将 state 和 action 写为相同的 20D 顺序：左臂 7 维、右臂 7 维、左夹爪、右夹爪、head yaw、head pitch、waist pitch、lift。

#### Scenario: Convert named G1 fields to Rail
- **WHEN** 转换器读取按字段命名的 G1 state/action 并使用腕部 Rail contract
- **THEN** 输出向量的每个索引 MUST 与该 Rail 顺序中的具名关节一致，且 state/action 使用同一顺序

#### Scenario: Keep the existing EVA contract
- **WHEN** 转换器显式使用既有 EVA contract
- **THEN** 输出 MUST 保持 EVA contract 声明的顺序
