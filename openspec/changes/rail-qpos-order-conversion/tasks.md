# Tasks

## 1. 固化 Rail contract

- [x] 1.1 新增 wrist Rail qpos20 contract，并在普通 wrist pipeline 设为默认；用 converter dry-run 确认三路腕部相机与 20D contract 一致
- [x] 1.2 转换器按目标 contract 的关节名称重排 state/action；用 1028 episode 对比写出 Parquet 中每个字段与源 H5 named joints 的值

## 2. 验证与说明

- [x] 2.1 更新运行手册中的腕部 contract 与 qpos 顺序说明；执行完整转换读校验和 ACT smoke
