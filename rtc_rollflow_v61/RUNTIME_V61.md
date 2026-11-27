# V6.1 运行时补充 — 双端一致、动作 codec、录制、硬件时序

V6 模型算法保持不变，OpenPI 与 Open-RAIL 使用字节级相同的 `rolling_rtc_protocol.py`、`rolling_rtc_runtime.py`、`rolling_rtc_codec.py`、`rolling_rtc_recording.py`。版本仍为 wire=5。双方必须同步使用新运行时；不要在外层继续叠加原生 RTC Broker 或 RAIL fuser。

## 1. 接入代码范围

- OpenPI：`RollingClient` 与 `WebsocketClientPolicy` 负责 transport、reset、shared Runtime。模型只显式声明 action_dim=16 元数据；checkpoint/模型 action_dim=32 不变。
- Open-RAIL：`rolling_rtc_bridge.py`、`rolling_rtc_adapter.py`，安装器在原始 client/server/model/recorder 的方法上加 opt-in hook。默认 `enabled=false`，普通策略不应进入新路径。
- 真正的完整 RAIL checkout 尚未得到；安装器只在本地完整源码匹配后应用，不能宣称上游集成已通过。已装 V6 的旧 overlay 必须用干净 checkout 重新安装（不要手工混搭备份）。

## 2. 状态和时间

|字段|含义|
|---|---|
|issued_until|已发命令的下一策略索引|
|applied_until|可信 controller receipt 已确认应用的下一索引|
|completed_until|已应用且名义执行区间经过的下一索引（不是到达关节目标）|
|observation_step|采集时刻尚未执行的下一步；由驱动与 ledger 核对|
|capture_ns|实际采集的 client monotonic clock 纳秒，不是收到/编码时刻|
|target_start_step|预定接管边界 k；请求延迟 d=k−observation_step|

`Runtime.observation_step_at(capture_ns)` 根据真实 receipt ledger 回溯，不得用之后的 cursor 填充过去的帧。相机和关节观测需要 SDK 同步或经标定的共同时间域；此函数不能纠正未知传感器曝光时间。离散训练模型仍要求近似 pre-action observation。`observation_tolerance_ms` 独立于控制应用 `timing_tolerance_ms`；过期或相位不合格的观测拒绝，不能任意提高容差掩盖训练错位。默认 obs age 为一个策略周期；若有效帧迟到导致超时，安全停止。新 `status()` 可查看拒绝原因与相位；`snapshot()` 返回独立副本，不改变游标。动作进度必须源自硬件回执，名义完成不能等同真实到位。

## 3. 通用 codec

`ActionCodec` 声明 policy_layout/native_layout、policy_names/native_names、每个 native 通道的 scale、offset、lower/upper。通道必须显式一一对应。encode 将模型的物理命令映射到本体命令；decode 将已确认应用的命令映回策略布局，保留原 ID、时间、tracking flag。超界拒绝而不是 silently clip。`CodecDriver` 包装已验证 native driver（必须返回本包相应 `Receipt` 类型，实际硬件证据由 driver 实现）。

```python
from openpi_client.rolling_rtc_codec import ActionCodec, CodecDriver
# 示例而非真实机器标定：假设两个绝对位置关节，单位及范围由实际设备决定。
codec = ActionCodec('two_joint_absolute_rad', 'two_joint_native_deg',
    ('joint_a','joint_b'), ('joint_b','joint_a'),
    (57.295779513,57.295779513), (0.,0.), (-90.,-90.), (90.,90.))
driver = CodecDriver(verified_native_driver, codec)
```

RAIL 中使用 `client.core.rolling_rtc_codec`（同一源码）。不能用这个简单 codec 将末端位姿/速度/力矩变成关节位置、解决冗余逆运动学或跨本体泛化。不同语义需要对应训练 checkpoint 和安全的专用 codec。V6 内置 π0.5 Teleavatar 仍是 16D 物理命令和 32D 模型空间。其他模型应提供自己的 `rolling_rail_observation(obs)`、相匹配的 metadata（action_layout/action_dim/FPS/H/C）、训练/归一化契约与 `SessionStore`，不能直接改变 Teleavatar checkpoint 维度。原生 WS 和 RAIL 共享 runtime 已以 3D 自定义模拟策略验证；不是任意本体已有 checkpoint 兼容。

## 4. 原生录制的新增 opt-in 接口

在基础 `rolling_rtc` 配置上设置 `aligned_recording: true`、`dataset_action_dim`（实际原始 dataset 命令维度）、`ledger_dir`。初始化时仍保持原生 `record.switch=false`，启动观测取得 camera_shape_dict 后，在第一个命令应用前由正常 start_recording hook 启动。每段必须是连续 episode，不允许 pause/resume 拼接。通过 `driver.rolling_rtc_dataset_pair(frame, record)` 明确返回 `(native_observation_dict, raw_dataset_action, extra_dict)`；驱动需要知道训练数据约定，不能把 16D model 输出伪装成 48/62D 命令。观测映射包含 `obs`，包含真实相机/状态数据；原始 action 由已确认应用命令与实际采集信息构造，不得虚构未测的字段。

采集帧必须包含真实 `rolling_rtc_episode_id`、`rolling_rtc_capture_ns`、`rolling_rtc_observation_step`，以及规范状态 `rolling_rtc_state`。由驱动提供，不能在压缩完才填写。`AlignedRecorder` 按 episode/step 匹配 frame 和 Receipt，检查观测在命令下发前且在容差内。乱序等待；缺失/重复/跨 episode/过载使录制无效，不填重复帧。Cold/sync hold 时初次推理观测可能很旧，需另有实际接管节点的 pre-action 观测用于录制；不能将冷启动前的观测当作每一步采集标签。原 writer 接口由安装器增加 `add_rolling_pair`，放入现有 `(observation, action, extra, None)` 队列，旧路径保持不变。原生 writer/视频/Parquet 尚未跑通；报告中的 `valid` 只代表严格配对通过，`native_dataset_verified=false` 表示不能直接用于训练。完整落盘/重新加载验收见 ACCEPTANCE.md。

## 5. 可视化和异常恢复

RAIL bridge 从 applied record 的独立副本推送现有 chart 接口，`rolling_rtc_visual_state()` 可提供同布局实测值；不提供则不画假反馈。不调用旧 fitted-action reader，不推进游标。真正 UI 刷新/视频兼容及高负载仍待完整 RAIL 测试。WebSocket 超时关闭 transport，显式 reset 后 reconnect，检查服务端 metadata 一致，再新建 episode；不能把旧响应视为新请求结果。旧活连接的普通策略 reset 不变。

## 6. 当前限制

真实 SDK、完整 RAIL 代码、实际 native recorder、完整 UI、真实 pi05 训练及 GPU 未在本容器验收；硬件和学习模型不可声称无振荡。严格回执约定可能要求为实际 driver 实现专用适配。默认控制频率和时序容差只是配置示例，必须在真实环境标定。实际延迟、录制吞吐、PNG 编码成本均需测量。详见 ACCEPTANCE.md。
