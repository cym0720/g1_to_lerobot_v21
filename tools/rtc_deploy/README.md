# rtc_deploy — AGI 机器人 RTC 客户端部署源

`/data/open-rail` 部署树不在本仓库的 git 里；这两个文件是其中两个被改过的文件的**源码副本**，
改动由 `tools/rtc_boundary_blend.py`（块边界平滑 + 夹爪 clip）引入。改动点：

- `g1_rtc_issue.py`：`Issuer.__init__` 增加 `blend_k`（0=关，默认关）与 `gripper_clip`
  （默认开）；`install()` 在 shape/finite 校验后先 `clip_gripper` 再对新块前 k 步做
  `blend_block`（对 `self.active` 的尾部速度延拓，k=0 时零开销直通）。
- `body_robot.py`：构造 Issuer 时从 `self.config["rtc_boundary_blend_k"]` 读 k（默认 0）。

## 部署

```bash
scp tools/rtc_boundary_blend.py        agi-192.168.168.197:/data/open-rail/client/core/rtc_boundary_blend.py
scp tools/rtc_deploy/g1_rtc_issue.py   agi-192.168.168.197:/data/open-rail/client/core/g1_rtc_issue.py
scp tools/rtc_deploy/body_robot.py     agi-192.168.168.197:/data/open-rail/client/robots/agibot_g1/body_robot.py
```

## 启用块边界平滑

在机器人侧客户端配置（web 9000 用的 conf，含 `rtc_sdk_issue: true` 的那份）加：

```yaml
rtc_boundary_blend_k: 5   # 融合每块前 5 步; 0 = 关闭(默认)
```

## 验证

- 单元：`uv run pytest tests/test_rtc_boundary_blend.py`（本仓库，9 项）
- 集成：AGI `/data/open-rail` 下跑 `test/test_g1_rtc_issue.py`（4 项，RTC 契约回归）
- 离线效果（RollFlow v62 录制块，k=5）：命令 jerk max 1.43→0.28、p95 0.0117→0.0096；
  夹爪越界点 5739→0。
