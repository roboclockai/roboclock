# Web 点选抓取

在 roboclock 目录下用三个独立终端运行。模型目录均为示例路径，需换成本机路径。

1. 在 SAM3 环境中运行已有的点提示服务。需要包含 tracker 的权重，健康检查应返回 `point_prompts: true`。

   ```bash
   python scripts/xpolicylab/serve_sam3.py /models/sam3 --port 8232
   ```

2. 在 [NVlabs 官方环境](https://github.com/NVlabs/contact_graspnet)中安装官方依赖、编译 PointNet++ 算子并准备官方 checkpoint。两个位置参数分别为官方仓库根目录和包含 config.yaml、checkpoint 文件的权重目录。服务端加载成功后才会开始监听。

   ```bash
   python scripts/xpolicylab/serve_contact_graspnet.py /opt/contact_graspnet /models/scene_test_2048_bs3_hor_sigma_001 --port 8233
   ```

3. 在 RoboClock 的 Isaac 环境里检查服务并启动 Web。健康检查只确认服务状态，实际推理需要在页面上测试。

   ```bash
   curl -fsS http://127.0.0.1:8232/health
   curl -fsS http://127.0.0.1:8233/health
   export VISION_LLM_SAM3_URL=http://127.0.0.1:8232
   export TELEOP_CONTACT_URL=http://127.0.0.1:8233
   python -m roboclock.policies.teleop
   ```

打开 http://127.0.0.1:8784 ，选择 Primitive、单臂、Grasp planner。先选择 Contact-GraspNet 和默认 approach，点击静止物体，再点 Grasp。检查结果或 actions.jsonl 中的 `Contact-GraspNet score`、世界中心和规划耗时。对比时使用相同任务、种子和点击位置。

| 模式 | 行为 |
| --- | --- |
| Original | 原有规则抓取。旧客户端未传 planner 时也走这个分支。 |
| Contact-GraspNet | 缺配置、选点过期、无有效解或手动指定 approach、tilt、yaw、depth 时直接失败。 |
| Hybrid（页面默认） | 优先模型。上述情况在移动前回退到 Original，并记录 Original fallback。运动开始后不会自动重抓。 |

## 坐标和限制

后端保留最近四次成功选点对应的 JPEG、深度和标定。SAM3 点提示掩码需覆盖点击像素。目标点云取掩码内距点击位置 15 cm 的可见点。POST /grasps 的请求体为小端 float32 的 N×4 数组，每行依次为光学相机 XYZ（米）及目标标记 0/1。返回 JSON 数组，字段为 pose（4×4）、contact（3）、opening（米）、score。

按官方 build_6d_grasp 定义，将接触点投影到接近轴求夹持中心。模型 X 轴映射为工具 Y 轴，Z 轴为进给方向。模型开口包含预留量，用接触点到中心的两倍距离检查物体厚度，实际预张开仍使用 opening 或机器人上限。模型终点不再追加 2 cm。

要求接触点距目标云不超过 5 mm，中心距点击不超过 6 cm。模型分数乘以距离权重（σ 为 4 cm），取前 12 个，选首个通过检查的解。检查包括可见非目标点上的近似手指和掌部插入扫掠、双臂间距、预接近和闭合位的 IK（位置 5 mm，姿态 10°）。这些阈值和夹爪包围盒尚需在实际场景标定。单视角检查无法覆盖遮挡或完整机械臂与环境的碰撞。

推理等待期间控制循环继续，Stop 可放弃执行结果。选点不跟踪物体，目标移动后应重新点击。当前只影响单臂 Grasp。试抬、滑落检测和任务评分沿用原逻辑。
