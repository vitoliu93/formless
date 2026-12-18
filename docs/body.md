# 抬手触额：骨架对照

在 macOS 运行 `uv run python -m formless.body_study`。打开 `output/body/compare.png`（上半身）、`hands.png`（手部）和 `full.png`（全身）。每列使用同一台摄像机和同一裁剪框。上排读取原始骨架，下排读取新版。绿色触点始终置顶。五组投影和新版空间坐标保存在 `body.json`。

- **肩带**：锁骨从胸锁关节连到肩锁关节。肩胛骨用肩峰、肩胛冈、内侧缘、下角和肩关节中心近似。抬手侧相对另一侧的镜像上旋 27°，锁骨两端距离保持 160 毫米。肩关节重新定位后，用固定的上臂、前臂长度和原腕点解肘位置，取最接近原肘的解。左右上臂均为 305 毫米，前臂均为 262 毫米。
- **脊柱**：颈、胸、腰各用 7、12、5 个中心点，另接骶骨。按各段端点连线检查颈腰向前、胸段向后。T3 到胸骨是胸廓定位线，不是骨骼。红线是中心线，不是椎体表面。
- **手部**：每手从腕点接五条链。拇指有两节指骨，其余各三节。按左腕到额部的距离求食指弯曲量。测试检查每条手部骨线与头部椭球的最小距离。指尖是末端标记，不含皮肤厚度。

这是一套固定姿态。结构参考 [OpenStax 肩带](https://openstax.org/books/anatomy-and-physiology/pages/8-chapter-review)、[脊柱](https://openstax.org/books/anatomy-and-physiology/pages/7-3-the-vertebral-column)、[手骨](https://openstax.org/books/anatomy-and-physiology/pages/8-2-bones-of-the-upper-limb)。尺寸、曲线和转角是演示参数，不是对某个人的测量。肩胛骨未模拟贴胸廓滑动和全部旋转自由度。手腕骨群合并为一个腕点。尚未用同步多机位真人数据校准，也未验证软组织碰撞。
