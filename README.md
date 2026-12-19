# 无相 · Formless

**[研发路线](docs/roadmap.md) · [需求与进度](docs/requirements.md) · [技术方案](docs/design.md)**

Formless 用三维人形表达人物结构和动作，再从指定机位生成构图。画风可以改变比例，但同一个人物换动作、换机位时骨长不变。真人数据用于对照，不要求一比一复刻。

**当前：Phase 2.5 · 艺术化运笔与造型提炼，规则已完成，待真人辨认。** Phase 2 的人体骨架与动态速写已完成：姿态、人物比例、机位和连续动作都用数据指定。写意稿由程序从任意姿态的原始速写里选线、并线、省线，不读手稿坐标。体积、光照、场景光色和颜料的底层也已做出，还没有画进人物成图。

![四套人物比例摆七个姿态](docs/images/cast.png)

同一个姿态从八个机位画，骨架、剪影、铅笔稿三层一致：

![《迟了》八机位](docs/images/around.png)

<p>
  <img src="docs/images/walk-child-yaw40.gif" width="300" alt="孩子比例走路，斜侧机位">
  <img src="docs/images/touch.gif" width="300" alt="抬手触额">
</p>

先看[换人、换机位、动起来](#换人换机位动起来)和[摆一个新姿态](#摆一个新姿态)。

## 换人、换机位、动起来

```sh
uv run formless-stances --poses --cast --figures
uv run formless-stances --around late --figures
uv run python -m formless.motion walk --build child --yaw 40
```

第一条把四套人物比例 × 每个新姿态画成一张铅笔稿合图 `output/poses/cast.png`。`--build tall` 只画一套比例，名字见 [builds.py](src/formless/builds.py)。

第二条把「迟了」按 0°、45°、…、315° 八个机位画成 `output/around/around-late.png`。`--yaw 120` 让所画的每个人都换到这个机位。相机只水平转动。

第三条画一段动作，输出到 `output/motion/`：铅笔稿动画 `.gif`、八帧合图 `.png`、五机位骨架动画 `-views.gif` 和逐帧坐标。动作名见 [moves.py](src/formless/moves.py)，写法见[动作合同](docs/motion.md)。

## 写意稿

![四个姿态的原始速写与写意稿](docs/images/loose.png)

```sh
uv run python -m formless.loose_study late
uv run python -m formless.loose_study --board waiting looking wind late
uv run python -m formless.loose_study late --nudge head=20
```

第一条在 `output/loose/` 输出 `late-pair.png`（原始速写与写意稿并排）、笔迹 `late-loose.json`、回放图和各部位笔数。可加 `--build child`、`--yaw 45`。第二条把几个姿态排成一张。第三条把一个关节转过 20°，输出改前、改后和叠图。`--blind NAME...` 输出不带标题的乱序稿，答案在 `key.json`。规则见[写意合同](docs/loose.md)。

## 体积、光照、场景与颜料

![《迟了》在四种光下的明暗与影子](docs/images/light.png)

```sh
uv run python -m formless.volume_study late
uv run python -m formless.scene_study
uv run python -m formless.paint_study
```

第一条输出人物的深度、表面朝向、部位三张图和四种光下的明暗与影子，见[体积合同](docs/volume.md)。第二条输出逆光、阴天、侧光三组光色和用颜料画的背景，见[场景合同](docs/scene.md)。第三条输出干湿和混色的色卡，见[颜料合同](docs/paint.md)。这三样还没有接到人物成图上。

## 三维骨架与摄像机

[抬手触额五机位动画](docs/lift.md)：运行 `uv run python -m formless.lift_movie`。

新版[肩带、脊柱与双手对照](docs/body.md)：运行 `uv run python -m formless.body_study`。原版入口保留。

在 macOS 运行 `uv run python -m formless.views`。打开 `output/camera/five.png`。下排为原投影局部放大三倍，绿色标记始终置顶，不能用标记判断遮挡。前臂长度按单个 470 × 900 视窗计算。

[三维骨架](src/formless/rig3d.py)用毫米记录固定姿态。人物左手食指末端位于头部椭球的额部。正面相机在 +Z，Y 为水平环绕角，P 为俯仰角，单位为度。五个机位距目标 3550 毫米，焦距 1550 像素。[摄像机](src/formless/camera.py)输出像素坐标和轴向深度。`output/camera/pose.json` 保存一份空间坐标及五组投影。骨架为手设示例，不是从单张照片反算。线框透视可见，按图元深度近似遮挡，未做人体表面碰撞检测。

## 真人对照

在 macOS 上运行 `uv run python -m formless.reference`。首次运行从 Pexels 下载两张照片，核对 SHA-256 后缓存。打开 `output/reference/late.png` 和 `wind.png`。逐点偏差、对齐参数和未加接触约束的迎风预设见同目录的 `report.json`。详见[参考图与标注口径](docs/reference.md)。单张照片测不出骨长，骨长比例用[动作捕捉数据对照](docs/mocap.md)：运行 `uv run python -m formless.mocap_check`。这条命令要先把 CMU 数据下载到 `output/mocap/`，缺文件时报错会写出下载地址。照片下载被拒绝（HTTP 403）时，照[参考图与标注口径](docs/reference.md)里的地址手动下载到缓存目录。

## 试笔

安装 uv 后，在仓库根目录运行：

```sh
uv run formless
uv run pytest
```

第一条命令生成 `output/study.png`。第二条命令检查笔迹和压感。首次运行时 uv 会准备 Python 和依赖，不需要安装 MyPaint。

试笔图使用同一条曲线，分别以恒定压力、先重后轻、先轻后重绘制。参考画笔只模拟线宽变化，不模拟石墨、纸纹或颜料。

- [试笔动作](src/formless/study.py)
- [笔迹与参考画笔](src/formless/stroke.py)

## 同一组笔迹，两支笔

在 macOS 上准备好 C 编译器、pkg-config 和 libmypaint 1.6。项目内附 David Revoy 的 [2B 铅笔预设](https://github.com/mypaint/mypaint-brushes/blob/master/brushes/deevad/2B_pencil.myb)（CC0，取自 mypaint-brushes 2.0.2），不需要安装 MyPaint 应用。

```sh
brew install pkgconf libmypaint
uv run formless-compare
uv run --with numpy examples/gesture.py
uv run formless-compare output/gesture.json --out output/gesture
```

打开 `output/comparison/pair.png` 看试笔，打开 `output/gesture/pair.png` 看人物。左侧是 Pillow 实心圆笔，右侧是 libmypaint 2B。试笔图从上到下是逐渐加压的点和断线、减压与加压长弧、急转与分别叠画一至三遍的排线。

两个目录都保存了 `strokes.json`、`reference.png`、`2b.png` 和缩略图 `preview.png`。直接回放不需要 NumPy：

```sh
uv run formless-compare output/gesture/strokes.json --out output/replay
```

只有 2B 绘制需要原生工具。缺少原生依赖时，`uv run formless` 仍可用，测试会跳过原生用例。人物示例用手工坐标合成轨迹，不是人体骨架生成器。

## 风中少女：骨架、重心和动态线

```sh
uv run formless-pose examples/wind.json
uv run formless-pose examples/wind.json --sketch output/gesture/2b.png
```

第一条命令只需要关节标注。第二条命令用上节的 2B 稿作底图。打开 `output/pose/board.png` 看三联图。重心和两条轴线的角度在 `balance.json` 中。动态线保存在 `action.json`，可用 `formless-compare` 回放。

编辑 `examples/wind.json` 可以移动关节。改标注时先用第一条命令：底图是固定的，不会跟随关节变形。

## 等待、眺望、迎风

```sh
uv run formless-stances
uv run formless-stances --figures
```

两条命令默认画空间里的斜侧身人形，加 `--flat` 画原来的平面预设。第一条命令生成骨架对照图 `output/stances/board.png`。红线概括动作，青线标出肩和骨盆的倾斜方向。重心投影保存在 `balance.json` 中。第二条命令还生成剪影 `silhouettes.png` 和铅笔稿 `pencils.png`，需要上面的 libmypaint 环境。用 `--out` 指定不同目录可保留多次试画。

每个姿态也有一张检查图。打开 `output/stances/wind-study.png`，从左到右看动态线、重心投影和速写。红色实线概括动作，红色虚线从估算重心垂直落到地面。绿色粗线是两只脚的接地段，细线是它们之间的支撑范围。投影落在范围内不代表真实受力正确。

### 摆一个新姿态

在 `src/formless/poses.py` 的 `POSES` 里加一条 `Intent`：身体的角度、头的朝向、每只手放哪。不用写代码。手的位置有 `free`、`front`、`behind`、`brow`、`temple`、`cheek`、`hip`、`wrist`、`elbow`、`upper_arm`、`knee`、`foot`，含义见[意图合同](docs/intent.md)。

```sh
uv run formless-stances --poses --figures
```

成图在 `output/poses/`。摆不出来时报错，写明哪只手、哪个位置。

### 调整一个姿态

运行第一条命令后，复制 `output/stances/wind-stance.json`，修改副本中的角度。以迎风为例：

```sh
uv run formless-stances --stance output/stances/wind-stance.json --reach left:temple --figures --out output/adjusted
uv run formless-compare output/adjusted/custom-strokes.json --out output/replay
```

打开 `output/adjusted/custom-study.png`。调整后的参数在 `custom-stance.json`。再次编辑时用不同的 `--out`，避免覆盖输入。去掉 `--figures` 只检查骨架，无需 libmypaint。每次试画用新目录，未生成的文件不会自动清理。

| 参数 | 含义 |
| --- | --- |
| `hip_x` | 骨盆中心横坐标，画面宽 1000、高 1460 |
| `spine` | 从下到上的四段方向，相对竖直向上，向右为正 |
| `legs`、`arms` | 第一组为 left，第二组为 right。分别填大腿、小腿和上臂、前臂、手掌的绝对方向，相对竖直向下，向右为正 |
| `pitch`、`shoulders` | 头部正值抬起；肩线正值向右下倾斜。所有角度以度为单位 |
| `lead` | 动态线落向 left、right 或 null（双脚之间）。不改变实际接地范围 |
| `breeze` | 0 至 1 的向右风力，null 表示根据姿态估算 |
| `depth` | 可选。`legs`、`spine`、`arms` 是每根骨头朝观察者的倾斜角，`feet` 是两脚转向观察者的角度，`turn` 是骨盆和肩的朝向（0 为正对，90 为面向画面左侧）。`head` 是头的朝向，同样的尺，缺省 90。有这一项时按空间检查：手臂不能穿过身体，重心要落在双脚之内 |

带 `depth` 的站姿在空间里求解 `--reach`，手够不到或会穿过身体时报错。`--reach 左右侧:目标` 让指定手的末端碰到太阳穴（temple）、另一侧手腕（wrist）或另一侧手肘（elbow）。例如静候用 `right:wrist`，迟了用 `right:elbow`。平面站姿的手掌方向不变；带 `depth` 的站姿手掌会平贴在接触面上。够不到就报错。修改姿态后需再次传入 `--reach` 才会重新计算接触点。

运行 `uv run python examples/reach.py`，打开 `output/phase2/reach/contact.png` 对比迎风时的三个抬头角度。程序只改颈部和头部角度，再解出手臂角度，没有手绘补线。

仅 `*-stance.json` 是可编辑参数。`wind.json` 记录解算后的关节点，供 `formless-pose` 读取。`wind-action.json` 和 `wind-strokes.json` 分别记录动态线和整幅速写，供 `formless-compare` 回放。

## 等待的三个瞬间

```sh
uv run formless-stances --waiting --figures
```

打开 `output/waiting/pencils.png` 对比静候、是你吗、迟了。三种姿态使用同一副骨架和同一档风力。调整 [WAITING](src/formless/stances.py) 的关节角度可改变动作。去掉 `--figures` 只生成骨架和动态线。

## 迟了 · 单幅精修

运行 `uv run python -m formless.late`。打开 `output/late/pair.png` 对照原稿和精修稿。左图优先读取 `output/waiting/late-2b.png`。右图以原姿态为参照，单独编排轮廓、排线、笔压和时间，不随骨架参数自动变化。可用 `uv run formless-compare output/late/study.json --out output/late/replay` 回放。

## 迟了 · 手工写意稿

运行 `uv run python -m formless.late_free`。打开 `output/late-free/pair.png` 对比精修稿和写意稿。每次调用 `line` 画一笔，首个参数逐点指定笔压，0 表示提笔，9 表示满压。

## 许可

代码按 [MIT 许可](LICENSE) 发布。附带的 2B 铅笔预设是 CC0。
