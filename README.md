# 无相 · Formless

用程序摆出合理的人物构图，再画成骨架图、剪影、铅笔稿和写意稿。

人物只在三维空间里摆一次。机位和画风读取这个姿态，不改关节。同一个人换动作、换机位，骨长不变。目标是合理和神似，不是复刻真人。

![四套人物比例摆七个姿态](docs/images/cast.png)

![《迟了》八机位](docs/images/around.png)

<p>
  <img src="docs/images/walk-child-yaw40.gif" width="300" alt="孩子比例走路，斜侧机位">
  <img src="docs/images/touch.gif" width="300" alt="抬手触额">
</p>

## 进度

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| Phase 0–1 | 压感画笔、libmypaint、笔迹回放 | 完成 |
| Phase 2 | 人体骨架与动态速写：姿态、比例、机位、连续动作 | 完成 |
| Phase 2.5 | 写意稿：程序从原始速写里选线、并线、省线 | 完成 |
| Phase 3–5 | 体积光照、场景光色、颜料 | 底层已有，未画进人物成图 |
| Phase 6 | 完整场景 | 未开始 |

细节见[研发路线](docs/roadmap.md)、[需求与进度](docs/requirements.md)、[技术方案](docs/design.md)。

## 安装

需要 [uv](https://docs.astral.sh/uv/)。铅笔稿和写意稿还需要 libmypaint 1.6：

```sh
brew install pkgconf libmypaint
uv run pytest -q
```

没有 libmypaint 时，骨架图仍能画，相关测试自动跳过。所有成图写到 `output/`。

测试默认用全部 CPU 核并行跑，12 核约 5 分钟。要串行跑，加 `-p no:xdist`。

## 画人

```sh
uv run formless-stances --poses --cast --figures
uv run formless-stances --around late --figures
uv run python -m formless.motion walk --build child --yaw 40
uv run python -m formless.views late --build child
```

| 命令 | 输出 |
| --- | --- |
| `--poses --cast` | 四套比例 × 每个姿态的铅笔稿合图，`output/poses/cast.png`。`--build tall` 只画一套 |
| `--around late` | 一个姿态的八机位图，`output/around/`。`--yaw 120` 指定单个机位 |
| `formless.motion` | 一段动作：铅笔稿动画、八帧合图、五机位骨架动画、逐帧坐标，`output/motion/` |
| `formless.views` | 一个姿态的五机位骨架图和全部点坐标，含脊柱和肩带，`output/views/` |

人物比例见 [builds.py](src/formless/builds.py)，姿态见 [poses.py](src/formless/poses.py)，动作见 [moves.py](src/formless/moves.py)。去掉 `--figures` 只画骨架。

## 写意稿

![四个姿态的原始速写与写意稿](docs/images/loose.png)

```sh
uv run python -m formless.loose_study late
uv run python -m formless.loose_study --board waiting looking wind late
uv run python -m formless.loose_study late --nudge head=20
```

第一条输出原始速写与写意稿的并排图、笔迹和回放，在 `output/loose/`。第二条把几个姿态排成一张。第三条把一个关节转 20°，输出改前、改后和叠图。可加 `--build`、`--yaw`。规则见[写意合同](docs/loose.md)。

## 体积、光照、场景、颜料

![《迟了》在四种光下的明暗与影子](docs/images/light.png)

```sh
uv run python -m formless.volume_study late
uv run python -m formless.scene_study
uv run python -m formless.paint_study
```

依次输出人物的深度、朝向和四种光下的明暗；三组场景光色和背景；干湿与混色的色卡。合同见[体积](docs/volume.md)、[场景](docs/scene.md)、[颜料](docs/paint.md)。

## 摆一个新姿态

在 [poses.py](src/formless/poses.py) 的 `POSES` 里加一条 `Intent`：身体的角度、头的朝向、骨盆侧移 `sway`、脊柱侧弯 `bend`、每只手放哪。手的位置有 `free`、`front`、`behind`、`brow`、`temple`、`cheek`、`cup`、`hip`、`wrist`、`elbow`、`upper_arm`、`knee`、`foot`。然后运行：

```sh
uv run formless-stances --poses --figures
```

成图在 `output/poses/`。摆不出来时报错，写明哪只手、哪个位置。字段含义见[意图合同](docs/intent.md)，动作的写法见[动作合同](docs/motion.md)。

## 调整一个姿态

先运行 `uv run formless-stances`，复制 `output/stances/wind-stance.json`，改副本里的角度，再画：

```sh
uv run formless-stances --stance output/stances/wind-stance.json --reach left:temple --figures --out output/adjusted
```

每次用新的 `--out`，避免覆盖输入。

| 参数 | 含义 |
| --- | --- |
| `hip_x` | 骨盆中心横坐标。画面宽 1000、高 1460 |
| `spine` | 从下到上四段的方向，相对竖直向上，向右为正 |
| `legs`、`arms` | 第一组 left，第二组 right。大腿、小腿和上臂、前臂、手掌的方向，相对竖直向下，向右为正 |
| `pitch`、`shoulders` | 头正值抬起；肩线正值向右下倾斜 |
| `lead` | 动态线落向 `left`、`right` 或 `null`（双脚之间） |
| `breeze` | 0 至 1 的向右风力，`null` 表示按姿态估算 |
| `depth` | 可选。`legs`、`spine`、`arms` 是每根骨头朝观察者的倾斜角，`feet` 是两脚的转向，`turn` 是骨盆和肩的朝向（0 正对，90 面向画面左侧），`head` 是头的朝向 |

角度以度为单位。`--reach 左右侧:目标` 让指定的手碰到 `temple`、另一侧的 `wrist` 或 `elbow`，够不到就报错。有 `depth` 时在空间里检查：手臂不穿过身体，重心落在双脚之内。改姿态后要再传一次 `--reach`。

## 骨架

全仓库只有一套骨架。脊柱和肩带由[细节层](src/formless/detail.py)从解出的姿态推出，没有手指。坐标、单位、左右和推法见[骨架约定](docs/skeleton.md)。线框按深度近似遮挡，没有做人体表面碰撞。

## 对照与早期样稿

| 命令 | 用途 |
| --- | --- |
| `uv run python -m formless.reference` | 与两张真人照片对照。首次运行从 Pexels 下载，见[参考图口径](docs/reference.md) |
| `uv run python -m formless.mocap_check` | 与 CMU 动作捕捉数据对照骨长比例。数据要先下载，见[说明](docs/mocap.md) |
| `uv run formless` | 试笔图 `output/study.png` |
| `uv run formless-compare` | 同一组笔迹用 Pillow 圆笔和 libmypaint 2B 各画一遍。也能回放任意 `*-strokes.json` |
| `uv run formless-pose examples/wind.json` | 从关节标注画骨架、重心和动态线 |
| `uv run formless-stances --waiting --figures` | 静候、是你吗、迟了三个瞬间 |
| `uv run python -m formless.late` | 《迟了》手工精修稿 |
| `uv run python -m formless.late_free` | 《迟了》手工写意稿 |

## 许可

代码按 [MIT 许可](LICENSE) 发布。附带的 [2B 铅笔预设](https://github.com/mypaint/mypaint-brushes/blob/master/brushes/deevad/2B_pencil.myb)出自 David Revoy，CC0。
