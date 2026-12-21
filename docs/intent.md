# 意图：用数据摆一个姿态

一个姿态写成一份意图。求解器把意图变成空间里的人形，再过空间检查。摆新姿态只写数据，不写代码。

本文是合同。三个模块按它实现，接口不许改名、不许改参数。

## 工作坐标系

意图在"工作坐标系"里求解：人的正面是 −X，人的右侧（`right`）是 +Z，Y 向上，地面 Y=0。求解完再把整个人转向观察者。

## 数据

```python
@dataclass(frozen=True)
class Hand:
    place: str = "free"
    of: str | None = None  # knee、foot 用：碰哪一侧的腿，缺省为同侧


@dataclass(frozen=True)
class Intent:
    body: Stance  # 侧面读法的身体：legs、spine、shoulders、pitch、hip_x、lead、breeze
    left: Hand = Hand()
    right: Hand = Hand()
    look: float = 55  # 转身之后头的朝向：90 侧脸朝画面左，0 正对观察者
    view: float = 35  # 整个人转向观察者的角度
    twist: float = 12  # 肩比骨盆多向观察者打开的角度
```

`body` 是一个不带 `depth` 的 `Stance`。`place="free"` 时手臂按它的 `arms` 摆。`front`、`behind`、`brow`、`wrist` 和抱臂以 `arms` 为起点找位置，所以 `arms` 不同，手落在合同范围内的位置也不同。其余位置不读 `arms`。

## 手的位置

| `place` | 含义 | 掌心（腕和手末端的中点）要满足 |
|---|---|---|
| `free` | 按 `body.arms` 的角度摆，只把穿过身体或腿的手臂移出来 | 不穿过身体和腿 |
| `front` | 垂在骨盆前方 | 在骨盆前方（x 小于骨盆），高度在骨盆上下 80 以内 |
| `behind` | 背在腰后 | 在骨盆后方（x 大于骨盆），高度在骨盆上下 80 以内 |
| `brow` | 搭在额前，遮眼 | 离头表面 6±1，高于头心，在脸的一侧 |
| `temple` | 贴太阳穴 | 离头表面 6±1，在头的本侧 |
| `cheek` | 托腮 | 掌心托在下颌：沿头自己的向下方向离头心 45 至 85，在脸和本侧之间；肘低于肩。头的方向随 `pitch` 俯仰 |
| `cup` | 双手捧下巴，像两片叶子托着脸 | 手末端贴在下颌：沿头自己的向下方向离头心 0.6 至 1.15 个下颌长（`JAW`），在脸前，朝本侧不超过头宽、越过中线不超过 0.3 个头宽；掌心比手末端低；手从腕向上（方向的竖直分量大于 0.3）。上臂向外向下：肘低于肩（方向的竖直分量不大于 −0.2），比肩更靠本侧；小臂向内向上。肘的夹角不大于 60°，求解时取最接近 30° 的摆法 |
| `hip` | 叉腰 | 离躯干表面 6±2，高度在骨盆和腰之间，肘比腕离脊柱更远 |
| `wrist` | 搭另一只手的腕 | 离对侧腕 22 至 30 |
| `elbow` | 搭另一只手的肘 | 离对侧肘 22 至 30 |
| `upper_arm` | 搭另一只手的上臂 | 离对侧上臂骨 20 至 24 |
| `knee` | 按在膝上 | 离 `of` 一侧的膝 20 至 32 |
| `foot` | 碰到脚（系鞋带） | 离 `of` 一侧踝到脚尖的线段 14 至 30 |

"头表面""躯干表面"用 `sound.gap`。头的朝向：工作坐标系里脸朝 `look + view` 所指的方向（`Depth.head` 的尺）。

求解顺序：先摆不依赖另一只手的手，再摆搭在另一只手上的手。两只手都是 `upper_arm` 时是抱臂：上臂先定，只转前臂，两条前臂之间留间距（现有的 `tuck`）。

## 接口

```python
# src/formless/intent.py
def arrange(intent: Intent, build: Build = FLAT) -> Stance   # 工作坐标系里的人形，带 depth
def pose(intent: Intent, build: Build = FLAT) -> Stance      # spin(arrange(intent), -intent.view)
def stand(intent: Intent, least: float = 15.0, build: Build = FLAT) -> Stance  # 出图用：pose 之后站稳

# src/formless/sound.py
def cross(points, build: Build = FLAT) -> list[str]          # 手臂与手臂、手臂与腿的穿模

# src/formless/steady.py
def steady(stance: Stance, least: float = 15.0, build: Build = FLAT) -> Stance
```

### `arrange` 与 `pose`

- 必须：结果通过 `audit` 和 `cross`，都返回空列表。
- 必须：每个 `place` 满足上表。
- 必须：手臂的肘、腕、手末端都不低于地面。
- 必须：上臂不穿过躯干。上臂轴线上离肩超过三分之一臂长的部分，不进入躯干表面（`sound.gap` 不小于 0）。`audit` 查这一条，所以 `stand`、`steady`、`checked_pose` 和动作的逐帧检查都查。
- 必须：`body` 带 `depth` 时抛 `ValueError`。
- 必须：头与肩的朝向相差超过 90°（`look + view + twist − 90` 的绝对值大于 90）时抛 `ValueError`。
- 必须：`knee`、`foot` 以外的位置带了 `of` 时抛 `ValueError`。
- 必须：摆不出来时抛 `ValueError`，消息写明哪只手、哪个位置。
- 必须：对[六个现有姿态的意图](#六个现有姿态)，`pose` 得到的关节与 `tests/data/turned_baseline.json` 相差不超过 2。
- 不许：模块里出现姿态名。`rg -n "waiting|looking|wind|quiet|hope|late" src/formless/intent.py` 没有结果。
- 不许：在导入时求解任何姿态。

### `stand`

出图用 `stand`。它在 `pose` 之后调用 `steady`。

- 必须：结果通过 `audit` 和 `cross`，重心余量不小于 `least`。
- 必须：站稳之后每只手仍满足上表。站稳把手带离位置时，在移动后的身体上重摆两只手。
- 做不到时抛 `ValueError`。手摆不到时消息写明哪只手、哪个位置；站不稳时写明能达到的余量；有穿模或关节问题时写明是哪一处。
- `formless-stances --poses` 报错时在消息前写上姿态名。

### `cross`

- 骨头的半径：上臂 12，前臂 9，手 5，大腿 26，小腿 16。
- 一条手臂的骨头与另一条手臂的骨头、与任一条腿的骨头，轴线间距小于两个半径之和的 0.6 倍时，报一条"左前臂穿过右上臂"式的消息。
- 必须：六个基线姿态返回空列表。
- 必须：把一只前臂摆到穿过另一只上臂或大腿时报出来。
- `audit` 不调用 `cross`。`arrange`、`stand`、`steady` 和 `checked_pose` 各自调用它。

### `steady`

- 重心余量 `margin` 不小于 `least` 时，原样返回同一个对象。
- 否则把骨盆水平移动最短的距离，让余量达到 `least`。
- 必须：两只脚的踝、跟、尖在画面 x 上不动（±0.5），两脚的相对位置不变。允许整个人沿 Z 平移。
- 必须：脊柱、手臂的角度和深度角不变，上身随骨盆平移。
- 必须：腿重新求解，骨长不变，膝不反折。
- 必须：结果的 `audit` 和 `cross` 不比输入多出问题。
- 做不到时抛 `ValueError`。

## 六个现有姿态

| 姿态 | `left` | `right` | `look` |
|---|---|---|---|
| waiting | free | free | 70 |
| looking | wrist | behind | 85 |
| wind | brow | free | 75 |
| quiet | front | wrist | 60 |
| hope | free | free | 70 |
| late | upper_arm | upper_arm | 65 |

`body` 取 `stances.py` 里同名的 `Stance`。

## 新姿态

新姿态写在 `src/formless/poses.py` 的 `POSES` 里，每个是一个 `Intent`。`uv run formless-stances --poses --figures` 画出它们。

## 侧张与歪头

`Intent` 多两个字段，缺省值下所有现有结果不变。

```python
    spread: tuple[Lean, Lean] = (0, 0)  # left、right 手臂向本侧张开的角度
    tilt: float = 0  # 头向侧面歪的角度，正值歪向 right 一侧
```

`Lean` 是一个数，或 `(上臂, 前臂, 手)` 三个数。一个数表示三段相同。

- `spread` 只对 `free` 的手有效。手臂先按 `body.arms` 摆，再让每段向本侧倾斜这个角度：工作坐标系里 `left` 倾向 −Z，`right` 倾向 +Z。`arms` 为 0、`spread` 为 90 时，手臂水平伸向侧面。
- 必须：`free` 以外的手带了非零 `spread` 时抛 `ValueError`。
- 必须：每段 `spread` 在 −30 到 150 之间，否则抛 `ValueError`。
- `tilt` 让颈到头这一段向侧面倾斜，头的轮廓跟着歪。它与 `body.pitch`（低头抬头）、`look`（转头）互不替代：只改 `tilt` 时，`pitch` 和头的朝向不变，肩、骨盆和脚不动。
- 必须：`tilt` 的绝对值不超过 35，否则抛 `ValueError`。
- 必须：结果通过 `audit` 和 `cross`。张开的手臂不穿过头。
- 必须：贴头的手（`brow`、`temple`、`cheek`）在歪头之后仍满足手的位置表。

## 骨盆侧移与脊柱侧弯

`Intent` 再多两个字段，缺省值下所有现有结果不变。

```python
    sway: float = 0  # 骨盆向 right 一侧平移的距离，两脚不动
    bend: float = 0  # 脊柱向 right 一侧弯的角度
```

- `sway` 移动骨盆，两脚的踝在空间里不动。腿重新求解，骨长不变。直腿够不到时，骨盆每次下沉 2，取够得到的最小下沉。
- 必须：`sway` 的绝对值不超过 0.5 个骨盆宽（`build.pelvis`），否则抛 `ValueError`。
- `bend` 让腰、胸、颈三段依次向 `right` 一侧倾斜 `bend` 的 1/3、2/3 和全部。头这一段不跟着倾斜，由 `tilt` 决定。肩线随胸段倾斜：`bend` 为正时 `right` 肩降低。
- 必须：`bend` 的绝对值不超过 30，否则抛 `ValueError`。
- 必须：结果通过 `audit` 和 `cross`，骨长不变（±0.01）。
- 先侧弯，再侧移，最后歪头和摆手。站稳 `steady` 在这之后进行。

## 人物比例

人物比例写在 `src/formless/builds.py` 的 `BUILDS: dict[str, Build]` 里，`LABELS` 给中文名。`BUILDS["standard"]` 就是 `FLAT`。至少另有三套，彼此看得出是不同的人：头身比、腿长、肩宽、粗细至少各有一套不同。

`Build` 可以加字段描述头的大小和肢体粗细，新字段必须有缺省值，`FLAT` 的值不变。

- 必须：`arrange`、`pose`、`stand`、`steady`、`audit`、`cross`、`checked_pose` 和成图都读传入的 `build`，不在内部写死 `FLAT`。
- 必须：`INTENTS` 和 `POSES` 里的每个意图，在每套比例上 `stand` 成功；或抛 `ValueError` 写明哪只手、哪个位置够不到。不成功的组合列在测试里，不超过总数的一成。
- 必须：换比例之后重新求解接触，手的位置表按该比例的尺寸成立。表里的距离按 `build` 的手臂粗细缩放。
- 必须：同一套比例下，换姿态时每根骨头的长度相同（±0.01）。
- 必须：`build=FLAT` 时所有结果与现在逐字节相同。
- 成图：头的大小读 `build.head`，四肢和躯干的粗细读 `build.limb` 和骨长，不写死 `FLAT`。`formless-stances` 加 `--build NAME`；加 `--cast`，把每套比例 × 所画的每个姿态画成一张铅笔稿合图 `cast.png`，一行一套比例，同一把尺，看得出高矮。

## 机位

```python
# src/formless/lens.py
def shot(stance: Stance, yaw: float, build: Build = FLAT, *, about: tuple[float, float] | None = None) -> Stance
```

`shot` 返回从绕人水平转了 `yaw` 度的相机看到的同一个人。`yaw` 为正时相机向画面右侧移动。人只摆一次：先 `stand`，再 `shot`。

- `about` 是转轴在地面上的位置 `(x, z)`。缺省时取这个人自己的中心，结果与把这个中心显式传入完全相同，深度也相同。一段动作的所有帧必须传同一个 `about`，这样踩在地上的脚转过去之后仍然不动。
- 必须：`shot(s, 0)` 的关节与 `s` 相同。
- 必须：`shot` 是刚体转动。任意两个关节的距离在转动前后相同（±0.01），高度不变。
- 必须：`yaw` 取 −180 到 180 的任意值都能出图：骨架图、剪影、铅笔稿。背面看得到后脑和头发，看不到脸；手臂、腿和躯干的前后遮挡按转动后的深度决定。
- 必须：不为某个机位或某个姿态写专用的轮廓修正。
- `formless-stances` 加 `--yaw DEG`，对所画的每个人生效；加 `--around NAME`，把一个姿态按 0、45、…、315 八个机位画成一张合图 `around-NAME.png`。
- 必须：不带这两个参数时成图逐字节不变。

相机只水平转动。俯视和仰视的成图不在本合同内。
