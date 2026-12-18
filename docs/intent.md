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
