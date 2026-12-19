# 连续动作：用几条意图摆一段动作

一段动作写成几个关键姿态，每个是一条[意图](intent.md)。求解器在它们之间补出每一帧。写新动作只写数据。

本文是合同。接口不许改名、不许改参数。

## 数据

```python
# src/formless/motion.py
@dataclass(frozen=True)
class Key:
    intent: Intent
    at: float  # 到达这个姿态的时刻，秒
    hold: float = 0  # 到达后保持多久，秒
    step: str | None = None  # 来到这个姿态时迈出的脚：left 或 right


def play(keys: Sequence[Key], fps: int = 30, build: Build = FLAT) -> list[Stance]
def check(frames: Sequence[Stance], keys: Sequence[Key], fps: int = 30, build: Build = FLAT) -> list[str]
```

动作写在 `src/formless/moves.py` 的 `MOVES: dict[str, tuple[Key, ...]]` 里，`LABELS` 给中文名。这个文件只有数据。

`play` 返回逐帧的人形，和 `stand` 的结果在同一个坐标系里。`check` 返回整段动作的问题，没有问题时是空列表。`play` 在返回前自己调用 `check`，有问题时抛 `ValueError` 并写明第几帧、哪一处。

## `play` 必须做到

- 关键帧：`at` 时刻的那一帧，关节与 `stand(key.intent, build=build)` 相差不超过 0.5。
- 骨长：每一帧每根骨头的长度与第一帧相同（±0.01）。
- 不突跳：相邻两帧之间，任何关节移动不超过 40；任何关节的速度变化（相邻两段位移之差）不超过 20。
- 每一帧通过 `audit` 和 `cross`：途中手臂不穿过身体、头、另一条手臂和腿，手不入地。
- 保持：`hold` 期间所有关节不动。
- 接触不滑：相邻两个关键姿态里同一只手的 `place` 相同且不是 `free` 时，它们之间的每一帧，这只手都满足[手的位置表](intent.md#手的位置)。
- 脚不滑：没有被 `step` 点名的脚，踝、跟、尖在这一段里不动（±0.5）。
- 迈步：被 `step` 点名的脚在这一段里离地，中途踝比站立时至少高 10，落在下一个关键姿态的脚位上。它离地期间，重心在画面 x 和深度 z 上都落在另一只脚的跟到尖之内。离地之前先把重心移过去。
- 不带 `step` 时，相邻两个关键姿态的双脚位置必须相同，否则抛 `ValueError`。
- 换比例：关键姿态的 `body.hip_x` 相对第一个关键姿态的差，按该比例腿长与 `FLAT` 腿长之比缩放。这样同一段走动的数据在每套比例上都成立。
- 相邻关键姿态的 `view` 必须相同，否则抛 `ValueError`。
- `at` 必须递增，且前一个的 `at + hold` 不晚于后一个的 `at`，否则抛 `ValueError`。

脚离地需要人形能表示抬起的脚。为此加的字段必须有缺省值，缺省值下所有现有结果逐字节不变。

## 必须有的动作

| 名字 | 内容 | 检验什么 |
| --- | --- | --- |
| `touch` | 垂臂 → 触额 → 保持 → 放下 | 接触的建立和解除 |
| `fold` | 垂臂 → 抱臂 | 换一种接触也能用 |
| `stride` | 站立 → 重心移到一只脚 → 另一只脚迈出 → 落地 | 换支撑脚 |
| `walk` | 向前走两步后站定：两只脚都落在起点前方至少 0.3 个腿长处 | 人能走出去，不是原地换脚 |

另加两段自选动作，至少一段用到手臂侧张或歪头。

- 不许：`motion.py` 里出现动作名或姿态名。
- 不许：为某段动作写专用的轨迹。

## 出图

`uv run python -m formless.motion NAME [--build B] [--yaw Y]` 输出到 `output/motion/`：

- `NAME.gif`：铅笔稿动画。
- `NAME.png`：等间隔抽 8 帧的合图。
- `NAME-views.gif`：同一段动作的五机位骨架动画。每一帧只算一次，五个机位读同一帧，经 [bridge](bridge.md) 换算后用 `views.py` 的画法画出。
- `NAME-frames.json`：逐帧关节坐标。

`--build` 换[人物比例](intent.md#人物比例)，`--yaw` 换[机位](intent.md#机位)。

## 连着走

- 必须：`walk` 至少四步。相邻两步之间，骨盆在行进方向上的速度不降到这段走路平均速度的三成以下：不许走一步停一下。起步前和站定后可以停。
- 必须：一只脚落地的同时或之前，重心已经开始移向它；另一只脚在它落地后 0.15 秒内离地。
- 必须：`Intent.view` 不是 0 的人朝自己的前方走。行进方向在地面上与人的朝向一致（差不超过 5°），画面上表现为 x 和深度 z 同时变化。`view=0` 时的结果与现在相同的规则一致：只沿画面 x 走。
- 必须：上面三条对四套人物比例都成立，`check` 仍返回空。脚不滑、迈步、重心三条原有规则不放宽。
