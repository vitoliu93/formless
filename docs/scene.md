# 场景与光色合同

人物、地面和背景共用一组光色。换一组光色，三者一起变。这里只做场景一侧：光色的数据，和用颜料画出来的背景与地面。人物受光在[体积与光照](volume.md)里做，接到一起是以后的事。

## 光色

```python
# src/formless/scene.py
@dataclass(frozen=True)
class Light:
    sun: tuple[float, float, float]  # 指向光源的单位向量，x 右、y 上、z 朝观察者
    sun_ink: str  # 直射光的颜色
    sky_ink: str  # 天空和环境光的颜色
    ground_ink: str  # 地面的颜色
    haze: float  # 0 清晰，1 全是散射光（阴天）
```

`LIGHTS` 至少有三组：`backlit`（逆光：太阳在人物后方偏上，`sun` 的 z 为负）、`overcast`（阴天：`haze` 不低于 0.8）、`side`（侧光：太阳在画面一侧）。`LABELS` 给中文名。

## 背景与地面

`scene.backdrop(light, size=(2000, 2920), horizon=..., seed=0) -> Painting`，用 [paint.py](paint.md) 的 `Coat` 和笔迹画出天空和地面。地平线的缺省高度与人物的地面线（成图里 y = 2 × 1319）相配：地面线必须落在地面那一块里。

- 必须：背景由笔迹画成，能 `save`、`load` 后回放出逐字节相同的图。不许直接填渐变图。
- 必须：天空的颜色取自 `sky_ink` 和 `sun_ink`，地面取自 `ground_ink`。换一个 `Light`，背景的平均颜色随之变。
- 必须：逆光时，天空在太阳所在的一侧和高度附近最亮，离太阳越远越暗。阴天时天空亮度均匀：整片天空亮度的最大与最小之差不超过逆光时的三分之一。
- 必须：`scene.shadow_ink(light)` 给出地面投影的颜色：比 `ground_ink` 暗，色相偏向 `sky_ink`。`haze` 越大，投影与地面的明度差越小，单调。
- 必须：留出人物的位置。画面中部竖直的一条（宽度可调）笔迹更淡、更少，不与人物争。
- 必须：同样的输入给出同样的结果。

## 出图

`uv run python -m formless.scene_study [--out DIR]`，输出到 `output/scene/`：每组光色一张背景，另加一张三组并排的对照图，每张图旁边标出这组光的方向和四种颜色的色块。
