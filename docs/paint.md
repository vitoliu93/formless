# 颜料合同

同一组笔迹，换颜色、换干湿，得到不同的画面。笔迹的路径、压力、时间不变。铅笔稿的 `Recording` 和 `mypaint.render` 不改，结果逐字节不变。

## 数据

```python
# src/formless/paint.py
@dataclass(frozen=True)
class Coat:
    strokes: tuple[Stroke, ...]
    ink: str            # "#rrggbb"
    diameter: float
    wet: float = 0.0    # 0 干，1 最湿
    cover: float = 1.0  # 0 到 1，颜料的遮盖力

@dataclass(frozen=True)
class Painting:
    size: tuple[int, int]
    coats: tuple[Coat, ...]   # 按先后画
    paper: str = "#faf8f2"
    seed: int = 0
```

`paint(painting) -> Image`（RGB）。`Painting.save(path)`、`Painting.load(path)` 存取 JSON。

## 必须做到

- 同样的 `Painting` 给出逐字节相同的图。`save` 后 `load` 再画，图逐字节相同。
- 覆盖：干的、`cover=1` 的一笔压在另一种颜色上，交叠处中心的颜色与上面那笔单独画在纸上时的颜色相差不超过 8（每通道，0–255）。`cover` 越小，下面的颜色透出越多，单调。
- 混色：湿的一笔压在另一种颜色上，交叠处的颜色落在两种颜色之间；`wet` 越大越靠近中间，单调。黄压蓝要出绿，不出灰：混色按颜料的减色方式算，不按 RGB 平均。
- 带色：湿的一笔穿过另一种颜色之后，离开交叠处的一段仍带着被穿过的颜色，随距离变淡。干的一笔不带色。
- 边缘：干笔的边缘比湿笔硬。同一条笔迹，垂直于走向量颜色从 10% 变到 90% 的宽度，`wet=1` 时至少是 `wet=0` 时的 1.5 倍。
- 压力和速度仍然起作用：压力大处更宽或更浓，与铅笔稿的规律一致。
- 不许：对整幅图做统一模糊来充当湿。

## 出图

`uv run python -m formless.paint_study [--out DIR]`，输出到 `output/paint/`：

- `swatch.png`：同一组交叉笔迹，按干湿（三档）× 颜色对（至少三对，含黄蓝、红蓝）排成表。
- `figure.png`：取一个现有姿态的铅笔稿笔迹，分别用干、湿两种方式上两种颜色，并排。
- `swatch.json`：这张表用到的 `Painting`，回放后与图一致。
