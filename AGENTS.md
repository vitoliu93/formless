# Formless 开发入口

先读 [研发路线](docs/roadmap.md)，再查 [需求与进度](docs/requirements.md) 和 [运行说明](README.md)。改姿态接口前读 [意图合同](docs/intent.md)。

人物只在三维空间中摆一次。机位与画风读取姿态，不反向修改关节。全仓库只有一套骨架，坐标、单位、左右和细节层的推法见[骨架约定](docs/skeleton.md)。

Python 用 uv。在仓库根目录运行 `uv run pytest -q`。涉及画面或动作时，重画相关样例并检查图片或视频。更新对应需求编号的状态与证据。不要用单个样稿、测试通过或真人比例接近替代阶段验收。
