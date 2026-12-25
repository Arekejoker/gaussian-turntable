# Gaussian Turntable · 圣诞肖像

[直接打开 360° 在线展示](https://arekejoker.github.io/gaussian-turntable/) · 鼠标或手指拖动旋转，滚轮或双指缩放。

[**下载 7 秒展示片**](https://github.com/Arekejoker/gaussian-turntable/releases/download/v1.1.0/turntable.mp4) · [9 秒原速版](https://github.com/Arekejoker/gaussian-turntable/releases/download/v1.1.0/turntable-9s.mp4) · [离线交互页](https://github.com/Arekejoker/gaussian-turntable/releases/download/v1.1.0/viewer.html)

前 2 秒，465,247 个发光粒子汇聚成圣诞肖像。画面接入实际网页后，鼠标拖动人物完成 360° 环绕。想自己控制视角，可以下载 `viewer.html`，用开启硬件加速的桌面浏览器打开。左右拖动旋转，滚轮缩放，点「面部」看近景，点「复位」返回正面。

| 附件 | 用途 |
| --- | --- |
| `turntable.mp4` · 18.3 MiB | 2 秒粒子成形与 5 秒鼠标环绕，1440 × 1800，60 fps |
| `turntable-9s.mp4` · 19.0 MiB | 同一段开场与 7 秒原速网页操作，1440 × 1800，60 fps |
| `model-orbit.mp4` · 3.2 MiB | 纯模型匀速环绕，1080 × 1920，60 fps，7 秒 |
| `viewer.html` · 142.5 MiB | 单文件离线 3DGS 交互页，内嵌模型和渲染器 |
| `model.ply` · 104.7 MiB | 原始三维高斯模型，465,247 个点，三阶球谐 |
| `orbit-124.zip` · 179.2 MiB | 124 张 896 × 1792 全身 PNG，供重新训练 |
| `SHA256SUMS` | 六个文件的 SHA-256，全部下载后可执行 `sha256sum -c SHA256SUMS` |

角色保持固定姿势，推荐沿水平轨道观看。粒子开场由模型的三维坐标生成，仅用于展示视频。训练使用 98 个机位，另有 8 个留出视角用于检查。

[项目首页](https://github.com/Arekejoker/gaussian-turntable/tree/v1.1.0) · [训练与展示片制作教程](https://github.com/Arekejoker/gaussian-turntable/blob/v1.1.0/docs/reproduce.md) · [交给 Agent 执行](https://github.com/Arekejoker/gaussian-turntable/blob/v1.1.0/docs/agent-prompt.md)
