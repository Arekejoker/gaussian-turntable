# Gaussian Turntable · 圣诞肖像

**想直接看效果，下载 viewer.html 即可。** 用开启硬件加速的桌面浏览器打开，左右拖动旋转，滚轮缩放。点「面部」切换近景，点「背面」或「复位」快速定位。支持断网使用。

| 附件 | 用途 |
| --- | --- |
| `viewer.html` · 142.5 MiB | 单文件离线 3DGS 交互页，内嵌模型和渲染器 |
| `model.ply` · 104.7 MiB | 原始三维高斯模型，465,247 个点，三阶球谐 |
| `orbit-124.zip` · 179.2 MiB | 124 张 896 × 1792 全身 PNG，供重新训练 |
| `turntable.mp4` · 3.2 MiB | 模型环绕展示，1080 × 1920，60 fps，7 秒 |
| `SHA256SUMS` | 四个文件的 SHA-256，全部下载后可执行 `sha256sum -c SHA256SUMS` |

角色保持固定姿势，推荐沿水平轨道观看。训练使用 98 个机位，另有 8 个留出视角用于检查。代码、全身定妆图、遮罩、相机参数、工作流和验证记录均已随源码提供。

[项目首页](https://github.com/Arekejoker/gaussian-turntable/tree/v1.0.0) · [从素材训练](https://github.com/Arekejoker/gaussian-turntable/blob/v1.0.0/docs/reproduce.md) · [交给 Agent 执行](https://github.com/Arekejoker/gaussian-turntable/blob/v1.0.0/docs/agent-prompt.md) · [全部附件](https://github.com/Arekejoker/gaussian-turntable/releases/tag/v1.0.0)
