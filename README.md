# Gaussian Turntable · 圣诞肖像

[![圣诞肖像，点击进入在线 3D 展示](docs/github-social-preview.png)](https://arekejoker.github.io/gaussian-turntable/)

**[直接打开 360° 交互展示 ↗](https://arekejoker.github.io/gaussian-turntable/)**　用鼠标或手指拖动旋转，滚轮或双指缩放。点击「面部」查看细节。

从一张全身定妆图出发，用 MiniMax H3 生成一圈固定姿态的全身视图，再用 98 个机位训练出一个 **465,247 个高斯点的 3DGS 模型**。下载一个 HTML，就能离线拖动人物、放大面部、转到背面看围巾的流苏。

[下载离线交互页](https://github.com/Arekejoker/gaussian-turntable/releases/download/v1.1.0/viewer.html) · [下载原始 PLY](https://github.com/Arekejoker/gaussian-turntable/releases/download/v1.1.0/model.ply) · [完整复现教程](docs/reproduce.md) · [给 Agent 的操作指南](AGENTS.md)

[![蓝金色粒子汇聚成圣诞肖像，随后鼠标拖动人物旋转一周，点击下载 7 秒高清 MP4](docs/turntable.webp)](https://github.com/Arekejoker/gaussian-turntable/releases/download/v1.1.0/turntable.mp4)

**前 2 秒**，465,247 个发光粒子聚成圣诞肖像。接着镜头回到网页，鼠标分两次拖动人物，经过背面再回到正面。

[7 秒展示片](https://github.com/Arekejoker/gaussian-turntable/releases/download/v1.1.0/turntable.mp4) · [9 秒原速版](https://github.com/Arekejoker/gaussian-turntable/releases/download/v1.1.0/turntable-9s.mp4) · [纯模型环绕](https://github.com/Arekejoker/gaussian-turntable/releases/download/v1.1.0/model-orbit.mp4) · [十二个角度](docs/orbit.jpg)

## 选择要下载的文件

[v1.1.0 全部附件](https://github.com/Arekejoker/gaussian-turntable/releases/tag/v1.1.0) 可直接下载。

| 想做什么 | 下载 | 使用方式 |
| --- | --- | --- |
| 直接旋转人物 | [viewer.html](https://github.com/Arekejoker/gaussian-turntable/releases/download/v1.1.0/viewer.html) · 142.5 MiB | 保存到电脑，使用支持 WebGL 2 的桌面浏览器打开。模型、代码、样式都在文件里 |
| 在其他渲染器里使用 | [model.ply](https://github.com/Arekejoker/gaussian-turntable/releases/download/v1.1.0/model.ply) · 104.7 MiB | 用支持 3D Gaussian Splatting 和三阶球谐的查看器导入。初始相机见 [view.json](records/view.json) |
| 自己训练 | [orbit-124.zip](https://github.com/Arekejoker/gaussian-turntable/releases/download/v1.1.0/orbit-124.zip) · 179.2 MiB | 放入 `release/`，保持 ZIP 原状。124 张无损 RGB PNG，配套 [前景遮罩](assets/masks.zip) 和 [机位参数](records/views.json) 已随 Git 提供 |
| 看粒子成形和网页操作 | [turntable.mp4](https://github.com/Arekejoker/gaussian-turntable/releases/download/v1.1.0/turntable.mp4) · 7 秒 | 2 秒粒子开场与 5 秒鼠标环绕，1440 × 1800，60 fps |
| 看原速操作 | [turntable-9s.mp4](https://github.com/Arekejoker/gaussian-turntable/releases/download/v1.1.0/turntable-9s.mp4) · 9 秒 | 相同开场，保留网页录制的全部 420 帧 |
| 只看人物 | [model-orbit.mp4](release/model-orbit.mp4) · 7 秒 | 匀速相机环绕模型，1080 × 1920，60 fps，无界面 |
| 校验下载 | [SHA256SUMS](release/SHA256SUMS) | 在存放六个文件和校验表的目录中执行 `sha256sum -c SHA256SUMS` |

### 在浏览器里看细节

**左右拖动**旋转，**滚轮**缩放。点「面部」看眼睛、发丝和帽沿，点「全身」返回。按 ← 或 → 每次转 1°，按住 Shift 每次转 15°。「自动旋转」会持续环绕，拖动画面可接管视角。「背面」直达 180°，「复位」回到正面全身。

默认锁定环绕高度。「自由视角」允许上下俯仰。素材来自一圈接近水平的视角，建议沿这一圈观看。帽顶、鞋底和被手遮住的区域缺少直接观测，大幅俯仰或极近距离放大时可能出现空隙。角色保持固定姿态，没有骨骼动画。

| 左侧斜视 · 305° | 正面 · 0° | 右侧斜视 · 55° |
| --- | --- | --- |
| ![305 度浏览器实拍](docs/browser-305.png) | ![正面浏览器实拍](docs/browser-000.png) | ![55 度浏览器实拍](docs/browser-055.png) |

## 一张图怎么变成可以旋转的模型

**3DGS** 是 3D Gaussian Splatting 的缩写。可以把它想成空间中许多带颜色的半透明小椭球。训练时，渲染器把这些椭球投影到不同相机的画面，与输入照片逐像素比较，调整位置、大小、朝向、不透明度和随视角变化的颜色。拖动网页时，浏览器会用新的相机位置重新投影、排序和合成这些椭球。

这张定妆图只记录了一个方向。侧面和背面的外观由视频模型推断，因此成品适合角色展示，不能作为真人扫描或精确尺寸测量的依据。

| 环节 | 本例的做法 | 可复用的文件 |
| --- | --- | --- |
| 1 · 定妆 | Qwen Image 2.1 结合姿势与面部参考，得到 2048 × 4096 全身图 | [工作流](workflows/portrait.api.json) · [定妆图](assets/portrait.png) |
| 2 · 环绕 | 同一张全身图同时约束 H3 的首尾帧，固定表情、四肢和道具，输出 124 帧 | [工作流与完整提示词](workflows/orbit.api.json) · [生成脚本](tools/generate.py) |
| 3 · 标定 | 分割前景，通过轮廓变化估计非匀速的旋转角度，用多视角轮廓交集得到初始点云 | [轮廓](pipeline/segment.py) · [角度](pipeline/angles.py) · [相机](pipeline/calibrate.py) · [点云](pipeline/hull.py) |
| 4 · 训练 | 先用 48 个基础机位拟合主体，再加入 50 个补充机位。全身跟踪、局部对齐和纹理优化共用同一套三维参数 | [主训练](pipeline/train.py) · [配准](pipeline/polish.py) · [精修](pipeline/refine/) |
| 5 · 交付 | 导出单个静态 PLY。用 Three.js 和 Spark 打包交互页，用 gsplat 离线渲染视频 | [模型与视频导出](pipeline/refine/export.py) · [网页打包](tools/export_html.py) · [浏览器源码](viewer/viewer.js) |
| 6 · 展示 | 每个高斯点对应一颗粒子，沿三维螺旋轨迹成形，再衔接实际网页拖动 | [粒子开场](pipeline/refine/particles.py) · [网页录制](tools/capture.py) · [合成与校验](tools/showcase.py) |

### 124 帧、98 个机位和 420 帧分别指什么

H3 提供 **124 张全身图**。首尾附近的多个画面很相似，且角色旋转的速度并不恒定。标定时按角度覆盖来取样，选出 **48 + 50 = 98** 个训练机位。另取 **8** 帧做留出检查，剩余 **18** 帧不参与高斯拟合。网页可停在任意角度。

**7 秒展示片**共有 420 帧，前 120 帧为粒子开场，后 300 帧从整圈网页操作中等间隔取样。**9 秒原速版**有 120 帧开场和 420 帧网页操作。

**纯模型环绕片**另设一条匀速相机轨迹，以每帧 `360° / 420` 的角度增量拍摄成品。下图每隔 30° 取一个视角。

![从成品 PLY 渲染，按行依次为零度到三百三十度](docs/orbit.jpg)

## 复现入口

以下命令在仓库根目录执行。示例使用已登录的 GitHub CLI，也可从 [Release](https://github.com/Arekejoker/gaussian-turntable/releases/tag/v1.1.0) 手动下载所需文件到 `release/`。

### 只修改网页

有 Python 3.12 和 Node.js 即可。把 [查看器模板](viewer/index.html) 或 [交互逻辑](viewer/viewer.js) 改好后运行以下命令。

```bash
gh release download v1.1.0 -p model.ply -D release
npm ci
python3 tools/export_html.py --output work/viewer.html
```

直接打开 `work/viewer.html`。打包会核对 PLY 点数和相机记录，整个过程无需训练环境。

要构建同款在线展示，见[静态网站打包与验证](docs/reproduce.md#静态网站打包与验证)。在线版让 Spark 提前解码 PLY，浏览器载入约 31.3 MB 的模型数据，保留全部高斯点和三阶球谐颜色。

### 从现成素材训练

先按 [环境说明](docs/reproduce.md#环境) 安装 CUDA 版 PyTorch、gsplat 和 FFmpeg。若已有准备好的环境，执行以下命令即可完成从 PNG 到 PLY、网页和视频的流程。

```bash
gh release download v1.1.0 -p orbit-124.zip -D release
npm ci
python3 tools/reconstruct.py all
```

默认读取已保存的遮罩和机位结果，产物在 `work/reconstruction/export/`。需要从头计算遮罩与相机时，使用单独的工作目录。

```bash
python3 tools/reconstruct.py all --recompute --work work/from-frames
```

### 制作带粒子开场的展示片

使用现成的 `release/viewer.html` 和 `release/model.ply` 即可。准备好 CUDA 版 PyTorch、gsplat、FFmpeg 和 Playwright 后执行以下命令。

```bash
python3 tools/showcase.py
```

输出在 `work/showcase/`，包含 7 秒版、9 秒版和首页动图。使用自己训练的模型时执行 `python3 tools/showcase.py --bundle work/reconstruction/export`。详见 [粒子开场与录制教程](docs/reproduce.md#6-粒子成形与鼠标环绕)。

### 从定妆图重新生成环绕

在本地 ComfyUI 中准备 [权重清单](records/models.json) 里的 H3 模型和所需节点，再运行以下命令。

```bash
python3 tools/generate.py orbit --check
python3 tools/generate.py orbit
```

默认输入是 [portrait.png](assets/portrait.png)。输出为 `work/generated/orbit-124.zip` 和预览 MP4。训练读取解码器直接保存的 PNG。重新生成的帧可能改变角度和遮挡，请先检查整圈画面，再按 [新素材的标定方法](docs/reproduce.md#换角色) 处理。

## 成品验证

| 检查项 | 本次成品记录 |
| --- | --- |
| [留出帧渲染](records/validation.json) | 8 个机位的前景轮廓平均 IoU 为 **0.9676**。前景内部平均 RGB 绝对误差为 **5.28 / 255** |
| [面部观察](pipeline/refine/validate.py) | 5 帧可见眼部区域的平均误差为 **14.03 / 255**。侧面眼睛比正面柔和，轮廓指标无法单独代表五官清晰度 |
| [离线交互](records/browser.json) | Chromium 断网打开 HTML，检查模型一致性、鼠标拖动和滚轮、面部、背面、复位、自动旋转和自由视角。拖动期间绘图缓冲区尺寸保持不变 |
| [粒子展示片](records/showcase.json) | 开场末帧与网页首帧逐像素相同。7 秒和 9 秒版从正面出发，经过 180° 并完成 360°。逐帧解码检查两版成片 |
| [纯模型环绕](records/video.json) | 验证 420 帧均可解码，渲染时另检查 360° 与 0° 的接缝，成片省去重复尾帧 |

留出帧的 RGB 没有参与高斯训练。轮廓参与了整圈转速估计，检查反映对同一条合成序列的拟合程度。完整指标口径和复验命令见 [复现教程](docs/reproduce.md#验证成品)。

## 仓库导航

- [AGENTS.md](AGENTS.md) 按任务列出入口、输入输出和验收标准。[可复制的 Agent 提示词](docs/agent-prompt.md) 可直接交给能操作终端的助手。
- [assets/](assets/) 存放两张定妆参考、全身定妆图和遮罩。[workflows/](workflows/) 包含可提交给 ComfyUI 的 API 图。
- [pipeline/](pipeline/) 实现标定、训练与导出。[tools/](tools/) 提供各阶段命令。[tests/](tests/) 用于浏览器复验。
- [records/](records/) 保存成品相机、素材和权重摘要以及实测数据。[release/](release/) 包含演示视频、说明与下载校验表。

## 使用说明

本仓库公开展示项目和复现步骤，未附带上游生成模型权重。项目代码、人物素材、训练帧、视频和 3DGS 模型未另行授予开源或商用许可。涉及再分发或商用时，请先确认相应权利和上游使用条款。

查看器使用 Three.js、Spark 和 fflate，相关许可见 [viewer/](viewer/)。在线和离线网页均保留对应声明。
