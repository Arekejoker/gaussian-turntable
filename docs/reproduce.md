# 从全身定妆图到 3DGS

[返回项目首页](../README.md) · [Agent 操作指南](../AGENTS.md) · [下载成品和素材](https://github.com/Arekejoker/gaussian-turntable/releases/tag/v1.1.0)

复现这个角色时，推荐从归档的 124 帧开始。它们固定了外观、姿态和各视角的遮挡关系，适合验证训练代码。想重新制作输入时，可以从第 1 节或第 2 节开始。

## 环境

| 任务 | 依赖 |
| --- | --- |
| 看成品 | 支持 WebGL 2 的桌面浏览器，开启硬件加速 |
| 下载与校验 | Git、已登录的 GitHub CLI、Python 3.12。也可直接从 Release 手动下载 |
| 打包 HTML | Python 标准库、Node.js、npm。项目通过 [package-lock.json](../package-lock.json) 锁定 Three.js 0.180.0、Spark 2.3.1 和 esbuild 0.25.12 |
| 重建及视频渲染 | Linux、NVIDIA CUDA、PyTorch、gsplat、支持 libx264 的 FFmpeg、[requirements.txt](../requirements.txt) |
| 重新分割 | rembg、ONNX Runtime 和 U²-Net 权重 |
| 重新生成图片与视频 | 单独运行的 ComfyUI 和本页列出的节点、权重 |
| 网页交互检查 | Playwright 和 Chromium，另见下方验证命令 |

制作环境为 Ubuntu 24.04、NVIDIA GB10、Python 3.12、PyTorch 2.13.0+cu130、gsplat 1.5.3、Node.js 24。训练和生成可以分开运行。98 个视角的全分辨率张量会同时占用显存，机器的可用内存和 CUDA 工具链都会影响能否复现。

### 获取仓库和成品

```bash
git clone https://github.com/Arekejoker/gaussian-turntable.git
cd gaussian-turntable
python3 tools/check.py
gh release download v1.1.0 -D release -p viewer.html -p model.ply -p orbit-124.zip -p turntable-9s.mp4
python3 tools/check.py --release
```

7 秒展示片、纯模型环绕片与 SHA256SUMS 随 Git 提供。`tools/check.py` 只用标准库，默认检查 Git 中的素材哈希、机位划分、工作流引用和视频。指定 `--release` 后还会检查四个额外附件，解码 HTML 里的模型并核对 PLY 哈希。若只训练，单独下载 `orbit-124.zip` 即可。

### 准备训练环境

以下命令在仓库根目录执行。先安装适合当前平台的 CUDA 版 PyTorch。本例使用 CUDA 13.0，安装源和架构要与目标机器匹配。gsplat 如需本地编译 CUDA 扩展，还要有匹配的 CUDA Toolkit、C++ 编译器和 Ninja。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -c "import torch, gsplat; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(), torch.version.cuda)"
ffmpeg -hide_banner -encoders | grep libx264
npm ci
```

制作机器使用 `TORCH_CUDA_ARCH_LIST=12.1`、`OMP_NUM_THREADS=6`、`OPENBLAS_NUM_THREADS=2`。其他 GPU 应按实际算力配置或让 PyTorch 自动检测。只重打包网页时跳过训练依赖，执行 `npm ci` 即可。

## 1. 生成定妆图

已附 [全身定妆图](../assets/portrait.png)。需要重做时，将 [姿势参考](../assets/pose.png) 和 [身份参考](../assets/identity.png) 一起送入 [Qwen 工作流](../workflows/portrait.api.json)。身份参考只在这一阶段使用。

本例的 [ComfyUI](https://github.com/Comfy-Org/ComfyUI/tree/989d93d0d968e704c589ce0146bb18c77f6b50cc) 提供 `TextEncodeQwenImage21` 和 `MiniMaxH3ImageToVideo` 等节点。[ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes/tree/eb356e6cd5dedac54bb84bc54b8da8f185fa8472) 提供 `ImagePadKJ`。两份 JSON 都是 API 格式，脚本负责上传输入图片、提交任务和下载输出。

### 权重清单

下表相对于 ComfyUI 的 `models/`。文件的精确字节数和 SHA-256 见 [models.json](../records/models.json)。归档帧训练不需要 Qwen 或 H3 权重。

| 环节 | 相对路径 |
| --- | --- |
| Qwen 主模型 | `diffusion_models/qwen_image_2.1_int8_convrot.safetensors` |
| Qwen 文本编码器 | `text_encoders/qwen3vl_8b_int8_convrot.safetensors` |
| Qwen VAE | `vae/qwen_image_2.1_vae_bf16.safetensors` |
| MiniMax H3 主模型 | `diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors` |
| H3 文本编码器 | `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| H3 VAE | `vae/minimax_h3_video_vae_fp16.safetensors` |
| H3 首尾帧 LoRA | `loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` |

U²-Net 使用 rembg 的 `u2net.onnx`，默认可放在 `~/.u2net/`。有全部权重时，可以按下例核对文件，其中 `COMFYUI_ROOT` 指向本机 ComfyUI 根目录。

```bash
python tools/check.py --models "$COMFYUI_ROOT/models" --u2net "$HOME/.u2net/u2net.onnx"
python tools/generate.py portrait --check
python tools/generate.py portrait
```

`--check` 只检查服务提供的节点类型。服务默认地址为 `http://127.0.0.1:8188`，可用 `--server` 指向自己的 ComfyUI。生成任务会把对应参考图上传到指定服务，请只使用有权接收这些素材的实例。

姿势参考通过 Lanczos 调整为 2048 × 4096，和身份参考一起传入节点 5。节点 6 使用种子 `741829`、`20` 步、CFG `3`、`er_sde`、`beta` 和去噪强度 `1`。输出保存为 `work/generated/portrait.png`。正负提示词完整保存在节点 5 的输入里。

检查帽顶、鞋跟、手指和围巾流苏都在画布内。确认眼睛睁开、表情自然、道具只有一个，背景保持中性灰。面部参考和姿势参考只用于制作这一张图。

## 2. 生成一圈全身视图

[H3 工作流](../workflows/orbit.api.json) 只加载一张全身图。默认读取仓库中的成品定妆图。若要使用第 1 节新生成的定妆图，在第二条命令后加 `--portrait work/generated/portrait.png`。

```bash
python tools/generate.py orbit --check
python tools/generate.py orbit
```

| 节点 | 关键设置 |
| --- | --- |
| 30 → 31 | Lanczos 缩至 832 × 1664。左右各补 32 像素，上补 46，下补 82，使用 `edge_pixel`。最终 896 × 1792 |
| 10 | 首帧和尾帧都接节点 31，长度 124 帧。提示词要求整个人物和圣诞球一起刚性转动，镜头、灯光和表情保持固定 |
| 6、11、12、13 | LoRA 强度 1.0，`res_multistep`，`simple`，8 步，噪声种子 123 |
| 16 → 19 | 从 VAE 解码器直接存 PNG，保持帧序，零起始编号 |
| 17 → 18 | 生成 24 fps MP4，供检查运动和整圈覆盖 |

输出 `work/generated/orbit-124.zip` 内含 `000000.png` 至 `000123.png`，`work/generated/orbit.mp4` 供预览。训练以 PNG 为准。若任务已提交而本地终端中断，可执行 `python tools/generate.py orbit --resume` 读取同一任务。也可用 `--collect PROMPT_ID` 从仍保留历史的服务取回结果。新任务可用 `--out` 指定另一目录。

**送入训练前先逐帧看一圈。** 检查正面、两侧和背面是否完整出现，眼睑和瞳孔是否随头部一起转动，手指与红球的接触位置是否稳定，支撑脚是否滑动。额外的眨眼、头部独立扭转、突然变焦和四肢形变会让同一个三维位置收到互相矛盾的颜色和轮廓。

## 3. 分割、挑选机位和标定相机

从发布包复现时，先将 `orbit-124.zip` 放在 `release/`。以下是分步命令，等价于在全新目录中运行 `python tools/reconstruct.py all` 的前两步。

```bash
python tools/reconstruct.py prepare
python tools/reconstruct.py calibrate
```

默认工作目录是 `work/reconstruction/`。`prepare` 核对输入哈希，再读取归档 PNG 和对应的 [遮罩](../assets/masks.zip)。`calibrate` 使用 [视角记录](../records/views.json) 和 [内参记录](../records/intrinsics.json) 重新构造相机、初始点云与场景文件。工作目录中的路径在本机生成，移动工程后应在新目录中重新准备。

要从 PNG 计算分割和标定，执行下列命令。后续每个阶段都要沿用同一个 `--work` 参数。

```bash
python tools/reconstruct.py prepare --recompute --work work/from-frames
python tools/reconstruct.py calibrate --work work/from-frames
```

1. [segment.py](../pipeline/segment.py) 用灰底亮度和色差取得主体，帽子和头发区域融合 U²-Net 结果，再做闭运算、连通域过滤、小孔填充和软边处理。
2. [angles.py](../pipeline/angles.py) 提取 63 个高度的水平轮廓。以第 `6、40、62、87、116` 帧作为正面、侧面、背面、另一侧、回到正面的时间锚点，拟合平滑的非匀速转角。所有帧号从零开始。
3. [hull.py](../pipeline/hull.py) 在缩小的遮罩上搜索等效焦距、俯仰与横向偏移。归档参数依次为 `9000 px、3°、−4 px`，即主点约为 `(444, 896)`。它们是合成相机拟合量。
4. [calibrate.py](../pipeline/calibrate.py) 把精确的第 0 帧作为正面，迭代比较轮廓重投影与遮罩，修正每帧的水平角。98 个训练机位的最大相邻角差约为 5.535°，包括跨越 360° 的间隔。
5. 以 48 个基础机位构造轮廓交集，保留有前景颜色支持的 581,011 个初始表面点。输出在 `turntable/scene/`。50 个补充机位单独写入 `turntable/extra.json`，8 个留出机位保存在 `turntable/scene/validation.json`。

## 4. 训练与精修

```bash
python tools/reconstruct.py train
python tools/reconstruct.py refine
```

训练过程共 **16,828 次参数更新**。表中轮次表示每个训练机位被访问的次数。

| 阶段 | 输入 | 更新次数 | 核心操作 |
| --- | --- | ---: | --- |
| 基础拟合 | 48 个机位 | 6,000 | `1792` 高度、`340000` 点上限，MCMC、前景重建误差、SSIM 和轮廓损失，优化相机位姿 |
| 全身配准 | 同一组 48 个机位 | 2,400 | 根据渲染和原图的光流修正局部对齐，限制位移为 18 px |
| 加密视角 | 48 + 50 个机位 | 3,332 | 每个机位访问 34 次，检查训练集与留出集互斥 |
| 联合精修 | 98 个机位 | 3,528 | 36 轮。根据多视角梯度拆分 125,000 个高斯点，交替使用对齐观测和原生像素，每个视角有 12 次原生观测 |
| 纹理精修 | 98 个机位 | 1,568 | 16 轮。再拆分 56,000 个点，固定拆分后的中心，优化球谐颜色、尺度、朝向和不透明度 |

[轨迹跟踪](../pipeline/refine/trajectories.py) 在相邻训练帧上检查双向运动，并用多视角重投影筛选轨迹。[局部对齐](../pipeline/refine/align.py) 在多个尺度估计双向偏移。[联合优化](../pipeline/refine/balanced.py) 同时考虑这些轨迹和直接来自图像的颜色。[纹理优化](../pipeline/refine/texture_pass.py) 降低不确定对应的权重，保留清晰区域的纹理。光流只在训练时使用。

基础训练可从 `turntable/base/latest.pt` 恢复。若中断，重新运行 `train`。只有达到目标步数且最终参数、数据集和采样记录齐全的配准阶段才会跳过。中途保存的配准参数未包含优化器状态，未完成的配准会从该阶段开头计算。`refine` 同样按阶段恢复。更换输入或训练配置时请指定新的工作目录。

## 5. 导出模型、网页和视频

```bash
python tools/reconstruct.py export
python tools/reconstruct.py video
```

[导出脚本](../pipeline/refine/export.py) 检查各视角的访问记录，按至少 65% 的视角支持和大于 0.04 的不透明度筛点。发布模型保留 465,247 个点，每点包括中心、尺度、四元数、不透明度和三阶球谐系数。查看器按深度排序并用同一相机姿态绘制，拖动期间保持绘图缓冲区尺寸。

产物位于 `work/reconstruction/export/`。

| 文件 | 内容 |
| --- | --- |
| `model.ply`、`jobs.json` | 二进制小端 3DGS 模型和匹配的初始相机 |
| `viewer.html` | 内嵌完整 PLY 和渲染代码的离线交互页 |
| `model-orbit.mp4`、`orbit.jpg` | 7 秒纯模型环绕和每隔 30° 取样的十二视图 |
| `verification.json`、`validation-views.png`、`video-checks.json` | 留出指标、检查图和视频验证结果 |

如果只调整网页，可沿用当前模型及其对应相机。命令中的反斜杠为 Bash 续行符。

```bash
python tools/export_html.py \
  --model work/reconstruction/export/model.ply \
  --view work/reconstruction/export/jobs.json \
  --output work/reconstruction/export/viewer.html \
  --title "圣诞肖像"
```

### 静态网站打包与验证

[在线展示](https://arekejoker.github.io/gaussian-turntable/) 使用与离线版相同的渲染器、视角和控制。只需下载发布版 `model.ply` 和 `viewer.html`，按下文安装 Playwright、Chromium 并执行 `npm ci`，无需 CUDA 训练环境。

```bash
python tools/build_site.py --out work/site
python tests/site.py work/site
```

构建时，Chromium 离线调用 Spark 的 PLY 解码器，提取两个高斯属性缓冲区和四个球谐颜色缓冲区。每个缓冲区单独用 gzip 压缩，文件名包含内容哈希。浏览器还原这些缓冲区后直接绘制 465,247 个高斯点。加载时播放粒子开场预览。

测试拦截静态文件请求，在同一浏览器里对比在线和离线页面的全身、正面及两侧面部截图，检查拖动、缩放、手机触控和断网提示。构建输出目录须为新目录。发布时将其内容连同 `.nojekyll` 放入 GitHub Pages 的 `gh-pages` 分支根目录。部署到自己的域名时，先在 [分享卡片信息](../viewer/site-head.html) 中修改网址。浏览器直接从磁盘打开时请用离线版。

## 6. 粒子成形与鼠标环绕

使用仓库里的 PLY 和网页就能制作展示片。只需下载 `model.ply`、`viewer.html`，相机记录在 `records/view.json`。脚本会校验 HTML 的内嵌 PLY 与磁盘模型一致，并核对相机位置和视场角。

在前文的 CUDA 环境中安装 Playwright。使用支持 libx264 和 libwebp_anim 的 FFmpeg。录制逐帧等待网页绘制完成，开启 WebGL 硬件加速能大幅节省时间。

```bash
python -m pip install playwright==1.61.0
python -m playwright install chromium
python tools/showcase.py
```

需要使用本机训练结果时，可改为以下命令。导出目录需同时包含 `model.ply`、`jobs.json` 和 `viewer.html`。

```bash
python tools/showcase.py --bundle work/reconstruction/export --out work/portrait-demo
```

可用 `BROWSER_PYTHON` 指定安装了 Playwright 的 Python，用 `CHROMIUM` 指定浏览器可执行文件。制作机器在 X11 下使用 `BROWSER_ARGS="--enable-gpu --ignore-gpu-blocklist --use-gl=angle --use-angle=gl --ozone-platform=x11"`。浏览器以离线模式载入文件。

1. [录制操作](../tools/capture.py) 以 640 × 800 的网页视口和 2.25 倍像素比截取 1440 × 1800 的画面。Playwright 在第 24、219 帧按下鼠标，在第 185、389 帧松开。两次拖动各完成半圈。页面通过指针事件显示箭头与按下反馈，每帧的实际角度写入 `angles.json`。
2. [渲染开场](../pipeline/refine/particles.py) 从同一份 PLY 读取高斯中心、尺度、旋转、不透明度和球谐颜色，随机种子固定为 9281。每个点沿三维轨迹回到模型坐标。多次采样形成短拖尾，蓝金色光点聚成轮廓，红围巾和面部先显现，随后恢复全身。相机回到网页正面视角，开场末帧与网页首帧的 RGB 逐像素相同。
3. [合成展示片](../tools/showcase.py) 保留完整的 120 帧开场。7 秒版从 420 帧拖动记录中均匀取 300 帧，保留首尾。9 秒版使用全部 420 帧。两版均检查转角递增、经过背面、累计旋转 360°，再用 FFprobe 核对格式并用 FFmpeg 完整解码。

默认结果保存在 `work/showcase/`，包括 `turntable.mp4`、`turntable-9s.mp4`、首页动图 `turntable.webp` 和 [验收记录](../records/showcase.json)。`frames/` 与 `intro/` 是制作时的无损中间帧，播放成品无需这些目录。

## 验证成品

[八个留出视图](../records/validation.json) 使用第 18、28、35、45、68、81、94、106 帧。留出 RGB 未参与优化。全序列的轮廓用于估算角度，因此这些数据衡量同一合成环绕里的视角一致性。

![留出机位渲染，按行依次对应八帧](validation.png)

- 轮廓 IoU 以透明度 0.5 为阈值，计算预测与目标前景的交集面积除以并集面积，八帧平均为 **0.9676**。
- 内部颜色误差先对遮罩大于 0.8 的前景做 9 × 9 腐蚀，再求每像素 RGB 绝对差的均值，最终平均 **5.28 / 255**。
- [局部测量](../pipeline/refine/validate.py) 在五张可见眼睛的图上取 39 × 27 小窗，眼部平均误差为 **14.03 / 255**。六帧手和红球区域的平均误差为 **10.26 / 255**。点位仅用于评估，训练没有单独的头部序列。
- 训练过程涉及 GPU 并行计算和随机采样。重训时比较轮廓、局部误差及连续旋转观感，发布文件本身则可以做逐字节校验。

### 浏览器回归

```bash
python -m pip install playwright==1.61.0
python -m playwright install chromium
python tests/browser.py
```

默认测试 `release/` 下的 HTML 和 PLY。测试本机重建结果时执行 `python tests/browser.py work/reconstruction/export`。如需指定 Chromium 可执行文件，设置 `CHROMIUM` 环境变量。脚本支持通过 `BROWSER_ARGS` 设置额外启动参数。制作机器使用 `--use-gl=angle --use-angle=gl --ozone-platform=x11`。

脚本在断网浏览器中切换正面、近景、55°、305°、背面和复位状态，测试滚轮、鼠标拖动、自动旋转及自由俯仰开关。在 `work/browser/` 写入截图和 `browser.json`。查看 [发布时的检查记录](../records/browser.json) 可核对两次回到 55° 的截图以及拖动时的缓冲区尺寸。尺寸一致只说明网页保持了渲染分辨率，实际清晰度仍受素材和几何一致性影响。

### 视频检查

两条粒子展示片均为 1440 × 1800、60 fps，分别是 420 帧和 540 帧。[合成脚本](../tools/showcase.py) 在编码后验证视频参数，并检查浏览器的角度记录和两段画面的衔接。纯模型环绕片可按下例复核。

```bash
ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames,duration -of csv=p=0 release/model-orbit.mp4
```

应得到 `h264,1080,1920,60/1,7.000000,420`。[渲染记录](../records/video.json) 包含相邻帧平均差、跨接缝差和四边最小留白。渲染时额外生成 360° 的检查帧，与首帧逐像素比较后丢弃，避免首尾停顿。

## 换角色

代码中的灰底阈值、帽顶区域、时间锚点、相机搜索范围和局部评估点都与本例相关。建议保留同样的分辨率、场景光线、正向转动顺序和单人构图，然后按顺序调整。

1. 替换定妆图并改写 [H3 节点 10 的提示词](../workflows/orbit.api.json)，让动作、衣服、手持物与新图一致。使用 `python tools/generate.py orbit --portrait 新定妆图.png --out work/new-input`。
2. 逐帧确定正面、侧面、背面、另一侧和返回正面的五个帧号。第 0 帧应当能作为精确正面。用真实帧号替换下面五个变量。

```bash
python tools/reconstruct.py prepare --work work/new \
  --orbit work/new-input/orbit-124.zip --recompute \
  --marks "$FRONT" "$SIDE" "$BACK" "$OTHER_SIDE" "$END"
python tools/reconstruct.py calibrate --work work/new
```

3. 检查 `work/new/masks/` 中帽顶、手指、鞋跟和衣物边缘。根据实际构图调整 [分割区域](../pipeline/segment.py)，核对 `work/new/turntable/scene/report.json` 和机位覆盖。
4. 当前训练配方按 48 个基础机位、50 个补充机位和 8 个留出机位做一致性检查。新视频的取样数量若有变化，先核对角度选择、留出集与间隔，再同步修改 [编排脚本](../tools/reconstruct.py)、[初始化检查](../pipeline/hull.py)、[训练集检查](../pipeline/refine/shared.py)、[采样检查](../pipeline/refine/seed.py) 和 [评估排版](../pipeline/refine/validate.py)。密集配准的步数应为训练机位数的整数倍。
5. 按 `train → refine → export → video` 的顺序执行，每条命令都加 `--work work/new`。对非归档序列，脚本关闭本例专用的眼睛、嘴唇和手部局部指标。新角色如需局部量化，应重新标注留出帧。
