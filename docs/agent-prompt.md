# 可复制的 Agent 提示词

这段提示词以公开仓库和归档 PNG 为起点。复现训练需要可用的 NVIDIA CUDA GPU。仅需浏览成品时，直接打开[在线展示](https://arekejoker.github.io/gaussian-turntable/)。

```text
请复现 Arekejoker/gaussian-turntable 的圣诞肖像。目标是一个支持任意水平角度旋转的静态 3DGS 人物，一份离线交互网页、带粒子开场和鼠标环绕的 7 秒与 9 秒展示片，以及单独的纯模型环绕片。

若本地没有项目，执行 git clone https://github.com/Arekejoker/gaussian-turntable.git。读取仓库的 README.md、AGENTS.md、docs/reproduce.md。使用 main 分支的代码和 v1.1.0 发布的素材。全程在本机处理，不更改 GitHub 可见性，不上传素材到第三方。

在仓库根目录运行 python3 tools/check.py。缺少 release/orbit-124.zip 时执行 gh release download v1.1.0 -p orbit-124.zip -D release。核对 release/SHA256SUMS 中对应的哈希。使用归档中的 124 张 896 × 1792 全身 PNG 作为唯一的 RGB 数据源。直接使用 assets/masks.zip 和 records/views.json、records/intrinsics.json。无需调用生成模型，也不要另生成头部序列。

按文档准备 Python 3.12、CUDA 版 PyTorch、gsplat、requirements.txt、Node.js 和带 libx264 的 FFmpeg。确认 GPU 可用并执行 npm ci。选择新的工作目录 work/portrait，在仓库根目录逐条运行以下命令。

python3 tools/reconstruct.py prepare --work work/portrait
python3 tools/reconstruct.py calibrate --work work/portrait
python3 tools/reconstruct.py train --work work/portrait
python3 tools/reconstruct.py refine --work work/portrait
python3 tools/reconstruct.py export --work work/portrait
python3 tools/reconstruct.py video --work work/portrait

标定后核对 48 个基础机位、50 个补充机位和 8 个留出机位。确认三个集合互斥。基础训练 6000 步，配准 2400 步，密集配准 3332 步，联合精修 36 轮，纹理精修 16 轮。训练遇到资源限制时保留已有检查点，按阶段恢复，报告阻塞所在环节。

检查 work/portrait/export/ 中的 model.ply、jobs.json、viewer.html、model-orbit.mp4、verification.json、validation-views.png 和 video-checks.json。安装 Playwright 及 Chromium 后执行 python3 tests/browser.py work/portrait/export。确认断网可打开、嵌入模型与 PLY 一致、鼠标拖动期间分辨率稳定、滚轮缩放和复位正常。检查 0°、55°、305° 的面部和 180° 的背面，连续旋转一圈观察手、红球和鞋跟。纯模型环绕片需为 1080 × 1920、60 fps、420 帧，无重复尾帧。

执行 python3 tools/showcase.py --bundle work/portrait/export --out work/portrait-demo。读取同一份 PLY，用每个三维高斯点生成一颗粒子。保留整段 120 帧的蓝金色粒子开场，接入两次真实网页拖动和指针按下反馈。核对 showcase.json 的 matched_handoff 为 true，两个视频的 sweep_degrees 都等于 360。主展示片用 work/portrait-demo/turntable.mp4（7 秒，420 帧），同时交付 turntable-9s.mp4（原速，540 帧），两条都是 1440 × 1800、60 fps。首页动图使用同目录的 turntable.webp。

将本机重训的点数、留出集 IoU、眼部误差和发布记录分开报告。允许 GPU 数值差异。提供可打开文件路径及 SHA-256，并明确说明你实际验证的内容。
```

## 可选替换段落

若目标是用定妆图重新生成素材，可将上面使用归档 PNG 的一段替换为以下指令。

```text
使用已授权的本地 ComfyUI。先运行 python3 tools/generate.py orbit --check，确认 H3 节点及权重。运行 python3 tools/generate.py orbit，以 assets/portrait.png 为输入生成整圈全身序列。检查 work/generated/orbit.mp4 和 orbit-124.zip，确认闭环、姿势和眼睛保持稳定，记录五个关键方向对应的零起始帧号。将 prepare 命令改为使用 --orbit work/generated/orbit-124.zip --recompute --marks 及实际五个帧号。在开始训练前按 docs/reproduce.md 的换角色一节检查遮罩与取样数量，确保机位与当前序列匹配。未经重新标注，不对新帧套用原来的眼部坐标。
```
