# Gaussian Turntable · Agent 操作指南

这是一套固定姿态、单人、整圈全身 3D Gaussian Splatting 工程。先读 [README](README.md) 和 [复现教程](docs/reproduce.md)，根据用户目标选择最短执行路径。所有命令从仓库根目录执行。文件分为 Git 中的工程和 [Release](https://github.com/Arekejoker/gaussian-turntable/releases/tag/v1.1.0) 中的大附件。

## 按目标操作

| 用户目标 | 输入 | 动作与验收 |
| --- | --- | --- |
| 浏览模型 | [在线展示](https://arekejoker.github.io/gaussian-turntable/) 或 `viewer.html` | 直接访问或下载离线文件。确认显示 465,247 个点，可旋转、缩放、复位 |
| 获取模型 | `model.ply` | 下载二进制 PLY，核对 [SHA256SUMS](release/SHA256SUMS)。渲染时使用 [相机记录](records/view.json) |
| 修改网页 | `model.ply`、`records/view.json` | 修改 [模板](viewer/index.html) 和 [交互逻辑](viewer/viewer.js)，执行 `npm ci` 和 `python3 tools/export_html.py --output work/viewer.html`。新页面应内嵌同一个模型 |
| 重建模型 | `orbit-124.zip`、Git 中的遮罩和机位 | 准备 CUDA 与 Node 环境后，执行 `python3 tools/reconstruct.py all`。交付 `work/reconstruction/export/` 中的产物 |
| 从原帧估计相机 | 归档 PNG 和 U²-Net | 执行 `python3 tools/reconstruct.py all --recompute --work work/from-frames`，检查视角分配及初始点云 |
| 制作展示片 | `viewer.html`、`model.ply`、匹配的相机记录 | 执行 `python3 tools/showcase.py`。重训后加 `--bundle work/reconstruction/export`。主展示片用 `work/showcase/turntable.mp4`，动图用同目录下的 `turntable.webp` |
| 生成输入 | 全身定妆图或两张参考图 | 阅读 [工作流](workflows/)，用 [生成脚本](tools/generate.py) 提交指定阶段。定妆用 Qwen，整圈全身用 H3 |
| 换角色 | 新的全身图和对应提示词 | 按 [换角色说明](docs/reproduce.md#换角色) 重做分割和标定，复核局部检查区域 |

## 下载与打开

仅需浏览时，提供[在线展示](https://arekejoker.github.io/gaussian-turntable/)。需要离线使用时下载 HTML。

```bash
gh release download v1.1.0 --repo Arekejoker/gaussian-turntable -p viewer.html -D release
(cd release && grep '  viewer.html$' SHA256SUMS | sha256sum -c -)
```

若文件已存在，先检查哈希。遇到 GitHub 404 时检查标签和文件名。调用 ComfyUI 时使用用户授权的实例。仅在用户明确要求时发布产物。

## 工程约定

- `assets/`、`records/`、`workflows/` 和 `release/` 保存可复验的输入与产物。新计算写到 `work/` 下的独立目录。保存结果时附带匹配的 `jobs.json`。
- 训练只使用一个固定姿态的全身序列。身份参考只接入 Qwen。H3 的首尾帧共享同一个输入，重建使用节点 19 输出的 PNG。
- 发布素材的帧号从零开始。48 个基础机位加 50 个补充机位，另有 8 个留出机位。训练集不能包含留出 RGB。输入哈希不同时需重新确认五个时间锚点并估计相机。
- 默认工作目录 `work/reconstruction/`。分阶段执行时依次为 `prepare`、`calibrate`、`train`、`refine`、`export`、`video`。在 `prepare` 指定 `--recompute`、`--orbit` 和 `--marks`，每个阶段使用同一 `--work`。
- `work/` 中的训练视图包含运行机器上的路径。共享时交付可移植的相机记录与输入包。任务回执、服务地址、缓存、模型权重和中间检查点留在本地。
- 输出说明应区分重打包、从已训练参数导出、从 PNG 训练和重新生成视频。说明实际运行了哪些步骤，报告可检查的文件路径、帧数、点数与指标。

## 验收

1. `python3 tools/check.py` 检查项目。大附件已下载时执行 `python3 tools/check.py --release`。
2. 网页测试目录同时包含 `viewer.html` 和 `model.ply`。执行 `python3 tests/browser.py release`，或传入本机的导出目录。检查 `work/browser/browser.json`、两次 55° 截图和反向 305° 截图。
3. 重训后检查 `verification.json` 的 8 个留出机位、轮廓与眼部误差。检查整圈的眼睛、手指、圣诞球、围巾和鞋跟。精确文件哈希只用于确认下载或从相同参数导出的文件。
4. 主展示片由 120 帧粒子成形和 300 帧鼠标环绕组成，9 秒版保留 420 帧原速鼠标环绕。两版均为 1440 × 1800、60 fps。检查 `showcase.json` 的 `matched_handoff` 和 `sweep_degrees`，并抽查首页动图能看到粒子开场。
5. 纯模型环绕片 `model-orbit.mp4` 的规格为 1080 × 1920、60 fps、420 帧、7 秒。查看 `video-checks.json`，确认画面不切边、首尾衔接自然。

需要复制到新任务的完整指令见 [Agent 提示词](docs/agent-prompt.md)。
