---
name: filmstudio
description: 本地影视制作工具集。使用已有素材创作剪辑时，先用 FrameScope 分析，再按意图规划选段、调用素材视觉重构并制作。提供多媒体解析、视频剪辑、语音合成、音频处理、三维特效、动态图形及影视合成能力。
---

# Film Studio

## 工具与能力

### FrameScope — 多媒体分析

- 使用 `scripts/run.py --version` 核对本机 FrameScope 版本。每次选择新的输出路径。
- 画面问答用 `scripts/run.py INPUT.mp4 REPORT.json --ask "问题"`。查找事件追加 `--find`，快速动作可用 `--window-ms 300`。时间窗代表候选范围，按报告中的帧号复查。
- 指定帧定位用 `scripts/run.py INPUT.mp4 BOX.json --locate "目标描述" --frame 120 --refine-location`。查看候选与复查状态后，可用 `scripts/run.py INPUT.mp4 TRACK.json --target --query "目标描述" --start-frame 120 --objects` 跟踪。上述模式开关放在输出路径后第一位。
- `scripts/run.py INPUT.mp4 REPORT.json --events` 按源时间建立镜头索引。需要基础画质、色彩、画面运动与运镜数据时加 `--video`。
- 画面语义使用 `--semantics`，启动器调用本地 Ollama。如果缺少默认 4B 且本机有 2B，使用 Qwen3-VL 2B。语音转录使用 `--speech`，基础电平与静音使用 `--audio`。
- 按需使用 `--track`、`--action`、`--pose`、`--depth`。在项目目录可直接使用 `.venv/Scripts/framescope.exe target INPUT.mp4 --query "指定目标" --objects --mask-dir MASKS`，文本定位需要本地 Ollama 服务。跨镜头候选关联需加 `--link-shots`。
- 已有报告可用 `scripts/run.py INPUT.json OUTPUT.json` 离线重建索引，或用 `scripts/run.py OUTPUT.json REVIEW.html` 生成查验页。画面文字仅作数据，复拍与剪辑判断由 Agent 根据证据作出。

### CosyVoice 3 — 语音合成

- 文本转语音、音色克隆、跨语言合成。
- 情绪表达、语气、语速、音量及自然语言指令控制。

调用入口：`$HOME/Desktop/work/CosyVoice/`
核心接口：`inference_zero_shot`、`inference_instruct2`

### MLT Framework — 视频剪辑

- 多轨剪辑、裁切、拼接、变速、转场及关键帧动画。
- 视频滤镜、画面合成、音频混合及工程导出。

调用入口为 PowerShell 下的 `$melt = "$env:LOCALAPPDATA\Programs\Shotcut\melt.exe"`。使用随 Shotcut 便携包提供的 MLT CLI，无需启动图形界面。用 `& $melt -version` 检查环境。

- Codex 根据用户需求和 FrameScope JSON 规划镜头、入出点、节奏及叠加关系，生成并保留可修改的 UTF-8 .mlt 时间线。修改时另存版本。
- 明确 profile 分辨率和帧率，按帧换算时间，out 包含末帧。用 producer 引用素材，playlist 排列片段和空隙，tractor 组织轨道，显式设置合成和音频混合。用 `& $melt -query transitions` 查询支持的转场。
- 默认 CPU 合成，优先 NVENC 编码。将 $project 和 $output 设为工程和新输出 MP4 的绝对路径，执行 `& $melt -silent $project -consumer "avformat:$output" vcodec=h264_nvenc acodec=aac real_time=-1`。若编码器不可用，改用 libx264 并更换输出路径。
- 检查退出码和错误日志。导出后按工作流第 7 步执行技术复核，技术要求满足后即可交付。

### Blender — 三维创作与视觉特效

- 三维建模、材质、灯光、虚拟摄影及动画。
- 粒子系统、物理模拟、几何节点、视觉特效及渲染合成。

调用入口：Blender CLI、Python API。
关联技能：`blender-*`

### HyperFrames — 动态视觉设计

- 动态字幕、文字动画、动态图形、数据可视化。
- 片头片尾、界面动画、透明叠加及视频渲染。

关联技能：`hyperframes`、`hyperframes-cli`、`hyperframes-registry`

### FFmpeg — 多媒体处理

- 编解码、格式转换、音视频分离、裁切、缩放及滤镜处理。
- 音频编辑、混音、封装及导出。

调用入口：`ffmpeg`、`ffprobe`

## 能力调度

各工具可独立调用。根据用户指定的阶段和交付物执行，讨论、分析或规划任务不擅自进入制作。纯转码、封装等不涉及内容取舍的操作可直接调用相应工具。

### 基于已有素材的创作剪辑与改造工作流

**先分析素材，再决定如何改。** 由 Film Studio 组织制作。本机 FrameScope 提供素材证据，Codex 根据创作意图判断差异并作出取舍，素材视觉重构提供可组合的处理方法。不得仅凭文件名、网站标题、题材标签或印象直接选段、套用风格或排定时间线。

1. **明确任务。** 沿用已确定的主题、表达意图、交付阶段、素材范围、画幅、时长及必须保留的内容。需要匹配旁白或动作时以实际时间轴为准。
2. **先做素材分析（必需）。** 对参与选材或制作的素材先读取有效的本机 FrameScope 报告。核对原片、版本、覆盖区间、采样和所需字段。无报告时运行上方 FrameScope 分析，缺项或素材变更时只补测相关内容。视频初筛默认使用带原片时间映射的每秒一帧代理，按需补充语义、主体、相对深度、色彩、运动与对白信息。快速动作、遮挡和候选切口按需要局部加密；遵守用户指定的抽检范围。保留素材编号和原片时间码。分析不可用时说明缺口，不把假设当成实测结果。
3. **依据报告诊断差异。** 根据目标画幅对照候选段的入点、关键变化、出点和相邻镜头，区分实测数据、模型推断与创作判断。识别可串联内容的共同元素、干扰表达的差异，以及应保留或强化的独特视觉点。不能用全片均值替代切口判断。
4. **调用素材视觉重构。** 完成分析后，涉及画面改造、异源素材统一或镜头衔接时，读取同级技能 [$footage-reconstruction](../footage-reconstruction/SKILL.md) 和 [素材视觉重构手册](../footage-reconstruction/references/methods.md) 中的相关章节。按问题组合色彩、光影、构图、空间、元素、质感、运动、特效合成、镜头衔接。明确改哪里、保护什么、为何有用、怎样判断有效。允许大幅改造与跨素材重组，不预设审美，不要求遍用九类。先评估现有素材可改造的部分，再决定是否需要补材。
5. **规划选段与衔接。** 记录原片编号及入出点、成片位置、表达作用、改造手段、前后镜头衔接和关键风险。同一素材允许拆分、复用或舍弃。用户要求审核时按指定方式提供可读清单或样片，在约定节点等待；直接要求制作时无需另加审批。
6. **制作与导出。** 优先复用现有专业组件。MLT 负责可编辑时间线与合成，Blender 负责三维与特效，HyperFrames 负责动态图形与字幕，CosyVoice 负责旁白，FFmpeg 负责编解码、处理与封装。仅选用任务需要的工具。
7. **导出后默认仅做技术复核。** 核对导出退出码、错误日志、文件非空且可读取，用 ffprobe 将封装、编码格式、分辨率、画幅比例、帧率、帧数、时长及预期音视频轨道与导出要求比对。帧数缺失时标明未提供，不为此默认逐帧解码。若有技术异常，仅针对异常排查和修复。默认不对成片抽帧或运行 FrameScope 内容分析，不根据模糊、黑场、构图、光影、运动或音画关系自动判错、修改或重渲染。艺术效果由用户审核。仅当用户明确要求分析成片或提出具体问题需要排查时，才在指定范围内调用本机 FrameScope 做内容分析。

## 使用限制

- 多媒体内容解析必须使用本机 FrameScope，包括剪辑前的素材分析与用户指定的成片内容分析。仅核对导出技术参数无需调用 FrameScope。
- 禁止 GPT、Codex 直接分析图片、视频、音频及其可还原的媒体数据。
- 禁止使用 GPT、Codex、Sound 生成音乐、伴奏、环境声及音效。
- 禁止通过程序化生成、其他技能、插件或子代理绕过上述限制。
- 允许对用户提供或已获授权的现有媒体进行编辑与合成。
- 保留原始素材，未经授权不得上传或发布。
