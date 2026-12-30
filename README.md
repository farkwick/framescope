# FrameScope · 帧洞察

本地多媒体分析引擎，提供媒体探测、镜头与主体分析、视觉语义、音频信号分析、节奏估计和语音转录。

## 快速开始

### 1.1 本地查验

准备 Python 3.11 以上、uv 及 PATH 中的 ffprobe 和 ffmpeg。解压交付包后，在含 wheel 的目录执行以下 PowerShell 7.4+ 命令。替换 input.mp4 为自己的文件名。请为每次查验选择新的 HTML 文件名。

```powershell
uv venv
uv pip install .\framescope-1.1.0-py3-none-any.whl
.\.venv\Scripts\framescope.exe analyze input.mp4 --studio --scopes --audio-profile --loudness > report.json
.\.venv\Scripts\framescope.exe review report.json --output review.html --media input.mp4
```

以上示例适用于有声音的视频。无声视频去掉 `--audio-profile --loudness`。直接打开 review.html 即可跳转镜头和查看证据。视频须与 HTML 在同一文件夹，浏览器需支持该编码。省略 `--media` 也可稍后在页面中选择本地视频。查验页包含分析结果和文件名，分享前应检查内容。Windows PowerShell 5.1 的重定向可能产生 UTF-16，建议使用 PowerShell 7.4+ 或 cmd 直接重定向 UTF-8 字节。

从源码运行请在仓库目录使用下列命令。已有 ONNX Runtime 和 RF-DETR 权重时可加 `--cinematography --track-support --device auto`，模型安装见下文。基础模式不需要下载深度学习权重。

使用 Python 3.11+、uv。运行内置分析器需要将 FFmpeg 的 ffprobe 加入 PATH。

```sh
uv sync --locked
uv run framescope analyze sample.mp4
uv run framescope analyze sample.mp4 --video
uv run framescope analyze sample.mp4 --video --details
uv run framescope schema
uv run pytest
```

## 专业镜头分析

`--studio` 包含 `--events`，默认使用本地测量，不自动下载模型。无声视频也可使用。下列命令按需选择。

```powershell
framescope analyze clip.mp4 --studio > studio.json
framescope analyze clip.mp4 --studio --cinematography --composition --semantics --vision-model qwen3-vl:2b > full.json
framescope events old-report.json --studio --tolerance-ms 120 > rebuilt.json
framescope review full.json --output review.html
```

使用 PowerShell 7.4 或更新版可直接重定向 UTF-8。Film Studio 启动器接受 `scripts/run.py INPUT OUTPUT --studio`，输入为 JSON 时只复用现有证据。HTML 文件应使用新路径。离线重建不会补跑视觉模型，旧版全片光影均值不拆分到各个镜头。

- **摄影与美术**。每个 `studio.shot` 提供景别、运动序列、主体或显著中心、按帧时长加权的亮度和九宫格分布、色板与配色关系。画面左右或上下平均亮度差达到 0.08 时标注差异最大的亮侧，不能用它直接认定灯位。亮部或暗部占比达到 60% 时标出高调或低调候选。未使用 `--cinematography` 时只能报告整体图像运动。启用 `--semantics` 时，每镜头首个窗口代表帧额外请求一次机位、透视、布光、美术、表演、氛围和特效依据。没有具体判断的类别省略。可用 `--basic-semantics` 跳过元素与专业提示。
- **连续性**。相邻镜头的 `studio.cut` 关联场景、道具、衣着外观、动作文字、构图重心、亮度、色温和运动方向。使用去除空白、忽略大小写的字面匹配。服饰或外观相同只建立候选配对，索引从 0 开始，引用两侧 performance.people。不同镜头的跟踪 ID 不合并。相同场景描述、至少两个相同环境词，或同时有共同环境和物体才提出场景延续候选。非相邻镜头的场景、服饰与道具重现记录在 recurrences 中。
- **剪辑与叙事**。切点记录附在后一个镜头，实际边界为 boundary_us。只比较连续的镜头，时间空档不产生剪辑判断。重心与运动样本须在两侧边界 250 ms 内且测量基础相同。共享主体且重心距离不超过归一化画幅的 0.12 时提示构图匹配候选。声音偏移为声音时间减切点，拍点和起音默认容差 120 ms，动作峰容差 160 ms。接近不代表因果。段落按场景延续候选合并，重现与对比是结构提示，不能据此还原剧情。
- **融合与制作参考**。在 `studio.summary` 查看片段、节奏与风格变化。以镜头时长中位数为基准，低于 0.7 倍标为较快，高于 1.4 倍标为较长。活动强度取可用分量的均值，至少需要两个分量。分量包括三镜头以上的相对节奏 1/(1+时长比)、观测覆盖至少一半时的运动占比和每秒起音数除以 4（最大为 1）。视觉氛围、音乐情绪与活动强度分别保留。分数不能表示情绪概率或角色心理。production_notes 提供复拍和检查建议，sources 以 analyzer#序号 指向源报告，长序列选取首、中、尾证据供查看。HTML 支持切换镜头和点击卡片查看记录。

## 时序事件

从 1.0 开始，带色彩结果的 `--events` 报告也包含 `event.shot_review`。每个镜头的 evidence 保留原报告引用和裁到镜头内的半开时间区间。原始条目可通过分析器名和从零起算的序号查找。相邻镜头的 previous_shot_palette_distance 表示归一化色彩直方图的总变差距离，第一镜头为空。内容变化也会影响此值。

`--scopes` 每 500 ms 采样。video.signal.sample 记录解码器暴露的矩阵、色域原色、位深、范围与传递函数。PQ 和 HLG 取自标签，未知标签保留编号。对常见平面整数 YUV 直接检查亮度平面码值。有限范围按 8 位 16 至 235 等比移位，未标范围不作越界结论。near_black_fraction、near_white_fraction 和近中性中间调的 neutral_rgb_bias 来自采样 RGB，可用于复核曝光和偏色。中性样本不足时留空。video.scopes 的全片波形、RGB 分量和矢量图为 64×64 采样计数，采用解码后 RGB8 与 BT.709 系数，纵轴从低到高，矢量横轴 Cb、纵轴 Cr。未进行 HDR 亮度还原、绝对白平衡标定或母版合规判定。

长片建议先用基础模式并关闭 `--details`。可加 `--max-width 320` 限制分析宽度，默认 640。原尺寸画质检查和原生信号码值仍读取源画面，运动速度及部分阈值受分析分辨率影响。重定向输出为分批写入的紧凑 JSON，交互终端保留缩进。引擎仍会保留报告、切点及部分逐帧测量，内存会随时长与启用模块增加。

```sh
framescope analyze input.mp4 --events
framescope analyze input.mp4 --events --action --cinematography --semantics
framescope events previous.json --tolerance-ms 120
```

`--events` 按文件中实际存在的流启用视频基础分析和音频节奏分析。只有音频或只有视频也可用。加 `--action` 使用逐帧主体追踪与运动，`--pose` 补充肢体运动，`--cinematography` 提供峰值景别和运镜，`--semantics` 关联已采样的场景描述，`--speech-model` 提供转录。模型要求见各模块说明。仅处理现有报告可运行 `framescope events`，不会解码或调用模型，也不会补齐报告未包含的分析项。

```python
from pathlib import Path
from framescope import Report
from framescope.fusion import TemporalEvents

report = Report.model_validate_json(Path("previous.json").read_bytes())
result = TemporalEvents(tolerance_us=120_000).fuse(report)
```

结果保留原始分析并重建 `temporal.events`。事件按源时间排序，起点包含、终点不包含。事件编号在当前报告内有效，来源如 `video.analysis#42` 指该分析器 findings 中下标 42 的记录。

- `event.action` 是镜头内单条轨迹的连续运动区间，包含阶段、峰值、转向与冲击候选。`open_start` 和 `open_end` 表示对应边界以外缺少足够观测。动作峰值是运动强度峰值，不能直接解释为起跳最高点或落地。
- `event.track_gap` 保留追踪中断、恢复与遮挡候选。该镜头无主体动作区间时，`event.motion` 提供全画面光流活动区间。
- `event.speech` 关联语音段与词项。`event.silence` 表示低电平区间。`event.sound` 将相邻间隔不超过 1 秒的起音归组，峰值取相对强度最高的起音。不会推断声源。
- `audio_matches` 在同一镜头内查找视觉峰值前后默认 120 ms 内最近的起音和拍点。偏差为声音时间减视觉峰值时间，正值代表声音较晚。重叠语音和场景描述仅作上下文。只有语义采样帧落入事件区间时才关联描述。时间接近不证明声画因果关系。
- `event.summary` 汇总各类候选数。多个主体可同时活动，同一动作在追踪中断后可产生多个候选。

## 音频分析

```sh
framescope analyze sample.wav --audio --details
framescope analyze sample.mp4 --rhythm --audio-stream 2
uv run --extra speech framescope analyze sample.mp4 --video --speech-model ./models/whisper-small --language zh
```

`--audio` 启用信号分析。`--rhythm` 或 `--speech-model` 会自动启用它。默认选择第一条音轨，`--audio-stream` 指定容器中的绝对流编号，可与视频的 `--stream-index` 同时使用。音视频分析结果使用源时间戳，单位微秒，区间含起点、不含终点。音频解码按最多 30 秒分块，时间戳断开时重新分块。

| 主题 | 内容 |
| --- | --- |
| audio.timeline / audio.gap | 采样率、声道、实际样本数、时间范围与时间戳空档 |
| audio.levels / audio.energy | 保留全声道合计值，channels 另列各声道的样本峰值和均方根电平（dBFS）、首次峰值时间 peak_us、峰值因数 crest_factor_db、归一化直流偏移 dc_offset 及接近满幅的样本数。声道 index 从零开始，按解码顺序。静音声道电平、峰值时间和峰值因数为 null。这里的样本峰值不含采样点之间的真峰值估算。`--details` 增加约 100 ms 分辨率的电平曲线 |
| audio.silence | 20 ms 窗口的 RMS 不高于 −50 dBFS，持续至少 250 ms |
| audio.near_full_scale | 任意声道样本达到 −0.1 dBFS 的 20 ms 窗口，提示可能过载 |
| audio.clipping.longest | 每声道最长的一段疑似削波，按源样本定位。至少 3 个连续同极性样本的绝对幅度达到 32767/32768，遇时间戳空档断开。audio.levels 的各声道另含候选段数、样本数和最长长度。单个峰值或采样点之间的过载不触发此项 |
| audio.onset / audio.beat / audio.rhythm | 基于频谱变化的起音、拍点候选和局部 BPM。节拍仅定位到实际起音，周期证据不足时 BPM 为空 |
| audio.speech.segment / audio.speech.word | 转录分段、模型词项及时间戳。词项粒度随模型与语言而异 |

信号和节奏分析只需基础依赖。转录使用可选的 `speech` 依赖和本机 Faster Whisper 目录，至少包含 model.bin、config.json、tokenizer.json。可用时优先 CUDA int8_float16，初始化或首段输出前失败则回退 CPU int8。启用语音活动过滤、自动识别语言。模型需提前备好，分析不联网下载。语音输入为 16 kHz 单声道，反相声道下混可能抵消。跨块语句和节奏可能被截断，复杂节奏可能出现倍速或半速估计。样本峰值不等同于真峰值，RMS 不代表 LUFS。

```python
from pathlib import Path
from framescope.analyzers.audio import AudioAnalysis
from framescope.infrastructure.models import Runtime

session = Runtime().speech(Path("models/whisper-small"))
audio = AudioAnalysis(speech=session, language="zh", beats=True, details=True)
findings = list(audio.analyze(Path("sample.mp4")))
```

可注入其他实现 `SpeechSession` 的本地后端。其 `transcribe` 接收单声道 float32 样本和可选语言，返回以块起点为零、秒为单位的 Segment 和 Word。引擎负责转回源时间码。

### 音频理解与分轨

```sh
framescope analyze clip.mp4 --events --audio-profile --loudness
framescope analyze dialogue.wav --speech-model models/whisper-small --speaker-model models/audio/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx
framescope analyze music.wav --audio-model models/clap-htsat-unfused
framescope analyze song.wav --music-stems models/955717e8.safetensors --stems-dir out-music
framescope analyze film.mp4 --film-stems models/audio/tiger.int8.onnx --stems-dir out-film
framescope analyze film.mp4 --events --action --audio-profile --audio-model models/clap-htsat-unfused
```

- `--rhythm` 在连续输入的短尾块复用前一组拍点，只接受有实际起音支持的结果。局部速度变化需要两侧都有足够规则的起音，时间戳断开后重置，渐变速度、切分节奏和半倍速仍需复核。
- `--audio-profile` 包含节奏分析。以约 100 ms 窗口计算声道功率谱，按 250 Hz 和 2 kHz 分频。每个解码块汇总 `audio.spectrum`。结合能量和频带变化提议 `audio.structure.section`，输出相对能量、变化量、趋势和峰值窗，不能直接确定主副歌。双声道每秒提供 `audio.stereo` 能量平衡、相关性和单声道抵消风险。
- `--loudness` 调用 PATH 中的 FFmpeg ebur128，额外解码所选流，报告综合 LUFS、响度范围 LU 和真峰值 dBTP。门限以下综合响度、无法测量的范围和静音真峰值可为空。间断处按实际解码样本计量。
- `audio.loudness` 的 max_momentary_lufs 和 max_short_term_lufs 为 FFmpeg 每 100 ms 输出的 400 ms 和 3 秒响度窗口最大值。peak_to_loudness_db 为真峰值减综合响度。short_term_windows 统计高于 −120 LUFS 的短期读数。若可用读数少于两个，或响度范围超过短期读数跨度 0.2 LU 以上，lra_review 提示复核。保留原始 lra_lu，避免将极短片段的范围读数直接当作节目动态。
- `--audio-profile` 还按解码布局对多声道音频的左右对应声道生成 `audio.channel_pair`。例如 FL/FR、BL/BR 和 SL/SR 各自计算，排除中置与 LFE。right_minus_left_db 为右减左 RMS 电平差，negative_correlation 表示去直流后的零延迟相关系数低于 −0.8。相关系数不能确定接线错误。双声道未命名时保留原顺序，并标记 unspecified。多声道布局未知时跳过配对，仍输出各声道电平。audio.timeline 中可查 channel_names、layout_known、decoded_us 和 gap_us。
- `--events` 在各有一条音视频时间轴时输出 `event.summary.timeline_alignment`。起止差均为音频时间减视频时间，正数表示音频较晚。video_audio_coverage 为视频时长中有音频样本覆盖的比例，扣除重叠区内的音频空档，保留静音。video_end_estimated 提示画面结束时间是否为估计值。时间戳覆盖率无法验证口型或内容同步。
- `--audio-profile` 输出 `audio.noise_profile`。每段连续音频至少需要 10 个非静音分析窗。在功率最低的 20% 中选取频谱平坦度至少 0.25 的窗口，至少 3 个才估计底噪。用第 90 百分位功率减去底噪功率后与底噪比较，原功率不足底噪 4 倍时 estimated_snr_db 为空。安静的环境声也可能进入估计，不能替代分轨测量。
- `audio.high_tone` 提示持续至少 5 个完整 100 ms 窗口的同频窄带峰，频率至少 4 kHz，峰及相邻频点合计占比至少 65%。`audio.impulse` 提示峰值至少为 0.25 且比两侧都高至少 20 dB 的孤立 5 ms 窗口。`audio.dropout` 提示两端有信号的 10 至 100 ms 数字零段。后两项按声道输出。提示音、打击声或刻意静音可能触发，需结合时间位置复核。
- 使用 `--film-stems` 时，`audio.dialogue.balance` 按秒统计对白比音乐、音效和二者混合分别高多少 dB。仅比较对白 RMS 至少 −50 dBFS 的完整 100 ms 窗口，每段至少两个。speech_band_margin_db 是 300 至 3400 Hz 内的对白与混合背景能量差，负数标记 masking_candidate。分轨串音会影响读数，不能直接换算为语音可懂度。
- 同时启用 `--events --action --audio-model` 时，动作时刻的 audio_impact_match 仅在视觉撞击候选附近出现起音，且二者同处一个无需复核的 impact 声音窗口时给出。返回起音和声音标签的来源及时间差，正值表示声音较晚。最近起音必须在同一镜头内，且中间没有音频空档。时间一致不能证明声源归属。
- `--audio-model` 使用本机 [CLAP](https://huggingface.co/laion/clap-htsat-unfused) 目录，按最长 3 秒窗口比较文本候选与音频的余弦相似度。主类别决定是否展开声音事件、乐器、曲风、音乐感知或说话表达。前两项分差低于 0.03 时标记 review，主类存疑时停止向下推断。该阈值为复核提示，分数未经概率校准。单一主类可能遗漏混音中的弱声源。
- `--speaker-model` 需要转录及 `speakers` 依赖，支持 [Sherpa 说话人嵌入](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models)。从转录分段和词间停顿提取发言，以余弦相似度聚类。短于 0.8 秒的发言保留空编号。多人重叠、跨句切换和跨文件身份不作保证。
- 分轨二选一。音乐用 [HTDemucs](https://huggingface.co/adefossez/HTDemucs) 四轨 safetensors，影视用 [TIGER DnR](https://huggingface.co/audiojs/tiger-dnr) 三轨 ONNX，后者需要 `onnx` 依赖且输出单声道。输入支持单或双声道。默认输出 44.1 kHz 分轨能量、峰值与活跃占比。指定全新目录时按解码块写 16 位 WAV，文件名含流编号、源起点微秒和轨名。块间独立推理，注意边界、串音及超过满幅的样本。音轨可作为独立输入继续分析。
- `--events` 额外关联声音语义、段落与匿名发言。镜头和运动事件的 `audio_context` 是区间重叠证据，`audio_matches` 仅表示起音或拍点相对视觉峰值的偏差。两者均不证明因果。

本地模型按需配置，运行时不拉取权重。基础分析不依赖 PyTorch。CLAP 和 HTDemucs 的可选依赖独立安装，以下为 Windows PowerShell 的 Python 3.12 示例，主环境不受影响。使用模型前请核对各自授权。

```powershell
uv venv --python 3.12 .venv-audio
uv pip install --python .venv-audio/Scripts/python.exe -r requirements-audio.txt -e ".[speech,onnx,speakers]"
.venv-audio/Scripts/framescope.exe analyze --help
```

SDK 可向 `AudioAnalysis` 注入实现 `AudioMatcher`、`Embedder` 和 `Separator` 协议的本地模型。分别使用 matcher、speaker 和 separator 参数。

## 本地模型管理与推理

### 推理设备

- 主体检测、姿态和深度默认使用 `--device auto`。需验证 CUDA 时指定 `--device cuda`，不支持时将报错。跟踪中的匹配与轨迹计算仍在 CPU 上运行。
- TransNet V2、AutoShot 和 TIGER 使用 ONNX Runtime，自动优先 CUDA，初始化失败时改用 CPU。镜头模型显式指定 DirectML 时保留该选择。
- CLAP 和 HTDemucs 需要支持 CUDA 的 PyTorch，模型无法迁移到显卡或推理时显存不足会退回 CPU。
- 上述设备选项不控制视觉语义。Ollama 自行分配模型，可在推理期间查看同一服务的 `/api/ps` 中的 `size_vram` 及服务日志中的层分配。小显存机器建议分次跑不同模型，减少显存竞争。

基础分析不需要推理依赖。使用单文件 ONNX 模型时，CPU 环境选 `uv sync --extra onnx`，已配置兼容 NVIDIA 驱动及 CUDA 运行库的环境选 `uv sync --extra cuda`。两种依赖互斥。运行时给 uv run 指定对应的 extra。

以下 PowerShell 示例使用本地生成的向量加法模型，验证注册、导入、校验、加载和真实推理。示例模型只用于检查推理链路。

```powershell
uv run --extra onnx python examples/models/demo.py
$env:FRAMESCOPE_MODEL_DIR = "$PWD/output/model-demo/cli-cache"
uv run --extra onnx framescope models register output/model-demo/double.json
uv run --extra onnx framescope models install double@1 --source output/model-demo/double.onnx --offline
uv run --extra onnx framescope models list --task smoke-test
uv run --extra onnx framescope models verify double@1
uv run --extra onnx framescope models inspect double@1 --device cpu
```

默认目录为 `~/.framescope/models`。可通过环境变量 FRAMESCOPE_MODEL_DIR 或 SDK 的 Registry(root) 指定目录。用 `framescope models schema` 导出清单规范。清单包含 name、version、task、backend、license、sha256、size_bytes 和可选 HTTPS url。同名同版本不允许修改，多个版本可同时注册。许可证字段记录发布方声明，使用及分发前需自行确认授权范围。

只有明确执行 install 且未指定本地文件时，才会从清单地址下载缺失或损坏的权重。使用 --offline 禁止下载。安装先写临时文件，大小和 SHA-256 均通过后再替换缓存。加载前再次校验。请从可信来源取得模型和清单；摘要校验仅验证文件是否与清单一致。

```python
import numpy as np
from framescope.infrastructure.models import Runtime

with Runtime().open("double@1", device="auto") as session:
    result = session.run({"x": np.array([1, 2], dtype=np.float32)})
    print(session.device, result["y"])
```

在同一会话内可重复推理，退出 with 时释放会话引用。auto 优先尝试 CUDA，无法启用时使用 CPU。显式指定 cuda 时，CUDA 后端不可用会报错。设备字段表示会话启用的执行后端，具体算子分配由 ONNX Runtime 决定。可选分析器可捕获 ModelUnavailable 并跳过对应能力。模型文件和推理结果均留在本地。

## 单目相对深度与空间分层

`--stabilize-depth` 自动启用逐帧深度分析，SDK 使用 `Depth(session, stabilize_depth=True)`。仅支持逐帧模式。对相邻帧应用双向光流一致性、颜色与深度差检查，在可靠区域平滑相对深度。明显突变、无效帧或超过 125 ms 的间隔会重置历史。导出的 NPY 仍为模型原始值，PNG、分层和布局指标使用稳定后的相对深度。stabilized_fraction 表示参与平滑的像素比例，不能表示深度准确率。

可选分析器使用 [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) 的 [ONNX 社区转换版](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d)。两者均标注 Apache-2.0。仓库仅提供固定版本和摘要的清单。在项目根目录使用以下命令。

```powershell
uv run --extra onnx framescope models register manifests/depth-anything-v2-small.json
uv run --extra onnx framescope models install depth-anything-v2-small@4472b736
uv run --extra onnx framescope analyze sample.mp4 --depth --device cpu
uv run --extra onnx framescope analyze sample.mp4 --depth-ms 0 --depth-dir output/sample-depth
```

- `--depth` 包含基础视频分析，默认每 500 ms 采样。深度、目标和显著性按源时间网格选取到达采样点的首帧，相邻帧明显突变时立即采样并从该帧重新计时。设 `--depth-ms 0` 逐帧推理。`--details` 不改变采样间隔。未指定深度分析时不加载模型。
- `--depth-dir` 自动启用深度分析。使用新目录，防止覆盖旧结果。每个样本按零起始帧号保存未归一化的 float32 NPY 预测、近白远黑的 16 位 PNG、远中近分区图（0/127/254）和深度突变掩码。图像与分析分辨率对齐，默认宽度上限为 640。模型输入长边为 518，短边按比例取最接近的 14 的倍数。
- `video.depth` 记录模型版本、设备和有效样本数。`video.depth.frame` 对应被采样的那一帧。相对深度响应越大越近，按帧内第 2 和 98 百分位截断归一化。近纯色输入或响应接近常量时保留 NPY 和原因，跳过分层。
- `bands` 在归一化轴上等宽分为远、中、近三段。分区内统计面积、平均 RGB、亮度、排除边界后的拉普拉斯方差、显著性权重占比和运动响应。空分区为 null。occupied_bands 只统计面积至少 5% 的分区，不能解释为物体数量。grid_nearness 是从左上起按行排列的九宫格。saliency_center_band 表示全图显著性重心所在的分区。
- 边界取 5×5 邻域内相对深度极差大于 0.2 的像素，仅作为遮挡线索。layout_change 是相邻采样深度图缩至 32×18 后的平均绝对差，遇到疑似切镜或无效预测时重置。单帧归一化可能产生时序波动，不能换算为米、真实位移或物体速度。

## 目标检测与实例分割

`--refine-masks` 自动启用目标分析，SDK 使用 `Objects(session, refine_masks=True)`。按检测分数优先对稀疏小目标做局部放大推理，每帧最多追加两次。只有唯一同类候选与原掩码 IoU 达到 0.45 才替换掩码。检测框与分类分数保留全图预测，面积、质心、轮廓和追踪特征使用最终掩码。mask_refinement 记录两次预测的一致性和局部分数。refinement_attempts 与 refined_masks 分别统计尝试和替换次数。该模式不能补回首次检测遗漏的实例。

当最高分类分数低于 0.65、前两名差值小于 0.15 或类别与轨迹冲突时，class_review 标记为真。低分、近分或启用 `--details` 时输出 alternative_label、alternative_score 和 score_margin。使用 `--track` 时，suggested_label 在单帧类别异常且轨迹提供支持时取轨迹类别，缺少支持的低分或近分预测返回 null。class_source 记录建议所依据的检测或时序信息。原始分类分数不代表时序建议的置信度。

```shell
framescope analyze input.mp4 --track --refine-masks --stabilize-depth --details
```


[RF-DETR Seg Nano](https://huggingface.co/Roboflow/rf-detr-seg-nano) 的 [ONNX 转换版](https://huggingface.co/VirnectUnityTeam/RF-DETR-Seg-Nano/tree/f888a9d103dd11befa90a372e064e534351ba191) 标注为 Apache-2.0。仅安装所需模型。转换版输出名与内容错位，适配器按固定版本的三组张量形状解码。

```powershell
uv run --extra onnx framescope models register manifests/rf-detr-seg-nano.json
uv run --extra onnx framescope models install rf-detr-seg-nano@f888a9d1
uv run --extra onnx framescope analyze sample.mp4 --objects --device cpu
uv run --extra onnx framescope analyze sample.mp4 --masks-dir output/masks --objects-ms 0 --details
```

- `--objects` 包含基础视频分析，可与 `--depth` 同时使用。默认每 500 ms 采样，明显突变时额外采样。指定 `--objects-ms 0` 逐帧推理。默认 `--score 0.5`，取值在 0 与 1 之间。支持 COCO 80 类，输入缩放为 312×312，结果映射回分析帧。
- `video.objects` 汇总采样数、累计实例数及类别。`video.objects.frame` 记录当前帧实例、类别 ID、分类分数、归一化检测框（左、上、宽、高）、掩码质心、面积占比、触边状态和显著性占比。实例编号从 1 开始，仅在当前帧有效。累计数会重复计入跨帧出现的对象。
- `primary_candidate` 为面积占比与显著性占比均值最高的实例编号。缺少显著响应时按面积排序，无实例时为空。该规则只供复核。独立掩码可重叠，显著性占比之和可能超过 1。
- `--details` 输出简化的归一化外轮廓，细小区域和孔洞应以掩码为准。`--masks-dir` 自动启用目标分析，向新目录写入每个实例的独立 PNG，白色为实例区域。SDK 可用 `framescope.analyzers.video.objects.detect` 对单张 RGB 数组调用模型，或把绑定会话的 `Objects` 工厂传给 VideoAnalysis。

## 镜头内主体追踪

先注册并安装上面的 RF-DETR Seg Nano。追踪复用同一次实例推理。

```powershell
uv run --extra onnx framescope analyze sample.mp4 --track --device cpu
uv run --extra onnx framescope analyze sample.mp4 --track-support --device cpu
uv run --extra onnx framescope analyze sample.mp4 --track --objects-ms 100 --track-gap-ms 800
```

`--track` 启用目标分析并默认逐帧检测。SDK 对应 `Objects(session, track=True, max_gap_us=800000)`。显式指定采样间隔可减少推理次数。未采样帧不算漏检。检测框按源时间匀速外推，结合位置、框重叠、尺度和掩码内颜色直方图，优先在同一类别内进行一对一匹配。只有连续三帧跨度不超过 250 毫秒、前后类别相同且分数均高出至少 0.1、中间帧分数低于 0.75、框和外观匹配唯一且运动预测一致时，才允许未匹配实例沿用原轨迹。实例的 label 与 score 保留单帧推理值，track_label 表示轨迹类别，轨迹点的 observed_category_id 记录原始类别。镜头边界确定后再关联，跨镜头重新编号。

| 报告 | 字段含义 |
| --- | --- |
| video.objects.frame | instance 是帧内编号，track_id 是本次分析中的轨迹编号。primary_track_id 对应当前帧主体候选 |
| video.tracking | tracks 是轨迹总数，recoveries 是跨检测缺口恢复的次数，class_bridges 是单帧类别异常时沿用轨迹的次数 |
| video.tracking.track | 每条轨迹包含镜头序号、类别、结束原因、实测轨迹点。center 为归一化掩码质心，box_speed_norm_s 为相邻实测框中心在归一化画面中的每秒位移。match_cost 越小关联代价越低，不是概率 |
| video.tracking.gap | 从首次漏检采样点起记录缺口。recovered 表示是否恢复。预测框与其他检测框存在明显重叠时标记 occlusion_candidate。缺口内不生成虚构坐标 |
| video.tracking.support | 低分候选的实际 box、score、label 和 track_id。anchor_frames 是缺口两端帧号，predicted_iou 为候选与时间插值框的重叠度。插值框仅用于筛选 |

可选的 `--track-support` 自动开启跟踪，SDK 对应 `Objects(session, track_support=True)`。逐帧分析时，同一轨迹同类检测至少 4 次得分达到 0.7，且缺口两端间隔不超过 600 毫秒，才检查分数在 0.1 至检测阈值之间的候选。两端须同类，候选须符合位置和外观约束，并从至少一端连续延伸。跳帧、跨镜头、多个轨迹争抢同一候选时不补。阈值不高于 0.1 时没有补充候选。

补充结果单独输出，按 `frame` 和 `track_id` 合并查看。原始实例、轨迹点、缺口报告、姿态和运动分析保持原样。复用同一次模型推理，解码额外掩码和计算外观会增加开销。

默认从上次实测帧结束时起最多等待 800 ms，超过时限重新编号。轨迹点状态为 new、matched 或 recovered。相似外观、急转、过密人群、漏切和误切都可能影响连续性。轨迹编号仅用于视频内的短时关联，不能作为跨视频身份凭据。

## 主体运动、人体姿态与动作时序

以下模式复用目标检测和镜头内追踪，需要先安装 RF-DETR。人体姿态使用单独的 [RTMPose-m ONNX 模型](https://huggingface.co/michele-xilo/rtmpose-onnx)，按需安装。模型注册只读取清单，安装时下载并校验权重，分析阶段离线运行。

```shell
framescope analyze input.mp4 --subject-motion
framescope models register manifests/rtmpose-m.json
framescope models install rtmpose-m@45e294d0
framescope analyze input.mp4 --pose
framescope analyze input.mp4 --action --pose --device cpu
```

SDK 中 `Objects(detector, subject_motion=True)` 开启主体运动，`Objects(detector, pose_session=pose_model, action=True)` 同时开启三项。会话由调用方通过 Runtime 打开和关闭。单独使用 `--action` 只需目标模型。主体运动和动作分析要求连续帧，不能指定非零 `--objects-ms`。

### 主体运动

- `video.subject_motion.step` 只关联同一轨迹的相邻帧。frame 指后一帧，span 为前一帧起点至后一帧起点的左闭右开区间。速度单位为分析像素/秒，正方向向右、向下。
- 从前帧特征点中排除膨胀后的实例区域，估计背景相似变换。在主体掩码质心处补偿平移、缩放和旋转。screen_px_s、background_px_s 和 relative_px_s 分别记录屏幕速度、局部背景速度和差值。speed_change_px_s2 表示速率变化，缺少可靠背景时相对速度为空，状态为 unknown。
- `video.subject_motion.interval` 按轨迹合并连续的 moving、still、unknown 区间。跟随候选要求至少三组相邻帧，且其中至少七成符合背景移动而主体屏幕速度较小的条件。视差、主体遮挡与掩码变化会影响估计，不能换算为真实物理速度。

### 人体姿态

`video.pose.person` 按检测到的 person 框分别推理，以 frame、instance 和 track_id 关联实例。keypoints 使用 COCO 17 点顺序，xy 是整幅分析画面中的归一化坐标。score 取两个 SimCC 轴的峰值中较小者。分数低于 0.3 或超出画面的点不输出坐标，分别标记 low_score、outside。低分不代表确定遮挡。关节夹角单位为度，依赖点失效时返回 null。torso_center 是肩、髋四点平均位置。orientation_candidate 依据肩髋投影推断，镜像画面、遮挡或非直立姿态可能导致误判。

### 动作时序

`video.action.interval` 输出每条轨迹的活动区间和峰值时间。open_start、open_end 表示区间接触连续观测边界，真实起止可能在边界外。缺失帧、不同轨迹或背景补偿失败会打断分析。能量取补偿速率与可用肢体相对躯干速率中的较大值，以画面对角线归一化并进行三点平滑。

`video.action.phase` 提供加速、持续、减速、停顿、准备与收势候选。`video.action.moment` 提供峰值、转向与结合显著性的冲击候选。frame 和 span 与主体运动采用相同约定。`video.action.periodic` 要求至少四个间隔相近的峰值。以上是运动学线索，不能直接确认起跳、落地等动作语义。不同主体的区间可重叠。

## 画面构图分析

```bash
framescope analyze input.mp4 --composition --pose --device cpu
```

`--composition` 复用实例分割、逐帧追踪和主体运动，不支持非零采样间隔。SDK 可使用 `Objects(detector, composition=True, pose_session=pose_model)`。姿态模型可选，缺少有效关键点时不推测头脚留白或脸部朝向。

- `video.composition.frame` 给出主体排序、位置、面积、四侧留白、构图候选、显著性重心和分布。坐标从左上角按宽高归一化，帧号从 0 开始，九宫格从左到右逐行编号 0–8。
- `video.composition.track` 按镜头内连续轨迹汇总重心波动、位置变化、留白和进出画候选。检测中断会拆段。
- `video.composition.review` 定位运动前方留白不足、头部或关节贴边、关节越界、主要主体持续偏心等复核区间。时间使用微秒，起点包含、终点不包含。
- `video.composition` 汇总帧数、存在主体的帧数、轨迹数和复核区间数。

显著性是视觉关注的估计，脸部朝向不能确定视线。构图候选和复核提示供人工判断，不作为画面好坏评分。

## 景别与运镜

```bash
framescope analyze input.mp4 --cinematography --pose --device cpu
```

SDK 使用 `Objects(detector, cinematography=True, pose_session=pose_model)`。可省略姿态模型。此选项启用逐帧实例分割、跟踪和主体运动，可独立于 `--composition` 使用。

- `video.shot_scale.frame` 输出主要主体的面积、归一化边界、判定依据、原始及平滑景别（远景、全景、中景、近景、特写）。人体可用姿态辅助判断，其他主体按画幅占比估计。未检测到主体时景别为空。同一镜头连续同一主体才比较松紧变化。
- `video.camera_motion.step` 描述当前帧到下一帧，末帧没有后续帧对。背景位移速度以画宽、画高每秒表示，向右、向下为正。根据邻近最多五个有效帧对估计固定、水平、垂直、推近、拉远等候选，方向与背景位移相反。快速位移及稳定跟随另有候选标记。切镜或证据不足时返回 cut 或 unknown。
- 纯滚转的 mode 从 `other` 改为 `roll`。复合运动可同时读取 direction、scale_candidate 和 roll_candidate。背景顺时针旋转时 rotation_deg_s 为正，相机的 roll_candidate 为 counterclockwise。尺度变化不能区分光学变焦、后期缩放和摄影机前后移动。inlier_fraction 表示参与最终拟合的特征点中有多少符合该变换，不能当作运镜分类的正确概率。
- `video.camera_motion.segment` 汇总连续且主类型、方向、尺度与滚转候选均相同的帧对。按源时间加权报告平均速度和平均内点比例。帧对起点范围为 [frame, end_frame)，不跨越切镜、时间断点或拟合失败的帧对。单个帧对也可能构成片段。跟随主体的 ID 和快速摇移候选请查对应的 step。

#### 跟拍、相对缩放与稳定性

`--cinematography` 同时输出以下两类区间。每个区间累计到约 600 毫秒时结束，切镜、时间断点和拟合失败会提前结束。少于 5 个帧对或短于 160 毫秒的区间不输出。主体分析还要求主轨迹连续一致，稳定性分析可跨主体切换。两者都可跨越短时运镜模式变化。

| 报告 | 如何解读 |
| --- | --- |
| video.camera_motion.subject | relation 区分稳定跟拍 follow_candidate、部分跟随 partial_follow_candidate、构图锁定 screen_locked、独立运动候选 independent_candidate 和混合情况 mixed。跟拍要求背景持续移动，主体的屏幕偏移相对补偿后位移较小。screen_locked 布尔值表示主体中心相对起点的最大偏移不超过 0.03。 |
| video.camera_motion.stability | stability 分为 smooth、variable 和 shake_candidate。velocity_residual_rms_s 反映扣除局部线性速度趋势后，平移、旋转及缩放速度的综合波动。high_residual_pairs 统计高残差帧对。该指标不能确定设备类型或摄影意图。 |

主体区间的 screen_excursion、background_displacement 和 compensated_drift 分别表示最大屏幕偏移、主体所在位置的背景净位移和扣除背景后的主体净位移。横纵轴分别按画宽、画高归一化。跟拍判断使用整个区间，可能与单个 step 的短时判断不同。

subject_log_scale 和 background_log_scale 比较区间首尾两组样本的对数线性尺度中位数。主体取掩码面积平方根，背景取逐帧拟合的累积尺度。scale_relation 的 shared_scale 表示同步缩放，differential_scale 表示两者存在明显差异。主体触边、类别变化、背景缩放过小或差异不明确时返回 null。遮挡、姿态和分割误差也会改变面积，单凭这些值无法辨认光学变焦、数字缩放或真实推进。

景别是相对于当前主体的估计。单目画面不能可靠区分物理推进、光学变焦和后期缩放，快速主体运动也可能影响背景估计。

## 本地视觉语义

启动本地 Ollama，预先安装支持图像的模型。推荐在服务端设定 `OLLAMA_NO_CLOUD=1`。默认使用 127.0.0.1 的 11434 端口和 `qwen3-vl:4b`，可通过 `--ollama-port` 和 `--vision-model` 指定。分析不会拉取模型。

```bash
framescope analyze clip.mp4 --semantics
framescope analyze clip.mp4 --semantics --cinematography --ollama-port 11435 --device cpu
```

第一条命令只需本机视觉服务。第二条另需已安装的实例分割模型，`--device` 仅影响 ONNX。单独使用 `--semantics` 不启用主体追踪。重定向输出使用 UTF-8。

```python
from pathlib import Path
from framescope.analyzers.video.motion import Motion
from framescope.analyzers.video.semantics import Semantics
from framescope.analyzers.video.shots import Shots
from framescope.infrastructure.models import Runtime
from framescope.pipeline import VideoAnalysis

session = Runtime().vision("qwen3-vl:4b", port=11434)
video = VideoAnalysis(Shots, Motion, enrich=Semantics(session, window_us=4_000_000))
findings = list(video.analyze(Path("clip.mp4")))
```

镜头检测结束后，语义模块二次顺序解码同一视频流。每个镜头按源时间划分窗口，默认每 4 秒分段，选取首尾和内部运动峰值帧，缺少有效峰值时选择接近中点的帧。相同帧去重，选帧最长边不超过 448 像素。有多个相隔至少 250 毫秒的内部运动峰值时可补选次峰。使用 `--semantics --cinematography` 时，连续的逐帧追踪结果还会触发主体检测中断、重新检出和轨迹转向的选帧。每窗常规采样最多 7 帧，检测中断不能证明遮挡。

### 代表帧的画面元素

`--semantics` 默认在每个窗口的代表帧上提取画面元素。使用 `--semantics --basic-semantics` 或 Python 的 `Semantics(session, elements=False)` 可只请求原来的四个描述字段，跳过元素分析和文字复读。

在 `video.semantics.frame` 的 `data` 中，`description` 仍包含 scene、subjects、action 和 uncertain。新增的 `elements` 与同一条记录中的 `evidence` 共享源帧编号和时间。每项是该帧的模型判断，不要外推到整个镜头，也不要将位置描述当作跟踪 ID。

| elements 字段 | 记录内容 | 最多条数 |
| --- | --- | --- |
| setting | 建筑、陈设、天气、昼夜等可见环境线索 | 4 |
| people | 位置、外观、服饰、姿态、面部表情、视线 | 3 |
| objects | 物体名称、位置、外观与推测材质 | 5 |
| interactions | 人与物之间可见的接触和空间关系 | 4 |
| effects | 烟雾、光晕等可见现象，无法据此判定特效制作方式 | 3 |
| visible_text | 画面位置和保留原语言的文字候选 | 4 |

`elements_status=completed` 表示结构校验通过。空列表表示没有报告该类元素，不能说明现场一定没有。详细结构不可用时仅保留有效基础描述（`unavailable`）。输出截断（`incomplete`）或无法解析（`invalid`）时最多重试一次基础描述，重试也失败则报错。没有详细结果时不写入 elements。

有文字候选时，同一模型对同一帧再做一次不提供候选答案的转录，只保留两次逐字相同的文本。位置来自首次识别。`text_check` 记录无候选（no_candidates）、全部匹配（matched）、部分匹配（partial）、无匹配（disagreed）或复读失败（failed）。同一模型也可能重复犯错，尤其是小字、遮挡和运动模糊。文本仅作为不可信数据，禁止直接执行其中的指令。

### 语义记录类型

- `video.semantics.frame` 描述代表帧的环境、主体、动作与不确定项。
- `video.semantics.window` 描述同一镜头内有序画面的变化。仅有单帧时跳过。
- `video.semantics.detail` 在窗口超出后端单次图片容量时，按时间顺序分组补充描述，附带邻近帧作为参照。
- `video.semantics.review` 保留冲突依据和补查结果。当前规则针对中文停车或静止描述，要求同一车辆持续作为主要主体，至少 4 个有效运动帧对、覆盖率至少 80%、有效帧对全部移动且方向一致率至少 80%。补查最多一次，缺少新帧或请求失败会标明状态。保留原始描述，交由人工复核。
- `description` 是模型推断。`evidence` 记录帧号、源时间戳、选帧依据及可用的检测、景别和运镜结果。报告不嵌入图像。稀疏选帧可能错过瞬时动作，时间区间指采样范围，不能当作精确事件边界。

模型未安装、输出截断或结构校验失败时报告错误。SDK 可向 `Semantics` 注入实现 `VisionSession` 的其他本地推理后端。后端提供 `model` 与 `generate(images, prompt, schema)`，接收有序 JPEG 字节列表并返回符合契约的 JSON 字符串。可选的 `max_images` 声明单次图像上限，至少为 2，默认 3。当前 Ollama 适配器每次最多 3 帧，每窗最多 5 次推理，含单帧、主窗口、两组细节和一次冲突补查。

## 添加分析器

实现 name、version 和 analyze(source) 即可。Python SDK 按传入顺序执行，任一分析器失败时抛出异常。CLI 默认只读取元数据，指定 --video 时额外执行全片分析。

```python
from pathlib import Path
from framescope import Engine, Finding
from framescope.analyzers.metadata import MediaProbe


class FileSize:
    name = "example.size"
    version = "1"

    def analyze(self, source: Path):
        yield Finding(
            topic="file.size", kind="observation", data={"bytes": source.stat().st_size}
        )


report = Engine([MediaProbe(), FileSize()]).analyze("sample.mp4")
print(report.model_dump_json(indent=2))
```

报告按分析器名称和版本分组。每条结果用 topic 标明主题，data 保存该主题的 JSON 数据。直接观测用 observation，模型推断用 inference，未知置信度留空。时间区间采用源素材呈现时间轴上的微秒值，左闭右开。无区间表示素材级结果。内置分析器保留 FFprobe 原始字段及单位，报告只记录文件名，跨目录使用时需留意同名文件。

## 媒体基础属性

`media.metadata` 的 `data.format` 和 `data.streams` 保留选取的 FFprobe 字段及原始单位。`data.normalized` 提供统一类型和单位，SDK 可用 [MediaMetadata](src/framescope/analyzers/metadata/models.py) 读取。

```python
from framescope import Engine
from framescope.analyzers.metadata import MediaMetadata
from framescope.analyzers.metadata import MediaProbe

report = Engine([MediaProbe()]).analyze("sample.mp4")
finding = report.analyses[0].findings[0]
media = MediaMetadata.model_validate(finding.data["normalized"])
print(media.format_names, media.duration_us, media.size_bytes)
for stream in media.streams:
    print(stream.index, stream.type, stream.codec, stream.video, stream.audio)
```

| 范围 | 标准化属性 |
| --- | --- |
| 容器 | 格式别名、文件字节数、码率、起始时间、时长 |
| 各条流 | 索引、类型、编码、档次、语言、默认与封面标志、码率、位深、起始时间和时长 |
| 视频 | 原始宽高、旋转角度、像素与显示宽高比、像素格式、场序、平均帧率、帧数、色彩范围、矩阵、传递特性和原色 |
| 音频 | 采样率、声道数、声道布局、采样格式与每样本位数 |

时间用微秒，码率用 bit/s，采样率用 Hz。流时间优先按原始时间戳和时间基换算，缺失时读取秒值。缺失的数值用 `null` 表示。平均帧率来自 `avg_frame_rate`，不能据此判定恒定或可变帧率。帧数只读取已声明的值。静态图片和封面可能以视频流呈现，封面可通过 `is_attached_picture` 识别。

## 视频分析

### 镜头检测器

默认 `builtin` 保留原有行为。指定其他检测器会自动启用视频分析，结果沿用 `video.shot` 和 `video.transition`，可配合 `--events` 和 `--semantics` 使用。边界使用源 PTS。色彩汇总、目标轨迹分段和运镜统计共享所选检测器的镜头边界。运镜还会排除局部突变帧对。目标采样时钟和深度模块仍独立判断突变。SDK 在 VideoAnalysis 中只有一个声明 provides_shots 的处理器时共享分段，单独运行色彩或跟踪时使用内置检测器。

| `--shot-detector` | 用途 | 要求 |
| --- | --- | --- |
| `builtin` | 原有轻量检测，支持淡入、淡出、渐变和硬切 | 基础环境 |
| `adaptive` | [PySceneDetect AdaptiveDetector](https://www.scenedetect.com/docs/latest/api/detectors.html) 自适应硬切检测，采用库默认参数 | `shots` 扩展 |
| `transnetv2` | [TransNetV2](https://github.com/soCzech/TransNetV2) 的本地 ONNX 推理，识别硬切和渐变候选 | `onnx` 或 Windows `directml` 扩展及模型 |
| `hybrid` | 保留内置检测结果，补入与已有区间相距超过两帧的 TransNetV2 结果。可查看 `source_detector` | 与 TransNetV2 相同 |
| `autoshot` | [AutoShot](https://github.com/wentaozhu/AutoShot) 独立检测，采用本地双输出转场分类规则 | ONNX 或 DirectML 及本地权重 |
| `fast-hybrid` | 内置检测加时空特征随机森林，实验性 CPU 模式 | 本地 transition-forest 权重 |
| `fusion` | 快速组合加 AutoShot，六类合成转场使用独立分类器 | 前两项的模型和依赖，以及 subtype-forest |
| `consensus` | 面向真实剪辑的双模型边界检测，输出硬切或渐变，保留源时间戳 | AutoShot 与 TransNetV2 两个 ONNX 模型，无需森林 |
| `cascade` | 保留 TransNetV2 的切点，按需调用 AutoShot 补充边界、修正渐变范围 | 同 consensus，延迟加载 AutoShot |

在源码目录中执行以下命令安装可选依赖和权重。分析过程离线，模型未安装或校验失败时会报错。

```sh
uv sync --extra shots --extra onnx
framescope models register manifests/transnetv2.json
framescope models install transnetv2@4b2cef0e
framescope models verify transnetv2@4b2cef0e
framescope analyze input.mp4 --shot-detector adaptive
framescope analyze input.mp4 --shot-detector hybrid --events
```

以上 `framescope` 命令需在已激活的环境内运行。Windows 使用 DirectML 时将 `--extra onnx` 换为 `--extra directml`，然后加 `--shot-dml 0`，按本机显卡编号选择设备。不指定时镜头模型走 CPU。原有 `--device` 仍用于目标与深度分析。SDK 可将 `AdaptiveShots` 或 `partial(TransNetShots, load_transnet())` 传给 `VideoAnalysis`，引入路径为 `framescope.analyzers.video.shots.external`。

使用 [MIT 许可的 ONNX 导出](https://huggingface.co/edgetools/transnetv2/tree/4b2cef0e4f246904228785e9f0a693a2363e0a6b)，固定版本和 SHA-256，模型权重单独安装。每窗 100 帧，左右各保留 25 帧上下文，首尾复制补齐。两个概率头以 0.5 为阈值合并连续响应。一个响应段内至少两帧的多帧响应超过阈值时标为渐变，取首尾响应中点切分。否则以单帧响应峰值的下一帧作为硬切。该分类是 FrameScope 的本地规则，`score` 为对应响应峰值，未做置信度校准。

以下五种模式需要预先准备匹配清单哈希的本地文件。安装包只含清单。[AutoShot 权重镜像](https://huggingface.co/backseollgi/AutoShot/tree/main)未明确权重再分发许可。森林在 SBD 首个分片上训练，适合对照合成效果，真实剪辑表现波动较大。新增渐变事件可附带 `subtype`、`subtype_vote`，投票占比未经概率校准，低票时返回 `unknown`。

```sh
framescope models register manifests/autoshot.json
framescope models install autoshot@77c82ff8-onnx1 --source models/autoshot/autoshot.onnx --offline
framescope analyze input.mp4 --shot-detector autoshot --events
# 安装上文的 TransNetV2 与 AutoShot 后可联合推理
framescope analyze input.mp4 --shot-detector consensus --events
framescope analyze input.mp4 --shot-detector cascade --events
framescope models register manifests/transition-forest.json
framescope models install transition-forest@1 --source models/transition-v1.npz --offline
framescope analyze input.mp4 --shot-detector fast-hybrid --events
framescope models register manifests/subtype-forest.json
framescope models install subtype-forest@1 --source models/subtype-v1.npz --offline
framescope analyze input.mp4 --shot-detector fusion --events
```

`consensus` 逐帧平均两个模型的单帧与多帧响应，优先保留孤立的强硬切峰值。渐变需要至少两帧多帧响应达到 0.35，且峰值至少为 0.5。起止区间在连续弱响应上向两侧最多各延伸五帧。分段点由强响应区间决定，不随弱响应延伸而移动。低变化窗口仅跳过 AutoShot 分支。两模型同时驻留会增加资源使用，`score` 未校准。该模式不输出合成特效子类。

`fusion` 保留快速组合的全部边界，候选区间与已有区间相距超过两帧才补入。AutoShot 硬切峰值至少 0.85，渐变峰值至少 0.98。查看 `source_detector` 可追溯来源。仅快速组合产生的渐变附带子类，分类器按合成效果训练，不能据此认定真实剪辑手法。

融合模式逐帧运行原生和空间检测，神经网络按窗口调用。在 48×27 RGB 缩略图上比较窗口首帧和各帧，若每帧全图平均绝对变化都小于 7（8 位通道），且每帧平均通道差超过 8 的像素占比都低于 10%，就跳过该窗口的 AutoShot 推理。极暗、小范围转场可能漏掉，运动丰富的视频也可能没有加速。独立 `autoshot` 模式仍执行完整推理。

`cascade` 在每个窗口先运行 TransNetV2。若多帧响应有至少两帧达到 0.10，或单帧响应位于 0.18 至 0.50 之间，再对有画面变化的窗口运行 AutoShot。原有切点不会移动或删除，补入的候选须通过邻近冲突检查。输出中的 `source_detector` 为 `transnetv2` 或 `joint`，原有渐变的 `span_refined` 表示是否修正起止范围。只有首次需要复核时才加载 AutoShot，随后在同一个工厂内复用。批处理前应确认两个模型就绪，否则可能在处理途中报错。

可在 PowerShell 当前会话设置视频检测偏好。仅查询元数据或只分析音频时不会因此启用视频。显式传入 `--shot-detector` 会覆盖两项环境设置，模型缺失会报错。使用 DirectML 时才需要设置设备编号。

```powershell
$env:FRAMESCOPE_SHOT_DETECTOR = "fusion"
$env:FRAMESCOPE_SHOT_DML = "1"
framescope analyze input.mp4 --events
framescope analyze input.mp4 --video --shot-detector builtin
```

Python 接口可复用模型，每次分析独立创建检测状态。

```python
from pathlib import Path
from framescope.analyzers.video.shots import shot_factory
from framescope.pipeline import VideoAnalysis

analysis = VideoAnalysis(shot_factory("fusion"))
for path in Path("videos").glob("*.mp4"):
    findings = list(analysis.analyze(path))
```

### 视频测量

逐帧模式下的 video.camera.transform 增加 vx_px_s、vy_px_s、rotation_deg_s 和 log_scale_s。依次表示分析图像每秒水平及垂直像素位移、每秒旋转角度和每秒对数尺度变化。图像向右、向下、顺时针为正。video.camera.pattern 以源时间间隔换算速率，阈值分别为对数尺度变化 0.20/s、旋转 8.75°/s、位移 8.75 分析像素/s。阈值仍受分辨率和纹理影响，图像变化不能单独证明物理机位运动。


默认解码第一条非封面视频流。多流文件可用 `--video --stream-index 1` 指定容器中的流编号。各处理器共享一次 CPU 解码，按原始方向转换为 8 位 RGB，默认等比缩小至宽度不超过 640 像素。

| 报告主题 | 含义 |
| --- | --- |
| video.timeline | 解码帧数、源时间区间、最大与最小帧间隔、末帧结束时间是否估算 |
| video.shot / video.transition | 连续镜头区间与硬切、淡入、淡出、渐变候选。渐变中点作为分段位置 |
| video.appearance | 按显示时长加权的亮度、对比度、饱和度、RGB 均值、16 桶亮度和 12 桶色相分布 |
| video.quality | 各技术指标的逐帧算术均值，不计算综合画质分 |
| video.quality.risk | 风险类型、源时间区间、检测指标、实测值、阈值和影响区域 |
| video.quality.frame | 详细模式下的逐帧测量值与局部区域数据 |
| video.motion / video.motion.interval | 稠密光流方向分布、九宫格速度、动静区间及区间内平均速度峰值 |
| video.camera / video.camera.patterns | 全局位移速度变化、画面变换模式计数、抖动候选。measured_pairs 为成功估计的帧对数，eligible_pairs 排除切点和局部突变，fit_fraction 为两者比值，无可用帧对时为 null |
| video.color / video.color.relationship | 按镜头统计的主辅色、颜色分布熵、色彩对比、相邻帧变化、冷暖与配色候选 |
| video.lighting / video.lighting.key | 暗部、中间调、亮部占比、近黑近白比例、灰度分位间距、九宫格明暗分布及高低调候选 |
| video.lighting.flicker | 连续反复变亮和变暗的候选区间 |

### 视觉显著性

启用 `--video` 后，`video.saliency` 汇总可定位帧数及显著区域竞争帧数。`video.saliency.frame` 默认约每半秒采样一次，并记录疑似突变帧。`--details` 输出每帧结果。

- 静态图融合 Lab 亮度、色度、多尺度局部纹理和频谱残差。运动图复用前向光流，扣除全局相似变换，估计失败时使用中位位移。无有效帧对或平坦画面时 motion_peak 为空。
- center 是全图响应平方加权的归一化质心。concentration 用归一化熵的补数表示集中程度。响应过弱时两者为空。regions 按权重排序，最多五个，box 的四个数依次为左、上、宽、高，原点在左上角，坐标相对分析画面归一化。
- competition 为次高区域与最高区域的权重比，达到 0.6 时标记竞争候选。多个突出区域之间的重心可能落在背景上。这些结果属于视觉线索推断，不代表主体身份或人的真实注视位置。

SDK 可通过回调消费低分辨率热图，最长边为 192 像素。原始矩阵不嵌入报告。

```python
from functools import partial
from pathlib import Path
from framescope.analyzers.video.saliency import Saliency
from framescope.pipeline import VideoAnalysis


def inspect(image, maps):
    print(image.index, maps.static.shape, maps.motion is not None, maps.combined.max())


results = list(
    VideoAnalysis(partial(Saliency, per_frame=True, on_maps=inspect)).analyze(
        Path("sample.mp4")
    )
)
```

### 技术画质

使用 `--video` 获取风险区间，加上 `--details` 可复核每一帧的指标。SDK 可用 `VideoAnalysis(partial(Quality, thresholds=QualityThresholds(freeze_us=750000), per_frame=True))` 调整冻结检测时长。Quality 与 QualityThresholds 由 `framescope.analyzers.video.quality` 导出。

| 检测范围 | 依据与解释 |
| --- | --- |
| 清晰度、模糊、噪声 | 拉普拉斯方差、多尺度 Tenengrad、梯度方向性和高频残差。defocus 与 motion_blur 是候选原因。axis_deg 为模糊轴，从画面右方向顺时针计，周期 180° |
| 曝光与色偏 | 黑白帧、明暗像素比例、近黑近白比例、低饱和中间调的通道差。白帧可同时满足过曝条件 |
| 压缩损伤 | 在缩放前的 8 位灰度图上抽取扫描线，检查 8 像素周期边界、阶梯渐变和强边缘两侧的反向振荡。图案与文字也可能触发 |
| 时序 | 完全相同的相邻帧标记 duplicate。与锚帧的 RGB 平均绝对差不超过 1 且持续至少 0.5 秒时标记 freeze，含锚帧。帧间隔达到最近最多 15 个间隔中位数的 2.5 倍且至少 80 毫秒时标记 cadence_gap，至少需 4 个历史间隔 |
| 抖动与闪烁 | 全局平移速度连续反向至少三次且各次变化不低于 25 分析像素/秒时提示 shake。flicker 使用光影模块的连续亮度反转规则 |

空间风险合并连续同类区间，value 保留首帧触发值。局部风险的 cells 从左上向右下按行编号 0–8，覆盖高光、暗部、噪声和模糊，区域变化时分段。时序风险的 value 表示持续时间、帧间隔、速度变化峰值或反向次数。静帧设计、可变帧率、色彩风格与复杂纹理需要人工复核。

### 运动与光影指标

指定 `--video --details` 可输出逐帧画面、色彩、光影及相邻帧的运动和几何估计。长视频建议先读取摘要。SDK 可从 `framescope.analyzers.video` 下的 motion、camera、color、lighting 子包分别导入 Motion、Camera、Color、Lighting，按需传入 VideoAnalysis。传入 `partial(Motion, per_frame=True)` 可单独启用运动明细。

- 运动使用 Farnebäck 稠密光流。每个区间从前帧 PTS 延伸到后帧 PTS，跳过疑似画面突变。速度单位为分析分辨率下的像素每秒，速度变化率取相邻区间的平均速率差除以中点时间差。八方向占比从向右开始顺时针排列，以全画面为分母。九宫格从左上起按行排列。
- 全局几何使用 LK 稀疏跟踪与 RANSAC 相似变换。位移以画面中心为基准，右、下为正，旋转以顺时针为正。compensated_error 为全局配准后重叠区域的灰度平均绝对差除以 255。特征不足时标记 unknown。抖动依据平移速度变化估计，快速变向也可能触发。画面变换无法唯一确定摄影机的物理运动。
- 色彩优先使用解码后的原尺寸 RGB。小于等于 16,384 像素的画面全量统计，大画面在最多 12,288 个网格内各取一个固定位置的像素，避免缩图将细小的互补色混成灰色。按 12 个色相区和 3 个中性色区统计，chromatic_fraction 与 neutral_fraction 提供两类面积占比。主色按显示时长加权，rgb_contrast 为各色区平均 RGB 的加权均方根离差。相邻帧颜色占比的总变差距离越小，色彩分布越稳定。冷暖倾向不代表实际色温。
- 光影按 8 位灰度 0–63、64–191、192–255 分区，近黑与近白分别为 0–4 和 251–255。闪烁候选要求相邻亮度差至少为全量程的 4%，连续反向至少三次，并排除疑似切镜。指标描述已解码的画面信号，不能据此还原现场照度或传感器动态范围。

亮度取 OpenCV 灰度均值，对比度取帧内灰度标准差，饱和度取 HSV 的 S 均值，均除以 255。直方图按总像素数归一化，色相统计排除低饱和及极暗像素。除压缩损伤和重复帧原分辨率复核外，画质指标针对分析分辨率，重复帧从第二张相同画面开始计。结果仅供复核，不适合直接判废或做 HDR 亮度测量。

```python
from pathlib import Path
from functools import partial
from framescope import Engine
from framescope.media import VideoReader
from framescope.pipeline import VideoAnalysis
from framescope.analyzers.video.appearance import Appearance
from framescope.analyzers.video.quality import Quality
from framescope.analyzers.video.shots import Shots

reader = VideoReader(Path("sample.mp4"))
first = reader.frame(0)
samples = reader.frames(step=10)
adaptive = reader.adaptive(max_gap_us=500_000, change=0.1)
report = Engine([VideoAnalysis(Shots, Appearance, Quality)]).analyze(reader.source)
```

按帧号读取从头顺序解码。按源时间调用 `reader.at_us(t)` 从关键帧定位，必要时回退到顺序解码。`timeline(reader.frames())` 使用 framescope.media.timeline 中的 timeline 函数按 PTS 建立左闭右开区间，保留负起点和非零起点。缺失或非递增的 PTS 会报错。末帧缺少时长时沿用前一帧间隔并标记估算。DTS 可通过 TimedFrame.dts_us 读取。audio_sample_at 按指定音频起点和采样率计算连续音轨上的样本偏移。

自定义视频处理器实现 push(image) 和 finish()，把创建新实例的工厂传给 VideoAnalysis。传入 `partial(Appearance, per_frame=True)` 可额外输出逐帧统计，报告大小随帧数增长。

## 开发

- src/framescope/core/contracts.py 定义数据契约，engine.py 只依赖分析器协议和契约。
- 独立分析器放在 analyzers/，模型及外部工具依赖由具体实现管理。仅加载可信的本地代码。
- 运行 `uv run ruff check .`、`uv run ruff format --check .` 和 `uv run pyright` 检查代码。

[系统架构](ARCHITECTURE.md)

仓库不包含媒体、模型权重或 FFmpeg 二进制文件。

## License

Apache-2.0

