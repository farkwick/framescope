# FrameScope · 帧洞察

本地多媒体分析引擎。输入素材，输出含源时间、目标轨迹、画面描述和对白的 JSON。分析器按需启用，不执行剪辑或渲染。

## 快速开始

使用 Python 3.11+、uv 和 PATH 中的 FFmpeg、ffprobe。以下示例在 PowerShell 7.4+ 运行。安装后激活环境，按需安装本地模型。基础测量不需要模型。

```powershell
uv sync --locked --extra onnx --extra speech
.\.venv\Scripts\Activate.ps1
framescope analyze input.mp4
framescope analyze input.mp4 --video --events > report.json
framescope review report.json --output review.html --media input.mp4
```

不加选项只探测媒体信息。`--video` 启用基础画质、色彩、运动与运镜测量，`--details` 可增加逐帧结果。单独使用 `--semantics`、`--track` 或 `--depth` 不会附带这组测量。新输出目录和查验页不得覆盖已有路径。查验页的可选视频须在同一目录且浏览器支持其编码。

## 向画面提问

本地 Ollama 默认端口为 11434。`ask`、`locate`、`target` 默认使用 `qwen3-vl:2b`，支持 `--vision-model` 和 `--ollama-port`。以下命令只读取画面。

```powershell
framescope ask input.mp4 "画面中的人物在做什么？"
framescope ask input.mp4 "手中物体是什么颜色？" --frame 120
framescope ask input.mp4 "人物举起右手" --find --first --window-ms 300
framescope locate input.mp4 "最右边的人手上的物体" --frame 120 --refine-location
```

`ask` 默认按镜头分窗，每窗约 4 秒，抽取首、中、尾最多三帧，返回分窗证据及汇总。单帧查询使用从 0 起算的帧号，也可直接输入图片。`--find` 默认每窗约 1 秒，读取 `video.query.window` 中状态为 `match` 的候选区间和证据帧。时间为源时间轴微秒，区间左闭右开。`--first` 在第一处匹配后停止推理。短动作可能漏检，缩短窗口会增加调用次数。未命中仅代表采样时未发现。

`locate` 返回归一化的左、上、右、下坐标。`--refine-location` 将原图局部与全景一同复查，最多处理四个候选。复查失败或不确定时保留初框，使用前检查 `checks`，其中 IoU 只衡量两次框的一致程度。该选项也可用于 `target --query`，有歧义的初始框需重新指定。

## 指定目标

```powershell
framescope target input.mp4 --query "穿红衣服的人" --objects --refine-masks --mask-dir masks > target.json
framescope target input.mp4 --start-frame 20 --box 0.1 0.2 0.5 0.9 > box.json
framescope review target.json --output target.html
```

文本查询需本地 Ollama，`target` 默认使用 `qwen3-vl:2b`。框选按解码画面归一化的左、上、右、下坐标，起始帧从 0 计数。仅框选可用 OpenCV 运行。多个初始匹配返回 `ambiguous` 及候选框，选择后用相应帧号和框重新运行。

`--objects` 使用 RF-DETR 校正掩码和恢复短暂漏检，`--refine-masks` 需同时开启它。默认在锁定目标的镜头结束时停止。可配合文本或检测器使用 `--link-shots` 搜索后续镜头。外观相似度不能确认身份。`video.target.frame` 提供时间、状态、位置与可选的二值 PNG 文件名。缺失帧不生成掩码。

## 语音与时序

```powershell
framescope analyze input.mp4 --audio
framescope analyze input.mp4 --speech-model C:\models\whisper-small --language zh --events > speech.json
framescope events report.json > indexed.json
```

`--audio` 提供基础电平、静音与音频时间轴。`--speech-model` 指向本地 Faster Whisper 模型目录，提供分段与单词时间。`--events` 根据现有音视频流启用基础音频测量和镜头划分，关联已请求的语义、轨迹、动作和对白证据。离线 `events` 复用已有结果，不重新解码或调用模型。

## 镜头切分

默认使用轻量内置检测器。可显式指定 `--shot-detector builtin` 只做切镜，或安装 TransNetV2。边界使用源时间戳。

```powershell
framescope models register manifests/transnetv2.json
framescope models install transnetv2@4b2cef0e
framescope analyze input.mp4 --shot-detector transnetv2
```

## 本地模型管理与推理

### 推理设备

- 主体检测、姿态和深度默认使用 `--device auto`。需验证 CUDA 时指定 `--device cuda`，不支持时将报错。跟踪中的匹配与轨迹计算仍在 CPU 上运行。
- TransNet V2 使用 ONNX Runtime，自动优先 CUDA，初始化失败时改用 CPU。镜头模型显式指定 DirectML 时保留该选择。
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

- `--depth` 默认每 500 ms 采样。深度和目标按源时间网格选取到达采样点的首帧，相邻帧明显突变时立即采样并从该帧重新计时。设 `--depth-ms 0` 逐帧推理。`--details` 不改变采样间隔。未指定深度分析时不加载模型。
- `--depth-dir` 自动启用深度分析。使用新目录，防止覆盖旧结果。每个样本按零起始帧号保存未归一化的 float32 NPY 预测、近白远黑的 16 位 PNG、远中近分区图（0/127/254）和深度突变掩码。图像与分析分辨率对齐，默认宽度上限为 640。模型输入长边为 518，短边按比例取最接近的 14 的倍数。
- `video.depth` 记录模型版本、设备和有效样本数。`video.depth.frame` 对应被采样的那一帧。相对深度响应越大越近，按帧内第 2 和 98 百分位截断归一化。近纯色输入或响应接近常量时保留 NPY 和原因，跳过分层。
- `bands` 将相对深度分成远、中、近三段，按分区统计可见面积和颜色等信息。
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

- `--objects` 可与 `--depth` 同时使用。默认每 500 ms 采样，明显突变时额外采样。指定 `--objects-ms 0` 逐帧推理。默认 `--score 0.5`，取值在 0 与 1 之间。支持 COCO 80 类，输入缩放为 312×312，结果映射回分析帧。
- `video.objects` 汇总采样数、累计实例数及类别。`video.objects.frame` 记录当前帧实例、类别 ID、分类分数、归一化检测框（左、上、宽、高）、掩码质心、面积占比、触边状态。实例编号从 1 开始，仅在当前帧有效。累计数会重复计入跨帧出现的对象。
- `primary_candidate` 是面积占比最大的实例编号，无实例时为空。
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

`video.action.phase` 提供加速、持续、减速、停顿、准备与收势候选。`video.action.moment` 提供峰值与转向候选。frame 和 span 与主体运动采用相同约定。`video.action.periodic` 要求至少四个间隔相近的峰值。以上是运动学线索，不能直接确认起跳、落地等动作语义。不同主体的区间可重叠。

## 本地视觉语义

启动本地 Ollama，预先安装支持图像的模型。推荐在服务端设定 `OLLAMA_NO_CLOUD=1`。默认使用 127.0.0.1 的 11434 端口和 `qwen3-vl:4b`，可通过 `--ollama-port` 和 `--vision-model` 指定。分析不会拉取模型。

```bash
framescope analyze clip.mp4 --semantics
framescope analyze clip.mp4 --semantics --track --ollama-port 11435 --device cpu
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

镜头检测结束后，语义模块二次顺序解码同一视频流。每个镜头按源时间划分窗口，默认每 4 秒分段，选取首尾和内部运动峰值帧（需加 `--video`），缺少有效峰值时选择接近中点的帧。相同帧去重，选帧最长边不超过 448 像素。有多个相隔至少 250 毫秒的内部运动峰值时可补选次峰。使用 `--semantics --track` 时，连续的逐帧追踪结果还会触发主体检测中断、重新检出和轨迹转向的选帧。每窗常规采样最多 8 帧，检测中断不能证明遮挡。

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
- `description` 是模型推断。`evidence` 记录帧号、源时间戳、选帧依据及可用的检测与运动结果。报告不嵌入图像。稀疏选帧可能错过瞬时动作，时间区间指采样范围，不能当作精确事件边界。

模型未安装、输出截断或结构校验失败时报告错误。SDK 可向 `Semantics` 注入实现 `VisionSession` 的其他本地推理后端。后端提供 `model` 与 `generate(images, prompt, schema)`，接收有序 JPEG 字节列表并返回符合契约的 JSON 字符串。可选的 `max_images` 声明单次图像上限，至少为 2，默认 3。当前 Ollama 适配器每次最多 3 帧，按需发送代表帧、窗口和细节，画面文字可能触发额外校验。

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

## 开发

- src/framescope/core/contracts.py 定义数据契约，engine.py 只依赖分析器协议和契约。
- 独立分析器放在 analyzers/，模型及外部工具依赖由具体实现管理。仅加载可信的本地代码。
- 运行 `uv run ruff check .`、`uv run ruff format --check .` 和 `uv run pyright` 检查代码。

[系统架构](ARCHITECTURE.md)

仓库不包含媒体、模型权重或 FFmpeg 二进制文件。

## License

Apache-2.0

