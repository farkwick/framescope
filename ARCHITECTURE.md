# FrameScope 架构

FrameScope 在本地分析多媒体素材，输出结构化分析报告。

| 层级 | 组件 | 职责 |
| --- | --- | --- |
| L1 | 接入层 | 通过统一接口提交分析任务、读取报告 |
| L2 | 核心引擎 | 编排分析器，汇总结果 |
| L3 | 基础设施 | 提供媒体管线、模型管理和任务调度 |
| L4 | 分析器插件 | 分析视觉、运动、声音、语义和技术质量 |
| L5 | 证据融合 | 按源素材时间轴对齐分析结果，交叉验证并保留来源与置信度 |

## 模型基础设施

L3 的 [models](src/framescope/infrastructure/models) 包管理本地模型。Registry 管理版本清单，ModelStore 负责显式安装及文件校验，Runtime 通过 Provider 加载 Session。分析器自行处理输入预处理、输出解释和可选能力降级。ONNX Session 接收具名张量。VisionSession 接收选帧 JPEG、提示与结构化输出契约，默认通过本机回环地址访问 Ollama。语义分析在镜头边界确定后按源时间码二次解码，拼接同一时间点的视觉证据。

可通过 `Runtime(providers={"backend-name": provider})` 注入其他后端。模型清单的 backend 字段选择实现。Session 的生命周期由调用方的上下文管理器约束。

AudioReader 按源时间戳分块解码。AudioAnalysis 在原采样率下分析电平、节奏、频谱和立体声关系，按需调用 FFmpeg 对所选音轨进行全程响度测量。节奏与结构分析在连续块间保留上下文，遇到时间戳空档时重置。

音频模型通过 SpeechSession、Embedder、AudioMatcher 和 Separator 协议注入。转录和说话人分组使用 16 kHz 单声道，声音语义使用 48 kHz 单声道，分轨适配器接收 44.1 kHz 双声道。结果映射回源时间轴。事件融合分别记录语义区间重叠和起音、拍点相对动作峰值的偏差。

[时序事件融合](src/framescope/fusion/temporal) 直接读取 Report，按源时间、镜头和轨迹关联证据，输出独立的 temporal.events 分析层。它不依赖解码器或推理会话，重复执行时替换已有事件层。

## 输出契约

[Report](src/framescope/core/contracts.py) 按分析器名称和版本组织结果。每条结果区分观测与推断，可附带源素材时间区间和置信度。Python SDK 返回报告对象，CLI 输出 JSON。
