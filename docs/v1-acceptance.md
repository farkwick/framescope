# FrameScope 1.0.0 本地交付记录

版本在本机冻结。打开交付目录的 index.html，保持 field.mp4 在旁边。播放器下方可切镜头，右侧记录可定位画面，下方展示全片示波图与所选证据。field.json 为同次分析的完整报告。样片仅用于本地查验，软件包不含媒体或模型权重。

## 验收记录

| 项目 | 结果 | 适用范围 |
| --- | --- | --- |
| 源信号 | 8 位、10 位小端、12 位大端的平面 YUV 测试通过 | 已检查行填充、有限范围、全范围和未标范围。传递标签覆盖 BT.709、PQ、HLG |
| 镜头级融合 | 同一跨切点证据分别裁入两个镜头，引用保持一致 | 按源 PTS 计算，区间左闭右开。该检查不测唇音同步 |
| 长片回归 | 6,000 帧，2,551 条结果，优化前后解析值逐项相等 | 本机 160×90、10 fps、600 秒合成测试图及静音音轨，未启用神经模型和逐帧详情 |
| 单独运行 | 基线 73.20 秒，优化后 66.83 秒，进程树采样峰值约 112.23 MiB | 每 50 ms 采样一次，含启动器和子进程。基线的内存计数不完整，不计算节省比例。并发任务争用时另一次耗时 149.15 秒 |
| 报告输出 | 重定向 JSON 从 3,296,936 字节降到 1,456,162 字节 | 去掉格式缩进并分批序列化。结果集仍随镜头、事件和明细数量增长 |
| 工程检查 | 289 项测试通过，Ruff、Pyright、锁文件检查通过 | Windows、CPython 3.14。可选模型和其他平台未穷举 |
| 安装验证 | 从源码分发包构建 wheel，干净虚拟环境安装后分析样片、导出 schema、生成 HTML | 基础安装需能够调用 ffprobe，响度计量另需 ffmpeg。浏览器验证使用 Edge |

## 本机实拍组合样片

field.mp4 取自工作区 validation23，时长 7.75 秒，含 186 帧和双声道音轨。启用本机 RF-DETR，得到 3 个镜头、17 段运镜、27 条轨迹。轨迹编号不是对象去重计数。24 条画质风险是候选，不能直接当作拍摄缺陷。建议先跳到第二个镜头 3.333 秒，比较画面、色板和局部模糊提示。

```powershell
framescope analyze field.mp4 --events --scopes --cinematography --audio-profile --loudness --track-support --device cpu > example.json
framescope review example.json --output example.html --media field.mp4
```

基础安装可用 `framescope analyze field.mp4 --events --scopes --audio-profile --loudness > base.json`，不加载跟踪模型。无音轨文件只用 `--events --scopes`。源素材引擎输出字段见 README，schema.json 定义报告外层结构，分析器版本独立演进。

## 使用边界

不据本次结果承诺长时 4K、多模型并发或其他机器的资源上限。示波图测量 RGB8，不能替代 HDR 母版校验。运动、跟随、对白遮蔽及声音来源均为候选。实拍样片未提供所有指标的独立真值，本次验证不能推算综合准确率。
