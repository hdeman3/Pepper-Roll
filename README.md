![head-p](head-p.png)

Pepper-Roll 日文转录使用说明
================================
https://t.me/+SbJNcKTLKxw0YmRl  问题收集和交流


一、操作流程
----------
按照显存选择合适的bat

显卡不可用时会自动改用 CPU，速度较慢但能正常完成

显存只是作为参考，如果可以承受更高的参数也可以拿来用

不确定就用 run_transcribe.bat

把文件夹拖动到.bat触发转录，等待字幕文件在源目录中产生

二、常用参数
--------------------
命令行或推荐 bat 里传入的参数优先于配置文件
也就是说对cofig参数的修改只有使用run_transcribe.bat才会生效

  --output_dir 目录          输出到指定目录（默认音频同目录）
  
  --overwrite                覆盖已有字幕
  
  --sub_formats srt,vtt,lrc,txt  选择输出格式
  
  --no_raw_words             不生成 raw\*.words.jsonl
  
  --version                  查看版本
  
  --doctor                   查看显卡与运行环境

想微调可编辑同目录 haas_config.json（用记事本改完保存即可）：

  workers / chunk_seconds / threads  留 null = 自动；填数字 = 手动指定
  
  line_max_chars / line_max_duration_s / line_gap_s
  
 字幕分行设置，默认 80 / 10 秒 / 1.2 秒


三、开发者说明
--------------

### 环境与运行
- Python 3.10+，依赖 `numpy`、`av`
- 推理后端按显卡只装一个：
  - NVIDIA：`onnxruntime-gpu`（CUDA）
  - Windows AMD / Intel / NVIDIA：`onnxruntime-directml`（DirectML）
  - 纯 CPU / macOS：`onnxruntime`
- 安装：

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -U pip
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m pip install onnxruntime-directml
```

- 模型从 https://huggingface.co/third-intelligence/Haas-ja-v1.5-ONNX 下载，放到 `models/Haas-ja-v1.5-int8` 或 `models/Haas-ja-v1.5-fp16`；也可用 `infer.py --download_model int8` 下载（模型不进 Git）
- 直接运行：`.venv\Scripts\python infer.py "foo.mp3"`，或 `python transcribe.py`（等价入口）
- 检查环境：`.venv\Scripts\python infer.py --doctor`

### 目录
- `haas_transcribe/`：核心代码
  - `cli.py` 命令行 / 任务调度 / 自动档位与降级
  - `backend.py` ONNX 推理、TDT token 时间戳、字幕行切分
  - `subtitles.py` LRC/SRT/VTT/TXT 输出与 raw words 导出
  - `config.py` 读取 `haas_config.json`
  - `runtime.py` 模型/运行时探测、显存检测、provider 诊断
  - `download.py` 模型下载
- `haas_runtime/ondevice/`：来自 Haas-ASR 的本地推理运行时源码（Apache-2.0）
- `packaging/`：构建单文件 exe 与组装发布包
- `infer.py` / `transcribe.py`：命令行入口

### 配置与兼容
- 参数优先级：命令行或档位 bat 显式传入 > `haas_config.json` > 按设备/显存自动预设
- `auto` provider 顺序：`CUDA → DirectML → OpenVINO → QNN → XNNPACK → CPU`
- 兼容旧项目参数：`--device`、`--compute_type`、`--task`、`--enable_batching`、`--console` 等会接受；GPU 下 `--compute_type=int8*` 映射为低显存保守档（`workers=1, chunk=60s, threads=4`），`--enable_batching` 仍按检测显存自动选档；未知参数打印提示后忽略
- 自动档位（DirectML）：≤3G → `1/60/4`，≤5G → `2/60/4`，<12G → `4/100/4`，≥12G → `8/150/4`

### 打包 Windows 发布包

```powershell
.venv\Scripts\python -m pip install pyinstaller pillow
.venv\Scripts\python packaging\build_infer_exe.py
.venv\Scripts\python packaging\make_release.py --skip-build
```

- `build_infer_exe.py`：生成单文件 `dist/infer.exe`，图标使用 `icon.png`
- `make_release.py`：组装 `release/Haas-Transcribe-win-x64/` 和 zip（exe + 模型 + `haas_config.json` + 各 bat + `README.txt` + `LICENSES.txt`）

### 许可证
本项目代码采用 Apache-2.0（见 `LICENSE`、`NOTICE`）；`haas_runtime/` 与 Haas-ja-v1.5 模型来自 Third Intelligence 的 Haas-ASR，同为 Apache-2.0。发布包中的第三方组件声明与许可全文合并为 `LICENSES.txt`。

四、常见问题
------------
- 首次启动要等几秒：程序在解压，属正常现象
- 杀毒软件提示风险：单文件程序的常见误报，添加信任即可
- 显存不足或转录报错：换并行数更小的 bat，或调小 haas_config.json 里的
  workers / chunk_seconds
- 想确认有没有用上显卡：运行 infer.exe --doctor，看到 DmlExecutionProvider 即正常
- 日志出现“降级提示”：显卡不可用或并行过高，已自动改用 CPU 或降低并行数，
  继续等它跑完即可
