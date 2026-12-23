![head-p](head-p.png)

蛋卷胡椒 日文转录使用说明
================================

一、操作流程
----------
选择合适的bat
  2G-4G显存_1并行_60s.bat     2G-4G 显存或要求最稳
  4G显存_2并行_60s.bat        4G 显存
  6G-8G显存_4并行_100s.bat    6G-8G 显存
  12G以上显存_8并行_150s.bat  12G 及以上显存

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


三、常见问题
------------
- 首次启动要等几秒：程序在解压，属正常现象
- 杀毒软件提示风险：单文件程序的常见误报，添加信任即可
- 显存不足或转录报错：换并行数更小的 bat，或调小 haas_config.json 里的
  workers / chunk_seconds
- 想确认有没有用上显卡：运行 infer.exe --doctor，看到 DmlExecutionProvider 即正常
- 日志出现“降级提示”：显卡不可用或并行过高，已自动改用 CPU 或降低并行数，
  继续等它跑完即可
