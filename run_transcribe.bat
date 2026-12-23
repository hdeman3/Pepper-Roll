@echo off
chcp 65001 >nul
set "ROOT=%~dp0"
set "PY=python"
if exist "%ROOT%.venv\Scripts\python.exe" set "PY=%ROOT%.venv\Scripts\python.exe"
if "%~1"=="" (
  echo 用法: run_transcribe.bat ^<音频或目录^> [其他参数...]
  exit /b 1
)
"%PY%" "%ROOT%infer.py" --task transcribe --sub_formats "srt,vtt,lrc" %*
