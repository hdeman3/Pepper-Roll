#!/usr/bin/env python3
"""Assemble a shareable Windows release folder/zip.

Usage:
    .venv\\Scripts\\python.exe packaging\\make_release.py
    .venv\\Scripts\\python.exe packaging\\make_release.py --skip-build --no-model --no-zip
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true", help="reuse existing dist/infer.exe")
    ap.add_argument("--no-model", action="store_true", help="do not copy models/")
    ap.add_argument("--no-zip", action="store_true", help="do not create zip")
    ap.add_argument("--variant", default="int8", choices=["int8", "fp16"])
    ap.add_argument("--out", default=None, help="release output directory (default: <project>/release)")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    pkg = root / "packaging"
    out_dir = Path(args.out).resolve() if args.out else root / "release"
    rel_name = "Haas-Transcribe-win-x64"
    rel_dir = out_dir / rel_name

    if not args.skip_build:
        print("[release] building infer.exe ...")
        code = subprocess.call([sys.executable, str(pkg / "build_infer_exe.py")], cwd=str(root))
        if code != 0:
            return code
    exe = root / "dist" / "infer.exe"
    if not exe.is_file():
        print(f"[release] missing {exe}; build first", file=sys.stderr)
        return 1

    if rel_dir.exists():
        shutil.rmtree(rel_dir)
    rel_dir.mkdir(parents=True)

    shutil.copy2(exe, rel_dir / "infer.exe")
    readme_text = (root / "README.md").read_text(encoding="utf-8")
    # README.txt in the release is plain text: drop the Markdown header image line.
    readme_text = "\n".join(
        line for line in readme_text.splitlines() if "head-p.png" not in line
    ).lstrip() + "\n"
    (rel_dir / "README.txt").write_text(readme_text, encoding="utf-8")
    license_parts = [
        "Haas-Transcribe 许可与第三方声明",
        "================================",
        "",
        (root / "NOTICE").read_text(encoding="utf-8").strip(),
        "",
        (pkg / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8").strip(),
        "",
        "Apache License 2.0 全文",
        "-----------------------",
        "",
        (root / "LICENSE").read_text(encoding="utf-8").strip(),
        "",
    ]
    (rel_dir / "LICENSES.txt").write_text("\n".join(license_parts), encoding="utf-8")

    bat = (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "if \"%~1\"==\"\" (\r\n"
        "  echo 用法: run_transcribe.bat ^<音频或目录^> [其他参数...]\r\n"
        "  exit /b 1\r\n"
        ")\r\n"
        "\"%~dp0infer.exe\" --task transcribe --sub_formats \"srt,vtt,lrc\" %*\r\n"
    )
    # Content already contains Windows CRLF; write bytes so text mode does not double the \r.
    (rel_dir / "run_transcribe.bat").write_bytes(bat.encode("utf-8"))
    presets = [
        (
            "2G-4G显存_1并行_60s.bat",
            "2G-4G显存或要求最稳 1并行 60s",
            "--haas_provider auto --haas_workers 1 --haas_chunk_seconds 60 --haas_threads 4",
        ),
        (
            "4G显存_2并行_60s.bat",
            "4G显存稳妥 2并行 60s",
            "--haas_provider auto --haas_workers 2 --haas_chunk_seconds 60 --haas_threads 4",
        ),
        (
            "6G-8G显存_4并行_100s.bat",
            "6G-8G显存 4并行 100s",
            "--haas_provider auto --haas_workers 4 --haas_chunk_seconds 100 --haas_threads 4",
        ),
        (
            "12G以上显存_8并行_150s.bat",
            "12G以上显存 8并行 150s",
            "--haas_provider auto --haas_workers 8 --haas_chunk_seconds 150 --haas_threads 4",
        ),
    ]
    for filename, desc, extra in presets:
        content = (
            "@echo off\r\n"
            "chcp 65001 >nul\r\n"
            "if \"%~1\"==\"\" (\r\n"
            f"  echo {desc}\r\n"
            "  echo 用法: 把音频文件或目录拖到本 bat 上\r\n"
            "  exit /b 1\r\n"
            ")\r\n"
            f"\"%~dp0infer.exe\" --task transcribe --sub_formats \"srt,vtt,lrc\" {extra} %*\r\n"
        )
        (rel_dir / filename).write_bytes(content.encode("utf-8"))

    import json

    config_template = {
        "_说明": "workers/chunk_seconds/threads 为 null 时按设备与显存自动选择；填数字则覆盖自动预设。命令行或档位 bat 显式传入的参数优先级更高。chunk_seconds 控制单块音频长度（越大越吃显存，一般 60-200）。",
        "provider": "auto",
        "workers": None,
        "chunk_seconds": None,
        "threads": None,
        "line_max_chars": 80,
        "line_max_duration_s": 10.0,
        "line_gap_s": 1.2,
        "line_min_duration_s": 1.0,
        "line_soft_break_chars": 10,
        "line_merge_chars": 5,
        "line_merge_gap_s": 1.6,
    }
    (rel_dir / "haas_config.json").write_text(
        json.dumps(config_template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if not args.no_model:
        model_name = f"Haas-ja-v1.5-{args.variant}"
        src = root / "models" / model_name
        if not src.is_dir():
            print(f"[release] model not found: {src} (use --no-model to skip)", file=sys.stderr)
            return 1
        shutil.copytree(src, rel_dir / "models" / model_name)

    print(f"[release] folder: {rel_dir}")
    if not args.no_zip:
        zip_path = shutil.make_archive(str(out_dir / rel_name), "zip", root_dir=str(out_dir), base_dir=rel_name)
        print(f"[release] zip   : {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
