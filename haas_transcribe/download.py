"""Download Haas-ja-v1.5 ONNX model files (int8 / fp16) with resume support."""

from __future__ import annotations

import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = "third-intelligence/Haas-ja-v1.5-ONNX"
DEFAULT_BASE = "https://huggingface.co"

MODELS: dict[str, dict[str, int]] = {
    "int8": {
        "config.json": 829,
        "decoder.bin": 25019004,
        "decoder_joint.onnx": 7893705,
        "decoder_step.onnx": 25046229,
        "encoder.onnx": 1046376,
        "encoder_stream.onnx": 1571317,
        "encoder_stream_fast.onnx": 1051035,
        "encoder_weights.bin": 655100928,
        "mel_filterbank.f32": 131584,
        "mel_window.f32": 1600,
        "speaker.onnx": 51206672,
        "tokenizer.json": 405686,
        "vocab.json": 23661,
    },
    "fp16": {
        "config.json": 829,
        "decoder.bin": 25019004,
        "decoder_joint.onnx": 7893705,
        "decoder_step.onnx": 25046229,
        "encoder.onnx": 591746,
        "encoder_stream.onnx": 984456,
        "encoder_stream_fast.onnx": 594295,
        "encoder_weights.bin": 1241037824,
        "mel_filterbank.f32": 131584,
        "mel_window.f32": 1600,
        "speaker.onnx": 51206672,
        "tokenizer.json": 405686,
        "vocab.json": 23661,
    },
}


def _download_file(url: str, dest: Path, expected_size: int, opener, retries: int = 3) -> bool:
    if dest.is_file() and dest.stat().st_size == expected_size:
        print(f"[skip] {dest.name} ({expected_size / 1e6:.1f} MB)")
        return True
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            have = part.stat().st_size if part.is_file() else 0
            if have > expected_size:
                part.unlink()
                have = 0
            headers = {"User-Agent": "haas-transcribe-downloader/1.0"}
            if have:
                headers["Range"] = f"bytes={have}-"
            req = urllib.request.Request(url, headers=headers)
            with opener.open(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if have and status == 206 else "wb"
                if mode == "wb":
                    have = 0
                total = expected_size
                print(f"[down] {dest.name} ({have / 1e6:.1f}/{total / 1e6:.1f} MB)", flush=True)
                last = time.time()
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        if time.time() - last > 1.0:
                            print(f"       {dest.name}: {have / 1e6:.1f}/{total / 1e6:.1f} MB", flush=True)
                            last = time.time()
            if part.stat().st_size == expected_size:
                if dest.exists():
                    dest.unlink()
                part.rename(dest)
                print(f"[ok]   {dest.name}", flush=True)
                return True
            print(f"[warn] {dest.name}: size {part.stat().st_size} != {expected_size}", flush=True)
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            print(f"[warn] {dest.name} attempt {attempt}/{retries} failed: {exc}", flush=True)
            time.sleep(1.5 * attempt)
    return False


def download_model(
    variant: str,
    dest_root: str | os.PathLike,
    *,
    mirror: str | None = None,
    proxy: str | None = None,
) -> int:
    if variant not in MODELS:
        print(f"unknown model variant: {variant}", file=sys.stderr)
        return 2
    base = (mirror or os.environ.get("HF_ENDPOINT") or DEFAULT_BASE).rstrip("/")
    name = f"Haas-ja-v1.5-{variant}"
    dest_dir = Path(dest_root) / name
    dest_dir.mkdir(parents=True, exist_ok=True)
    if proxy:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        )
    else:
        opener = urllib.request.build_opener()
    files = MODELS[variant]
    print(f"[haas] downloading {name} -> {dest_dir} (base={base})", flush=True)
    for filename, size in files.items():
        url = f"{base}/{REPO}/resolve/main/{name}/{filename}"
        if not _download_file(url, dest_dir / filename, size, opener):
            print(f"[haas] failed: {filename}", file=sys.stderr)
            return 1
    print(f"[haas] model ready: {dest_dir}", flush=True)
    return 0
