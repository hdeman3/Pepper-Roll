"""Command-line entry point for standalone Haas transcription."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from . import __version__, runtime
from .backend import HaasBackend, transcribe_file_task
from .subtitles import (
    SUB_WRITERS,
    Segment,
    dump_chars,
    dump_raw_words,
    dump_segments,
    enforce_segment_timeline,
)

DEFAULT_AUDIO_SUFFIXES = "mp3,wav,flac,m4a,aac,ogg,wma,mp4,mkv,avi,mov,webm,flv,wmv"
DEFAULT_SUB_FORMATS = "srt,vtt,lrc"


@dataclass
class TranscribeTask:
    audio_path: str
    sub_prefix: str
    sub_formats: list[str]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="haas-transcribe",
        description="Haas-ja-v1.5 ONNX 日语转写（只做转写，不依赖 VAD / Whisper；输出兼容现有翻译流程）",
    )
    hidden = argparse.SUPPRESS
    p.add_argument("inputs", nargs="*", help="音频/视频文件或目录")
    p.add_argument("--output_dir", default=None, help="统一输出到指定目录（默认写到音频同目录）")
    p.add_argument("--overwrite", action="store_true", default=False, help="覆盖已有字幕")
    p.add_argument("--audio_suffixes", default=DEFAULT_AUDIO_SUFFIXES, help=hidden)
    p.add_argument("--sub_formats", default=DEFAULT_SUB_FORMATS, help="字幕格式，默认 srt,vtt,lrc")
    p.add_argument("--task", default="transcribe", choices=["transcribe", "translate"], help=hidden)
    p.add_argument("--dump_segments", default=None, help=hidden)
    p.add_argument("--dump_chars", default=None, help=hidden)
    p.add_argument("--no_raw_words", action="store_true", default=False, help="不写 raw/*.words.jsonl")
    p.add_argument("--doctor", action="store_true", default=False, help="查看运行环境")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--haas_config", default=None, help="自定义参数 JSON 配置文件（默认 exe 同目录 haas_config.json）")
    p.add_argument("--log_level", default="INFO", help=hidden)
    p.add_argument("--download_model", nargs="?", const="auto", default=None,
                   choices=["auto", "int8", "fp16"], help="下载 Haas ONNX 模型后退出")
    p.add_argument("--download_dir", default=None, help="下载目录（默认 exe 同目录 models）")
    p.add_argument("--download_mirror", default=None, help="镜像站，如 https://hf-mirror.com")
    p.add_argument("--download_proxy", default=None, help="下载代理，如 http://127.0.0.1:10090")

    p.add_argument("--haas_model_dir", "--model_name_or_path", dest="haas_model_dir", default=None, help=hidden)
    p.add_argument("--haas_runtime_dir", default=None, help=hidden)
    p.add_argument("--haas_provider", default=None, help="dml / cpu / cuda，默认 auto")
    p.add_argument("--haas_workers", type=int, default=None, help="并行文件数，默认按设备自动选择")
    p.add_argument("--haas_chunk_seconds", type=float, default=None, help="音频分块秒数，默认按设备自动选择")
    p.add_argument("--haas_line_max_chars", type=int, default=None, help="单行最大字数（默认 80 或配置文件）")
    p.add_argument("--haas_line_max_duration_s", type=float, default=None, help="单行最大时长（秒，默认 10 或配置文件）")
    p.add_argument("--haas_line_gap_s", type=float, default=None, help=hidden)
    p.add_argument("--haas_line_min_duration_s", type=float, default=None, help="单行最短显示时长（秒，默认 1.0 或配置文件）")
    p.add_argument("--haas_line_soft_break_chars", type=int, default=None, help="句末标点触发断行的最少字数（默认 10 或配置文件）")
    p.add_argument("--haas_line_merge_chars", type=int, default=None, help="短句双向合并字数阈值（默认 5 或配置文件）")
    p.add_argument("--haas_line_merge_gap_s", type=float, default=None, help="短句双向合并最大间隔秒数（默认 1.6 或配置文件）")
    p.add_argument("--haas_decoder", choices=["native", "onnx"], default="native", help=hidden)
    p.add_argument("--haas_threads", type=int, default=None, help=hidden)

    p.add_argument("--device", default="auto", help=hidden)
    p.add_argument("--compute_type", default="auto", help=hidden)
    p.add_argument("--generation_config", default=None, help=hidden)
    p.add_argument("--merge_segments", dest="merge_segments", action="store_true", default=None, help=hidden)
    p.add_argument("--no_merge_segments", dest="merge_segments", action="store_false", help=hidden)
    p.add_argument("--merge_max_gap_ms", type=int, default=None, help=hidden)
    p.add_argument("--merge_max_duration_ms", type=int, default=None, help=hidden)
    p.add_argument("--smart_split_with_vad", default=None, help=hidden)
    p.add_argument("--target_chunk_duration_s", type=float, default=None, help=hidden)
    p.add_argument("--vad_threshold", type=float, default=None, help=hidden)
    p.add_argument("--vad_min_speech_duration_ms", type=int, default=None, help=hidden)
    p.add_argument("--vad_min_silence_duration_ms", type=int, default=None, help=hidden)
    p.add_argument("--vad_speech_pad_ms", type=int, default=None, help=hidden)
    p.add_argument("--console", action="store_true", default=False, help=hidden)
    p.add_argument("--enable_batching", action="store_true", default=False, help=hidden)
    p.add_argument("--batch_size", type=int, default=None, help=hidden)
    p.add_argument("--max_batch_size", type=int, default=None, help=hidden)
    return p


def _filter_unknown_args(parser: argparse.ArgumentParser, argv: list[str]) -> tuple[list[str], list[str]]:
    """Drop unrecognized options so a replacement exe stays tolerant of extra args.

    For an unknown option written as ``--foo value``, the following token is also
    ignored when it does not point to an existing path; otherwise a value would
    be mistaken for an input file. Existing paths are kept as inputs so
    ``--unknown_flag audio.mp3`` still transcribes audio.mp3.
    """
    known = parser._option_string_actions

    def is_known(name: str) -> bool:
        if name in known:
            return True
        if name.startswith("--"):
            matches = [opt for opt in known if opt.startswith(name)]
            return len(matches) == 1
        return False

    out: list[str] = []
    ignored: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            out.extend(argv[i:])
            break
        if tok.startswith("-") and tok != "-":
            name, sep, _ = tok.partition("=")
            if is_known(name):
                out.append(tok)
                i += 1
                continue
            ignored.append(tok)
            if not sep and i + 1 < len(argv):
                nxt = argv[i + 1]
                if (not nxt.startswith("-") and not os.path.exists(os.path.expanduser(nxt))):
                    ignored.append(nxt)
                    i += 1
            i += 1
            continue
        out.append(tok)
        i += 1
    return out, ignored


def scan_tasks(
    inputs: list[str],
    suffixes: set[str],
    formats: list[str],
    output_dir: str | None,
    overwrite: bool,
) -> list[TranscribeTask]:
    tasks: list[TranscribeTask] = []
    out_root: Path | None = None
    if output_dir:
        out_root = Path(output_dir)
        if not out_root.is_absolute():
            out_root = Path.cwd() / out_root

    def process(base_path: Path, audio_path: Path) -> None:
        suffix = audio_path.suffix.lower().lstrip(".")
        if suffix not in suffixes:
            return
        rel_path = audio_path.relative_to(base_path)
        out_base = Path(os.path.join(str(out_root or base_path), str(rel_path)))
        wanted: list[str] = []
        for fmt in formats:
            sub_path = out_base.parent / f"{out_base.stem}.{fmt}"
            if sub_path.exists() and not overwrite:
                continue
            wanted.append(fmt)
        if not wanted:
            return
        tasks.append(TranscribeTask(str(audio_path), str(out_base.parent / out_base.stem), wanted))

    for item in inputs:
        path = Path(os.path.expanduser(item))
        if path.is_dir():
            parent = path.parent
            for root, _dirs, files in os.walk(path, topdown=True):
                for name in files:
                    process(parent, Path(root) / name)
        elif path.is_file():
            process(path.parent, path)
        else:
            raise SystemExit(f"[haas] 输入不存在: {item}")
    return tasks


def _log_provider_info(log: logging.Logger, provider: str, available: list[str]) -> None:
    if not available:
        log.warning("onnxruntime 不可用或未检测到任何 ExecutionProvider，将无法转录")
        return
    if provider == "auto":
        chosen = runtime.auto_chosen_providers(available)
        log.info("ONNX providers: %s -> %s", available, chosen)
        if chosen[0] == "CPUExecutionProvider":
            log.warning("降级提示: 未检测到可用的 GPU 后端（DirectML/CUDA），已降级为 CPUExecutionProvider（速度较慢）")
            log.warning("  Windows 显卡加速请安装 onnxruntime-directml；NVIDIA CUDA 请安装 onnxruntime-gpu")
        return
    ep = _effective_ep(provider, available)
    if provider.lower() in ("cpu", "none"):
        log.info("ONNX providers: %s (requested=cpu)", available)
    elif ep == "CPUExecutionProvider":
        log.info("ONNX providers: %s (requested=%s)", available, provider)
        log.warning("降级提示: 请求的后端 `%s` 不可用，已降级为 CPUExecutionProvider（速度较慢）", provider)
        log.warning("  当前可用后端: %s", available)
    else:
        log.info("ONNX providers: %s (requested=%s -> %s)", available, provider, ep)


def _effective_ep(provider: str, available: list[str]) -> str:
    if provider == "auto":
        return runtime.auto_chosen_providers(available)[0]
    mapping = {
        "cpu": "CPUExecutionProvider",
        "cuda": "CUDAExecutionProvider",
        "dml": "DmlExecutionProvider",
        "directml": "DmlExecutionProvider",
        "openvino": "OpenVINOExecutionProvider",
        "qnn": "QNNExecutionProvider",
        "xnnpack": "XnnpackExecutionProvider",
        "coreml": "CoreMLExecutionProvider",
    }
    ep = mapping.get(provider.lower(), provider)
    return ep if ep in available else "CPUExecutionProvider"


def _auto_preset(ep: str, vram_mb: int | None = None) -> dict[str, float]:
    if ep == "CPUExecutionProvider":
        threads = max(1, min(8, os.cpu_count() or 4))
        return {"workers": 1, "chunk_seconds": 60.0, "threads": threads}
    if ep == "CUDAExecutionProvider":
        v = vram_mb or 8192
        if v < 6144:
            return {"workers": 1, "chunk_seconds": 120.0, "threads": 4}
        if v < 10240:
            return {"workers": 2, "chunk_seconds": 120.0, "threads": 4}
        if v < 16384:
            return {"workers": 4, "chunk_seconds": 120.0, "threads": 4}
        if v < 24576:
            return {"workers": 4, "chunk_seconds": 150.0, "threads": 4}
        return {"workers": 8, "chunk_seconds": 150.0, "threads": 4}
    # DirectML / other GPU: mirror the conservative preset bats.
    v = vram_mb or 4096
    if v <= 3072:
        return {"workers": 1, "chunk_seconds": 60.0, "threads": 4}
    if v <= 5120:
        return {"workers": 2, "chunk_seconds": 60.0, "threads": 4}
    if v < 12288:
        return {"workers": 4, "chunk_seconds": 100.0, "threads": 4}
    return {"workers": 8, "chunk_seconds": 150.0, "threads": 4}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    clean_argv, unknown = _filter_unknown_args(parser, raw_argv)
    args = parser.parse_args(clean_argv)
    if unknown:
        print(f"[haas] 忽略未识别的参数: {unknown}", file=sys.stderr)

    if args.doctor:
        print(runtime.doctor())
        return 0

    if args.download_model:
        try:
            available = runtime.available_providers()
        except Exception:
            available = []
        requested = runtime.normalize_provider(args.haas_provider, args.device)
        ep = _effective_ep(requested, available)
        variant = args.download_model
        if variant == "auto":
            variant = "fp16" if ep == "CUDAExecutionProvider" else "int8"
        dest = Path(args.download_dir) if args.download_dir else runtime.exe_root() / "models"
        from .download import download_model

        return download_model(
            variant,
            dest,
            mirror=args.download_mirror,
            proxy=args.download_proxy,
        )

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(message)s",
        stream=sys.stdout,
    )
    log = logging.getLogger("haas")

    if args.task == "translate":
        log.warning("Haas 只做日语转写；--task=translate 将按 transcribe 处理（翻译由后续流程完成）")
    if not args.inputs:
        parser.error("需要输入音频文件或目录")

    suffixes = {s.strip().lower().lstrip(".") for s in args.audio_suffixes.split(",") if s.strip()}
    formats = [f.strip().lower() for f in args.sub_formats.split(",") if f.strip()]
    for fmt in formats:
        if fmt not in SUB_WRITERS:
            raise SystemExit(f"[haas] 未知字幕格式: {fmt}")

    try:
        model_dir = runtime.resolve_model_dir(args.haas_model_dir)
    except RuntimeError as exc:
        log.error("%s", exc)
        return 2
    try:
        runtime_base = runtime.ensure_runtime_on_path(args.haas_runtime_dir)
    except RuntimeError as exc:
        log.error("%s", exc)
        return 2

    from .config import load_config

    user_cfg, cfg_warnings, cfg_existed, cfg_path = load_config(args.haas_config)
    for warn in cfg_warnings:
        log.warning("%s", warn)

    # Precedence for provider: CLI > legacy --device (non-auto) > config > auto.
    device_norm = (args.device or "auto").strip().lower()
    if args.haas_provider is not None:
        provider = runtime.normalize_provider(args.haas_provider, args.device)
    elif device_norm not in ("", "auto"):
        provider = runtime.normalize_provider(None, args.device)
    elif user_cfg.get("provider"):
        provider = runtime.normalize_provider(user_cfg["provider"], None)
    else:
        provider = "auto"

    try:
        available = runtime.available_providers()
    except Exception:
        available = []
    active_ep = _effective_ep(provider, available)
    gpu = runtime.detect_gpu()
    preset = _auto_preset(active_ep, gpu.get("vram_mb"))

    # Compatibility profiles for the old HDE bats (which cannot be edited):
    #   --compute_type=int8* + GPU -> low-vram conservative preset
    #   --enable_batching         -> high-memory mode, still auto by detected VRAM
    compute_norm = (args.compute_type or "auto").strip().lower()
    legacy_low = (
        compute_norm in ("int8", "int8_float16", "int8_bfloat16")
        and active_ep != "CPUExecutionProvider"
    )
    legacy_high = bool(args.enable_batching)
    compat_preset = (
        {"workers": 1, "chunk_seconds": 60.0, "threads": 4} if legacy_low else None
    )

    tasks = scan_tasks(args.inputs, suffixes, formats, args.output_dir, args.overwrite)

    def choose(cli_val, key: str, auto_val, compat_val=None):
        if cli_val is not None:
            return cli_val, "cli"
        if compat_val is not None:
            return compat_val, "compat"
        if key in user_cfg:
            return user_cfg[key], "config"
        return auto_val, "auto"

    eff_workers, src_workers = choose(
        args.haas_workers, "workers", int(preset["workers"]),
        int(compat_preset["workers"]) if compat_preset else None,
    )
    eff_chunk, src_chunk = choose(
        args.haas_chunk_seconds, "chunk_seconds", float(preset["chunk_seconds"]),
        float(compat_preset["chunk_seconds"]) if compat_preset else None,
    )
    eff_threads, src_threads = choose(
        args.haas_threads, "threads", int(preset["threads"]),
        int(compat_preset["threads"]) if compat_preset else None,
    )
    eff_max_chars, src_chars = choose(args.haas_line_max_chars, "line_max_chars", 80)
    eff_max_dur, src_dur = choose(args.haas_line_max_duration_s, "line_max_duration_s", 10.0)
    eff_gap, src_gap = choose(args.haas_line_gap_s, "line_gap_s", 1.2)
    eff_min_dur, _ = choose(args.haas_line_min_duration_s, "line_min_duration_s", 1.0)
    eff_soft_break, _ = choose(args.haas_line_soft_break_chars, "line_soft_break_chars", 10)
    eff_merge_chars, _ = choose(args.haas_line_merge_chars, "line_merge_chars", 5)
    eff_merge_gap, _ = choose(args.haas_line_merge_gap_s, "line_merge_gap_s", 1.6)
    eff_workers = int(eff_workers)
    eff_chunk = float(eff_chunk)
    eff_threads = int(eff_threads)
    eff_max_chars = int(eff_max_chars)
    eff_max_dur = float(eff_max_dur)
    eff_gap = float(eff_gap)
    eff_min_dur = float(eff_min_dur)
    eff_soft_break = int(eff_soft_break)
    eff_merge_chars = int(eff_merge_chars)
    eff_merge_gap = float(eff_merge_gap)
    sources = {src_workers, src_chunk, src_threads}
    params_source = "+".join(s for s in ("cli", "compat", "config", "auto") if s in sources)

    log.info("Haas model  : %s", model_dir)
    log.info("Haas runtime: %s", runtime_base)
    if cfg_existed:
        state = "loaded" if user_cfg else "empty/ignored"
        log.info("Config      : %s (%s)", cfg_path, state)
    _log_provider_info(log, provider, available)
    if gpu.get("name"):
        log.info("GPU         : %s (%s MiB, %s)", gpu["name"], gpu.get("vram_mb"), gpu.get("source"))
    log.info("Device      : %s", active_ep)
    if legacy_low:
        log.info(
            "Compat      : HDE low-vram (--compute_type=%s) -> workers=1 chunk=60s threads=4",
            args.compute_type,
        )
    if legacy_high:
        log.info("Compat      : HDE high-memory (--enable_batching) -> auto by VRAM")
    log.info("Batch       : workers=%d chunk=%gs threads=%d (%s)", eff_workers, eff_chunk, eff_threads, params_source)
    log.info(
        "Lines       : max_chars=%d max_duration=%gs gap=%gs min_dur=%gs soft_break=%d merge_chars=%d merge_gap=%gs",
        eff_max_chars, eff_max_dur, eff_gap, eff_min_dur, eff_soft_break, eff_merge_chars, eff_merge_gap,
    )
    log.info("Tasks       : %d", len(tasks))
    if not tasks:
        return 0

    base_cfg = {
        "model_dir": str(model_dir),
        "runtime_dir": str(runtime_base),
        "provider": provider,
        "chunk_seconds": eff_chunk,
        "line_max_chars": eff_max_chars,
        "line_max_duration_s": eff_max_dur,
        "line_gap_s": eff_gap,
        "line_min_duration_s": eff_min_dur,
        "line_soft_break_chars": eff_soft_break,
        "line_merge_chars": eff_merge_chars,
        "line_merge_gap_s": eff_merge_gap,
        "decoder_backend": args.haas_decoder,
        "threads": eff_threads,
    }

    def handle(task: TranscribeTask, result: dict) -> None:
        segments = [
            Segment(
                start=int(s["start"]),
                end=int(s["end"]),
                text=str(s["text"]),
                words=s.get("words") or None,
            )
            for s in result.get("segments", [])
            if str(s.get("text", "")).strip() and int(s.get("end", 0)) > int(s.get("start", 0))
        ]
        segments = enforce_segment_timeline(segments, None)
        for seg in segments:
            dur_ms = seg.end - seg.start
            if dur_ms < 300 and len(seg.text.strip()) >= 10:
                log.warning(
                    "时间戳异常提示: %s [%.2fs->%.2fs] (%dms, %d字): %s",
                    os.path.basename(task.audio_path),
                    seg.start / 1000.0,
                    seg.end / 1000.0,
                    dur_ms,
                    len(seg.text.strip()),
                    seg.text.strip()[:40],
                )
        if not args.no_raw_words:
            path = dump_raw_words(segments, task.sub_prefix)
            log.info("raw words -> %s (%d segments)", path, len(segments))
        if args.dump_segments:
            log.info("dump segments -> %s", dump_segments(segments, task.audio_path, args.dump_segments))
        if args.dump_chars:
            log.info("dump chars -> %s", dump_chars(segments, task.audio_path, args.dump_chars))
        os.makedirs(os.path.dirname(task.sub_prefix) or ".", exist_ok=True)
        for sub_suffix in task.sub_formats:
            sub_path = f"{task.sub_prefix}.{sub_suffix}"
            SUB_WRITERS[sub_suffix](segments, sub_path)
            log.info("已写入: %s (%d segments)", sub_path, len(segments))

    workers = max(1, min(eff_workers, len(tasks)))
    root = str(runtime.project_root())
    existing_pp = os.environ.get("PYTHONPATH", "")
    if root not in existing_pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = root + ((os.pathsep + existing_pp) if existing_pp else "")

    pending = list(tasks)
    current_workers = workers
    failed: list[tuple[str, str]] = []
    while pending:
        if current_workers <= 1:
            log.info("Workers     : 1 (单进程)")
            backend = HaasBackend(**base_cfg)
            for task in pending:
                try:
                    handle(task, backend.transcribe_file(task.audio_path))
                except Exception as exc:
                    name = os.path.basename(task.audio_path)
                    log.error("转录失败: %s (%s: %s)", name, type(exc).__name__, exc)
                    failed.append((name, f"{type(exc).__name__}: {exc}"))
            break

        log.info("Workers     : %d", current_workers)
        completed: set[int] = set()
        pool_error: Exception | None = None
        try:
            with ProcessPoolExecutor(max_workers=current_workers) as pool:
                futures = {}
                for task in pending:
                    cfg = dict(base_cfg)
                    cfg["audio_path"] = task.audio_path
                    futures[pool.submit(transcribe_file_task, cfg)] = task
                for fut in as_completed(futures):
                    task = futures[fut]
                    name = os.path.basename(task.audio_path)
                    try:
                        result = fut.result()
                    except Exception as exc:
                        log.warning(
                            "降级提示: 文件 %s 在并行模式失败 (%s: %s)",
                            name, type(exc).__name__, exc,
                        )
                        continue
                    try:
                        handle(task, result)
                    except Exception as exc:
                        log.error("写入字幕失败: %s (%s: %s)", name, type(exc).__name__, exc)
                        failed.append((name, f"{type(exc).__name__}: {exc}"))
                    completed.add(id(task))
        except Exception as exc:
            pool_error = exc
            log.warning("降级提示: 并行执行异常 (%s: %s)", type(exc).__name__, exc)

        pending = [t for t in pending if id(t) not in completed]
        if not pending:
            break
        next_workers = max(1, current_workers // 2 if current_workers >= 4 else current_workers - 1)
        reason = f"{type(pool_error).__name__}: {pool_error}" if pool_error is not None else "部分文件失败"
        log.warning(
            "降级提示: 并行数 %d 不可用（%s），降级为 %d 重试剩余 %d 个文件",
            current_workers, reason, next_workers, len(pending),
        )
        current_workers = next_workers

    if failed:
        log.error("共有 %d 个文件转录失败", len(failed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
