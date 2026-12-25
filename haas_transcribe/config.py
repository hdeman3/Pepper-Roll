"""External JSON config (haas_config.json) for user-adjustable parameters.

Search order:
  1. --haas_config PATH
  2. HAAS_CONFIG environment variable
  3. haas_config.json next to infer.exe (project root when running from source)

Precedence: explicit CLI arguments / preset bat arguments > config > auto preset.
Unknown keys and keys starting with "_" are ignored (usable for comments).
Null values mean "not set" (fall back to auto preset).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from . import runtime

CONFIG_NAME = "haas_config.json"


def config_path(explicit: str | os.PathLike | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get("HAAS_CONFIG")
    if env:
        return Path(env).expanduser()
    return runtime.exe_root() / CONFIG_NAME


def _as_int(v, *, minimum: int = 1) -> int | None:
    if isinstance(v, bool):
        return None
    try:
        iv = int(v)
    except (TypeError, ValueError):
        return None
    return iv if iv >= minimum else None


def _as_number(v, *, minimum: float = 0.0) -> float | None:
    if isinstance(v, bool):
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if fv >= minimum else None


def load_config(explicit: str | os.PathLike | None = None) -> tuple[dict, list[str], bool, Path]:
    """Return (values, warnings, existed, path)."""
    path = config_path(explicit)
    if not path.is_file():
        return {}, [], False, path
    warnings: list[str] = []
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return {}, [f"配置文件解析失败，已忽略: {path} ({exc})"], True, path
    if not isinstance(raw, dict):
        return {}, [f"配置文件顶层必须是 JSON 对象，已忽略: {path}"], True, path

    out: dict = {}

    def take(key: str, parsed):
        if parsed is None:
            warnings.append(f"配置项 {key}={raw.get(key)!r} 无效，已忽略")
            return
        out[key] = parsed

    if raw.get("provider") not in (None, ""):
        if isinstance(raw["provider"], str):
            out["provider"] = raw["provider"].strip().lower()
        else:
            warnings.append(f"配置项 provider={raw.get('provider')!r} 无效，已忽略")

    for key in ("workers", "threads", "line_max_chars", "line_soft_break_chars"):
        if raw.get(key) is not None:
            take(key, _as_int(raw[key], minimum=1))

    if raw.get("line_merge_chars") is not None:
        take("line_merge_chars", _as_int(raw["line_merge_chars"], minimum=0))

    if raw.get("chunk_seconds") is not None:
        val = _as_number(raw["chunk_seconds"], minimum=0.1)
        if val is not None and val > 300.0:
            warnings.append(f"配置项 chunk_seconds={val} 超过 300，已按 300 处理")
            val = 300.0
        if val is None:
            warnings.append(f"配置项 chunk_seconds={raw.get('chunk_seconds')!r} 无效，已忽略")
        else:
            out["chunk_seconds"] = val

    if raw.get("line_max_duration_s") is not None:
        take("line_max_duration_s", _as_number(raw["line_max_duration_s"], minimum=0.1))

    for key in ("line_gap_s", "line_min_duration_s", "line_merge_gap_s"):
        if raw.get(key) is not None:
            take(key, _as_number(raw[key], minimum=0.0))

    return out, warnings, True, path


CONFIG_TEMPLATE = {
    "_说明": "workers/chunk_seconds/threads 为 null 时按设备与显存自动选择；填数字则覆盖自动预设。命令行或预设 bat 显式传入的参数优先级更高。",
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
