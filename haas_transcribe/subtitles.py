"""Subtitle model and writers shared with the existing translation workflow.

Output layout matches the old pipeline:
  <audio dir>/<stem>.{lrc,srt,vtt,txt}
  <audio dir>/raw/<stem>.words.jsonl
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from .char_timeline import build_char_timeline


@dataclass
class Segment:
    start: int  # ms
    end: int  # ms
    text: str
    words: list[dict[str, Any]] | None = None


def _max_segment_end(start: int, end: int, max_duration_ms: int | None) -> int:
    if max_duration_ms is None or max_duration_ms <= 0:
        return end
    return min(end, start + max_duration_ms)


def enforce_segment_timeline(segments: list[Segment], max_duration_ms: int | None = None) -> list[Segment]:
    normalized: list[Segment] = []
    for segment in sorted((s for s in segments if s.text.strip()), key=lambda s: (s.start, s.end)):
        start = max(segment.start, normalized[-1].end if normalized else segment.start)
        end = _max_segment_end(start, segment.end, max_duration_ms)
        if end <= start:
            continue
        normalized.append(Segment(start=start, end=end, text=segment.text, words=segment.words))
    return normalized


class SubWriter:
    @classmethod
    def txt(cls, segments: list[Segment], path: str):
        lines = [f"{segment.text}\n" for segment in segments]
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(lines)

    @classmethod
    def lrc(cls, segments: list[Segment], path: str):
        lines = []
        for idx, segment in enumerate(segments):
            start_ts = cls.lrc_timestamp(segment.start)
            end_ts = cls.lrc_timestamp(segment.end)
            lines.append(f"[{start_ts}]{segment.text}\n")
            if idx != len(segments) - 1:
                next_start = segments[idx + 1].start
                if next_start is not None and end_ts == cls.lrc_timestamp(next_start):
                    continue
            lines.append(f"[{end_ts}]\n")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(lines)

    @staticmethod
    def lrc_timestamp(ms: int) -> str:
        m = ms // 60_000
        ms = ms - m * 60_000
        s = ms // 1_000
        ms = ms - s * 1_000
        ms = ms // 10
        return f"{m:02d}:{s:02d}.{ms:02d}"

    @classmethod
    def vtt(cls, segments: list[Segment], path: str):
        lines = ["WebVTT\n\n"]
        for idx, segment in enumerate(segments):
            lines.append(f"{idx + 1}\n")
            lines.append(f"{cls.vtt_timestamp(segment.start)} --> {cls.vtt_timestamp(segment.end)}\n")
            lines.append(f"{segment.text}\n\n")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(lines)

    @classmethod
    def vtt_timestamp(cls, ms: int):
        return cls._timestamp(ms, ".")

    @classmethod
    def srt(cls, segments: list[Segment], path: str):
        lines = []
        for idx, segment in enumerate(segments):
            lines.append(f"{idx + 1}\n")
            lines.append(f"{cls.srt_timestamp(segment.start)} --> {cls.srt_timestamp(segment.end)}\n")
            lines.append(f"{segment.text}\n\n")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(lines)

    @classmethod
    def srt_timestamp(cls, ms: int):
        return cls._timestamp(ms, ",")

    @classmethod
    def _timestamp(cls, ms: int, delim: str):
        h = ms // 3600_000
        ms -= h * 3600_000
        m = ms // 60_000
        ms -= m * 60_000
        s = ms // 1_000
        ms -= s * 1_000
        return f"{h:02d}:{m:02d}:{s:02d}{delim}{ms:03d}"


SUB_WRITERS = {
    "lrc": SubWriter.lrc,
    "srt": SubWriter.srt,
    "vtt": SubWriter.vtt,
    "txt": SubWriter.txt,
}


def dump_raw_words(segments: list[Segment], sub_prefix: str) -> str:
    out_dir = os.path.dirname(sub_prefix)
    stem = os.path.basename(sub_prefix)
    path = os.path.join(out_dir, "raw", stem + ".words.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in segments:
            f.write(
                json.dumps(
                    {"start": s.start, "end": s.end, "text": s.text, "words": s.words or []},
                    ensure_ascii=False,
                )
                + "\n"
            )
    return path


def _resolve_dump_path(target: str, stem: str, suffix: str) -> str:
    if target.endswith(("/", "\\")) or os.path.isdir(target):
        return os.path.join(target, stem + suffix)
    return target


def dump_segments(segments: list[Segment], audio_path: str, target: str) -> str:
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    path = _resolve_dump_path(target, stem, ".jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in segments:
            f.write(
                json.dumps(
                    {"start": s.start, "end": s.end, "text": s.text, "words": s.words or []},
                    ensure_ascii=False,
                )
                + "\n"
            )
    return path


def dump_chars(segments: list[Segment], audio_path: str, target: str) -> str:
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    path = _resolve_dump_path(target, stem, ".chars.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in segments:
            chars = build_char_timeline(s.text, s.words, s.start, s.end)
            f.write(
                json.dumps(
                    {"start": s.start, "end": s.end, "text": s.text, "chars": chars},
                    ensure_ascii=False,
                )
                + "\n"
            )
    return path
