"""Haas (Hear Anything At Speed) ONNX backend (transcription only).

Runs Haas-ja-v1.5 ONNX through onnxruntime and reads the TDT decoder's native
token timings (80 ms encoder frames) to build subtitle lines.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .runtime import ensure_runtime_on_path, resolve_model_dir

SAMPLE_RATE = 16_000
FRAME_SEC = 0.08

SENT_END = set("。！？!?")
PUNCT = set("。、，．,.！？!?…‥・：:；;「」『』（）()【】［］\"'”’‘“〜～")
NOISE_RE = re.compile(r"^(?:([a-zA-Z])\1{2,}|\.{3,}|w{3,})$", re.IGNORECASE)

_CAP: list[tuple[int, int, int]] = []
_PATCHED = False
_BACKEND_CACHE: dict[tuple, "HaasBackend"] = {}


def _progress(msg: str) -> None:
    try:
        sys.stdout.buffer.write((msg + "\n").encode("utf-8", "replace"))
        sys.stdout.buffer.flush()
    except Exception:
        pass


def _apply_greedy_patch() -> None:
    """Patch the TDT greedy decoder to capture (token, label_time_frame, duration)."""
    global _PATCHED
    if _PATCHED:
        return
    import ondevice.common.decoder as cdec
    import ondevice.onnx.decoder as odec

    def rec_greedy(frames, labels, joint, emit, *, blank_id, max_symbols, start=0, first=None):
        t = start
        last_time, repeats = -1, 0
        pending = first
        while t < frames:
            label_time = t
            token, duration = pending if pending is not None else joint(t)
            t += duration
            while token == blank_id and t < frames:
                label_time = t
                token, duration = joint(t)
                t += duration
            if token == blank_id:
                break
            labels.append(token)
            _CAP.append((token, label_time, duration))
            repeats = repeats + 1 if last_time == label_time else 1
            last_time = label_time
            if t < frames and max_symbols is not None and repeats >= max_symbols and last_time == t:
                t += 1
            pending = emit(token, min(t, frames - 1))
        return t - frames

    cdec.greedy_chunk = rec_greedy
    odec.greedy_chunk = rec_greedy
    _PATCHED = True


def _decode_audio_av(path: str) -> np.ndarray:
    import av

    container = av.open(path)
    stream = container.streams.audio[0]
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    chunks: list[np.ndarray] = []
    for frame in container.decode(stream):
        for fr in resampler.resample(frame):
            chunks.append(fr.to_ndarray())
    try:
        for fr in resampler.resample(None):
            chunks.append(fr.to_ndarray())
    except Exception:
        pass
    if not chunks:
        raise RuntimeError(f"Failed to decode audio: {path}")
    data = np.concatenate(chunks, axis=1)
    return data[0].astype(np.float32) / 32768.0


def _units_from_cap(cap: list[tuple[int, int, int]], tokenizer: Any, piece_start: float) -> list[dict[str, Any]]:
    from ondevice.common.runtime import BYTE_PIECE, UNKNOWN_PIECE, UNKNOWN_TEXT, WORD_START

    pieces = tokenizer.pieces
    control = tokenizer.control
    units: list[dict[str, Any]] = []
    run = bytearray()
    run_start: float | None = None
    run_end: float | None = None

    def flush_run() -> None:
        nonlocal run, run_start, run_end
        if not run:
            return
        text = bytes(run).decode("utf-8", "replace")
        n = len(text) or 1
        s = run_start if run_start is not None else piece_start
        e = run_end if run_end is not None else s
        for k, ch in enumerate(text):
            units.append({"text": ch, "start": s + (e - s) * k / n, "end": s + (e - s) * (k + 1) / n})
        run = bytearray()
        run_start = None
        run_end = None

    for tok, lt, dur in cap:
        piece = pieces[tok] if 0 <= tok < len(pieces) else ""
        s = piece_start + lt * FRAME_SEC
        e = piece_start + (lt + max(1, dur)) * FRAME_SEC
        if piece in control:
            continue
        m = BYTE_PIECE.fullmatch(piece)
        if m:
            if run_start is None:
                run_start = s
            run_end = e
            run.append(int(m.group(1), 16))
            try:
                bytes(run).decode("utf-8")
                flush_run()
            except UnicodeDecodeError:
                if len(run) >= 4:
                    flush_run()
            continue
        flush_run()
        if piece == UNKNOWN_PIECE:
            text = UNKNOWN_TEXT.strip()
        else:
            text = piece.replace(WORD_START, " ")
        if not text.strip():
            continue
        units.append({"text": text, "start": s, "end": e})
    flush_run()
    return units


def _clean_text(s: str) -> str:
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s+([。、，．,.！？!?…‥・：:；;」』）)】\]〜～])", r"\1", s)
    return s.strip()


def _is_punct_only(t: str) -> bool:
    t = t.strip()
    return bool(t) and all(ch in PUNCT for ch in t)


def _ends_sentence(t: str) -> bool:
    t = t.rstrip()
    return bool(t) and t[-1] in SENT_END


def build_subtitle_lines(
    units: list[dict[str, Any]],
    max_chars: int = 40,
    max_duration_s: float = 10.0,
    gap_s: float = 1.2,
) -> list[dict[str, Any]]:
    """Group token units into subtitle lines and return ms segment dicts."""
    lines: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_chars = 0
    for u in units:
        tok = str(u["text"])
        tstrip = tok.strip()
        if cur and not _is_punct_only(tok):
            g = u["start"] - cur[-1]["end"]
            dur = u["end"] - cur[0]["start"]
            if (cur_chars + len(tstrip) > max_chars) or (dur > max_duration_s) or (g > gap_s):
                lines.append(cur)
                cur = []
                cur_chars = 0
        cur.append(u)
        cur_chars += len(tstrip)
        if tok.rstrip()[-1:] in SENT_END:
            lines.append(cur)
            cur = []
            cur_chars = 0
    if cur:
        lines.append(cur)

    cleaned: list[list[dict[str, Any]]] = []
    for ln in lines:
        text = _clean_text("".join(x["text"] for x in ln))
        if not text or NOISE_RE.match(text.replace(" ", "")):
            continue
        if cleaned and _is_punct_only(text):
            cleaned[-1].extend(ln)
            continue
        cleaned.append(ln)

    merged: list[list[dict[str, Any]]] = []
    for ln in cleaned:
        text = _clean_text("".join(x["text"] for x in ln))
        vis = [c for c in text if c not in PUNCT and not c.isspace()]
        dur = ln[-1]["end"] - ln[0]["start"]
        tiny = len(vis) <= 2 or dur < 0.7
        if merged and tiny and not _ends_sentence(_clean_text("".join(x["text"] for x in merged[-1]))):
            if (ln[0]["start"] - merged[-1][-1]["end"]) <= 1.2:
                merged[-1].extend(ln)
                continue
        merged.append(ln)

    out: list[dict[str, Any]] = []
    for i, ln in enumerate(merged):
        text = _clean_text("".join(x["text"] for x in ln))
        if not text:
            continue
        st = ln[0]["start"]
        en = max(ln[-1]["end"], st + 0.1)
        if out and st < out[-1]["end"] / 1000.0:
            st = out[-1]["end"] / 1000.0
            en = max(en, st + 0.1)
        if i + 1 < len(merged):
            nx = merged[i + 1][0]["start"]
            if nx > st:
                en = min(en, nx)
        words = []
        for w in ln:
            ws = int(round(max(w["start"], st) * 1000))
            we = int(round(max(w["end"], w["start"]) * 1000))
            if we <= ws:
                we = ws + 1
            words.append({"start": ws, "end": we, "word": str(w["text"])})
        start_ms = int(round(st * 1000))
        end_ms = max(start_ms + 1, int(round(en * 1000)))
        if out and start_ms < out[-1]["end"]:
            start_ms = out[-1]["end"]
            end_ms = max(end_ms, start_ms + 1)
        out.append({"start": start_ms, "end": end_ms, "text": text, "words": words})
    return out


class HaasBackend:
    def __init__(
        self,
        model_dir: str | None = None,
        provider: str = "auto",
        runtime_dir: str | None = None,
        chunk_seconds: float = 30.0,
        line_max_chars: int = 40,
        line_max_duration_s: float = 10.0,
        line_gap_s: float = 1.2,
        decoder_backend: str = "native",
        threads: int | None = None,
    ):
        self.runtime_dir = str(ensure_runtime_on_path(runtime_dir))
        _apply_greedy_patch()
        self.model_dir = str(resolve_model_dir(model_dir))
        self.provider = provider or "auto"
        self.chunk_seconds = float(chunk_seconds)
        self.line_max_chars = int(line_max_chars)
        self.line_max_duration_s = float(line_max_duration_s)
        self.line_gap_s = float(line_gap_s)
        self.decoder_backend = decoder_backend
        self.threads = threads
        self._asr = None
        self._cpu_fallback = False

    def _get_asr(self):
        if self._asr is None:
            from ondevice.onnx.run import OnnxTranscriber

            effective_provider = "cpu" if self._cpu_fallback else self.provider
            self._asr = OnnxTranscriber(
                Path(self.model_dir),
                provider=effective_provider,
                threads=self.threads,
                decoder_backend=self.decoder_backend,
            )
        return self._asr

    def transcribe_file(self, audio_path: str) -> dict[str, Any]:
        x = _decode_audio_av(audio_path)
        try:
            return self._transcribe_file_once(audio_path, x)
        except Exception as exc:
            if self._cpu_fallback or str(self.provider).lower() == "cpu":
                raise
            _progress(
                f"[haas] 降级提示: {os.path.basename(audio_path)} 使用 {self.provider} 转录失败"
                f"（{type(exc).__name__}: {exc}），已降级为 CPUExecutionProvider 重试"
            )
            self._cpu_fallback = True
            self._asr = None
            return self._transcribe_file_once(audio_path, x)

    def _transcribe_file_once(self, audio_path: str, x: np.ndarray) -> dict[str, Any]:
        from ondevice.common.runtime import QUIET_WINDOW_SECONDS, SEARCH_SECONDS, split_at_quiet_points

        asr = self._get_asr()
        sr = SAMPLE_RATE
        hop2 = 2 * int(asr.config["mel"]["hop"])
        mode_idx = asr._mode_index(None)
        chunk_samples = int(self.chunk_seconds * sr)
        if x.size <= chunk_samples:
            ranges = [(0, x.size)]
        else:
            ranges = split_at_quiet_points(
                x, chunk_samples, int(SEARCH_SECONDS * sr), int(QUIET_WINDOW_SECONDS * sr)
            )

        texts: list[str] = []
        units: list[dict[str, Any]] = []
        total_chunks = len(ranges)
        name = os.path.basename(audio_path)
        _progress(f"[haas] start: {name} ({x.size / sr:.1f}s, {total_chunks} chunks)")
        for i, (a, b) in enumerate(ranges, 1):
            if b - a < hop2:
                continue
            piece = x[a:b]
            mel = asr.frontend(piece)
            if mel.shape[1] == 0:
                continue
            projected, _ = asr._run_encoder(mel, None)
            labels: list[int] = []
            _CAP.clear()
            asr._make_decoder_session(mode_idx, None).decode_chunk(projected, labels)
            txt = asr.tokenizer.text(labels).strip()
            if txt:
                texts.append(txt)
                units.extend(_units_from_cap(_CAP, asr.tokenizer, a / sr))
            _progress(f"[haas] chunk {i}/{total_chunks} done: {name}")

        segments = build_subtitle_lines(
            units,
            max_chars=self.line_max_chars,
            max_duration_s=self.line_max_duration_s,
            gap_s=self.line_gap_s,
        )
        return {"duration": x.size / sr, "text": "".join(texts), "segments": segments}


def transcribe_file_task(config: dict[str, Any]) -> dict[str, Any]:
    """ProcessPoolExecutor worker: transcribe one audio file (caches model per process)."""
    key = (
        str(resolve_model_dir(config.get("model_dir"))),
        config.get("runtime_dir"),
        config.get("provider", "auto"),
        float(config.get("chunk_seconds", 30.0)),
        int(config.get("line_max_chars", 40)),
        float(config.get("line_max_duration_s", 10.0)),
        float(config.get("line_gap_s", 1.2)),
        config.get("decoder_backend", "native"),
        config.get("threads"),
    )
    backend = _BACKEND_CACHE.get(key)
    if backend is None:
        backend = HaasBackend(
            model_dir=config.get("model_dir"),
            provider=config.get("provider", "auto"),
            runtime_dir=config.get("runtime_dir"),
            chunk_seconds=float(config.get("chunk_seconds", 30.0)),
            line_max_chars=int(config.get("line_max_chars", 40)),
            line_max_duration_s=float(config.get("line_max_duration_s", 10.0)),
            line_gap_s=float(config.get("line_gap_s", 1.2)),
            decoder_backend=config.get("decoder_backend", "native"),
            threads=config.get("threads"),
        )
        _BACKEND_CACHE[key] = backend
    result = backend.transcribe_file(config["audio_path"])
    result["audio_path"] = config["audio_path"]
    return result
