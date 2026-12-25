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
MAX_TOKEN_SEC = 1.5
MIN_SUBTITLE_SEC = 1.0

SENT_END = set("。！？!?")
HARD_SENT_END = frozenset("。！？?!」』")
PUNCT = set("。、，．,.！？!?…‥・：:；;「」『』（）()【】［］\"'”’‘“〜～")
LEADING_PUNCT = set("。、，．,.！？!?…‥・：:；;」』）)】］")
SPLIT_PARTICLES = frozenset(
    {"は", "が", "を", "に", "へ", "と", "で", "も", "の", "て", "し", "から", "けど", "ので", "のに", "たり", "ながら"}
)
SMALL_KANA = frozenset("っゃゅょぁぃぅぇぉッャュョァィゥェォー")
NOISE_RE = re.compile(r"^(?:([a-zA-Z])\1{2,}|\.{3,}|w{3,})$", re.IGNORECASE)
KANA_STUTTER_RE = re.compile(r"([ぁ-んァ-ヶー])\1{6,}")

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
        e = min(piece_start + (lt + max(1, dur)) * FRAME_SEC, s + MAX_TOKEN_SEC)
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
    s = re.sub(r"([!?])([^\s。、，．,.！？!?…‥・：:；;」』）)】\]〜～])", r"\1 \2", s)
    return s.strip()


def _is_punct_only(t: str) -> bool:
    t = t.strip()
    return bool(t) and all(ch in PUNCT for ch in t)


def _ends_sentence(t: str) -> bool:
    t = t.rstrip()
    return bool(t) and t[-1] in SENT_END


def _line_text(ln: list[dict[str, Any]]) -> str:
    return _clean_text("".join(str(x["text"]) for x in ln))


def _visible_char_count(text: str) -> int:
    return sum(1 for c in text if c not in PUNCT and not c.isspace())


def _blocks_merge(prev_ln: list[dict[str, Any]], next_ln: list[dict[str, Any]]) -> bool:
    """Block merges across hard sentence endings."""
    pt = _line_text(prev_ln).rstrip()
    nt = _line_text(next_ln).strip()
    if not pt or not nt:
        return False
    return pt[-1] in HARD_SENT_END


def _join_line_units(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ta = _line_text(a)
    tb = _line_text(b)
    if ta and tb and tb[0] not in PUNCT and not tb[0].isspace():
        gap = b[0]["start"] - a[-1]["end"]
        if ta[-1] in "!?" or (ta[-1] not in PUNCT and gap >= 0.4):
            gap_t = a[-1]["end"]
            return a + [{"text": " ", "start": gap_t, "end": gap_t}] + b
    return a + b


def _coalesce_short_lines(
    lines: list[list[dict[str, Any]]],
    max_chars: int,
    max_duration_s: float,
    gap_s: float,
    merge_gap_s: float = 1.6,
) -> list[list[dict[str, Any]]]:
    """Merge consecutive short lines separated by small pauses into readable lines."""
    coalesce_max_chars = min(max_chars, 40)
    coalesce_max_dur = min(max_duration_s, 8.5)
    coalesce_gap = max(min(gap_s, 0.75), merge_gap_s * 0.5) if merge_gap_s > 1.6 else min(gap_s, 0.75)

    out: list[list[dict[str, Any]]] = []
    for ln in lines:
        if out:
            prev = out[-1]
            gap = ln[0]["start"] - prev[-1]["end"]
            comb_dur = ln[-1]["end"] - prev[0]["start"]
            pt = _line_text(prev)
            nt = _line_text(ln)
            if gap <= coalesce_gap and (len(pt) + len(nt)) <= coalesce_max_chars and comb_dur <= coalesce_max_dur:
                if (_visible_char_count(pt) <= 16 or _visible_char_count(nt) <= 16) and not _blocks_merge(prev, ln):
                    out[-1] = _join_line_units(prev, ln)
                    continue
        out.append(ln)
    return out


def _merge_tiny_lines(
    lines: list[list[dict[str, Any]]],
    max_chars: int,
    max_duration_s: float,
    gap_s: float,
    merge_chars: int = 5,
    merge_gap_s: float = 1.6,
) -> list[list[dict[str, Any]]]:
    """Bidirectionally merge remaining tiny fragments with their closer neighbor."""
    tiny_max_gap = max(gap_s, merge_gap_s)
    merged = list(lines)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        i = 0
        while i < len(merged):
            ln = merged[i]
            txt = _line_text(ln)
            dur = ln[-1]["end"] - ln[0]["start"]
            if _visible_char_count(txt) > merge_chars and dur >= 1.0:
                i += 1
                continue
            if txt in ("っ", "ッ"):
                i += 1
                continue

            best_dir: str | None = None
            best_gap = float("inf")
            if i > 0:
                prev = merged[i - 1]
                g_prev = ln[0]["start"] - prev[-1]["end"]
                if (
                    g_prev <= tiny_max_gap
                    and (len(_line_text(prev)) + len(txt)) <= max_chars
                    and (ln[-1]["end"] - prev[0]["start"]) <= max_duration_s
                    and not _blocks_merge(prev, ln)
                ):
                    best_dir = "prev"
                    best_gap = g_prev
            if i + 1 < len(merged):
                nxt = merged[i + 1]
                g_next = nxt[0]["start"] - ln[-1]["end"]
                if (
                    g_next <= tiny_max_gap
                    and (len(txt) + len(_line_text(nxt))) <= max_chars
                    and (nxt[-1]["end"] - ln[0]["start"]) <= max_duration_s
                    and g_next < best_gap
                    and not _blocks_merge(ln, nxt)
                ):
                    best_dir = "next"

            if best_dir == "prev":
                merged[i - 1] = _join_line_units(merged[i - 1], ln)
                merged.pop(i)
                changed = True
                continue
            if best_dir == "next":
                merged[i + 1] = _join_line_units(ln, merged[i + 1])
                merged.pop(i)
                changed = True
                continue
            i += 1
    return merged


_BAD_PARTICLE_NEXT = {
    "に": ("は", "も", "な", "す", "し", "入"),
    "と": ("して", "は", "も", "い", "し", "す", "思"),
    "で": ("は", "も", "す", "し"),
    "の": ("で", "に", "は", "が", "を"),
    "て": ("は", "も", "い", "お", "く", "し", "み", "あ"),
}


def _split_at_last_hard_sent_end(
    cur: list[dict[str, Any]],
    *,
    min_prefix_vis: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Split after the last internal hard sentence ending when the prefix is meaningful."""
    for idx in range(len(cur) - 2, -1, -1):
        tok = str(cur[idx]["text"]).rstrip()
        if not tok or tok[-1] not in HARD_SENT_END:
            continue
        nxt_t = str(cur[idx + 1]["text"]).strip()
        if not nxt_t or nxt_t[0] in LEADING_PUNCT or nxt_t[0] in SMALL_KANA:
            continue
        head = cur[: idx + 1]
        if _visible_char_count(_line_text(head)) >= min_prefix_vis:
            return head, cur[idx + 1 :]
    return None


def _is_bad_particle_split(cur: list[dict[str, Any]], idx: int) -> bool:
    """Avoid splitting common Japanese compound/auxiliary expressions on a trailing particle."""
    left = _line_text(cur[: idx + 1]).rstrip()
    right = _line_text(cur[idx + 1 :]).lstrip()
    if not left or not right:
        return True
    if left.endswith("気に") and right.startswith("入"):
        return True
    if left.endswith(("ては", "では")) and right.startswith(("なり", "なら", "いけ", "だめ", "ダメ")):
        return True
    if left.endswith("ようと") and right.startswith(("し", "す", "思")):
        return True
    bad_next = _BAD_PARTICLE_NEXT.get(left[-1])
    if bad_next and right.startswith(bad_next):
        return True
    return False


def _find_best_split(cur: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a long line at a sentence end, comma, internal pause, or safe particle boundary."""
    # 0. Prefer an internal hard sentence boundary (even if the opening sentence is short)
    sent_split = _split_at_last_hard_sent_end(cur, min_prefix_vis=2)
    if sent_split is not None:
        return sent_split
    low = max(1, len(cur) // 3)
    # 1. Prefer a large internal pause (>= 0.60s): often a sentence break missing punctuation in ASR
    for idx in range(len(cur) - 2, low - 1, -1):
        if (cur[idx + 1]["start"] - cur[idx]["end"]) >= 0.60:
            nxt_t = str(cur[idx + 1]["text"]).strip()
            if nxt_t and nxt_t[0] not in LEADING_PUNCT and nxt_t[0] not in SMALL_KANA:
                return cur[: idx + 1], cur[idx + 1 :]
    # 2. Prefer ellipsis boundary (…… / … / ‥) in ASMR dialogue (stronger pause than comma)
    for idx in range(len(cur) - 2, low - 1, -1):
        tok = str(cur[idx]["text"]).rstrip()
        if tok and tok[-1] in ("…", "‥"):
            nxt_t = str(cur[idx + 1]["text"]).strip()
            if nxt_t and nxt_t[0] not in LEADING_PUNCT and nxt_t[0] not in SMALL_KANA:
                return cur[: idx + 1], cur[idx + 1 :]
    # 3. Prefer comma (also handles multi-char tokens ending with 、/，)
    for idx in range(len(cur) - 2, low - 1, -1):
        tok = str(cur[idx]["text"]).rstrip()
        if tok and tok[-1] in ("、", "，"):
            nxt_t = str(cur[idx + 1]["text"]).strip()
            if nxt_t and nxt_t[0] not in LEADING_PUNCT and nxt_t[0] not in SMALL_KANA:
                return cur[: idx + 1], cur[idx + 1 :]
    # 4. Prefer small internal pause (>= 0.16s)
    for idx in range(len(cur) - 2, low - 1, -1):
        if (cur[idx + 1]["start"] - cur[idx]["end"]) >= 0.16:
            nxt_t = str(cur[idx + 1]["text"]).strip()
            if nxt_t and nxt_t[0] not in LEADING_PUNCT and nxt_t[0] not in SMALL_KANA:
                return cur[: idx + 1], cur[idx + 1 :]
    # 5. Prefer safe particle / clause boundary (avoid splitting compound words)
    for idx in range(len(cur) - 2, low - 1, -1):
        tok = str(cur[idx]["text"]).strip()
        if tok in SPLIT_PARTICLES:
            nxt_t = str(cur[idx + 1]["text"]).strip()
            if nxt_t and nxt_t[0] not in LEADING_PUNCT and nxt_t[0] not in SMALL_KANA:
                if not _is_bad_particle_split(cur, idx):
                    return cur[: idx + 1], cur[idx + 1 :]
    return cur, []


def build_subtitle_lines(
    units: list[dict[str, Any]],
    max_chars: int = 80,
    max_duration_s: float = 10.0,
    gap_s: float = 1.2,
    min_duration_s: float = MIN_SUBTITLE_SEC,
    soft_break_chars: int = 10,
    merge_chars: int = 5,
    merge_gap_s: float = 1.6,
) -> list[dict[str, Any]]:
    """Group token units into subtitle lines and return ms segment dicts."""
    norm_units: list[dict[str, Any]] = []
    for u in units:
        us = float(u["start"])
        ue = min(max(us, float(u["end"])), us + MAX_TOKEN_SEC)
        norm_units.append({"text": u["text"], "start": us, "end": ue})

    soft_max_chars = min(max_chars, 42)
    lines: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_chars = 0
    for u in norm_units:
        tok = str(u["text"])
        tstrip = tok.strip()
        if cur:
            g = u["start"] - cur[-1]["end"]
            dur = u["end"] - cur[0]["start"]
            if _is_punct_only(tok):
                if dur > max_duration_s or g > max(gap_s, 1.5):
                    lines.append(cur)
                    cur = []
                    cur_chars = 0
                    continue
            else:
                cur_txt = _line_text(cur)
                eff_gap = gap_s if _ends_sentence(cur_txt) else (max(gap_s, 1.8) if _visible_char_count(cur_txt) < 8 else gap_s)
                limit_hit = (cur_chars + len(tstrip) > max_chars) or (dur > max_duration_s)
                if limit_hit or (g > eff_gap):
                    if limit_hit and g <= eff_gap and not _ends_sentence(cur_txt):
                        head, tail = _find_best_split(cur)
                        lines.append(head)
                        cur = tail
                        cur_chars = sum(len(str(x["text"]).strip()) for x in cur)
                    else:
                        lines.append(cur)
                        cur = []
                        cur_chars = 0
        cur.append(u)
        cur_chars += len(tstrip)
        if tok.rstrip()[-1:] in SENT_END:
            cur_txt = _line_text(cur)
            cur_dur = cur[-1]["end"] - cur[0]["start"]
            if _visible_char_count(cur_txt) >= soft_break_chars or cur_dur >= 1.8:
                lines.append(cur)
                cur = []
                cur_chars = 0
        elif tstrip and tstrip[-1] in ("、", "，") and cur_chars >= soft_max_chars:
            cur_dur = cur[-1]["end"] - cur[0]["start"]
            if cur_dur >= 3.5:
                lines.append(cur)
                cur = []
                cur_chars = 0
        else:
            cur_dur = cur[-1]["end"] - cur[0]["start"]
            if cur_chars >= 24 or cur_dur >= 5.0:
                sent_split = _split_at_last_hard_sent_end(cur, min_prefix_vis=3)
                if sent_split is not None:
                    head, tail = sent_split
                    lines.append(head)
                    cur = tail
                    cur_chars = sum(len(str(x["text"]).strip()) for x in cur)
    if cur:
        lines.append(cur)

    cleaned: list[list[dict[str, Any]]] = []
    for ln in lines:
        while ln and all(ch in LEADING_PUNCT or ch.isspace() for ch in str(ln[0]["text"])):
            lead = ln.pop(0)
            if cleaned and str(lead["text"]).strip():
                cleaned[-1].append(lead)
        if not ln:
            continue
        text = _line_text(ln)
        if not text or NOISE_RE.match(text.replace(" ", "")):
            continue
        if cleaned and _is_punct_only(text):
            cleaned[-1].extend(ln)
            continue
        cleaned.append(ln)

    merged = _coalesce_short_lines(cleaned, max_chars, max_duration_s, gap_s, merge_gap_s=merge_gap_s)
    merged = _merge_tiny_lines(
        merged, max_chars, max_duration_s, gap_s, merge_chars=merge_chars, merge_gap_s=merge_gap_s
    )

    # Drop isolated 1-char punctuation-less micro-noise that could not merge with any neighbor
    filtered: list[list[dict[str, Any]]] = []
    for ln in merged:
        txt = _line_text(ln)
        dur = ln[-1]["end"] - ln[0]["start"]
        if _visible_char_count(txt) <= 1 and not _ends_sentence(txt) and dur <= 0.35:
            continue
        filtered.append(ln)

    out: list[dict[str, Any]] = []
    for i, ln in enumerate(filtered):
        text = KANA_STUTTER_RE.sub(r"\1\1\1\1…", _line_text(ln))
        if not text:
            continue
        st = ln[0]["start"]
        en = max(ln[-1]["end"], st + min_duration_s)
        if max_duration_s > 0:
            en = min(en, st + max_duration_s)
        if out and st < out[-1]["end"] / 1000.0:
            st = out[-1]["end"] / 1000.0
            en = max(en, st + 0.1)
        if i + 1 < len(filtered):
            nx = filtered[i + 1][0]["start"]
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
        line_max_chars: int = 80,
        line_max_duration_s: float = 10.0,
        line_gap_s: float = 1.2,
        line_min_duration_s: float = MIN_SUBTITLE_SEC,
        line_soft_break_chars: int = 10,
        line_merge_chars: int = 5,
        line_merge_gap_s: float = 1.6,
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
        self.line_min_duration_s = float(line_min_duration_s)
        self.line_soft_break_chars = int(line_soft_break_chars)
        self.line_merge_chars = int(line_merge_chars)
        self.line_merge_gap_s = float(line_merge_gap_s)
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
            min_duration_s=self.line_min_duration_s,
            soft_break_chars=self.line_soft_break_chars,
            merge_chars=self.line_merge_chars,
            merge_gap_s=self.line_merge_gap_s,
        )
        return {"duration": x.size / sr, "text": "".join(texts), "segments": segments}


def transcribe_file_task(config: dict[str, Any]) -> dict[str, Any]:
    """ProcessPoolExecutor worker: transcribe one audio file (caches model per process)."""
    key = (
        str(resolve_model_dir(config.get("model_dir"))),
        config.get("runtime_dir"),
        config.get("provider", "auto"),
        float(config.get("chunk_seconds", 30.0)),
        int(config.get("line_max_chars", 80)),
        float(config.get("line_max_duration_s", 10.0)),
        float(config.get("line_gap_s", 1.2)),
        float(config.get("line_min_duration_s", MIN_SUBTITLE_SEC)),
        int(config.get("line_soft_break_chars", 10)),
        int(config.get("line_merge_chars", 5)),
        float(config.get("line_merge_gap_s", 1.6)),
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
            line_max_chars=int(config.get("line_max_chars", 80)),
            line_max_duration_s=float(config.get("line_max_duration_s", 10.0)),
            line_gap_s=float(config.get("line_gap_s", 1.2)),
            line_min_duration_s=float(config.get("line_min_duration_s", MIN_SUBTITLE_SEC)),
            line_soft_break_chars=int(config.get("line_soft_break_chars", 10)),
            line_merge_chars=int(config.get("line_merge_chars", 5)),
            line_merge_gap_s=float(config.get("line_merge_gap_s", 1.6)),
            decoder_backend=config.get("decoder_backend", "native"),
            threads=config.get("threads"),
        )
        _BACKEND_CACHE[key] = backend
    result = backend.transcribe_file(config["audio_path"])
    result["audio_path"] = config["audio_path"]
    return result
