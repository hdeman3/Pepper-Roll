"""Build a per-character timeline from Whisper word-level timestamps.

Whisper gives token-level times (often 1-3 kana/kanji per token). For subtitle
re-segmentation we want the time of *every character*:

- a token's [start, end] is split evenly across its characters;
- punctuation / whitespace that are not part of any token get the gap between
  the previous token end and the next token start;
- if there are no tokens at all, the segment span is split evenly per character.
"""

from __future__ import annotations

from typing import Any


def build_char_timeline(
    text: str,
    words: list[dict[str, Any]] | None,
    seg_start: int,
    seg_end: int,
) -> list[dict[str, Any]]:
    """Return ``[{"c": char, "s": start_ms, "e": end_ms}, ...]`` for ``text``."""
    text = text or ""
    n = len(text)
    if n == 0:
        return []

    spans: list[tuple[int, int, int, int]] = []
    if words:
        cursor = 0
        for w in words:
            token = str(w.get("word", w.get("text", ""))).strip()
            if not token:
                continue
            idx = text.find(token, cursor)
            if idx == -1:
                idx = cursor
            start = int(w.get("start", seg_start))
            end = max(start, int(w.get("end", start)))
            spans.append((idx, idx + len(token), start, end))
            cursor = idx + len(token)

    if not spans:
        span = max(1, seg_end - seg_start)
        return [
            {
                "c": ch,
                "s": seg_start + span * i // n,
                "e": seg_start + span * (i + 1) // n,
            }
            for i, ch in enumerate(text)
        ]

    # char index -> covering span
    cover: list[tuple[int, int, int, int] | None] = [None] * n
    for a, b, s, e in spans:
        for ci in range(max(0, a), min(b, n)):
            cover[ci] = (a, b, s, e)

    chars: list[dict[str, Any]] = []
    for ci, ch in enumerate(text):
        span = cover[ci]
        if span is not None:
            a, b, s, e = span
            k = max(1, b - a)
            j = ci - a
            cs = s + (e - s) * j // k
            ce = s + (e - s) * (j + 1) // k
            if ce <= cs:
                ce = cs + 1
        else:
            prev = max((sp for sp in spans if sp[1] <= ci), key=lambda x: x[1], default=None)
            nxt = min((sp for sp in spans if sp[0] > ci), key=lambda x: x[0], default=None)
            ps = prev[3] if prev else (nxt[2] if nxt else seg_start)
            ns = nxt[2] if nxt else (prev[3] if prev else seg_end)
            cs, ce = (ps, ns) if ps <= ns else (ns, ps)
        chars.append({"c": ch, "s": int(cs), "e": int(ce)})

    return chars
