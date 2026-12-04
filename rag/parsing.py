"""Parse a timestamped lecture transcript (.docx or .txt) into clean sentence units."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

TS_RE = re.compile(r"(\d{1,2}:\d{2}:\d{2})\s*$")
FILLER_RE = re.compile(
    r"^(okay|ok|so|all right|alright|yeah|yes|yep|awesome|right|hmm+|um+|uh+|great|"
    r"cool|perfect|good|fine|sure|thank you|thanks|and|but|now)[\s.,!?…-]*$",
    re.IGNORECASE,
)
END_RE = re.compile(r"[.?!]['\")\]]?$")


@dataclass
class Unit:
    """A cleaned sentence-like unit of the transcript."""
    text: str
    start_sec: int
    end_sec: int


def ts_to_sec(ts: str) -> int:
    h, m, s = (int(x) for x in ts.split(":"))
    return h * 3600 + m * 60 + s


def sec_to_ts(sec: int) -> str:
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_lines(path: str | Path) -> list[str]:
    path = Path(path)
    if path.suffix.lower() == ".docx":
        import docx  # python-docx

        return [p.text for p in docx.Document(str(path)).paragraphs]
    return path.read_text(encoding="utf-8", errors="ignore").splitlines()


def parse_lines(lines: list[str]) -> list[tuple[str, int]]:
    """Return (text, seconds) for every line that carries a timestamp; drop filler lines."""
    out: list[tuple[str, int]] = []
    last_sec = 0
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        m = TS_RE.search(raw)
        if m:
            sec = ts_to_sec(m.group(1))
            text = raw[: m.start()].strip()
        else:
            # Lines without a timestamp (e.g. a header) inherit the previous time.
            sec, text = last_sec, raw
        last_sec = sec
        text = re.sub(r"\s+", " ", text).replace("…", "...").strip()
        if not text or FILLER_RE.match(text):
            continue
        out.append((text, sec))
    return out


def merge_units(lines: list[tuple[str, int]], max_words: int = 70) -> list[Unit]:
    """Merge transcript fragments into sentence-like units."""
    units: list[Unit] = []
    buf: list[str] = []
    start = end = 0
    for text, sec in lines:
        if not buf:
            start = sec
        buf.append(text)
        end = sec
        words = sum(len(t.split()) for t in buf)
        if (END_RE.search(text) and words >= 8) or words >= max_words:
            units.append(Unit(" ".join(buf), start, end))
            buf = []
    if buf:
        units.append(Unit(" ".join(buf), start, end))
    return units


def parse_transcript(path: str | Path) -> list[Unit]:
    lines = read_lines(path)
    # Drop a leading title line with no timestamp (e.g. "Team Vizuara").
    if lines and not TS_RE.search(lines[0].strip()):
        lines = lines[1:]
    return merge_units(parse_lines(lines))


def guess_lecture_no(filename: str) -> int | None:
    m = re.search(r"lecture[\s_-]*(\d+)", filename, re.IGNORECASE)
    return int(m.group(1)) if m else None
