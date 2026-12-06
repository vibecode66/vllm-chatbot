"""Parse a timestamped lecture transcript (.docx or .txt) into clean sentence units.

Two transcript layouts are supported, detected per file:
- leading:  "[00:01:51] Team Vizuara: Hello everyone"   (Maven export, Session 1+)
- trailing: "Hello everyone. 00:02:39"                  (Lecture-0 export)
Lines before the first timestamped line (title, Date:, Source:, Lines/Span:) are header
metadata, never transcript text; their times are never used for citations.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

# Bump when parsing/chunking changes, so re-uploading the same file re-indexes it.
PARSER_VERSION = "2"

LEAD_RE = re.compile(r"^\[?(\d{1,2}:\d{2}:\d{2})\]?\s*[-–:]?\s*")
TRAIL_RE = re.compile(r"\s*\[?(\d{1,2}:\d{2}:\d{2})\]?\s*$")
# "Team Vizuara: ", "Rajat Dandekar: " — a short capitalised name followed by a colon.
SPEAKER_RE = re.compile(r"^([A-Z][\w.'-]*(?: [A-Z][\w.'-]*){0,3}):\s+")
HEADER_DATE_RE = re.compile(r"^Date:\s*(.+)$", re.IGNORECASE)
HEADER_SKIP_RE = re.compile(r"^(Date|Source|Lines|Span|Audio Transcript)\b", re.IGNORECASE)
FILLER_RE = re.compile(
    r"^(okay|ok|so|all right|alright|yeah|yes|yep|awesome|right|hmm+|um+|uh+|great|"
    r"cool|perfect|good|fine|sure|thank you|thanks|and|but|now)[\s.,!?…-]*$",
    re.IGNORECASE,
)
END_RE = re.compile(r"[.?!…]['\")\]]?$")


@dataclass
class Unit:
    """A cleaned sentence-like unit of the transcript."""
    text: str
    start_sec: int
    end_sec: int


@dataclass
class Transcript:
    units: list[Unit]
    title: str = ""          # e.g. "vLLM & SGLang Session 4: Serving with SGLang"
    date: str = ""           # e.g. "December 4, 2026"
    layout: str = ""         # "leading" or "trailing"
    header: list[str] = field(default_factory=list)


def ts_to_sec(ts: str) -> int:
    h, m, s = (int(x) for x in ts.split(":"))
    return h * 3600 + m * 60 + s


def sec_to_ts(sec: int) -> str:
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data + PARSER_VERSION.encode()).hexdigest()


def read_lines(path: str | Path) -> list[str]:
    path = Path(path)
    if path.suffix.lower() == ".docx":
        import docx  # python-docx

        paras = [p.text for p in docx.Document(str(path)).paragraphs]
    else:
        paras = [path.read_text(encoding="utf-8-sig", errors="ignore")]
    # A paragraph can hold several lines (soft line breaks).
    return [line for p in paras for line in p.splitlines()]


def detect_layout(lines: list[str]) -> str:
    lead = sum(1 for l in lines if LEAD_RE.match(l.strip()))
    trail = sum(1 for l in lines if TRAIL_RE.search(l.strip()) and not LEAD_RE.match(l.strip()))
    if not lead and not trail:
        raise ValueError("No timestamps found. Each transcript line must start or end with HH:MM:SS.")
    return "leading" if lead >= trail else "trailing"


def _clean(text: str) -> str:
    text = SPEAKER_RE.sub("", text.strip())
    return re.sub(r"\s+", " ", text).replace("…", "...").strip()


def parse_lines(lines: list[str]) -> tuple[list[tuple[str, int]], str, list[str]]:
    """Return ([(text, seconds)], layout, header_lines). Filler lines are dropped."""
    layout = detect_layout(lines)
    out: list[tuple[str, int]] = []
    header: list[str] = []
    last_sec: int | None = None
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        m = LEAD_RE.match(raw) if layout == "leading" else TRAIL_RE.search(raw)
        if m:
            sec = ts_to_sec(m.group(1))
            text = raw[m.end():] if layout == "leading" else raw[: m.start()]
        elif last_sec is None:
            header.append(raw)  # before the first timestamped line: metadata only
            continue
        else:
            sec, text = last_sec, raw  # continuation line inherits the previous time
        last_sec = sec
        text = _clean(text)
        if not text or FILLER_RE.match(text):
            continue
        out.append((text, sec))
    return out, layout, header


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


def _header_meta(header: list[str]) -> tuple[str, str]:
    title = date = ""
    for h in header:
        m = HEADER_DATE_RE.match(h)
        if m:
            date = m.group(1).strip()
        elif not title and not HEADER_SKIP_RE.match(h) and len(h) <= 120:
            title = h.strip()
    # A bare speaker name (Lecture-0's "Team Vizuara") is not a title.
    if title and len(title.split()) <= 3 and ":" not in title and "session" not in title.lower():
        title = ""
    return title, date


def parse_transcript_full(path: str | Path) -> Transcript:
    lines, layout, header = parse_lines(read_lines(path))
    units = merge_units(lines)
    title, date = _header_meta(header)
    return Transcript(units=units, title=title, date=date, layout=layout, header=header)


def parse_transcript(path: str | Path) -> list[Unit]:
    return parse_transcript_full(path).units


def guess_lecture_no(filename: str) -> int | None:
    m = re.search(r"(?:lecture|session)[\s_-]*(\d+)", filename, re.IGNORECASE)
    return int(m.group(1)) if m else None
