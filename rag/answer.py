"""Question -> condensed query -> retrieval -> grounded, cited, streamed answer."""
from __future__ import annotations

from typing import Iterator

from . import config, llm
from .prompts import get_prompt_set
from .retrieve import LECTURE_TITLES, Retrieval, retrieve

CONTEXT_NOTE = ("Each excerpt starts with its lecture, session title and time span. "
                "[HH:MM:SS] inside an excerpt marks when the following words were spoken.")


def condense(question: str, history: list[dict], template: str) -> str:
    turns = [m for m in history if m.get("role") in ("user", "assistant")][-6:]
    if not turns:
        return question
    convo = "\n".join(f"{m['role']}: {str(m['content'])[:600]}" for m in turns)
    try:
        q = llm.complete([{"role": "user", "content": template.format(history=convo, question=question)}],
                         model=config.LLM_FAST_MODEL, temperature=0.0, max_tokens=400)
        return q.strip().strip('"') or question
    except Exception:  # noqa: BLE001 - fall back to the raw question
        return question


def _title(lecture_no: int) -> str:
    t = LECTURE_TITLES.get(lecture_no)
    return f" — {t}" if t else ""


def build_context(r: Retrieval) -> str:
    parts = [CONTEXT_NOTE]
    for s in r.sections:
        if s.get("summary"):
            parts.append(f"[Section overview — Lecture {s['lecture_no']}{_title(s['lecture_no'])} "
                         f"@ {s['start_ts']} – {s['end_ts']}: {s['title']}]\n{s['summary']}")
    for b in r.blocks:
        parts.append(f"[{b.span}{_title(b.lecture_no)}]\n{b.text}")
    return "\n\n".join(parts)


def sources_md(r: Retrieval) -> str:
    lines = [f"- {b.span}" for b in sorted(r.blocks, key=lambda b: (b.lecture_no, b.start_sec))]
    return "\n\n**Sources**\n" + "\n".join(lines) if lines else ""


def answer_stream(question: str, history: list[dict] | None = None,
                  lecture_no: int | None = None, prompt_set: str | None = None) -> Iterator[str]:
    """Yields the growing answer text (Gradio streaming style)."""
    ps = get_prompt_set(prompt_set)
    query = condense(question, history or [], ps["condense"])
    r = retrieve(query, lecture_no, top_n=ps["top_n"], budget=ps["budget"])
    if not r.blocks or r.top_score < config.RERANK_MIN_SCORE:
        yield config.NOT_FOUND_MESSAGE
        return

    messages = [
        {"role": "system", "content": ps["system"]},
        {"role": "user", "content": ps["answer"].format(context=build_context(r), question=question)},
    ]
    text = ""
    for token in llm.stream(messages):
        text += token
        yield text
    if not text.strip():
        # Some free models stream nothing (e.g. all output went to hidden reasoning); retry once.
        text = llm.complete(messages)
    if not text.strip():
        yield "The model returned an empty answer. Please ask again."
        return
    if config.NOT_FOUND_MESSAGE.lower() not in text.lower()[:120]:
        text += sources_md(r)
    yield text
