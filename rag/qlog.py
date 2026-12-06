"""Question log: every question asked in the app is stored in Supabase table `questions`.

Logging never blocks or breaks an answer: it runs in a background thread and swallows errors
(e.g. before supabase/002_questions.sql has been run).
"""
from __future__ import annotations

import csv
import logging
import tempfile
import threading

from . import config
from .db import db

log = logging.getLogger(__name__)
COLUMNS = ["asked_at", "username", "input_mode", "prompt_set", "lecture_filter", "question",
           "search_query", "not_found", "top_score", "total_sec", "sources", "answer", "model", "error"]


def log_question(record: dict) -> None:
    row = {k: v for k, v in record.items() if k in COLUMNS and k != "asked_at"}
    row.setdefault("model", config.LLM_MODEL)
    for k in ("answer", "sources", "question", "search_query", "error"):
        if k in row and row[k] is not None:
            row[k] = str(row[k])[:20000]

    def work():
        try:
            db().table("questions").insert(row).execute()
        except Exception as e:  # noqa: BLE001
            log.warning("Question log write failed: %s", e)

    threading.Thread(target=work, daemon=True).start()


def recent(limit: int = 200) -> list[dict]:
    return (db().table("questions").select(",".join(COLUMNS)).order("asked_at", desc=True)
            .limit(limit).execute().data)


def export_csv(limit: int = 5000) -> str:
    rows = recent(limit)
    f = tempfile.NamedTemporaryFile("w", delete=False, suffix=".csv", prefix="questions_",
                                    newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in COLUMNS})
    f.close()
    return f.name
