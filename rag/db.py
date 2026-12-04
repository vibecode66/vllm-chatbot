"""Supabase access (server-side, service key)."""
from __future__ import annotations

from supabase import Client, create_client

from . import config

_db: Client | None = None
PAGE = 1000


def db() -> Client:
    global _db
    if _db is None:
        if not config.SUPABASE_URL or not config.SUPABASE_SERVICE_KEY:
            raise RuntimeError("SUPABASE_URL / SUPABASE_SERVICE_KEY are not set.")
        _db = create_client(config.SUPABASE_URL, config.SUPABASE_SERVICE_KEY)
    return _db


def vec(v) -> str:
    """pgvector literal."""
    return "[" + ",".join(f"{float(x):.6f}" for x in v) + "]"


def list_lectures() -> list[dict]:
    return (db().table("lectures").select("id,lecture_no,title,source_file,file_hash,num_chunks,created_at")
            .order("lecture_no").execute().data)


def get_lecture_by_no(lecture_no: int) -> dict | None:
    rows = db().table("lectures").select("*").eq("lecture_no", lecture_no).execute().data
    return rows[0] if rows else None


def delete_lecture(lecture_no: int) -> None:
    db().table("lectures").delete().eq("lecture_no", lecture_no).execute()


def all_chunks() -> list[dict]:
    """All chunks without embeddings (for BM25 and neighbour expansion)."""
    out: list[dict] = []
    start = 0
    cols = "id,lecture_id,section_id,lecture_no,chunk_no,header,text,start_ts,end_ts,start_sec,end_sec,token_count"
    while True:
        rows = (db().table("chunks").select(cols).order("lecture_no").order("chunk_no")
                .range(start, start + PAGE - 1).execute().data)
        out.extend(rows)
        if len(rows) < PAGE:
            return out
        start += PAGE


def match_chunks(query_embedding, k: int, lecture_no: int | None = None) -> list[dict]:
    return db().rpc("match_chunks", {
        "query_embedding": vec(query_embedding), "match_count": k, "filter_lecture": lecture_no,
    }).execute().data


def match_sections(query_embedding, k: int) -> list[dict]:
    return db().rpc("match_sections", {
        "query_embedding": vec(query_embedding), "match_count": k,
    }).execute().data
