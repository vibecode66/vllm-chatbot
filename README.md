---
title: vLLM Lecture Assistant
emoji: 🎓
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.33.0
python_version: "3.10"
app_file: app.py
pinned: false
short_description: Q&A over the vLLM & SGLang course lectures
---

# vLLM & SGLang Engineering — Lecture Assistant

A RAG chatbot that answers questions about the course lectures **only** from the lecture
transcripts, citing the lecture and timestamp for every point. See [AGENT.md](AGENT.md) for the
full specification.

**Pipeline:** transcript → semantic, time-aware chunks (350–500 tokens, 15% overlap) → LLM section
titles/summaries → bge-m3 embeddings → Supabase pgvector (HNSW) + in-memory BM25 →
RRF fusion → bge-reranker-v2-m3 → Kimi K2.6 (OpenRouter) with a grounded, cited answer.

## Layout

```
app.py                 Gradio UI (Ask tab, Admin upload tab, password login)
rag/parsing.py         .docx/.txt transcript -> cleaned sentence units with timestamps
rag/chunking.py        semantic + time-aware chunking
rag/ingest.py          sections (LLM), embeddings, Supabase writes
rag/bm25.py            BM25 keyword index
rag/retrieve.py        vector + BM25 -> RRF -> rerank -> neighbour expansion
rag/answer.py          condense question, build context, stream answer + sources
rag/prompts.py         system prompt and other prompts
supabase/001_init.sql  database schema (run once in the Supabase SQL editor)
eval/                  gold questions + retrieval evaluation
```

## One-time setup

1. Supabase → SQL Editor → paste `supabase/001_init.sql` → Run.
2. Hugging Face Space secrets: `OPENROUTER_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`,
   `APP_PASSWORD`, `ADMIN_PASSWORD`. Variables: `LLM_MODEL`, `LLM_FAST_MODEL`, `LLM_BATCH_MODEL`.
3. GitHub repo secret `HF_TOKEN` (write token) — pushes to `main` deploy to the Space.

## Adding a lecture

Open the app → **Admin** tab → admin password → upload `Lecture-N.docx` → **Index lecture**.

## Evaluation

```bash
pip install -r requirements.txt
export SUPABASE_URL=... SUPABASE_SERVICE_KEY=...
python -m eval.run_eval            # Recall@5 and MRR against eval/gold_questions.jsonl
```
