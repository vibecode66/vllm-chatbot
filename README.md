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

A chatbot for the **vLLM & SGLang Engineering** course (Vizuara, on Maven). It answers questions
**only from the lecture transcripts** and cites the lecture and timestamp for every point, e.g.
`(Lecture 4 @ 00:21:44)`. If the lectures don't cover something it says
*"This information was not found in the lectures."*

The full specification for agents and contributors is in [AGENT.md](AGENT.md).

## Features

| Feature | What it does |
|---|---|
| **Grounded, cited answers** | Every fact comes from retrieved lecture passages and carries `(Lecture N @ HH:MM:SS)`; a **Sources** list follows each answer. |
| **Exact timestamps** | Chunks contain inline `[HH:MM:SS]` markers about every 45 s, so citations point to the moment the lecturer said it. |
| **Hybrid search** | BM25 keyword search + vector search (pgvector HNSW) fused with Reciprocal Rank Fusion, then reranked by a cross-encoder. |
| **Three answer styles** | **Prompt-1**: concise cited answers. **Prompt-2**: connected explanations, comparisons, scenarios and cross-session reasoning with labelled inferences. **Prompt-3**: simple, practical English — what was done, why, how, and what happened — with experiments, code and calculations explained step by step. Pick it in the *Answer style* dropdown. |
| **Lecture filter** | Search all lectures or one lecture (*Search in*). |
| **Voice conversation (hands-free)** | Press **🎙️ Start conversation** (the button below the recorder; it turns red and reads **⏹ End conversation** while running) once. It listens, notices when you pause, sends your question, shows the full cited answer in the chat and **replies out loud like a warm, friendly tutor**: 2–4 short, simple sentences, spoken **one sentence at a time** with a short pause, each shown on screen as it is said (sometimes ending with a gentle "Does that make sense?"), then listens again by itself. Say **"stop"** / **"goodbye"** or press the button again to finish. The mic is off while it speaks. |
| **Dictation** | The 🎤 recorder below the question box turns speech into text in the box so you can check it and press Enter. Shortcut: **press Ctrl twice quickly** to start/stop recording. |
| **Question log** | Every question (typed, dictated or from a conversation) is saved in Supabase with the answer, prompt, sources, user and time. Admins can view it or download a CSV in the **Admin** tab. |
| **Admin upload** | Upload a transcript (`.docx` / `.txt`), pick the lecture number and the prompt for section titles; progress shows each step, its time, and whether ZeroGPU or CPU was used. Re-uploading a lecture number replaces it; tick **Re-index even if unchanged** to redo a file that is already indexed (e.g. after section titles fell back to "Part N"). |
| **Timing line** | Under each answer: `⏱ rewrite · embed · search · rerank · first word · writing · total`. |
| **Password access** | Class password for students; separate admin password for uploads, deletes and the question log. |

## How it works

```
Upload (Admin) ─► parse transcript ─► semantic, time-aware chunks (350–500 tokens, 15% overlap,
                  [HH:MM:SS] markers) ─► LLM section titles + summaries ─► bge-m3 embeddings ─► Supabase

Question ─► (conversation/dictation: browser records ─► Whisper) ─► rewrite follow-ups ─► BM25 + HNSW vector search ─► RRF fusion
         ─► bge-reranker-v2-m3 ─► ±1 neighbouring chunks + section summaries
         ─► LLM (OpenRouter) with Prompt-1, -2 or -3 ─► streamed, cited answer
         ─► chat window ─► (conversation: short spoken reply ─► browser speaks ─► listens again) ─► question log
```

| Part | Technology |
|---|---|
| UI and hosting | Gradio 6 on Hugging Face Space `sureshhugf/vllm-chatbot` (ZeroGPU hardware) |
| Database | Supabase Postgres + pgvector |
| LLM | OpenRouter — `deepseek/deepseek-v4-flash-0731` (set in Space variables) |
| Embeddings / reranker | `BAAI/bge-m3` / `BAAI/bge-reranker-v2-m3` (CPU for chat; ZeroGPU first for indexing) |
| Speech to text | faster-whisper `base.en` on the Space CPU, with course vocabulary as hotwords |
| Text to speech | The browser's built-in speech voices; warm "Natural" voices (e.g. Aria, Jenny, Ava on Edge/Windows) are preferred, at a slightly slower rate |
| Conversation loop | `ui/conversation.js`: voice-activity detection (pause ≈1.3 s ends a question), recording, speaking, re-listening |
| Deploy | GitHub `vibecode66/vllm-chatbot` → GitHub Action → Hugging Face Space |

## Supported transcript formats

Detected automatically per file:

- **Maven export (Sessions 1+)** — `[00:01:51] Team Vizuara: Hello everyone…`, with a header
  (`title`, `Date:`, `Source:`, `Lines | Span`). The title and date become the lecture title.
- **Lecture-0 style** — `Hello everyone… 00:02:39` (time at the end of the line).

Speaker labels are removed and header lines are never used as timestamps.

## One-time setup

1. **Supabase** → SQL Editor → run `supabase/001_init.sql` (lectures, sections, chunks, search
   functions, permissions), then `supabase/002_questions.sql` (question log).
2. **Hugging Face Space** → Settings → Variables and secrets:
   - Secrets: `OPENROUTER_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, `APP_PASSWORD`, `ADMIN_PASSWORD`
   - Variables: `LLM_MODEL`, `LLM_FAST_MODEL`, `LLM_BATCH_MODEL` (e.g. `deepseek/deepseek-v4-flash-0731`)
3. **GitHub** repo secrets: `HF_TOKEN` (write token; pushes to `main` deploy the Space).
   Optional: `SUPABASE_URL` + `SUPABASE_PUBLISHABLE_KEY` for the daily keep-awake ping.

## Using the app

- **Ask**: type a question and press Enter (or **Send**), or record it with 🎤.
  Choose *Search in* and *Answer style* first if needed. Examples fill the box; then press Send.
- **Layout**: question box + **Send**; below it the dictation recorder + **Clear chat**; below that the
  single **Start / End conversation** button and its status line.
- **Voice conversation**: press **🎙️ Start conversation**, allow the microphone, ask your question and
  pause. The status line shows *Listening → Thinking → Speaking*. After the spoken reply it listens
  again. Say "stop" or press the (red) **⏹ End conversation** button to finish. Use headphones in a noisy room.
  The first question after the Space starts can take longer while the speech model loads.
- **Dictation**: press **Record** under the question box (or **double-press Ctrl**), speak, press **Stop**
  (or double-press Ctrl again), check the text, press Enter.
- **Admin**: enter the admin password, then upload/replace/delete lectures, or open
  **Question log** → *Show recent questions* / *Download all as CSV*.

## Settings (Space variables — no code change needed)

| Variable | Default | Purpose |
|---|---|---|
| `LLM_MODEL` / `LLM_FAST_MODEL` / `LLM_BATCH_MODEL` | `deepseek/deepseek-v4-flash-0731` | Answer / question-rewrite / indexing models on OpenRouter |
| `LLM_REASONING` | `none` | Hidden model "thinking": `none` is fastest; `low`/`medium` for harder cross-session questions |
| `LLM_PROVIDER_SORT` | `latency` | Route to the fastest provider of the model |
| `CHAT_DEVICE` | `cpu` | `gpu` = try ZeroGPU first for chat, CPU fallback |
| `RERANK_CANDIDATES` / `RERANK_MAX_LENGTH` | `15` / `384` | Reranker work per question |
| `RERANK_MIN_SCORE` | `0.05` | Below this the bot answers "not found" without calling the LLM |
| `WHISPER_MODEL` | `base.en` | Speech model: `tiny.en` (fastest) … `medium.en` (most accurate) |
| `SHOW_TIMINGS` | `1` | Show the ⏱ timing line under answers |
| `CPU_THREADS` | auto | Override the CPU thread count |

## Repository layout

```
app.py                    Gradio UI: Ask (chat, conversation, dictation), Admin (upload, question log)
ui/conversation.js        Browser side of the hands-free conversation
AGENT.md                  Specification and rules
rag/parsing.py            Transcript parsing (both formats) -> sentence units with timestamps
rag/chunking.py           Semantic, time-aware chunking with [HH:MM:SS] markers
rag/ingest.py             Sections (LLM), embeddings, Supabase writes, progress log
rag/bm25.py               BM25 keyword index
rag/retrieve.py           Vector + BM25 -> RRF -> rerank -> neighbour expansion (+ stage timings)
rag/answer.py             Question rewrite, context, streamed answer, sources, timings
rag/prompts.py            Prompt-1 and the prompt-set registry
rag/prompts_v2.py         Prompt-2
rag/prompts_v3.py         Prompt-3
rag/models.py             Embedding/reranker models, CPU / ZeroGPU selection
rag/speech.py             Speech-to-text (Whisper), short spoken replies, stop-word detection
rag/qlog.py               Question log (write, list, CSV export)
rag/llm.py, db.py, config.py
supabase/001_init.sql     Core schema
supabase/002_questions.sql Question log table
eval/                     Gold questions + retrieval evaluation (Recall@5, MRR)
tests/                    Offline tests
```

## Evaluation and tests

```bash
pip install -r requirements.txt
python -m tests.test_pipeline path/to/Lecture-0.docx path/to/Session-4.docx   # offline checks
SUPABASE_URL=... SUPABASE_SERVICE_KEY=... python -m eval.run_eval              # Recall@5, MRR
```
