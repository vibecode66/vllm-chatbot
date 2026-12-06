"""All settings come from environment variables (HF Space secrets/variables)."""
import os


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


OPENROUTER_API_KEY = _env("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = _env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODEL = _env("LLM_MODEL", "deepseek/deepseek-v4-flash-0731")
LLM_FAST_MODEL = _env("LLM_FAST_MODEL", LLM_MODEL)
LLM_BATCH_MODEL = _env("LLM_BATCH_MODEL", LLM_MODEL)
# Hidden "thinking" before the answer: none (fastest) | minimal | low | medium | high.
LLM_REASONING = _env("LLM_REASONING", "none").lower()
# Route to the provider with the lowest latency for the model ("" = OpenRouter default).
LLM_PROVIDER_SORT = _env("LLM_PROVIDER_SORT", "latency")
# Show a timing line under each answer (condense, search, rerank, first word, total).
SHOW_TIMINGS = _env("SHOW_TIMINGS", "1") not in ("0", "false", "no")

SUPABASE_URL = _env("SUPABASE_URL")
SUPABASE_SERVICE_KEY = _env("SUPABASE_SERVICE_KEY")

APP_PASSWORD = _env("APP_PASSWORD")
ADMIN_PASSWORD = _env("ADMIN_PASSWORD")

EMBED_MODEL = _env("EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL = _env("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
EMBED_DIM = 1024

# Speech-to-text (faster-whisper on CPU): tiny.en | base.en (default, fast) | small.en | medium.en
WHISPER_MODEL = _env("WHISPER_MODEL", "base.en")
WHISPER_LANGUAGE = _env("WHISPER_LANGUAGE", "en")

# Chunking (tokens are bge-m3 tokens when the tokenizer is loaded, else ~1.33 x words)
CHUNK_TARGET_MIN = 350
CHUNK_TARGET_MAX = 500
CHUNK_HARD_MAX = 600
CHUNK_MIN = 150
CHUNK_OVERLAP_RATIO = 0.15
BREAKPOINT_PERCENTILE = 85

# Retrieval
VECTOR_TOP_K = int(_env("VECTOR_TOP_K", "30"))
BM25_TOP_K = int(_env("BM25_TOP_K", "30"))
RRF_K = 60
RERANK_CANDIDATES = int(_env("RERANK_CANDIDATES", "15"))
RERANK_MAX_LENGTH = int(_env("RERANK_MAX_LENGTH", "384"))
# Where chat-time models run: "cpu" (default) or "gpu" (ZeroGPU first, CPU fallback).
CHAT_DEVICE = _env("CHAT_DEVICE", "cpu").lower()
RERANK_TOP_N = int(_env("RERANK_TOP_N", "6"))
RERANK_MIN_SCORE = float(_env("RERANK_MIN_SCORE", "0.05"))
NEIGHBOR_WINDOW = 1
CONTEXT_TOKEN_BUDGET = int(_env("CONTEXT_TOKEN_BUDGET", "4000"))
SECTION_TOP_K = 2

NOT_FOUND_MESSAGE = "This information was not found in the lectures."


def cpu_threads() -> int:
    """CPUs this container may actually use (os.cpu_count() reports the whole host on Spaces)."""
    import os

    n = os.cpu_count() or 1
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    try:  # cgroup v2 quota, e.g. "200000 100000" -> 2 CPUs
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    limit = int(os.environ.get("CPU_THREADS", "0") or 0)
    return max(1, min(limit or n, 8))
