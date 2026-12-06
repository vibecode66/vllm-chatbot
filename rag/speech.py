"""Speech-to-text for spoken questions (faster-whisper on the Space CPU).

The recording is transcribed into the question box so the student can check technical terms
before sending. Course vocabulary is passed as hotwords so "vLLM", "SGLang", "KV cache" etc.
come out spelled correctly.
"""
from __future__ import annotations

import os
import re
import threading

from . import config

_lock = threading.Lock()
_model = None

COURSE_TERMS = (
    "vLLM, SGLang, KV cache, PagedAttention, paged KV cache, RadixAttention, radix tree, prefill, "
    "decode, TTFT, time to first token, inter-token latency, throughput, batch size, continuous batching, "
    "H100, A100, T4, VRAM, SRAM, HBM, FLOPs, arithmetic intensity, roofline, quantization, FP8, INT8, "
    "LoRA, speculative decoding, tensor parallelism, MoE, DeepSeek, Llama, Qwen, Modal, RunPod, "
    "Hugging Face, OpenAI API, scheduler, chunked prefill, prefix caching, structured output, JSON"
)


def get_model():
    global _model
    with _lock:
        if _model is None:
            from faster_whisper import WhisperModel

            _model = WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type="int8",
                                  cpu_threads=max(1, os.cpu_count() or 1))
    return _model


def transcribe(audio_path: str) -> str:
    """Return the transcript of a short spoken question ('' if nothing was heard)."""
    if not audio_path:
        return ""
    segments, _info = get_model().transcribe(
        audio_path,
        language=config.WHISPER_LANGUAGE or None,
        beam_size=5,
        vad_filter=True,                      # skip silence at the start/end
        condition_on_previous_text=False,
        initial_prompt=f"A student asks about an LLM inference course covering {COURSE_TERMS}.",
        hotwords=COURSE_TERMS,
    )
    text = " ".join(s.text.strip() for s in segments).strip()
    return _fix_terms(text)


_FIXES = [
    (r"\b(?:v\s?l\s?l\s?m|vee\s?llm|v-llm|we llm|via llm)\b", "vLLM"),
    (r"\b(?:sg\s?lang|s\s?g\s?lang|sg lang|sglang|s g language)\b", "SGLang"),
    (r"\bk\s?v\s?cash(e)?\b", "KV cache"),
    (r"\bpage(d)? attention\b", "PagedAttention"),
    (r"\bradix attention\b", "RadixAttention"),
]


def _fix_terms(text: str) -> str:
    for pat, rep in _FIXES:
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    return text


def warmup() -> None:
    get_model()
