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
                                  cpu_threads=config.cpu_threads())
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


# --- reading answers aloud (voice mode) ----------------------------------------------------------

_CITE_RE = re.compile(r"\((?:[^()]*?Lecture \d+ @[^()]*?)\)")


def speakable(answer: str) -> str:
    """Answer text cleaned for text-to-speech: no citations, sources list, timings or markdown."""
    t = answer.split("\n\n**Sources**")[0]
    t = re.sub(r"<sub>.*?</sub>", "", t, flags=re.DOTALL)
    t = _CITE_RE.sub("", t)
    t = re.sub(r"```.*?```", " (code shown on screen) ", t, flags=re.DOTALL)
    t = re.sub(r"^[ \t]*\|?[ \t]*:?-{3,}.*$", "", t, flags=re.MULTILINE)      # table separator rows
    t = re.sub(r"^[ \t]*\|(.*)\|[ \t]*$", r"\1", t, flags=re.MULTILINE)  # outer table pipes
    t = t.replace("|", ", ")
    t = re.sub(r"^\s{0,3}#{1,6}\s*", "", t, flags=re.MULTILINE)          # headings
    t = re.sub(r"^\s*[-*•]\s+", "", t, flags=re.MULTILINE)               # bullets
    t = re.sub(r"[*_`>#]", "", t)
    t = re.sub(r"\s*,\s*,+", ",", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s*\n\s*", ". ", t.strip())
    t = re.sub(r"\s+([.,;:])", r"\1", t)
    t = re.sub(r"([.,])[.,]+", r"\1", t)
    return t.strip(" .,") + ("." if t.strip() else "")
