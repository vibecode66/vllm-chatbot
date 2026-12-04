"""OpenRouter client (OpenAI-compatible) with retry/backoff for free-tier rate limits."""
from __future__ import annotations

import json
import re
import time
from typing import Iterator

from openai import APIStatusError, OpenAI, RateLimitError

from . import config

_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            base_url=config.OPENROUTER_BASE_URL,
            api_key=config.OPENROUTER_API_KEY,
            default_headers={"X-Title": "vLLM Lecture Chatbot"},
            timeout=180,
        )
    return _client


def _retry(fn, attempts: int = 5):
    delay = 5.0
    for i in range(attempts):
        try:
            return fn()
        except RateLimitError:
            if i == attempts - 1:
                raise
        except APIStatusError as e:
            if e.status_code < 500 or i == attempts - 1:
                raise
        time.sleep(delay)
        delay = min(delay * 2, 60)


# Ask reasoning models to keep their thinking out of the reply (ignored by other models).
EXTRA = {"reasoning": {"exclude": True}}


def complete(messages: list[dict], model: str | None = None, temperature: float = 0.2,
             max_tokens: int = 4000) -> str:
    def call():
        r = client().chat.completions.create(
            model=model or config.LLM_MODEL, messages=messages,
            temperature=temperature, max_tokens=max_tokens, extra_body=EXTRA,
        )
        return (r.choices[0].message.content or "").strip()

    return _retry(call)


def stream(messages: list[dict], model: str | None = None, temperature: float = 0.2,
           max_tokens: int = 4000) -> Iterator[str]:
    def call():
        return client().chat.completions.create(
            model=model or config.LLM_MODEL, messages=messages,
            temperature=temperature, max_tokens=max_tokens, stream=True,
            extra_body=EXTRA,
        )

    for event in _retry(call):
        if event.choices and event.choices[0].delta and event.choices[0].delta.content:
            yield event.choices[0].delta.content


def complete_json(messages: list[dict], model: str | None = None, max_tokens: int = 6000):
    """Ask for JSON and parse it, tolerating ```json fences or surrounding prose."""
    text = complete(messages, model=model, temperature=0.0, max_tokens=max_tokens)
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start > 0:
        text = text[start:]
    return json.loads(text)
