"""OpenRouter client (OpenAI-compatible).

Speed settings (see AGENT.md 7c):
- `reasoning`: "none" turns the model's hidden thinking off (fastest); "low"/"medium"/"high" keep it,
  hidden from the reply. Thinking tokens are generated before the first visible word, so they are
  the main cause of slow answers.
- Providers are sorted by latency (LLM_PROVIDER_SORT) so the fastest host of the model answers.
- Chat calls retry once, quickly; indexing calls retry with backoff.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Iterator

from openai import APIStatusError, BadRequestError, OpenAI, RateLimitError

from . import config

log = logging.getLogger(__name__)
_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            base_url=config.OPENROUTER_BASE_URL,
            api_key=config.OPENROUTER_API_KEY,
            default_headers={"X-Title": "vLLM Lecture Chatbot"},
            timeout=180,
            max_retries=0,  # retries are handled below
        )
    return _client


def _extra(reasoning: str) -> dict:
    body: dict = {}
    if reasoning == "none":
        body["reasoning"] = {"enabled": False}
    else:
        body["reasoning"] = {"effort": reasoning, "exclude": True}
    if config.LLM_PROVIDER_SORT:
        body["provider"] = {"sort": config.LLM_PROVIDER_SORT}
    return body


def _call(make, reasoning: str, attempts: int, delay: float):
    """Run make(extra_body) with retries. If the model refuses reasoning=none, retry with low."""
    for i in range(attempts):
        try:
            return make(_extra(reasoning))
        except BadRequestError as e:
            if reasoning == "none" and "reason" in str(e).lower():
                log.warning("Model requires reasoning; retrying with effort=low.")
                reasoning = "low"
                continue
            raise
        except RateLimitError:
            if i == attempts - 1:
                raise
        except APIStatusError as e:
            if e.status_code < 500 or i == attempts - 1:
                raise
        time.sleep(delay)
        delay = min(delay * 2, 60)
    raise RuntimeError("LLM call failed after retries.")


def complete(messages: list[dict], model: str | None = None, temperature: float = 0.2,
             max_tokens: int = 2500, reasoning: str | None = None, attempts: int = 2,
             delay: float = 1.0) -> str:
    reasoning = reasoning or config.LLM_REASONING

    def make(extra):
        r = client().chat.completions.create(
            model=model or config.LLM_MODEL, messages=messages,
            temperature=temperature, max_tokens=max_tokens, extra_body=extra,
        )
        return (r.choices[0].message.content or "").strip()

    return _call(make, reasoning, attempts, delay)


def stream(messages: list[dict], model: str | None = None, temperature: float = 0.2,
           max_tokens: int = 2500, reasoning: str | None = None) -> Iterator[str]:
    reasoning = reasoning or config.LLM_REASONING

    def make(extra):
        return client().chat.completions.create(
            model=model or config.LLM_MODEL, messages=messages,
            temperature=temperature, max_tokens=max_tokens, stream=True, extra_body=extra,
        )

    for event in _call(make, reasoning, attempts=2, delay=1.0):
        if event.choices and event.choices[0].delta and event.choices[0].delta.content:
            yield event.choices[0].delta.content


def complete_json(messages: list[dict], model: str | None = None, max_tokens: int = 8000):
    """Ask for JSON and parse it, tolerating ```json fences or surrounding prose (indexing only)."""
    text = complete(messages, model=model, temperature=0.0, max_tokens=max_tokens,
                    reasoning="low", attempts=5, delay=5.0)
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start > 0:
        text = text[start:]
    return json.loads(text)
