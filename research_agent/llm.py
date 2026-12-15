"""LLM access: one tiny interface, two real providers, and a JSON-with-validation helper.

We deliberately do NOT use provider-specific tool-calling. Every LLM call is
"return JSON matching this shape", validated with Pydantic and re-asked on failure.
That keeps the orchestration provider-agnostic, testable with a mock, and makes malformed
output a handled case instead of a crash.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from .trace import Tracer

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The LLM call failed or kept returning unusable output."""


class LLM(Protocol):
    name: str
    usage: dict[str, int]

    def complete(self, system: str, user: str, stage: str) -> str: ...


class OpenAILLM:
    """OpenAI, or any OpenAI-compatible endpoint (Groq below) via base_url/api_key."""

    provider, default_model = "openai", "gpt-4o-mini"

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        from openai import OpenAI  # lazy import: only needed for this provider

        self.model = model or os.getenv("RESEARCH_MODEL") or self.default_model
        self.name = f"{self.provider}:{self.model}"
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=45.0, max_retries=2)  # SDK backs off on 429/5xx

    def complete(self, system: str, user: str, stage: str) -> str:
        r = self._client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        if r.usage:
            self.usage["input_tokens"] += r.usage.prompt_tokens
            self.usage["output_tokens"] += r.usage.completion_tokens
        return r.choices[0].message.content or ""


class GroqLLM(OpenAILLM):
    """Groq's API is OpenAI-compatible, so this is just a different base_url + key + default model."""

    provider, default_model = "groq", "llama-3.3-70b-versatile"

    def __init__(self, model: str | None = None):
        super().__init__(model, base_url="https://api.groq.com/openai/v1", api_key=os.getenv("GROQ_API_KEY"))


class AnthropicLLM:
    def __init__(self, model: str | None = None):
        import anthropic  # lazy import

        self.model = model or os.getenv("RESEARCH_MODEL") or "claude-haiku-5-5"
        self.name = f"anthropic:{self.model}"
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self._client = anthropic.Anthropic(timeout=45.0, max_retries=2)

    def complete(self, system: str, user: str, stage: str) -> str:
        r = self._client.messages.create(
            model=self.model,
            max_tokens=2000,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        self.usage["input_tokens"] += r.usage.input_tokens
        self.usage["output_tokens"] += r.usage.output_tokens
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")


def make_llm(provider: str = "auto", model: str | None = None) -> LLM:
    if provider == "auto":
        if os.getenv("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif os.getenv("OPENAI_API_KEY"):
            provider = "openai"
        elif os.getenv("GROQ_API_KEY"):
            provider = "groq"
        else:
            raise LLMError(
                "No API key found. Set GROQ_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY "
                "(env var or .env file), or run with --offline."
            )
    if provider == "anthropic":
        return AnthropicLLM(model)
    if provider == "openai":
        return OpenAILLM(model)
    if provider == "groq":
        if not os.getenv("GROQ_API_KEY"):
            raise LLMError("GROQ_API_KEY is not set.")
        return GroqLLM(model)
    raise LLMError(f"unknown provider '{provider}'")


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def extract_json(text: str) -> str:
    """Models sometimes wrap JSON in prose or code fences; pull out the outermost object."""
    text = _FENCE.sub("", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in model output")
    return text[start : end + 1]


def call_json(
    llm: LLM,
    model_cls: type[T],
    system: str,
    user: str,
    stage: str,
    tracer: Tracer,
    retries: int = 2,
) -> T:
    """Call the LLM and validate against `model_cls`. On malformed output, re-ask with the error."""
    prompt, last_err = user, ""
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            raw = llm.complete(system, prompt, stage)
            obj = model_cls.model_validate_json(extract_json(raw))
            tracer.log("llm_call", stage=stage, attempt=attempt, ok=True, ms=int((time.time() - t0) * 1000))
            return obj
        except (ValidationError, ValueError, json.JSONDecodeError) as e:
            last_err = str(e)[:400]
            tracer.log("llm_call", stage=stage, attempt=attempt, ok=False, error=last_err)
            prompt = (
                f"{user}\n\nYour previous reply was invalid: {last_err}\n"
                "Reply again with ONLY a valid JSON object that matches the requested shape."
            )
        except Exception as e:  # network / provider error that the SDK retries could not fix
            last_err = f"{type(e).__name__}: {str(e)[:300]}"
            tracer.log("llm_call", stage=stage, attempt=attempt, ok=False, error=last_err)
            time.sleep(min(2**attempt, 4))
    raise LLMError(f"stage '{stage}' failed after {retries + 1} attempts: {last_err}")
