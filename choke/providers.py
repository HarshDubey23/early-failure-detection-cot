"""OpenAI-compatible generator providers (Groq, local Ollama, any other endpoint).

Keys are read from the environment only and never returned by the API. Each call returns the model's visible
answer text plus measured usage, latency and finish reason; provider-side reasoning fields are dropped, never shown.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

import httpx


@dataclass
class Provider:
    name: str
    base_url: str
    key_env: str | None          # environment variable holding the key (None = no key needed, e.g. Ollama)
    default_model: str
    available: list = field(default_factory=list)
    status: str = "unchecked"     # unchecked | ok | no_key | unreachable | error
    detail: str = ""

    @property
    def key(self) -> str:
        return os.environ.get(self.key_env, "") if self.key_env else ""

    def public(self) -> dict:
        """What the API may show: never the key itself."""
        return {"name": self.name, "base_url": self.base_url, "key_env": self.key_env, "key_set": bool(self.key),
                "default_model": self.default_model, "available": self.available, "status": self.status,
                "detail": self.detail}


def default_providers() -> dict:
    ps = [
        Provider("groq", os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
                 "GROQ_API_KEY" if os.environ.get("GROQ_API_KEY") or not os.environ.get("LLM_API_KEY") else "LLM_API_KEY",
                 os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")),
        Provider("hf", os.environ.get("HF_ROUTER_URL", "https://router.huggingface.co/v1"), "HF_TOKEN",
                 os.environ.get("HF_MODEL", "openai/gpt-oss-20b")),
    ]
    if os.environ.get("CHOKE_PUBLIC") != "1":   # a public deployment has no local Ollama
        ps.append(Provider("ollama", os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1"), None,
                           os.environ.get("OLLAMA_MODEL", "llama3.2:3b")))
    if os.environ.get("CUSTOM_LLM_BASE_URL"):
        ps.append(Provider("custom", os.environ["CUSTOM_LLM_BASE_URL"], "CUSTOM_LLM_API_KEY",
                           os.environ.get("CUSTOM_LLM_MODEL", "")))
    return {p.name: p for p in ps}


def _headers(p: Provider) -> dict:
    return {"Authorization": f"Bearer {p.key}"} if p.key else {}


def check(p: Provider, timeout: float = 8.0) -> Provider:
    """Startup availability check: list the endpoint's models and confirm the default model is served."""
    if p.key_env and not p.key:
        p.status, p.detail, p.available = "no_key", f"set {p.key_env} to enable this provider", []
        return p
    try:
        r = httpx.get(f"{p.base_url.rstrip('/')}/models", headers=_headers(p), timeout=timeout)
        r.raise_for_status()
        p.available = sorted(m["id"] for m in r.json().get("data", []) if m.get("id"))
        p.status = "ok"
        p.detail = "" if p.default_model in p.available else f"default model {p.default_model!r} is not served here"
    except httpx.HTTPStatusError as e:
        p.status, p.detail, p.available = "error", f"HTTP {e.response.status_code} from /models", []
    except httpx.HTTPError as e:
        p.status, p.detail, p.available = "unreachable", type(e).__name__, []
    return p


class GenerationError(RuntimeError):
    pass


THINK = re.compile(r"<think>.*?</think>", re.S)


@dataclass
class Generation:
    text: str
    model: str                    # model id reported by the provider
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: int


async def generate(client: httpx.AsyncClient, p: Provider, model: str, messages: list, *, temperature: float,
                   top_p: float, max_tokens: int, seed: int | None, timeout: float) -> Generation:
    if p.key_env and not p.key:
        raise GenerationError(f"{p.name}: no API key (set {p.key_env})")
    body = {"model": model, "messages": messages, "temperature": temperature, "top_p": top_p,
            "max_tokens": max_tokens, "stream": False}
    if seed is not None:
        body["seed"] = seed
    if p.name == "groq" and "gpt-oss" in model:
        body["reasoning_effort"] = "low"     # spend the token budget on the answer; reasoning is never shown
    t0 = time.perf_counter()
    try:
        r = await client.post(f"{p.base_url.rstrip('/')}/chat/completions", json=body, headers=_headers(p),
                              timeout=timeout)
    except httpx.TimeoutException as e:
        raise GenerationError(f"{p.name}/{model}: timed out after {timeout:.0f}s") from e
    except httpx.HTTPError as e:
        raise GenerationError(f"{p.name}/{model}: {type(e).__name__}") from e
    ms = int((time.perf_counter() - t0) * 1000)
    if r.status_code >= 400:
        raise GenerationError(f"{p.name}/{model}: HTTP {r.status_code}: {r.text[:300]}")
    try:
        j = r.json()
        ch = j["choices"][0]
        text = ch.get("message", {}).get("content") or ""
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise GenerationError(f"{p.name}/{model}: malformed response") from e
    u = j.get("usage") or {}
    return Generation(THINK.sub("", text).split("</think>")[-1].strip(), j.get("model") or model,
                      ch.get("finish_reason"), u.get("prompt_tokens"), u.get("completion_tokens"), ms)
