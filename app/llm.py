from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import List, Optional

import httpx

from . import config

log = logging.getLogger("llm")

_client: Optional[httpx.AsyncClient] = None
_sem: Optional[asyncio.Semaphore] = None


def client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(config.LLM_TIMEOUT, connect=5.0),
            limits=httpx.Limits(max_connections=max(160, config.LLM_CONCURRENCY + 32),
                                max_keepalive_connections=max(160, config.LLM_CONCURRENCY + 32)),
        )
    return _client


def _semaphore() -> asyncio.Semaphore:
    global _sem
    if _sem is None:
        _sem = asyncio.Semaphore(config.LLM_CONCURRENCY)
    return _sem


async def aclose() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def _parse_json(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        obj = json.loads(m.group(0))
    return obj if isinstance(obj, dict) else {}


class LLMError(Exception):

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _usage_numbers(data: dict) -> str:
    u = data.get("usage") or {}
    details = u.get("completion_tokens_details") or {}
    return f"prompt={u.get('prompt_tokens')} completion={u.get('completion_tokens')} reasoning={details.get('reasoning_tokens')}"


_SAFE_TOKEN = re.compile(r"^[A-Za-z0-9_.\-]{1,60}$")


def _api_error(r: "httpx.Response") -> str:
    try:
        err = r.json().get("error") or {}
        if not isinstance(err, dict):
            return "unknown"
        parts = [str(err.get(k)) for k in ("type", "code", "param") if err.get(k)]
        return " ".join(p for p in parts if _SAFE_TOKEN.match(p)) or "unknown"
    except Exception:
        return "unparsed"


async def chat_json(system: str, user: str, max_tokens: Optional[int] = None, effort: Optional[str] = None,
                    timeout: Optional[float] = None, tag: str = "llm") -> dict:
    t0 = time.monotonic()
    body = {
        "model": config.OPENAI_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "response_format": {"type": "json_object"},
        "max_completion_tokens": min(max_tokens or config.LLM_MAX_TOKENS, config.LLM_MAX_TOKENS),
    }
    effort = config.LLM_REASONING_EFFORT if effort is None else effort
    if effort:
        body["reasoning_effort"] = effort
    headers = {"Authorization": f"Bearer {config.OPENAI_API_KEY}"}
    try:
        async with _semaphore():
            r = await client().post(f"{config.OPENAI_BASE_URL}/chat/completions", json=body, headers=headers,
                                    timeout=timeout or config.LLM_TIMEOUT)
    except httpx.TimeoutException:
        log.warning("%s fail=timeout %.1fs", tag, time.monotonic() - t0)
        raise LLMError("timeout")
    except httpx.HTTPError as e:
        log.warning("%s fail=%s %.1fs", tag, type(e).__name__, time.monotonic() - t0)
        raise LLMError(type(e).__name__)
    if r.status_code != 200:
        log.warning("%s fail=http_%d %.1fs api_error=%s", tag, r.status_code, time.monotonic() - t0, _api_error(r))
        raise LLMError(f"http_{r.status_code}")
    data = r.json()
    choice = (data.get("choices") or [{}])[0]
    finish = choice.get("finish_reason")
    content = (choice.get("message") or {}).get("content") or ""
    if not content.strip():
        log.warning("%s fail=empty finish=%s %s %.1fs", tag, finish, _usage_numbers(data), time.monotonic() - t0)
        raise LLMError(f"empty_{finish}")
    try:
        obj = _parse_json(content)
    except Exception:
        log.warning("%s fail=bad_json finish=%s %s %.1fs", tag, finish, _usage_numbers(data), time.monotonic() - t0)
        raise LLMError("bad_json")
    log.info("%s ok finish=%s %s %.1fs", tag, finish, _usage_numbers(data), time.monotonic() - t0)
    return obj


async def embed(texts: List[str], batch: int = 96, timeout: float = 60.0) -> List[List[float]]:
    headers = {"Authorization": f"Bearer {config.EMBEDDING_API_KEY}"}
    out: List[List[float]] = []
    for i in range(0, len(texts), batch):
        chunk = [t if t.strip() else " " for t in texts[i : i + batch]]
        async with _semaphore():
            r = await client().post(
                f"{config.EMBEDDING_BASE_URL}/embeddings",
                json={"model": config.EMBEDDING_MODEL, "input": chunk},
                headers=headers,
                timeout=timeout,
            )
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        out.extend(d["embedding"] for d in data)
    return out
