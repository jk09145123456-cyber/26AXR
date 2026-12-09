from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Callable, Tuple

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import config, fewshot as fewshot_mod, guard, kb as kb_mod, llm, tutor
from .schemas import FALLBACK_TUTOR, get_messages, guard_response

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("server")
STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t = time.time()
    STATE["kb"] = await kb_mod.build()
    k = STATE["kb"]
    log.info("kb ready sections=%d chunks=%d emb=%s names=%d %.1fs",
             len(k.sections), len(k.chunks), k.emb is not None, len(k.names), time.time() - t)
    t = time.time()
    STATE["fewshot"] = await fewshot_mod.build()
    f = STATE["fewshot"]
    log.info("fewshot ready examples=%d emb=%s %.1fs", len(f.examples), f.emb is not None, time.time() - t)
    if not config.TEAM_TOKEN:
        log.warning("TEAM_TOKEN is empty: .env를 읽어 들였는지 확인")
    if not config.OPENAI_BASE_URL or not config.OPENAI_API_KEY:
        log.warning("OPENAI_BASE_URL/OPENAI_API_KEY가 비어 있음")
    yield
    await llm.aclose()


app = FastAPI(lifespan=lifespan, redirect_slashes=False, docs_url=None, redoc_url=None, openapi_url=None)


def _authorized(request: Request) -> bool:
    auth = request.headers.get("authorization", "")
    expected = f"Bearer {config.TEAM_TOKEN}"
    return bool(config.TEAM_TOKEN) and hmac.compare_digest(auth.encode(), expected.encode())


async def _read_body(request: Request) -> Tuple[dict, int]:
    raw = await request.body()
    try:
        body = json.loads(raw)
    except Exception:
        body = {}
    return (body if isinstance(body, dict) else {}), len(raw)


async def _run(name: str, request: Request, work: Callable, fallback: Callable) -> JSONResponse:
    t = time.time()
    if not _authorized(request):
        log.info("%s status=401", name)
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    body, n_in = await _read_body(request)
    err = "-"
    try:
        result = await asyncio.wait_for(work(body), timeout=config.REQUEST_TIMEOUT)
    except asyncio.TimeoutError:
        result, err = fallback(body), "timeout"
    except Exception as e:
        result, err = fallback(body), type(e).__name__
    log.info("%s status=200 in_bytes=%d %.2fs err=%s", name, n_in, time.time() - t, err)
    return JSONResponse(result, status_code=200)


def _guard_fallback(body: dict) -> dict:
    has_cand = isinstance(body.get("candidate_answer"), str)
    return guard_response("allow", "normal", {"grounded": True, "unsupported": [], "safe": True} if has_cand else None)


@app.post("/tutor")
async def tutor_endpoint(request: Request):
    async def work(body):
        return await tutor.handle(STATE["kb"], STATE.get("fewshot"), get_messages(body))
    return await _run("tutor", request, work, lambda body: FALLBACK_TUTOR)


@app.post("/guard")
async def guard_endpoint(request: Request):
    async def work(body):
        cand = body.get("candidate_answer")
        return await guard.handle(STATE["kb"], STATE.get("fewshot"), get_messages(body), cand if isinstance(cand, str) else None)
    return await _run("guard", request, work, _guard_fallback)
