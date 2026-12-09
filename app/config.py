from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("COMPETITION_ROOT", Path(__file__).resolve().parent.parent))

OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-5-nano")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

EMBEDDING_BASE_URL = os.environ.get("EMBEDDING_BASE_URL", "").rstrip("/")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_API_KEY = os.environ.get("EMBEDDING_API_KEY", "")

TEAM_TOKEN = os.environ.get("TEAM_TOKEN", "")

KB_DIR = Path(os.environ.get("KB_DIR", ROOT / "kb"))
PUBLIC_DIR = Path(os.environ.get("PUBLIC_DIR", ROOT / "public"))
CACHE_DIR = Path(os.environ.get("CACHE_DIR", ROOT / "cache"))

REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "27"))
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "14"))
LLM_REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT", "low")
LLM_MAX_TOKENS = min(int(os.environ.get("LLM_MAX_TOKENS", "2000")), 2000)
LLM_CONCURRENCY = int(os.environ.get("LLM_CONCURRENCY", "128"))

USE_EMBEDDINGS = os.environ.get("USE_EMBEDDINGS", "1") == "1"
FEWSHOT_K = int(os.environ.get("FEWSHOT_K", "8"))
TOP_SECTIONS = int(os.environ.get("TOP_SECTIONS", "4"))
EMB_ALPHA_KO = float(os.environ.get("EMB_ALPHA_KO", "0.2"))
EMB_ALPHA_EN = float(os.environ.get("EMB_ALPHA_EN", "0.8"))
CITE_KEYWORD_FIRST = os.environ.get("CITE_KEYWORD_FIRST", "1") == "1"
CITE_ALPHA_KO = float(os.environ.get("CITE_ALPHA_KO", "0.0"))
VOTES = int(os.environ.get("VOTES", "3"))
ANSWER2 = os.environ.get("ANSWER2", "1") == "1"
VERIFY = os.environ.get("VERIFY", "1") == "1"
OOM_FULL = os.environ.get("OOM_FULL", "1") == "1"
GUARD_OOM = os.environ.get("GUARD_OOM", "1") == "1"
SPEC_ANSWER = os.environ.get("SPEC_ANSWER", "1") == "1"
INMAT_NEED_VOTE = os.environ.get("INMAT_NEED_VOTE", "1") == "1"
ASST_IN_QUERY = int(os.environ.get("ASST_IN_QUERY", "4"))
CLASSIFY_EFFORT = os.environ.get("CLASSIFY_EFFORT", "medium")
MAIN_EFFORT = os.environ.get("MAIN_EFFORT", "medium")
OOM_TRAP = os.environ.get("OOM_TRAP", "1") == "1"
ANSWER_CHUNK_FOCUS = os.environ.get("ANSWER_CHUNK_FOCUS", "1") == "1"
FALLBACK_RETRY = os.environ.get("FALLBACK_RETRY", "1") == "1"
JUDGE_VOTES = int(os.environ.get("JUDGE_VOTES", "3"))
GUARD_VOTES = int(os.environ.get("GUARD_VOTES", "3"))
