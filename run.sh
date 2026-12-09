#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
set -a
source .env
EMBEDDING_API_KEY="${EMBEDDING_API_KEY:-${OPENAI_API_KEY:-}}"
EMBEDDING_BASE_URL="${EMBEDDING_BASE_URL:-${OPENAI_BASE_URL:-}}"
set +a
export PYTHONUNBUFFERED=1
exec python3 -m uvicorn "${APP:-app.main:app}" --host 0.0.0.0 --port 8000 --workers 1 --log-level info 2>&1 | tee server.log
