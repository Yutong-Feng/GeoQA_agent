#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${GEOQA_VALIDATE_PORT:-18100}"
cd "$REPO_DIR"
export GEOQA_VALIDATE_DATA_DIR="${GEOQA_VALIDATE_DATA_DIR:-$REPO_DIR/data_agent/singapore}"
export GEOQA_VALIDATE_RUNS_DIR="${GEOQA_VALIDATE_RUNS_DIR:-$REPO_DIR/experiment-validate/01_baseline/api-runs}"
export GEOQA_VALIDATE_LLM_CONFIG="${GEOQA_VALIDATE_LLM_CONFIG:-$REPO_DIR/configs/llm.toml}"
export GEOQA_VALIDATE_API_KEYS="${GEOQA_VALIDATE_API_KEYS:-$REPO_DIR/secrets/api_keys.toml}"
exec python -m uvicorn geoqa.validation.api:app --host "${GEOQA_VALIDATE_HOST:-127.0.0.1}" --port "$PORT"
