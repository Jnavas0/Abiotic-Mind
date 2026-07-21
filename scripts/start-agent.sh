#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -z "${ABIOTIC_CONTROL_PLANE_URL:-}" || -z "${ABIOTIC_AGENT_TOKEN:-}" ]]; then
  echo "Set ABIOTIC_CONTROL_PLANE_URL and ABIOTIC_AGENT_TOKEN from Abiotic Mind → Runners." >&2
  exit 2
fi
export PYTHONPATH="$ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$ROOT/.venv/bin:$PATH"
exec "$ROOT/.venv/bin/python" "$ROOT/engine/run_agent.py"

