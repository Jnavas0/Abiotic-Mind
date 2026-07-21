#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$ROOT/.venv/bin:$PATH"
echo "start-engine.sh is retained for standalone LM Studio evaluation. For SaaS training use start-agent.sh." >&2
exec "$ROOT/.venv/bin/python" "$ROOT/engine/run.py"
