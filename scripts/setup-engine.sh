#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
VENV="$ROOT/.venv"
LLAMA_FACTORY_REF="${LLAMA_FACTORY_REF:-7af909522a951e3ad9f022ea6f88b6755257eaa5}"

"$PYTHON" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/pip" install \
  -r "$ROOT/engine/requirements.txt" \
  "git+https://github.com/hiyouga/LlamaFactory.git@$LLAMA_FACTORY_REF" \
  "bitsandbytes==0.49.2"
echo "Abiotic Mind is ready. Start a self-hosted API with scripts/start-api.sh or enroll this machine with scripts/start-agent.sh."
