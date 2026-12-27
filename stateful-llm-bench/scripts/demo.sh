#!/usr/bin/env bash
# Launch the offline demo dashboard (no model/GPU needed; reads recorded results).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"
exec "$PY" web/app.py "$@"
