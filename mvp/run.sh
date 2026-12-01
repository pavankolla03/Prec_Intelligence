#!/usr/bin/env bash
# Start the Precision Intelligence MVP: build the synthetic demo database if it is missing, then serve the API and
# web UI on http://127.0.0.1:8765 (local only). Set PI_PORT to change the port, PI_PYTHON to choose the interpreter.
set -euo pipefail

cd "$(dirname "$0")"
PY="${PI_PYTHON:-../03_engine/.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

if [ -z "${PI_DB_URL:-}" ]; then
  "$PY" -m pi_mvp.cli demo-db --if-missing
fi

exec "$PY" -m pi_mvp.cli serve --host 127.0.0.1 --port "${PI_PORT:-8765}"
