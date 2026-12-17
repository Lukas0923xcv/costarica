#!/usr/bin/env bash
# Starts the web app on http://localhost:8000
set -euo pipefail
cd "$(dirname "$0")"
# shellcheck disable=SC1091
. .venv/bin/activate
exec python -m app serve "$@"
