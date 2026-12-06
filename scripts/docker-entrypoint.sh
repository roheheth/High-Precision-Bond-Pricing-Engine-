#!/bin/sh
set -eu

python -m bondengine.cli.main demo
exec uvicorn bondengine.api.app:app --host 0.0.0.0 --port "${PORT:-8000}"
