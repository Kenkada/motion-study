#!/usr/bin/env bash
# Author: Pranjal Singh Sesodia
# Starts the website at http://localhost:8800 (Ctrl+C to stop).
cd "$(dirname "$0")"
exec .venv/bin/python figure_service/app.py --port 8800 "$@"
