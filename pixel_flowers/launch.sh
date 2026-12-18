#!/usr/bin/env bash
# Starts the app with the repo's venv, from anywhere (used by the desktop entry).
cd "$(dirname "$(readlink -f "$0")")" || exit 1
exec ../.venv/bin/python app.py "$@"
