#!/usr/bin/env bash
# Convenience launcher for the DeepFER backend API.
cd "$(dirname "$0")"
python3 -m venv .venv 2>/dev/null || true
source .venv/bin/activate 2>/dev/null || true
pip install -r requirements.txt --break-system-packages 2>/dev/null || pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
