#!/bin/bash
# Double-click to start PostureCoach. First run installs everything (a few minutes).
cd "$(dirname "$0")"
PY=""
for c in python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1; then
    v=$("$c" -c 'import sys;print(sys.version_info[0]*100+sys.version_info[1])' 2>/dev/null)
    if [ -n "$v" ] && [ "$v" -ge 309 ]; then PY="$c"; break; fi
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10+ is needed. Install Python 3.12 from https://www.python.org/downloads/macos/ and run this again."
  read -p "Press Enter to close"; exit 1
fi
if [ ! -x ".venv/bin/python" ]; then
  echo "Setting up PostureCoach with $PY (first run only)…"
  "$PY" -m venv .venv || { echo "Could not create a virtual environment."; read -p "Press Enter to close"; exit 1; }
  .venv/bin/python -m pip install --upgrade pip -q
  if ! .venv/bin/python -m pip install -r requirements.txt; then
    echo ""
    echo "Install failed. MediaPipe may not support your Python version ($($PY --version))."
    echo "Install Python 3.12 from https://www.python.org/downloads/macos/ , delete the .venv folder here, and run again."
    rm -rf .venv; read -p "Press Enter to close"; exit 1
  fi
fi
exec .venv/bin/python posture_coach.py
