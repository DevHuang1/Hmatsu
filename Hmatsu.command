#!/bin/bash
# Double-click in Finder to open the Hmatsu UI (starts the local server if needed).
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "Environment missing. Run ./setup.sh once first."
  read -r -p "Press Enter to close..."
  exit 1
fi
if ! lsof -ti :8765 >/dev/null 2>&1; then
  mkdir -p /tmp/hmatsu
  nohup .venv/bin/python app/live_test/server.py --port 8765 > /tmp/hmatsu/ui.log 2>&1 &
  for _ in $(seq 1 40); do
    sleep 1
    if curl -s -m 1 http://127.0.0.1:8765/health | grep -q '"ok": true'; then break; fi
  done
fi
open "http://127.0.0.1:8765/"
