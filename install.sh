#!/bin/sh
set -eu
cd "$(dirname "$0")"
PY=""
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1; then
    PY="$candidate"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "EYE requires Python 3.9+. No usable interpreter was found."
  exit 1
fi
exec "$PY" bootstrap.py --install-only
