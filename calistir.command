#!/bin/bash
# Mac / Linux: çift tıklayın ya da terminalde  bash calistir.command
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  PY=""
  for p in python3 /opt/anaconda3/bin/python3 "$HOME"/anaconda3/bin/python3 /opt/homebrew/bin/python3 \
           /usr/local/bin/python3 /Library/Frameworks/Python.framework/Versions/Current/bin/python3; do
    if "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then PY="$p"; break; fi
  done
  if [ -z "$PY" ]; then
    echo "Python 3.10 veya üstü bulunamadı. https://www.python.org/downloads adresinden kurun."
    exit 1
  fi
  echo "Sanal ortam kuruluyor: $("$PY" --version)"
  "$PY" -m venv .venv || exit 1
fi
if [ ! -f .venv/kuruldu ] || [ requirements.txt -nt .venv/kuruldu ]; then
  .venv/bin/python -m pip install -r requirements.txt || exit 1
  touch .venv/kuruldu
fi
exec .venv/bin/python -m streamlit run uygulama.py
