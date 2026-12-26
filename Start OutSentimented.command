#!/bin/zsh
cd -- "${0:A:h}" || exit 1
if [[ ! -x .venv-train/bin/python ]]; then
  print 'The project Python environment is missing. See README.md for setup.'
  read '?Press Enter to close.'
  exit 1
fi
.venv-train/bin/python scripts/web_app.py --open
if [[ $? -ne 0 ]]; then
  read '?Press Enter to close.'
fi
