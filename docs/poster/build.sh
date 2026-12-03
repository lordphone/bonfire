#!/bin/sh
# Rebuild poster.pdf (36 x 42 in). make_figures.py needs matplotlib and segno; printing needs Google Chrome.
cd "$(dirname "$0")" && "${PYTHON:-python3}" make_figures.py >/dev/null && "${PYTHON:-python3}" make_poster.py && "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --allow-file-access-from-files --no-pdf-header-footer --user-data-dir="$(mktemp -d)" --print-to-pdf=poster.pdf "file://$PWD/poster.html"
