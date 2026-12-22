#!/bin/bash
# Build the browser version for https://kuhy.duckdns.org/apps/artgate-gen/.
# The page runs the gate in Pyodide; every path in it is relative.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 -c 'import PIL' 2>/dev/null && exec python3 scripts/build_site.py build/site
[[ -x venv/bin/python ]] || { python3 -m venv venv && venv/bin/pip install -q pillow; }
venv/bin/python scripts/build_site.py build/site
