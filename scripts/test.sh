#!/bin/bash

# ============================================================================
# Run the full test suite. A fresh clone or worktree has no venv/ (it is
# gitignored), so make one first: the pinned requirements plus pytest, through
# uv when it is there (seconds from its cache), else python -m venv and pip.
# An existing venv/ is used as it is.
# ============================================================================

set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

if [[ ! -x venv/bin/python ]]; then
    echo "test: no venv/, making one from requirements.txt" >&2
    if command -v uv >/dev/null 2>&1; then
        uv venv -q venv
        uv pip install -q --python venv/bin/python -r requirements.txt pytest pytest-cov
    else
        python3 -m venv venv
        venv/bin/pip install -q -r requirements.txt pytest pytest-cov
    fi
fi

exec venv/bin/python -m pytest -q "$@"
