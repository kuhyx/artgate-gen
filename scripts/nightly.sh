#!/bin/bash
# The nightly checks on kuhy's PC (todoImplementer nightly.py). Every check runs,
# also after a red one; the red ones are named at the end.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

red=()
check() { # check <name> <command...>; exit 75 means the build queue is busy
    local name=$1 rc
    shift
    echo "== $name"
    while :; do
        rc=0
        "$@" || rc=$?
        ((rc == 75)) || break
    done
    ((rc == 0)) || red+=("$name")
}

check venv bash -c "[[ -x venv/bin/python ]] || uv venv -q venv &&
    uv pip install -q --python venv/bin/python -e '.[dev]'"
check format venv/bin/ruff format --check .
check tests venv/bin/pytest

if ((${#red[@]})); then
    echo "nightly: red: ${red[*]}" >&2
    exit 1
fi
echo "nightly: all green"
