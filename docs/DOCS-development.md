# Development

## Setup

```bash
git clone https://github.com/kuhyx/artgate-gen
cd artgate-gen
python -m venv venv
venv/bin/pip install -e ".[dev]"
pre-commit install && pre-commit install --hook-type pre-push
```

Generation additionally needs `.[generate]`, the `sd-cli` binary from
stable-diffusion.cpp (`./run.sh --setup-only` installs it) and a Vulkan GPU.
Everything else — the gate, the finisher, the CLI, the whole test suite — runs
without them.

## The gate

```bash
ruff check . && ruff format --check .
mypy --strict artgate_gen tools tests generate.py mcp_server.py
pytest
python tools/check_line_cap.py
shellcheck run.sh
```

These checks take less than two seconds.
Each night the PC runs `scripts/nightly.sh`, which runs `ruff format` and the tests.

The mypy cache key covers every path mypy is given, `tests/` included. An
earlier key omitted it, so editing a test reused a cache computed before the
edit and hid a real strict-mode failure until CI caught it. A cold
`mypy --strict` over this tree is ~35s, so the cache earns its place — but
only if it invalidates correctly.

## Three rules that shape the code

**No file has more than 250 lines.**
`tools/check_line_cap.py` checks each text file when you commit.
The rule has no list of files that may break it.

**No lint suppressions.** `ruff` runs with `select = ["ALL"]` and there are no
`# noqa` comments and no per-file ignores anywhere. The five entries in the
global `ignore` list are all rules that cannot be satisfied in source, and each
carries its reason. When a rule fires, fix the code — the exits used so far
were `contextlib.suppress` for blind excepts, a `console.emit` helper for
prints, and `importlib` for deliberately deferred imports.

**100% branch coverage.** `pytest` fails below it. Warnings are errors, which
has already earned its keep: it caught a file-descriptor leak in the repair
path and a Pillow 14 deprecation in `describe_icon`.

## Tests without a GPU

`tests/stubs/` holds real stub packages for transformers and huggingface_hub,
installed into `sys.modules` by `tests/conftest.py` before anything imports
them. They are ordinary source: linted, type-checked and diffable.

Rendering is tested through a real subprocess: `tests/conftest.py` points
`ARTGATE_SD_CLI` at a wrapper around `tests/fake_sd_cli.py`, which parses the
same flags as `sd-cli`, writes a flat PNG at `-W` x `-H`, and can be told
(`FAKE_SD_MODE`) to fail, write nothing, or write the wrong size.

numpy and Pillow are **not** stubbed. The finisher and the gate do genuine
array work, and faking that would make the coverage meaningless.

Tests use the `check_*` helpers from `tests/assertions.py` rather than bare
`assert`, because `S101` applies here too. Each one carries an explanation,
which is what you read when it fails.

## The vendored gate

`artgate_gen/gate/` is vendored from `python_pkg/artgate` in the author's
`testsAndMisc` repository, with its tests. It is a copy and can drift; there is
no sync mechanism, because sync mechanisms rot silently. The vendored tests are
the behavioural contract.

When changing anything under `gate/`, check a real icon's `--json` verdict
before and after. Passing the tests is weaker evidence than it looks, because
the tests came from the same source as the code.

## Releasing

A tag builds nothing.
You build a wheel by hand.
Then you install it in a new `venv`.
The wheel must hold the style files.
The tests do not check that.
