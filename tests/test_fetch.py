"""Tests for the model cache fetcher.

The probe branches on whether ``snapshot_download`` raises, and it must use the
same allow-patterns the real download uses: a probe with different patterns
once let a partial cache pass as complete.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from artgate_gen.fetch import REPOS, fetch_thrifty, is_cached
from artgate_gen.pipeline import MODEL, MODEL_FILES, TOKENIZER, TOKENIZER_FILES
from tests.assertions import check, check_equal

if TYPE_CHECKING:
    import pytest


def test_repos_fetch_exactly_what_a_render_reads() -> None:
    """Only the files the pipeline resolves; never a whole-repo snapshot."""
    check_equal(
        actual=dict(REPOS),
        expected={MODEL: list(MODEL_FILES), TOKENIZER: list(TOKENIZER_FILES)},
        message="every resolved file is fetched, and nothing else",
    )


def test_is_cached_is_true_when_the_probe_succeeds() -> None:
    """A resolvable snapshot means the files are present."""
    check(condition=is_cached(*REPOS[0]), message="a cached repo probes true")


def test_is_cached_is_false_when_the_probe_raises() -> None:
    """A failing probe means a download is still required."""
    sys.modules["huggingface_hub"].missing.add(MODEL)
    check(condition=not is_cached(*REPOS[0]), message="an uncached repo probes false")


def test_the_probe_uses_the_download_patterns(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cache probe and the download ask about the same files."""
    seen: list[object] = []

    def _record(repo_id: str, **kwargs: object) -> str:
        seen.append(kwargs.get("allow_patterns"))
        return f"/stub/cache/{repo_id}"

    monkeypatch.setattr("artgate_gen.fetch.snapshot_download", _record)
    fetch_thrifty()
    check_equal(
        actual=seen,
        expected=[allow for _, allow in REPOS],
        message="each probe passes its repo's patterns",
    )


def test_thrifty_reports_a_complete_cache(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With everything cached, nothing is downloaded."""
    fetch_thrifty()
    out = capsys.readouterr().out
    check(condition="already cached" in out, message="reports the cache is populated")


def test_thrifty_downloads_what_is_missing(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing repositories are fetched and reported individually."""
    hub = sys.modules["huggingface_hub"]
    hub.missing.add(MODEL)
    original = hub.snapshot_download

    def _download(repo_id: str, **kwargs: object) -> str:
        if kwargs.get("local_files_only"):
            return str(original(repo_id, **kwargs))
        hub.missing.discard(repo_id)
        return f"/stub/cache/{repo_id}"

    monkeypatch.setattr("artgate_gen.fetch.snapshot_download", _download)
    fetch_thrifty()
    out = capsys.readouterr().out
    check(condition="fetching 1 of 2" in out, message="reports the work to be done")
    check(condition=f"cached {MODEL}" in out, message="reports each fetch")
