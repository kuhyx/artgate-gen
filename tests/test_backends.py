"""Tests for backbone selection: FLUX.1-schnell is the default and only one."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest

from artgate_gen import backends, pipeline
from artgate_gen.cli import build_parser, main
from tests.assertions import check, check_equal

if TYPE_CHECKING:
    from pathlib import Path

    from artgate_gen.profiling import RunProfile


def test_flux_is_the_default_backend() -> None:
    """Omitting ``--backend`` renders with FLUX.1-schnell."""
    args = build_parser().parse_args(["out", "axe=a stone axe"])
    check_equal(actual=args.backend, expected="flux", message="the default backend")
    check_equal(actual=backends.DEFAULT, expected="flux", message="the registry")


def test_flux_resolves_to_the_pipeline_module() -> None:
    """The registry maps the name onto the module that renders with it."""
    check(condition=backends.load("flux") is pipeline, message="flux is pipeline")


@pytest.mark.parametrize("removed", ["sdxl", "sd35"])
def test_the_non_free_backends_are_gone(removed: str) -> None:
    """SDXL and SD3.5 (use-restricted weight licences) are usage errors now."""
    check(condition=removed not in backends.MODULES, message=f"{removed} unregistered")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["out", "axe=a stone axe", "--backend", removed])


def test_the_cli_renders_with_the_chosen_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--backend flux`` routes the whole run through the pipeline module."""
    used: list[str] = []
    original = pipeline.load_pipeline

    def spy(profile: RunProfile | None = None) -> object:
        used.append("flux")
        return original(profile)

    monkeypatch.setattr(pipeline, "load_pipeline", spy)
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate.py", str(tmp_path), "axe=a stone axe", "--backend", "flux"],
    )
    main()
    check_equal(actual=used, expected=["flux"], message="the Flux loader ran")
    check(condition=(tmp_path / "axe.png").exists(), message="the icon was written")
