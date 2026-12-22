"""Tests for the Python the browser page calls (``site/bridge.py``)."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

from PIL import Image

from artgate_gen.pipeline import full_prompt
from artgate_gen.targets import TARGETS
from tests.assertions import check, check_equal

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
ICONS = ROOT / "art" / "icons-64px"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("bridge", ROOT / "site/bridge.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bridge = _load()


def _spec_text(name: str) -> str:
    return (ROOT / "artgate_gen" / "styles" / name).read_text(encoding="utf-8")


def _verdict(data: bytes, spec: str = "pixel_icon_64.toml") -> dict:
    return json.loads(bridge.check(data, _spec_text(spec)))


def test_accepted_icon_passes_every_gate() -> None:
    """A shipped icon passes, with numbers for each declared gate."""
    verdict = _verdict((ICONS / "coin.png").read_bytes())
    check_equal(actual=verdict["exit"], expected=0, message="exit")
    check(condition=all(c["ok"] for c in verdict["checks"]), message="all ok")
    check(condition=verdict["overlay"] is None, message="nothing to mark")


def test_soft_resize_fails_with_marked_pixels() -> None:
    """A smooth resize fails and the overlay shows where."""
    soft = bridge.soft_resize((ICONS / "sword.png").read_bytes())
    verdict = _verdict(soft)
    check_equal(actual=verdict["exit"], expected=1, message="exit")
    failed = {code for c in verdict["checks"] for code in c["codes"]}
    check_equal(actual=failed, expected=set(verdict["codes"]), message="codes")
    check(condition=verdict["overlay"] is not None, message="overlay")


def test_broken_spec_reports_why() -> None:
    """An unreadable spec is exit 2 with a message, not a crash."""
    verdict = json.loads(bridge.check((ICONS / "coin.png").read_bytes(), "nope ="))
    check_equal(actual=verdict["exit"], expected=2, message="exit")
    check(condition=bool(verdict["error"]), message="error text")


def test_finish_makes_an_icon_of_the_target_size() -> None:
    """The real finisher runs on a visitor's render."""
    raw = (ROOT / "art" / "raw-1024px" / "apple.png").read_bytes()
    with Image.open(io.BytesIO(bridge.finish(raw, "64x64"))) as image:
        check_equal(actual=image.size, expected=(64, 64), message="size")


def test_prompt_stem_matches_the_real_pipeline() -> None:
    """The page builds ``style, subject``, exactly like the generator."""
    listed = {t["key"]: t for t in json.loads(bridge.targets())}
    for (width, height), target in TARGETS.items():
        stem = listed[f"{width}x{height}"]["style"]
        check_equal(
            actual=f"{stem}, a lamp",
            expected=full_prompt("a lamp", target),
            message="prompt",
        )


def test_check_takes_the_page_byte_array() -> None:
    """Pyodide passes a proxy of a JavaScript array, read through ``to_py``."""
    data = (ICONS / "coin.png").read_bytes()
    proxy = SimpleNamespace(to_py=lambda: memoryview(data))
    check_equal(actual=_verdict(proxy)["exit"], expected=0, message="exit")
