"""What the browser page calls: the real gate and finishers, plus measurements.

Runs in Pyodide. Verdicts come from ``artgate_gen.gate.cli.evaluate``; this
module only adds the numbers and the overlay mask that explain them.
"""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from artgate_gen.gate import backdrop, contrast, pixels
from artgate_gen.gate.cli import evaluate
from artgate_gen.gate.codes import Code
from artgate_gen.gate.spec import TargetSpec, load_spec
from artgate_gen.targets import TARGETS

# Larger uploads would exhaust the memory of a phone browser.
MAX_SIDE = 4096
_SHOWN_COLOURS = 64


def _rgba(data: bytes) -> np.ndarray:
    # The page hands over a JavaScript Uint8Array, not bytes.
    data = data.to_py() if hasattr(data, "to_py") else data
    with Image.open(io.BytesIO(data)) as img:
        if max(img.size) > MAX_SIDE:
            msg = f"image is {img.width}x{img.height}; the limit is {MAX_SIDE}px"
            raise ValueError(msg)
        return np.array(img.convert("RGBA"), dtype=np.uint8)


def _png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def _spec(text: str) -> TargetSpec:
    with TemporaryDirectory() as folder:
        path = Path(folder) / "spec.toml"
        path.write_text(text, encoding="utf-8")
        return load_spec(path)


def _used_colours(rgba: np.ndarray) -> np.ndarray:
    return np.unique(pixels.opaque_rgb(rgba), axis=0)


def _off_palette(rgba: np.ndarray, spec: TargetSpec) -> np.ndarray:
    allowed = [(r << 16) | (g << 8) | b for r, g, b in spec.palette]
    rgb = rgba[:, :, :3].astype(np.int64)
    packed = (rgb[:, :, 0] << 16) | (rgb[:, :, 1] << 8) | rgb[:, :, 2]
    return (rgba[:, :, 3] == pixels.OPAQUE) & ~np.isin(packed, allowed)


def _margin(rgba: np.ndarray) -> int | None:
    rows, cols = np.nonzero(rgba[:, :, 3])
    if rows.size == 0:
        return None
    height, width = rgba.shape[:2]
    return int(
        min(rows.min(), cols.min(), height - 1 - rows.max(), width - 1 - cols.max())
    )


def _impure_mask(rgba: np.ndarray, factor: int) -> np.ndarray:
    mask = np.zeros(rgba.shape[:2], dtype=bool)
    for top in range(0, rgba.shape[0] - factor + 1, factor):
        for left in range(0, rgba.shape[1] - factor + 1, factor):
            block = rgba[top : top + factor, left : left + factor]
            mask[top : top + factor, left : left + factor] = bool(
                (block != block[0, 0]).any()
            )
    return mask


def _measure(code: Code, rgba: np.ndarray, spec: TargetSpec) -> tuple[str, str]:
    """Return ``(measured, required)`` for one declared gate."""
    height, width = rgba.shape[:2]
    alpha = rgba[:, :, 3]
    if code == Code.CANVAS_SIZE:
        want = "any" if spec.canvas is None else "{}x{}".format(*spec.canvas)
        return f"{width}x{height}", want
    if code == Code.ALPHA_NOT_BINARY:
        soft = int(((alpha != 0) & (alpha != pixels.OPAQUE)).sum())
        return f"{soft} half-clear pixels", "0"
    if code == Code.TOO_MANY_COLORS:
        return f"{len(_used_colours(rgba))} colours", f"at most {spec.max_colors}"
    if code == Code.OFF_PALETTE:
        return f"{int(_off_palette(rgba, spec).sum())} pixels off palette", "0"
    if code == Code.SCALE_NOT_INVARIANT:
        factor = pixels.detect_scale(rgba) if spec.scale is None else spec.scale
        mixed = pixels.block_impurity(rgba, factor) if factor > 1 else 0.0
        return f"{mixed:.1%} mixed blocks at {factor}x", "0.0%"
    if code == Code.SILHOUETTE_LOW_CONTRAST:
        dark = contrast.silhouette_delta(rgba, 0)
        light = contrast.silhouette_delta(rgba, 255)
        return (
            f"{dark:.1f} on black, {light:.1f} on white",
            f"at least {contrast.DEFAULT_MIN_DELTA:g} on both",
        )
    if code == Code.MARGIN_TOO_SMALL:
        margin = _margin(rgba)
        got = "nothing painted" if margin is None else f"{margin}px clear"
        return got, f"at least {spec.min_margin}px"
    if code == Code.FULLY_OPAQUE_REQUIRED:
        return f"{(alpha == pixels.OPAQUE).mean():.1%} opaque", "100%"
    if code == Code.LETTERBOX_BARS:
        return "dark edge bars" if backdrop.check_letterbox(rgba) else "no bars", "none"
    if code == Code.NO_VERTICAL_STRUCTURE:
        return (
            f"row brightness range {backdrop.row_luma_range(rgba):.1f}",
            f"at least {backdrop.MIN_ROW_LUMA_RANGE:g}",
        )
    horizontal, vertical = backdrop.wrap_discontinuity(rgba)
    seams = {"horizontal": horizontal, "vertical": vertical}
    return (
        ", ".join(f"{axis} {seams[axis]:.2f}" for axis in spec.seam_axes),
        f"at most {backdrop.SEAM_ENERGY_MAX:g}",
    )


def _overlay(rgba: np.ndarray, spec: TargetSpec, failed: set[Code]) -> str | None:
    """Return a PNG (base64) marking the pixels behind the failures in magenta."""
    mask = np.zeros(rgba.shape[:2], dtype=bool)
    alpha = rgba[:, :, 3]
    if Code.ALPHA_NOT_BINARY in failed:
        mask |= (alpha != 0) & (alpha != pixels.OPAQUE)
    if Code.OFF_PALETTE in failed:
        mask |= _off_palette(rgba, spec)
    if Code.MARGIN_TOO_SMALL in failed:
        band = np.ones(mask.shape, dtype=bool)
        edge = spec.min_margin
        band[edge:-edge, edge:-edge] = False
        mask |= band & (alpha > 0)
    if Code.SCALE_NOT_INVARIANT in failed:
        factor = pixels.detect_scale(rgba) if spec.scale is None else spec.scale
        mask |= _impure_mask(rgba, factor)
    if not mask.any():
        return None
    out = np.zeros(rgba.shape, dtype=np.uint8)
    out[mask] = (255, 0, 200, 220)
    return base64.b64encode(_png(Image.fromarray(out, "RGBA"))).decode("ascii")


def check(data: bytes, spec_text: str) -> str:
    """Gate one image. Returns JSON; exit 2 means the spec or image is unreadable."""
    try:
        spec = _spec(spec_text)
        rgba = _rgba(data)
        codes = evaluate(rgba, spec)
        checks = []
        for code in Code:
            if code not in spec.gates:
                continue
            alone = evaluate(rgba, dataclasses.replace(spec, gates=frozenset({code})))
            measured, required = _measure(code, rgba, spec)
            checks.append(
                {
                    "gate": str(code),
                    "ok": not alone,
                    "codes": [str(c) for c in alone],
                    "measured": measured,
                    "required": required,
                }
            )
        used = _used_colours(rgba)
        verdict = {
            "style": spec.name,
            "exit": 1 if codes else 0,
            "codes": [str(c) for c in codes],
            "checks": checks,
            "width": rgba.shape[1],
            "height": rgba.shape[0],
            "colour_count": len(used),
            "colours": ["#{:02x}{:02x}{:02x}".format(*c) for c in used]
            if len(used) <= _SHOWN_COLOURS
            else [],
            "overlay": _overlay(rgba, spec, set(codes)),
        }
    # A visitor's spec can be wrong in any way; the page must show why.
    except Exception as exc:
        logging.getLogger(__name__).exception("check failed")
        return json.dumps({"exit": 2, "error": str(exc)})
    return json.dumps(verdict)


def _target(key: str) -> tuple[int, int]:
    width, height = key.split("x")
    return int(width), int(height)


def targets() -> str:
    """List the output kinds with their prompt stems, as JSON."""
    return json.dumps(
        [
            {
                "key": f"{w}x{h}",
                "spec": t.spec,
                "style": t.style,
                "negative": t.negative,
                "render": "{}x{}".format(*t.render),
            }
            for (w, h), t in TARGETS.items()
        ]
    )


def finish(data: bytes, key: str) -> bytes:
    """Run the real finisher for ``key`` on a full-size render; return a PNG."""
    target = TARGETS[_target(key)]
    raw = Image.fromarray(_rgba(data), "RGBA")
    return _png(target.finisher(raw, target.canvas, target.max_colors))


def soft_resize(data: bytes) -> bytes:
    """Make the failing sample: an icon resized smoothly, not by whole pixels."""
    raw = Image.fromarray(_rgba(data), "RGBA")
    return _png(raw.resize((60, 60), Image.Resampling.BILINEAR))
