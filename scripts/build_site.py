"""Assemble the browser version into ``build/site`` (the page, the Python, samples)."""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODULES = ("__init__.py", "background.py", "finish.py", "targets.py")


def python_files() -> dict[str, Path]:
    """Return ``archive name -> source`` for the Python the page imports."""
    package = ROOT / "artgate_gen"
    sources = [package / name for name in MODULES]
    sources += sorted((package / "gate").glob("*.py"))
    files = {str(path.relative_to(ROOT)): path for path in sources}
    for name in ("bridge.py", "kuhy_credit.py"):
        files[name] = ROOT / "site" / name
    return files


def build(out: Path) -> None:
    """Write the whole site into ``out``, replacing what was there."""
    shutil.rmtree(out, ignore_errors=True)
    (out / "samples").mkdir(parents=True)
    for pattern in ("*.html", "*.css", "*.js"):
        for path in (ROOT / "site").glob(pattern):
            shutil.copy(path, out / path.name)
    shutil.copytree(ROOT / "site" / "vendor", out / "vendor")
    shutil.copytree(ROOT / "artgate_gen" / "styles", out / "specs")
    with zipfile.ZipFile(out / "python.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in python_files().items():
            archive.write(path, name)
    art = ROOT / "art"
    for name in ("coin", "potion", "sword"):
        shutil.copy(art / "icons-64px" / f"{name}.png", out / "samples")
    shutil.copy(art / "icons-32px" / "sword.png", out / "samples" / "sword-32px.png")
    with Image.open(art / "raw-1024px" / "apple.png") as raw:
        raw.resize((512, 512)).save(out / "samples" / "render-512.png")


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build" / "site"))
