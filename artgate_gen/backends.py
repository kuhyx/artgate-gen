"""Backbone registry: ``--backend`` name -> module exposing ``generate``.

One entry since 2026-12-06: FLUX.1-schnell (Apache-2.0). SDXL and SD3.5 were
removed because their weight licences restrict use; a new backbone must be
free-licensed (OSI/FSF), weights and any LoRA included.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

MODULES = {"flux": "artgate_gen.pipeline"}
DEFAULT = "flux"


class BackendUnavailableError(RuntimeError):
    """A backend cannot render on this machine yet, e.g. its weights are absent."""


def load(name: str) -> ModuleType:
    """Import ``name``'s module lazily, keeping its libraries out of ``--help``."""
    return importlib.import_module(MODULES[name])
