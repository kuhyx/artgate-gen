"""The resolved inputs of one stable-diffusion.cpp render.

Generation runs in a separate ``sd-cli`` process, so there is no in-memory
model to hold: a "pipeline" is just the binary plus the weight files it is
pointed at. Keeping that as one frozen record preserves the
``load_pipeline`` / ``generate`` split the CLI, the MCP server and the session
drivers were already written against.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class Pipeline:
    """Everything ``sd-cli`` needs besides the prompt.

    Attributes:
        binary: Path to the ``sd-cli`` executable.
        diffusion_model: The FLUX.1-schnell GGUF, for ``--diffusion-model``.
        t5xxl: The T5-XXL text encoder GGUF.
        clip_l: The CLIP-L text encoder.
        vae: The Flux autoencoder (``ae.safetensors``).
        tokenizer_dir: The CLIP-L tokenizer folder, for
            ``prompt_budget.token_count``.
    """

    binary: str
    diffusion_model: Path
    t5xxl: Path
    clip_l: Path
    vae: Path
    tokenizer_dir: Path
