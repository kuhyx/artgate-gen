"""Model resolution and rendering through stable-diffusion.cpp: FLUX.1-schnell.

Rendering runs in the ``sd-cli`` binary from stable-diffusion.cpp (MIT) on its
Vulkan backend, as a subprocess. That replaced diffusers on CUDA: torch pulled
in NVIDIA's proprietary CUDA wheels, and torch on CPU took about 11 minutes per
image.

**Every weight file is free-licensed.** The backbone is FLUX.1-schnell
(Apache-2.0). SDXL (CreativeML OpenRAIL++-M) and SD3.5-Large (Stability AI
Community License) were removed on 2026-12-06 because their licences restrict
use, and so were the pixel-art LoRAs built on them. No Flux pixel-art LoRA
under a free licence exists, so the pixel look comes from the prompt stem and
the deterministic finisher (downscale, palette quantisation) alone.

The files come from ``second-state/FLUX.1-schnell-GGUF`` (Apache-2.0, ungated,
quantised with stable-diffusion.cpp itself), because the upstream
``black-forest-labs`` repo is click-through gated. Its ``ae.safetensors``
matches upstream's byte count, and its ``clip_l.safetensors`` is the OpenAI
CLIP-L text encoder (MIT), byte-identical to ``comfyanonymous/flux_text_encoders``.

Why q8_0 for both the diffusion model and T5-XXL: it is the quant closest to
fp16, and together they take about 18 GB, which fits the 24 GB RTX 3090 with
the CLIP-L, the VAE and the 1024px compute buffers. fp16 (33 GB) does not.

schnell is timestep-distilled: 4 steps at CFG 1. At CFG 1 there is no
unconditional pass, so a negative prompt would be ignored and none is sent.

Nothing in this package imports an ML library.
"""

from __future__ import annotations

import contextlib
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from huggingface_hub import hf_hub_download

from artgate_gen import prompt_budget
from artgate_gen._types import Pipeline
from artgate_gen.sd_cli import find_sd_cli, run_sd_cli
from artgate_gen.targets import ICON_NEGATIVE, ICON_STYLE

if TYPE_CHECKING:
    from collections.abc import Iterator

    from PIL import Image

    from artgate_gen.profiling import RunProfile
    from artgate_gen.targets import Target

MODEL = "second-state/FLUX.1-schnell-GGUF"
DIFFUSION = "flux1-schnell-Q8_0.gguf"
T5XXL = "t5xxl-Q8_0.gguf"
CLIP_L = "clip_l.safetensors"
VAE_WEIGHTS = "ae.safetensors"
# What a render reads from MODEL, and all the fetch downloads from it: the
# repo also carries every other quant and the fp16 originals (~70 GB).
MODEL_FILES = (DIFFUSION, T5XXL, CLIP_L, VAE_WEIGHTS)
# For prompt_budget.token_count only: the CLIP-L tokenizer (OpenAI CLIP, MIT).
# CLIPTokenizer reads the whole folder, so the fetch takes all four files.
TOKENIZER = "openai/clip-vit-large-patch14"
TOKENIZER_FILES = (
    "vocab.json",
    "merges.txt",
    "tokenizer_config.json",
    "special_tokens_map.json",
)

# Re-exported from `targets`, which owns them alongside the backdrop variants.
# Kept as module-level names here because callers already import them.
STYLE = ICON_STYLE
NEGATIVE = ICON_NEGATIVE

# FLUX.1-schnell's published settings: 4 steps, no classifier-free guidance.
STEPS = 4
GUIDANCE = 1.0
SAMPLER = "euler"

# Both artgate icon specs cap the palette at 32, and that number is calibrated
# against real art, not chosen: 250 genuine 32x32 icons top out at 30 colours,
# and 300 genuine 48x48 icons top out at 14. Hand-made art does not spend more
# colours on a bigger canvas, so this cap does NOT scale with `size`.
MAX_COLOURS = 32


def resolve(repo: str, filename: str) -> Path:
    """Return the cached path of one file, downloading it only if absent.

    Local first, so a warm cache costs no Hub round-trip; any miss falls back
    to the network. huggingface_hub raises a wide, version-dependent family of
    errors for "not cached", so the catch is deliberately broad.

    Args:
        repo: A Hugging Face repo id.
        filename: The file within the repo.

    Returns:
        The local path.
    """
    with contextlib.suppress(Exception):
        return Path(hf_hub_download(repo, filename, local_files_only=True))
    return Path(hf_hub_download(repo, filename))


def load_pipeline(profile: RunProfile | None = None) -> Pipeline:
    """Find the binary and the weight files it renders with.

    Nothing is loaded into memory here: ``sd-cli`` loads the weights per render
    and frees the GPU when it exits.

    Args:
        profile: When given, the resolution step is timed.

    Returns:
        The resolved render inputs.
    """
    span = profile.phase if profile is not None else _null_span
    with span("load:resolve"):
        binary = find_sd_cli()
        diffusion, t5xxl, clip_l, vae = (resolve(MODEL, f) for f in MODEL_FILES)
        tokenizer = [resolve(TOKENIZER, f) for f in TOKENIZER_FILES]
        return Pipeline(
            binary=binary,
            diffusion_model=diffusion,
            t5xxl=t5xxl,
            clip_l=clip_l,
            vae=vae,
            tokenizer_dir=tokenizer[0].parent,
        )


@contextmanager
def _null_span(_name: str, **_detail: object) -> Iterator[None]:
    """Stand in for ``RunProfile.phase`` when profiling is off."""
    yield


def build_argv(
    pipe: Pipeline, prompt: str, seed: int, target: Target, out: Path
) -> list[str]:
    """Return the ``sd-cli`` command line for one render.

    The prompt goes through untouched. Flux's T5 reads plain language; A1111
    weighting such as ``(word:1.2)`` is still parsed by sd.cpp, but schnell
    was not trained with it. No ``-n``: at CFG 1 sd.cpp runs no unconditional
    pass, so a negative prompt would be silently ignored.

    Args:
        pipe: The resolved render inputs.
        prompt: The subject, appended to the target's style stem.
        seed: Seed for the sampler.
        target: What is being rendered.
        out: Where ``sd-cli`` writes the PNG.

    Returns:
        The argv, binary first.
    """
    width, height = target.render
    return [
        pipe.binary,
        *("--diffusion-model", str(pipe.diffusion_model), "--vae", str(pipe.vae)),
        *("--clip_l", str(pipe.clip_l), "--t5xxl", str(pipe.t5xxl)),
        *("-p", full_prompt(prompt, target)),
        *("--steps", str(STEPS), "--cfg-scale", str(GUIDANCE)),
        *("--sampling-method", SAMPLER, "-s", str(seed)),
        *("-W", str(width), "-H", str(height), "-o", str(out)),
    ]


def full_prompt(prompt: str, target: Target) -> str:
    """Join ``target``'s style stem and ``prompt`` as sent to the pipeline."""
    return f"{target.style}, {prompt}"


def token_count(pipe: Pipeline, text: str) -> int:
    """Return how many CLIP tokens ``text`` costs; see ``prompt_budget``."""
    return prompt_budget.token_count(pipe, text)


def generate(pipe: Pipeline, prompt: str, seed: int, target: Target) -> Image.Image:
    """Render one candidate for ``prompt`` at ``target``'s render size.

    Args:
        pipe: The resolved render inputs.
        prompt: The subject, appended to the target's style stem.
        seed: Seed for the sampler.
        target: What is being rendered.

    Returns:
        One render at ``target.render``.
    """
    return run_sd_cli(
        lambda out: build_argv(pipe, prompt, seed, target, out), target.render
    )
