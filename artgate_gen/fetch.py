"""Populate the local Hugging Face cache for the files a render reads.

Only those files: the FLUX.1-schnell q8_0 GGUF, the q8_0 T5-XXL, CLIP-L and
the autoencoder (~18.4 GB) from one repo, plus the CLIP tokenizer. The model
repo also carries every other quant and the fp16 originals, so a whole-repo
snapshot would be about 70 GB of files nothing reads. The pipeline resolves
each file on its own, local first, so this cache is enough to render with no
Hub round-trip.
"""

from __future__ import annotations

import contextlib

from huggingface_hub import snapshot_download

# Imported from its defining submodule, not `huggingface_hub.utils` (the
# library's own documented path): `huggingface_hub.utils` re-exports it
# without an explicit `__all__`, which mypy --strict rejects as an implicit
# re-export.
from huggingface_hub.utils.tqdm import disable_progress_bars

from artgate_gen.console import emit
from artgate_gen.pipeline import MODEL, MODEL_FILES, TOKENIZER, TOKENIZER_FILES

# Patterns are PER REPO, and the cache probe uses exactly the patterns its own
# download uses: a probe with different patterns once let a partial cache pass
# as complete while the weights were missing.
REPOS: tuple[tuple[str, list[str]], ...] = (
    (MODEL, list(MODEL_FILES)),
    (TOKENIZER, list(TOKENIZER_FILES)),
)


def is_cached(repo: str, allow: list[str]) -> bool:
    """Report whether ``repo``'s wanted files are all in the local HF cache.

    Args:
        repo: A Hugging Face repo id.
        allow: The same ``allow_patterns`` the real download uses. Passing a
            different set here would let a partial cache masquerade as a
            complete one.

    Returns:
        ``True`` when every matching file is present locally.
    """
    # Any miss -- absent repo, absent revision, absent file -- means we still
    # have to go to the network, and the reason does not change that. The error
    # family is wide and version-dependent, so narrowing this would turn a
    # graceful re-fetch into a crash.
    with contextlib.suppress(Exception):
        snapshot_download(repo, allow_patterns=allow, local_files_only=True)
        return True
    return False


def fetch_thrifty() -> None:
    """Download whatever is missing, and say so only when there is work."""
    disable_progress_bars()
    missing = [(repo, allow) for repo, allow in REPOS if not is_cached(repo, allow)]

    if not missing:
        emit(f"all {len(REPOS)} models already cached")
        return

    emit(f"fetching {len(missing)} of {len(REPOS)} models (this downloads ~18 GB)")
    for repo, allow in missing:
        snapshot_download(repo, allow_patterns=allow)
        emit(f"cached {repo}")
