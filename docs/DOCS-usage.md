# Usage

## Command line

```bash
artgate-gen OUT_DIR "name=prompt" ["name=prompt" ...] [options]
```

| Flag | Default | Meaning |
|---|---|---|
| `--size` | `64` | Icon edge in pixels. 64 is recommended; see below. |
| `--colours` | spec cap | Palette cap. Defaults to 32, which is calibrated, not chosen. |
| `--candidates` | `1` | Renders per subject, each with its own seed. |
| `--seed` | `11` | Base seed; candidate *n* uses `seed + n`. |
| `--keep-raw` | off | Also save the 1024px render. |
| `--profile` | off | Report where the time went, plus peak GPU/RAM/load. |
| `--profile-json` | — | Write the full timing trace to a file. |

The hit rate is not 1.0. When quality matters ask for `--candidates 3` and
pick; that is cheaper than three separate runs, because the model loads once.

`--keep-raw` is worth more than it sounds: the 1024px render is often better
than any downscale of it, and it is the input you want if you later decide to
finish at a different size.

### Why 32 colours, at every size

Both shipped specs cap the palette at 32, and that number comes from measuring
real art rather than from taste. 250 genuine 32×32 icons top out at 30 colours;
300 genuine 48×48 icons top out at 14. Hand-made art does not spend more
colours just because the canvas grew, so the cap does **not** scale with
`--size`. Deriving it from the canvas — the original bug here — produced
64-colour icons that failed `TOO_MANY_COLORS` on all 18 subjects.

## The full pipeline script

`run.sh` wraps setup, generation, gating and repair:

```bash
./run.sh --out ./icons --size 64 "lantern=a brass lantern with a lit wick"
./run.sh --setup-only     # just build the venv and fetch the model
```

It creates its own venv, installs the pinned requirements, fetches the model,
generates, gates every output, and attempts a repair on anything that fails a
repairable check.

## MCP registration

The portable form, once the package is installed:

```json
{
  "mcpServers": {
    "artgate": { "command": "artgate-gen-mcp" }
  }
}
```

If you are running from a checkout with its own venv, point at that
interpreter instead:

```json
{
  "mcpServers": {
    "artgate": {
      "type": "stdio",
      "command": "/path/to/artgate-gen/venv/bin/python",
      "args": ["/path/to/artgate-gen/mcp_server.py"],
      "env": { "PYTHONPATH": "/path/to/artgate-gen" }
    }
  }
}
```

## Model caching

Generation needs about 18.4 GB of weights, all free-licensed:

```bash
python -m artgate_gen.fetch_cli
```

It pulls only the files a render touches, from
`second-state/FLUX.1-schnell-GGUF` (Apache-2.0, ungated, quantised with
stable-diffusion.cpp): `flux1-schnell-Q8_0.gguf`, `t5xxl-Q8_0.gguf`,
`clip_l.safetensors` (OpenAI CLIP-L, MIT) and `ae.safetensors`, plus the CLIP
tokenizer from `openai/clip-vit-large-patch14`. The upstream
`black-forest-labs/FLUX.1-schnell` repo is click-through gated; the mirror's
`ae.safetensors` has upstream's size and sha256 `afc8e282…`.

The loader resolves each file local-first, so a thrifty cache renders with no
Hub round trip. A file missing from the cache is downloaded on first use. If
you see an "unauthenticated requests" notice, a file was not cached; that
notice is deliberately not silenced.

## The renderer

Rendering runs in `sd-cli` from stable-diffusion.cpp (MIT) on its Vulkan
backend, one process per render: FLUX.1-schnell q8_0 as
`--diffusion-model`, T5-XXL q8_0, CLIP-L and the Flux autoencoder, 4 Euler
steps at CFG 1. At CFG 1 there is no unconditional pass, so no negative prompt
is sent. No LoRA: no free-licensed Flux pixel-art LoRA exists, so the pixel
look comes from the prompt stem and the finisher. The binary is found on `PATH` as `sd-cli`; set `ARTGATE_SD_CLI` to use
another one. A missing binary fails with a message naming
`./run.sh --setup-only`, and a render that exits non-zero, writes no PNG or
writes the wrong size raises with the tail of the sd-cli log.

Measured on an RTX 3090 (Vulkan, NVK) on 2026-12-06: about 30 to 40 s per
1024px image including the model load with the weights in the page cache,
about 55 s cold. sd-cli peaks at about 4.9 GiB of RAM, so its memory-capped
scope allows 6 GiB.

## VRAM

Nothing stays resident: each `sd-cli` process loads FLUX.1-schnell (about
18 GB of weights) and frees the VRAM on exit, so the GPU is free for other work between renders.
`model_status` reports whether the server holds resolved render inputs, which
cost no VRAM.
