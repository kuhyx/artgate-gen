# This tool makes game icons and checks their style

[![ci](https://github.com/kuhyx/artgate-gen/actions/workflows/ci.yml/badge.svg)](https://github.com/kuhyx/artgate-gen/actions/workflows/ci.yml)

This tool draws icons for game things with `FLUX.1-schnell`.
Then it checks each icon by a style spec that you write.
You can use it as a CLI or as an MCP server.

I put this way to draw in a test with three more ways.
It beat all three of them.
The test gave the same twelve themes to each way.
The first way that lost drew each pixel by code.
The next one drew `SVG` files, and the last one used `Blender`.
The check, or gate, gives the same call each time.
The gate checks the size of the frame and the count of shades.
It checks that each pixel stays clear or full, with no half shade.
It checks that the icon still reads when you scale it down.
It checks the shape's light and dark split and the blank edge round it.
The gate never rates the look of the art.
You make that call on your own.

## These steps install the tool

```bash
pip install artgate-gen              # The base gives you the gate tools and the `describe` tools, with no GPU.
pip install "artgate-gen[generate]"  # This one adds the step that draws with `FLUX.1-schnell`.
```

I keep the base install small on its own terms.
So you can use the gate tools on each host.
Just `generate_icons` needs the model.

The tool `sd-cli` from [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) draws the art.
That tool has the MIT terms, and it runs on its `Vulkan` back end.
No part of the tree that this tool needs holds `torch`.
No part of that tree holds a `CUDA` wheel.
The weights take up `18.4 GB` in all.
They hold `FLUX.1-schnell` and `T5-XXL` as `q8_0` `GGUF`.
They hold `CLIP-L` and the `autoencoder` too.
The first set up grabs them from `second-state/FLUX.1-schnell-GGUF`.
`./run.sh --setup-only` gets `sd-cli` from the `AUR` (`stable-diffusion.cpp-vulkan-bin`).
On a host with no `AUR`, you build `stable-diffusion.cpp` with `Vulkan`.
Then you put `sd-cli` on the `PATH` list.
Or you point `ARTGATE_SD_CLI` at the `sd-cli` file.

## These steps show a first run

```bash
# This step draws two icons at a size of 64 and then gates them.
artgate-gen ./icons "lantern=a brass lantern with a lit wick" "axe=a stone axe"

# This step checks an icon that you have now.
artgate-gate ./icons/lantern.png --spec pixel_icon_64.toml --json
```

You can run it as an MCP server with `.mcp.json`:

```json
{
  "mcpServers": {
    "artgate": { "command": "artgate-gen-mcp" }
  }
}
```

The server gives four tools to the AI.
It gives `generate_icons`, `gate_icon`, `describe_icon`, and `model_status`.
The file [docs/DOCS-tools.md](docs/DOCS-tools.md) tells you more.

## You should know two facts first

**You should draw your icons at `64px`, not at `32px`.**
The model draws its art at 1024 by 1024.
So a `32px` icon cuts the art down by 32 times.
At that scale, fine marks lose all their form.
You lose a coin's struck sign and a shield's ring of lines.
The same art keeps its marks at 64.

**Each draw runs as its own `sd-cli` process.**
It loads `FLUX.1-schnell` with near 18 GB of weights in the GPU's own RAM.
It draws the art in 4 steps.
It then frees the GPU when it ends.
So the GPU keeps no weights from one draw to the next.
On an `RTX 3090` one draw at 1024 takes 30 to 40 seconds.
That time counts the load, with the weights in the page cache.
From a cold cache, the draw takes near 55 seconds.

**For a set of one role, you draw one base.**
**Then you paint just the part that shifts.**
The set might show moods, ways to stand, or small swaps of the look.
You should not run the whole prompt once more for each swap.
That way adds a new clause to the prompt for each swap.
Each new roll draws the whole thing from scratch.
So the model makes up each mark that the prompt does not pin.
I tried this on six seeds.
The small gear changed its shade.
The clothes gained and lost marks.
The hair changed its shade as well.
I tried hard to pin the role's look in the prompt.
That try did not fix the look.
A mask solves this.
For each pixel out of the mask, the tool takes the base's pixel.
So the role keeps the same look by the way the tool works.

`sd-cli` takes `-i`, `--mask`, and `--strength` for this job.
This tool does not wire those flags up yet.
You should find the mask from the image, not from a fixed box.
You should soft the mask's edge to near `12px` at 1024.
A hard edge leaves a line once you scale it down.
The mask must not hold a part that has to stay the same.
Then you paint the mask once more at a strength near 0.9.
The mask, not a weak strength, keeps the role's look safe.
`artgate_gen/set_difference.py` holds the math that finds a face by its marks.

## These links tell you more

- The [`Usage`](docs/DOCS-usage.md) page shows the CLI flags and the MCP set up.
  - It shows the model cache too.
- [`Tools`](docs/DOCS-tools.md) lists the four MCP tools and their gate codes.
- [`Development`](docs/DOCS-development.md) shows the gate, the test suite, and the way to help.

## The code has the MIT terms

The code has the MIT terms, as [`LICENSE`](LICENSE) shows.
The tool grabs the model weights from `Hugging Face`.
The weights have their own terms, and all of those terms are free.
`FLUX.1-schnell`, its `autoencoder`, and `T5-XXL` have the `Apache-2.0` terms.
`CLIP-L` and the `CLIP` `tokenizer` have the MIT terms from `OpenAI`.
The tool takes no weights with use rules, like `OpenRAIL` or `Stability Community`.
The tool takes no `LoRA` at all.
The prompt and the fixed last pass give the art its pixel art look.
