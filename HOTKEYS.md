# Path tracer hotkeys

Example: Cornell box bunny at 1280×720 with the OptiX denoiser (`-D`), the
filmic tone curve and adaptive sampling:

```
./build/pathtracer.exe -r 1280 720 -s 1024 -a 64 0.05 -l 1 -m 5 -D -T ./glb/CBbunny.glb
```

All options are listed under [Command line options](#command-line-options).

Letter keys are not case-sensitive, except `C` (cell render), which needs a
capital. The program has three modes. It starts in **Edit** mode, a fast
GPU preview you can fly around in. Press `R` to render and `V` to view the
BVH. `F` starts **Live** mode (fly around with full lighting, GPU only).

## Edit mode (preview)

Camera rays only, shaded like the CPU path tracer's `normal_shading` /
`debug_shading`: surfaces show their normal as color (`n × 0.5 + 0.5`), and
empty space shows the ray direction. Antialiased over 16 samples while the
camera is still. Mesh editing (half-edge selection, upsample, flip, ...) is
gone with the OpenGL view it lived in.

| Key / mouse | Action |
|---|---|
| `W` / `A` / `S` / `D` | Move forward / left / back / right |
| `Q` / `E` | Move down / up |
| `Shift` (held) | Move 4× faster |
| Left drag | Look around |
| Scroll | Fly speed ×1.25 / ÷1.25 |
| `Space` | Reset camera |
| `9` / `0` | Field of view −5° / +5° |
| `R` | Full render from the current view (Render mode) |
| `F` | Live mode with lighting |
| `V` | BVH visualizer (switch to Visualize mode) |
| `I` | Toggle the info panels |
| `[` `]`, `+` `-`, `.` `,` | Samples, light samples, bounces for the next render (shown in the info panel) |
| `K` / `L`, `;` / `'` | Lens radius, focal distance (shown in the preview) |
| `Y` | Fog on / off for the next render (the preview doesn't show it) |
| `1` / `2`, `3` / `4`, `5` / `6` | Fog density ÷1.25 / ×1.25, albedo −0.05 / +0.05, g −0.1 / +0.1, for the next render |

## Render mode

Settings marked "re-render" stop the current render, apply the change and
start again. Display settings apply right away, without re-rendering.

| Key / mouse | Action | |
|---|---|---|
| `]` / `[` | Samples per pixel ×2 / ÷2 | re-render |
| `=` (`+`) / `-` | Area light samples ×2 / ÷2 | re-render |
| `.` (`>`) / `,` (`<`) | Max ray depth +1 / −1 | re-render |
| `H` | Toggle direct lighting: hemisphere vs. importance sampling (CPU path) | re-render |
| `K` / `L` | Lens radius −0.05 / +0.05 | re-render |
| `9` / `0` | Field of view −5° / +5° (vertical; zoom in / out) | re-render |
| `;` / `'` | Focal distance −0.1 / +0.1 | re-render |
| `Y` | Toggle fog (`-F` settings; without `-F`, density 1, albedo 0.9, g 0.6) | re-render |
| `1` / `2` | Fog density ÷1.25 / ×1.25 (turns fog on if off) | re-render |
| `3` / `4` | Fog albedo −0.05 / +0.05 (turns fog on if off) | re-render |
| `5` / `6` | Fog g (anisotropy) −0.1 / +0.1, between −0.9 and 0.9; higher = more forward scattering, stronger light shafts (turns fog on if off) | re-render |
| `X` / `Z` | Exposure +½ stop / −½ stop | display only |
| `T` | Toggle filmic (ACES) tone curve | display only |
| `G` | Toggle the denoiser. A finished (or `P`-stopped) render is re-shown from its samples; a render in progress switches at its next display update | display only |
| `N` / `M` | Highlights: compress more / less (white point ÷2 / ×2; first `N` turns it on at 16, `M` past 64 turns it off) | display only |
| `R` | Re-render | |
| `P` | Stop the render, keeping the image so far. Until `R`, the keys above only change the settings (shown in the info panel) instead of re-rendering on every press | |
| `I` | Toggle the info panels (samples, light samples, bounces; FPS, resolution, denoise, upscale) | |
| `F` | Live mode: fly around with WASD (see below) | |
| `S` | Save screenshot | |
| `D` | Dump camera settings to `<scene>_cam_settings.txt` | |
| `E` | Back to Edit mode | |
| `V` | BVH visualizer | |
| `C` (capital) | Toggle cell render mode | |
| Left drag (cell mode) | Select a cell to render | re-render |
| Right click | Autofocus on the clicked point | re-render |

Exposure, filmic and highlights start from the `-x`, `-T` and `-W` command line options.
Highlight compression lowers only bright values: brightness `W` (after
exposure) maps to white, and brighter values roll off smoothly. It works on
brightness, not on each channel, so bright colored light keeps its hue. Lower
`W` means stronger compression.
Exposure prints its new value as stops in the console.

## Live mode (fly camera, GPU only)

Press `F` in Render mode. The image keeps accumulating samples while the
camera is still, up to `-s` samples per pixel, and restarts whenever it moves.

| Key / mouse | Action |
|---|---|
| `W` / `A` / `S` / `D` | Move forward / left / back / right |
| `Q` / `E` | Move down / up |
| `Shift` (held) | Move 4× faster |
| Left drag | Look around |
| Scroll | Fly speed ×1.25 / ÷1.25 |
| `Space` | Reset camera |
| `9` / `0` | Field of view −5° / +5° (zoom in / out) |
| `G` | Toggle denoiser (temporal while in live mode) |
| `C` | Toggle firefly clamp: caps each sample at 8× the exposure's white (on by default) |
| `V` | Toggle fixed random sequence: same random numbers after every move, so noise doesn't flicker (on by default) |
| `U` | Toggle 2x upscaling: trace at half the window size and let the denoiser upscale it (DLSS-style; only while the denoiser is on; off by default, `-U` turns it on) |
| `Y`, `1` – `6` | Toggle fog, density, albedo, g (same as Render mode) |
| `X` / `Z`, `T`, `N` / `M` | Exposure, filmic, highlights (same as Render mode) |
| `R` | Full-quality render from the current view |
| `F` | Leave live mode, keeping the last image (then `S` saves it) |
| `P` | Same as `F`, and hold re-renders (see `P` in Render mode) |
| `I` | Toggle the info panels |

## Visualize mode (BVH viewer)

| Key / mouse | Action |
|---|---|
| `↑` | Go to parent node |
| `←` / `→` | Go to left / right child |
| `A` | Toggle ray display |
| `R` | Render (switch to Render mode) |
| `E` | Back to Edit mode |
| `Space` | Reset camera |
| Left drag / right drag / scroll | Rotate / pan / zoom |

## Command line options

Usage: `pathtracer.exe [options] <scenefile>`. The scene can be `.dae`, `.glb`
or `.gltf`.

| Option | Setting |
|---|---|
| `-s <n>` | samples per pixel (maximum, when adaptive sampling is on) |
| `-a <batch> <tol>` | adaptive sampling: check every `<batch>` samples, and stop a pixel once its 95% confidence interval is within `<tol>` × its mean (e.g. `-a 64 0.05`) |
| `-l <n>` | light samples (shadow rays) per hit; on the GPU each picks one light by RIS among 32 candidates |
| `-m <n>` | max ray depth |
| `-o <0/1>` | accumulate bounces of light |
| `-D` | denoise the result with the OptiX AI denoiser (GPU) |
| `-U` | live mode: trace at half size, denoiser upscales 2x (DLSS-style; with `-D`). With `-f -D` the windowless render is upscaled the same way |
| `-C` | keep glTF textures uncompressed (RGBA8). By default they are block-compressed to BC1 (opaque) / BC3 (with alpha) at load time: 8x / 4x less GPU memory, no visible difference |
| `-M <size>` | downscale glTF normal / metallic-roughness maps (halving) until neither side exceeds `size` px, to save GPU memory. E.g. the 0.75 Morningstar bake needs this to fit in 32 GB |
| `-K <r> <g> <b>` | constant sky radiance for rays that leave the scene (GPU; default black). Sponza: `-K 0.20 0.26 0.36` |
| `-F <density> <albedo> <g>` | homogeneous fog filling the scene's bounding box (GPU). `density`: optical thickness across the box diagonal (0 = off; 1 loses ~63% of light crossing the whole scene); `albedo`: fraction scattered rather than absorbed (0–1); `g`: Henyey–Greenstein anisotropy (−1..1, > 0 forward, brightens light shafts). Sponza: `-F 1.0 0.9 0.6` |
| `-x <stops>` | exposure (image scaled by 2^x, default 0) |
| `-T` | filmic (ACES) tone curve instead of clipping |
| `-W <white>` | highlight compression white point (e.g. 4; 0 = off) |
| `-b <radius>` | lens radius (aperture size) |
| `-d <dist>` | focal distance |
| `-e <file.exr>` | environment map |
| `-c <file>` | load camera settings (as written by `D` in Render mode) |
| `-t <n>` | render threads (CPU path) |
| `-H` | hemisphere sampling for direct lighting (CPU path) |
| `-r <w> <h>` | resolution |
| `-p <x> <y> <dx> <dy>` | render only this cell |
| `-f <file.png>` | render to file without a window |
| `-h` | print help |
