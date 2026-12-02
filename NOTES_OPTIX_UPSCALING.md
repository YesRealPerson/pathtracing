# OptiX 2x upscaling for live mode (`-U` / `U` key)

In live mode, the path tracer can trace at **half the window size in each direction**,
which is **1/4 of the rays**. The OptiX **temporal upscaling** denoiser
(`OPTIX_DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X`) then denoises that image and scales it
up 2x to the window size. It's the same idea as DLSS Super Resolution with Ray
Reconstruction, done entirely in CUDA/OptiX.

## Why not real DLSS

The request was DLSS plus Ray Reconstruction "using the CUDA API". NVIDIA's NGX SDK
doesn't offer that:

- **DLSS Super Resolution** works only through D3D11, D3D12 and Vulkan.
- **DLSS Ray Reconstruction** works only through D3D12 and Vulkan.
- **The CUDA path:** NGX has a CUDA entry point, but it doesn't support either feature
  (it returns `FeatureNotSupported`).

Real DLSS would mean porting the renderer's display path to Vulkan or D3D12 and sharing
buffers between CUDA and that API. OptiX's upscaling denoiser needs none of that: it runs
on the CUDA buffers we already have.

## How to use it

```bash
./build/pathtracer.exe -r 1920 1080 -s 512 -l 1 -m 5 -D -U -T glb/main_sponza/NewSponza_Main_glTF_003_lit.gltf
```

Then press `R` and `F` to enter live mode.

- `-U` turns upscaling on at startup. The `U` key toggles it in live mode.
- **It needs the denoiser,** because the denoiser does the upscaling: use `-D` or press
  `G`. If you press `U` with the denoiser off, it prints `(needs the denoiser: press G)`
  and keeps rendering at full size.
- The status line shows the size actually traced, e.g. `| 960x540 -> 2x`.
- **Live mode only.** Offline renders (`-f out.png`, `R` in edit mode) are not affected.

## Results (RTX 5090, 1280x720 window, `-D`)

| Scene | Full size | With `-U` |
|---|---|---|
| CBbunny | 0.75 ms per spp | 0.23 ms per spp |
| Sponza (lit) | 18.3 ms per spp, ~44 fps | 5.5 ms per spp, ~101 fps |

Images stay clean while flying. Fine detail is a little softer than at full size, which
is expected from a 2x upscale.

## Code changes

### `gpu_optix.cu` / `gpu_optix.h`: the denoiser

- **New `TemporalDenoiser` struct.** The temporal denoiser's state used to be loose
  `tdn_*` fields in `GPUOptixState`. It is now a struct, and `GPUOptixState` holds two of
  them:
  - `tdn{1}`: `TEMPORAL_AOV`. This is the existing live-mode denoiser, output at the
    render size.
  - `udn{2}`: `TEMPORAL_UPSCALE2X`. Its output is 2x the render size in each direction.

  Each one has its own OptiX denoiser, state, scratch, ping-pong outputs, internal guide
  layers, flow buffer and previous camera, so each keeps its own history. Both share the
  averaged input buffers (`dn_color`, `dn_albedo`, `dn_normal`).
- **`ensure_temporal(context, t, w, h)`** creates the right model kind from `t.scale`.
  `w` and `h` are always the **input** (render) size.
- **`optix_denoise_temporal(..., bool reset, bool upscale = false)`** picks `udn` or
  `tdn`. With `upscale`, the image it returns is `(2w) x (2h)`. The default argument keeps
  the old call sites unchanged.
- **`optix_destroy`** frees and destroys both denoisers.

#### OptiX sizing rules (the non-obvious part)

With the upscaling model, buffers come in two sizes. Getting one wrong produces garbage
or an OptiX error, not a clean failure.

| Buffer | Size |
|---|---|
| `layer.input` (color), `guides.albedo`, `guides.normal` | input `w x h` |
| `guides.flow` (motion vectors) | input `w x h`, **in input pixels** |
| `layer.output`, `layer.previousOutput` | output `2w x 2h` |
| `outputInternalGuideLayer`, `previousOutputInternalGuideLayer` | output `2w x 2h` |
| `optixDenoiserComputeMemoryResources`, `optixDenoiserSetup` | called with the **input** size |

So `ensure_temporal` computes memory resources and runs setup at `w x h`, but allocates
the guide layers and outputs at `out_pixels = w*h*scale²`.

**First frame of a sequence.** The 1x model wants `previousOutput = input` when there is
no history. The upscaler can't take that, because the input is the wrong size. It gets
the other (not yet valid) output buffer instead. That's safe because
`temporalModeUsePreviousLayers = 0` on that frame, so OptiX ignores it.

### `gpu_render.cu` / `gpu_render.h`: display

- `tonemap_kernel` takes a source row width (`src_w`) separate from the display width,
  so it can read the `2w`-wide upscaled image and crop it to the window. `render_tonemap`
  passes `buf.w` for both, so its behavior is unchanged.
- **`render_tonemap_image(buf, linear, src_w, w, h, tm, host_out)`** tone maps a device
  image that isn't the render buffer's size. It writes into `display_rgba`, a new buffer
  in `GPURenderBuffers` that grows as needed and is freed in `render_free`.
- **`copy_image_to_host(dev, src_w, w, h, host_out)`** is a cropped `cudaMemcpy2D`. It's
  used when leaving live mode.

### `raytraced_renderer.cpp` / `.h`: live mode

- `live_frame`:
  - With `up = upscale && denoise`, it traces at `rw = (w+1)/2` by `rh = (h+1)/2`. It
    rounds **up**, so odd window sizes give an upscaled image 1 pixel too big, which is
    cropped when displayed.
  - The render buffers are re-initialized when that size changes, as well as on
    `live_reset`. A size change also resets `live_ms_per_spp`, since the old timing was
    measured at the other size.
  - It passes `up` to `optix_denoise_temporal` and displays with `render_tonemap_image`
    (source width `2*rw`).
- `toggle_upscale()`: sets `live_dn_reset`, because the other model's history (if any) is
  stale.
- `stop_live()`: if the buffers are half size, it runs the upscaler once more with the
  same camera and copies the cropped result into `sampleBuffer`. Exposure, tone keys and
  `S` (save) then work on the final image as usual.
- `set_upscale(bool)`, member `bool upscale = false`, and a `U` line in the live-mode
  help text.

### `main.cpp`, `application.cpp` / `.h`, `HOTKEYS.md`

- `-U` option → `config.pathtracer_upscale` → `renderer->set_upscale(...)`.
- `U` key in live mode → `renderer->toggle_upscale()`.
- `HOTKEYS.md` documents both.

## Known limits / ideas

- **2x only.** OptiX has no 3x or 4x model.
- **More memory:** the upscaler's guide layers and outputs are at the output size, on
  top of the 1x denoiser's buffers if both have been used. This is small next to the
  scene data.
- **Speed vs. sharpness:** upscaling helps most in scenes where tracing time dominates
  (Sponza). In cheap scenes the denoiser's fixed cost matters more, so the fps gain is
  smaller.
- **Not in this change:** the many-lights sampling change in `gpu_pathtrace.cuh` (for the
  10K-candles scene). It's still uncommitted and separate.
