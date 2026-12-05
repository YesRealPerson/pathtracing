# AI Iteration beyond base path tracing

We effectively made all of homework 3's functionality for .dae files by hand.
However, we wanted to expand to get to real time(ish) ray tracing in a scene.
For this we wanted more complex scenes, glTF files; and faster rendering, replacing our handwritten implementation with NVIDIA's OptiX (which should be much more optimized for our hardware).

We considered that the primary goal of our project was to make our own implementation of a GPU accelerated path tracer, thus these changes simply build upon the structure we've already made.

However, there are some changes to features we implemented such as adaptive sampling and russian roulette for higher render quality as well as light sampling for speed.

Below is a summary of the primary Claude-assisted changes. Each has a detailed report in [docs/md/](docs/md/). For usage, see [HOTKEYS.md](HOTKEYS.md) (all keys and command line options).

| Change | In short | Report |
|---|---|---|
| OptiX | Hardware BVH and traversal replace our CUDA BVH | [OPTIX.md](docs/md/OPTIX.md) |
| glTF scenes | `.glb` / `.gltf` with textures, alpha, cameras, lights | [GLTF.md](docs/md/GLTF.md) |
| Materials | glTF PBR (GGX), normal maps, mirror, glass | [MATERIALS.md](docs/md/MATERIALS.md) |
| Lights | Physical units, spot and area lights, sky, one shadow ray per hit | [LIGHTS.md](docs/md/LIGHTS.md) |
| Sampling | Adaptive sampling, Russian roulette, firefly clamp | [SAMPLING.md](docs/md/SAMPLING.md) |
| Denoising | OptiX AI denoiser, temporal in live mode | [DENOISING.md](docs/md/DENOISING.md) |
| Upscaling | Live mode at half size, upscaled 2x | [NOTES_OPTIX_UPSCALING.md](docs/md/NOTES_OPTIX_UPSCALING.md) |
| Display | Exposure, filmic curve, highlight compression, GPU tone mapping | [DISPLAY.md](docs/md/DISPLAY.md) |
| Live mode and UI | Fly-through, GPU preview, info panels, stop key | [LIVE_MODE.md](docs/md/LIVE_MODE.md) |
| Volumetric fog | Uniform fog in the scene's bounding box | [FOG.md](docs/md/FOG.md) |
| Compressed textures | BC1 / BC3 / BC5 with mipmaps, hardware filtering; 4× less memory | [TEXTURES.md](docs/md/TEXTURES.md) |
| Fixes and speedups | Shadow acne, double-sided surfaces, NaNs, and more | [FIXES.md](docs/md/FIXES.md) |

## OptiX replaces the CUDA BVH and intersection

OptiX builds the BVH and traverses it on the GPU's RT cores. Our path tracing
code (`trace_pixel` in [gpu_pathtrace.cuh](src/pathtracer/gpu_pathtrace.cuh))
still does all the shading; it asks OptiX for the closest hit and for shadow
ray visibility through a small `Tracer` interface. Triangles and spheres go
into separate OptiX BVHs under one top level, and alpha-tested triangles get
their own hit program. Our BVH builder, traversal and `render_kernel` are gone.

## glTF scenes

`.glb` / `.gltf` files load next to COLLADA, into the same scene structures.
They bring base color, emissive, metallic-roughness and normal textures (with
`KHR_texture_transform`), alpha cut-outs and decals, the file's camera, and
point, spot and sun lights in physical units. glTF meshes skip the half-edge
mesh, which exits on the non-manifold geometry real scenes contain. A Blender
bake script turns node-heavy materials and area lights into something glTF can
carry.

## Materials

glTF's metallic-roughness BRDF (GGX with Smith masking and Schlick Fresnel
over a Lambertian base), sampled with visible-normal GGX sampling. Normal maps
use tangents built from each triangle's UVs. Mirror and smooth glass (exact
Fresnel, total internal reflection) render on the GPU. COLLADA conductors map
to metallic PBR instead of rendering black.

## Lights

- glTF light units are converted from candela and lux (÷ 683 lm/W), and match
  Cycles to within 1%.
- glTF point and spot lights fall off as 1/d² with glTF's range window. Spot
  lights are implemented.
- Area lights come from the bake script's scene extras.
- A constant sky color (`-K`).
- **One shadow ray per hit:** each hit picks one light out of the scene's lights
  by resampled importance sampling (RIS) over 32 candidates, instead of tracing
  to every light. Dominion (281 lights) renders 14× faster at the same
  brightness.

## Sampling

- **Russian roulette** keeps a path with probability equal to its throughput
  (at most 0.95), from the third hit on.
- **Adaptive sampling** stops each pixel once it's converged. It judges noise
  on displayed brightness rather than raw radiance, and requires the "rule of
  three" so pixels lit by rare paths don't stop at black.

## Denoising and upscaling

- **`-D`:** OptiX's AI denoiser, guided by first-hit albedo and normal.
- **Live mode:** the temporal model, with motion vectors from reprojecting each
  pixel's first hit into the previous camera, so the image doesn't boil while
  moving.
- **`-U`:** traces live mode at half size and lets the denoiser upscale 2x
  (Sponza: about 44 → 101 fps).

## Display

- Display-only controls: exposure (`-x`, `X`/`Z`), an ACES filmic curve (`-T`,
  `T`), and highlight compression that keeps hue (`-W`, `N`/`M`).
- Tone mapping runs on the GPU, so only 8-bit pixels come back to the CPU.

## Live mode and UI

- **Live mode (`F`):** fly through a scene with WASD while it converges. Each
  frame traces samples within an 8 ms budget, and moving restarts accumulation.
- **Edit mode** is now a GPU normals preview on the same loop, replacing the
  OpenGL mesh editor.
- **Info panels (`I`)** show settings and performance.
- **`P`** stops a render and holds re-renders while you change settings.

## Volumetric fog

`-F <density> <albedo> <g>`; `Y` toggles it, `1`/`2` change density, `3`/`4` albedo and `5`/`6` g. Uniform fog fills the scene's
bounding box. Each ray segment samples where it scatters; scattering points
pick a light with the same RIS step as surfaces and continue in a
Henyey–Greenstein direction. Shadow rays are dimmed by the fog they cross.
Bounding the fog lets sunlight and the sky still reach the scene.

## Compressed textures

Textures are block-compressed at load (BC1 for color, BC3 for color with
alpha, BC5 for normal maps), get full mip chains, and are sampled through CUDA
texture objects. The hardware decompresses them and filters trilinearly; ray
cones pick the mip level. Sponza's textures drop from 4.6 GB to 1.1 GB on the
GPU, and renders get about 18% faster. `PT_TEX_UNCOMPRESSED=1` keeps RGBA8 for
comparison.

## Fixes and speedups

- **Shadow acne far from the origin:** fixed by a ray offset that scales with
  the coordinates.
- **Double-sided surfaces:** now lit from both sides without leaking light.
- **Black NaN pixels:** fixed.
- **Adaptive sampling stuck at black:** fixed (see Sampling above).
- **Hotkey crashes:** fixed.
- **Speedups:** compressed textures (above) and fast math in the shading code.

## Command line additions

| Option | |
|---|---|
| scene path | `.glb` / `.gltf` accepted |
| `-D` | OptiX denoiser |
| `-U` | live-mode 2x upscaling (needs `-D`) |
| `-K <r> <g> <b>` | constant sky radiance |
| `-x <stops>`, `-T`, `-W <white>` | exposure, filmic, highlight compression |
| `-F <density> <albedo> <g>` | volumetric fog |

`-a <batch> <tol>` (adaptive sampling) predates these changes, but matters
more now. `-l` now means shadow rays per hit. Full list in
[HOTKEYS.md](HOTKEYS.md#command-line-options).
