# AI Iteration beyond base path tracing

We effectively made all of homework 3's functionality for .dae files by hand.
However, we wanted to expand to get to real time(ish) ray tracing in a scene.
For this we wanted more complex scenes, glTF files; and faster rendering, replacing our handwritten implementation with NVIDIA's OptiX (which should be much more optimized for our hardware).

Below is a Claude summary of the primary changes.

1. **OptiX** replaces our CUDA BVH build and scene intersection.
2. **glTF (`.glb` / `.gltf`)** scenes load next to COLLADA, with textures,
   alpha cut-outs and physical light units.

On top of those: an AI denoiser, GPU tone mapping, an interactive fly-through
mode ("live mode") with 2x upscaling, a constant sky, glTF PBR materials with
normal maps, mirror and glass on the GPU, and many-light sampling.

For usage, see [HOTKEYS.md](HOTKEYS.md) (all keys and command line options).
For glTF loader internals, see [src/scene/gltf/README.md](src/scene/gltf/README.md).

## Commits

| Commit | Author | What |
|---|---|---|
| `66cfa30` "lmao" | CONnor9029 | OptiX backend: CUDA BVH and intersection replaced |
| `584c481` | spark | Adaptive sampling + Russian roulette, ported to the OptiX path (NOTE: here as a result of merge conflicts, oops) |
| `fc96d54` | YesRealPerson / Claude | glTF loader, textures, alpha, area lights, exposure / filmic / highlight controls |
| `6aa433b` | YesRealPerson | README |
| `7ace556` "+Optix" | spark | Alpha cut-outs under OptiX (any-hit program) |
| `ed8b6e9` | CONnor9029 / Claude | OptiX AI denoiser (`-D`) |
| `6019076` | CONnor9029 / Claude | Tone mapping on the GPU |
| `d1cea3c` "lmao" | CONnor9029 | Live mode: WASD fly camera, mouse look |
| `ed9524d` | merge | OptiX branch merged into `glb-solution` (kept the OptiX version of adaptive + RR) |
| `26a5ff1` | Claude | Temporal denoiser for live mode; HOTKEYS.md options |
| `de62172` | Claude | Live-mode firefly clamp, fixed random sequence, constant sky `-K` |
| `dc87a27` "lol" | YesRealPerson | This file |
| `17dc953` "upscaling" | CONnor9029 / Claude | Live-mode 2x upscaling through the OptiX denoiser (`-U`, section 13) |
| "PBR materials, normal maps, many-light sampling" | YesRealPerson / Claude | Mirror and glass on the GPU; GGX metallic-roughness BSDF and normal maps; normal / roughness / metallic in the bake script; scale-aware ray offsets; one-light-per-hit sampling (RIS); throughput Russian roulette; sRGB table; fast math; FOV keys; GPU `_rate.png` (sections 9 to 14) |

`8ce8795` and `584c481` are the same change: the first is written against the
old CUDA kernel, the second against OptiX. Only the OptiX version is still in
the code.

---

## 1. OptiX replaces the CUDA BVH and intersection

**Before:** `gpu_scene.cu` built a BVH on the CPU, uploaded the nodes, and
`render_kernel` in `gpu_render.cu` walked it with our own ray-box and
ray-triangle tests.

**Now:** OptiX builds the BVH and traverses it. Triangles are tested on the
GPU's RT cores.

**Files:**
- [gpu_optix.cu](src/pathtracer/gpu_optix.cu) / [gpu_optix.h](src/pathtracer/gpu_optix.h): host side. It creates the context, compiles the pipeline, builds the acceleration structures, launches, and runs the denoiser.
- [optix_programs.cu](src/pathtracer/optix_programs.cu): device programs.
  - `__raygen__render`: one per pixel; replaces `render_kernel`.
  - `__closesthit__radiance`: reports which primitive was hit, `t`, and the barycentrics.
  - `__anyhit__alpha`: alpha cut-outs.
  - `__miss__radiance` / `__miss__shadow`: rays that hit nothing.
- [gpu_optix_params.h](src/pathtracer/gpu_optix_params.h): launch parameters (buffers, camera, scene) shared by host and device.
- [gpu_pathtrace.cuh](src/pathtracer/gpu_pathtrace.cuh): **the path tracing code itself**: camera rays, light sampling, BSDF sampling, `bounce`, `trace_pixel`. It moved out of `gpu_render.cu`. It's templated on a `Tracer`, so the hit-finding method can be swapped.

**How the acceleration structures are set up:**
- **GAS** ("geometry acceleration structure"): OptiX's BVH over one kind of geometry. There's one over all triangles and one over all spheres.
- **IAS** ("instance acceleration structure"): a small top level with those two as children. Every ray traces this.
- Everything is rebuilt on each scene upload (`optix_build_accel`), and the GASes are compacted afterwards.
- Opaque triangles are flagged `DISABLE_ANYHIT`, so they cost nothing extra. Triangles whose material uses alpha get a second hit record that runs `__anyhit__alpha`.

**Build:**
- OptiX is header-only at build time; the runtime ships inside the NVIDIA driver. CMake downloads the `optix-dev` v9.0.0 headers unless `OPTIX_ROOT` points at an installed SDK.
- `optix_programs.cu` is compiled to OptiX-IR, not into the exe. [cmake/embed_file.cmake](cmake/embed_file.cmake) embeds those bytes as a C array, and OptiX compiles them for the actual GPU when the program starts.
- Needs CMake ≥ 3.27, for `CUDA_OPTIX_COMPILATION`.

**What's gone:** our BVH builder and traversal (`gpu_scene.cu`, `gpu_intersect.cuh`) and `render_kernel`. `gpu_intersect.cuh` now only holds `GPURay` / `GPUIntersect` and the hit helpers. GPU primitives are uploaded in scene order, because OptiX does its own reordering.

## 2. Adaptive sampling and Russian roulette (kept through the port)

The behaviour is the same as `8ce8795`, in new places:

- **Russian roulette** is in `trace_pixel` ([gpu_pathtrace.cuh](src/pathtracer/gpu_pathtrace.cuh)). From the third bounce on, a path continues with probability equal to its throughput's largest channel, at most 0.95, and is divided by that probability. (Originally a fixed 0.35 stop chance; changed in section 12.)
- **Adaptive sampling** is in `__raygen__render`. It tracks the running sums (s1, s2, n) of each pixel's illuminance in `GPURenderBuffers::s12`. Every `samples_per_batch` samples it checks the 95% confidence interval and sets `converge[pixel]` once that's within `maxTolerance × mean`. Converged pixels return immediately.
- **New: rare light.** The confidence interval only sees samples that have already happened. A pixel lit mostly by rare paths (a black first batch, thin geometry, one nearby light among hundreds) has tiny variance until the first bright sample lands, and used to stop at or near black. Now every pixel must also pass the "rule of three": after `n` samples, light not seen yet could add up to `3/n` to the tone-mapped mean (which is below 1), and that has to be within the same allowed error as the interval (`tol × max(mean, 0.05)`). Pixels whose camera rays have all missed the scene are exempt, since they only ever see the constant sky.
- Every consumer of the accumulator divides each pixel by **its own** sample count (`s12.z`): readback, tone mapping and the denoiser.

## 3. glTF scenes

The full write-up is in [src/scene/gltf/README.md](src/scene/gltf/README.md). The short version:

- **Loader:** [gltf_loader.cpp](src/scene/gltf/gltf_loader.cpp) uses [cgltf](src/scene/gltf/cgltf.h) and [stb_image](src/scene/gltf/stb_image.h), both vendored and unmodified. It fills the same `Collada::SceneInfo` the COLLADA parser does, so the rest of the app doesn't care about the format. `main.cpp` picks the loader by file extension, and the launcher GUI accepts `.dae`, `.glb` and `.gltf`.
- **Meshes** skip the half-edge mesh. `HalfedgeMesh::build()` calls `exit(1)` on non-manifold input, which real scenes almost always contain. New types handle them instead:
  - `TriMeshInfo` (`collada/trimesh_info.h`)
  - `GLScene::TriMesh` (`gl_scene/tri_mesh.*`): render-only preview.
  - `SceneObjects::MeshData`: shared through a `shared_ptr` between the preview mesh and the path tracer mesh, so the vertices exist once on the host.
- **Textures:**
  - Base color and emissive textures, with `KHR_texture_transform`, decoded in parallel. Only images that are actually used get decoded.
  - On the GPU they're one flat array of RGBA8 texels plus a per-texture table. Sampling is bilinear, with sRGB decoded through a table and repeat / clamp / mirror wrapping. There are no mipmaps.
  - Defined in [src/scene/texture.h](src/scene/texture.h).
- **Materials:** glTF materials map to PBR (GGX metallic-roughness, section 10), glass or emission. All of them render on the GPU. A material that emits and also has textures (screens, signs) is a diffuse surface that also emits, and its emission counts when a bounce ray hits it (`emit_indirect`). COLLADA emitters don't do that, because the CS184 scenes already put an area light on top of their emissive quads.
- **Alpha:** `alphaMode` MASK (cutoff) and BLEND (stochastic: skipped with probability 1 − alpha) are tested during traversal, so decals are see-through for camera, bounce and shadow rays alike. The random number is a hash of the ray and the triangle, so the closest-hit and shadow queries for one ray agree.
- **Camera:** the file's first perspective camera is used, and its field of view is kept at any `-r` or window size.
- **⚠ Out of date:** the glTF README's "Memory optimization" section (16-byte indexed triangles, our BVH builder) describes the code from before OptiX. The current `GPUPrimitive` stores each triangle's three positions, normals and UVs inline, and OptiX builds the BVH.

## 4. Lights

- **glTF light units:** intensities are photometric (candela for point and spot, lux for sun). The loader divides by 683 lm/W, the same conversion Blender uses. The commit message reports a match with Cycles to within 1%.
- **Falloff:** glTF point and spot lights fall off as 1/d², faded to zero at the light's `range`. COLLADA lights keep the old no-falloff behaviour (`inverse_square` is off by default).
- **Spot lights** are now implemented on CPU and GPU, with a smooth falloff between the inner and outer cone. Before, they were stubs.
- **Area lights from glTF:** glTF can't store area lights. The Blender bake script writes them into the scene's `extras` as `pt_area_lights`, and the loader turns them into the existing area lights.
- **Constant sky, `-K r g b`** (GPU, default black): rays that leave the scene return `throughput × sky`. It's only reached by BSDF sampling, never light-sampled. Sponza looks right with `-K 0.20 0.26 0.36`.
- Environment maps (`-e`) still only work on the CPU path.

## 5. Denoising

- **`-D`, single frame:** OptiX's AOV denoiser, guided by first-hit **albedo** and world-space **normal**. Those are summed per sample in `GPURenderBuffers::albedo` / `normal`, like the color. Before denoising, each pixel is averaged by its own sample count, and the normal is renormalized. The commit message reports about 5 ms per call at 1080p.
- **Live mode, temporal:** OptiX's `TEMPORAL_AOV` model. Each frame it also takes the previous frame's output, plus per-pixel **motion vectors**. Those come from each pixel's first-hit position (`GPURenderBuffers::first_pos`), projected into the previous frame's camera (the `motion_vectors` kernel). The outputs and the internal guide layers alternate between two buffers. The history is cleared when you enter live mode or turn the denoiser back on.
- Full renders and the image kept when leaving live mode still use the single-frame denoiser.

## 6. Display: exposure, tone curve, GPU tone mapping

- **Display-only controls**, which apply without re-rendering:
  - `-x <stops>` / `X`, `Z`: exposure.
  - `-T` / `T`: filmic (ACES) tone curve.
  - `-W <white>` / `N`, `M`: highlight compression. Extended Reinhard on luminance, so colored highlights keep their hue.
- **GPU tone mapping** (`render_tonemap`): averaging, exposure, highlight compression, ACES, gamma and RGBA packing all run in one kernel. Only the 8-bit image is copied to the CPU, 4 bytes per pixel instead of 24. The commit message reports a 1 spp 1080p frame going from 44 ms to 6.4 ms, and output matching the CPU path to within 1/255.
- `PT_DEBUG_ALBEDO=1` (environment variable): shows base color at the first hit, with no lighting.
- `PT_DEBUG_NORMALS=1` (environment variable): the Edit-mode preview's normal shading, for a full render or `-f`.

## 7. Live mode (interactive fly-through)

Press `F` in Render mode. The keys are in [HOTKEYS.md](HOTKEYS.md).

- It runs on the GUI thread, one `live_frame()` per displayed frame, with no worker thread. That lets the camera move between frames without locking.
- Each frame traces as many samples as fit in an **8 ms budget**, adding to the same accumulator. It stops at `-s` samples per pixel.
- Any camera move restarts accumulation from zero.
- Movement:
  - `Camera::fly`: WASD, Q/E, Shift for 4× speed, scroll to change speed.
  - `Camera::look_by`: left drag turns the camera in place (first-person, not orbiting).
- `R` starts a full render from the current view. `F` leaves live mode and keeps the last image as a finished render, so `S` saves it.
- **Noise controls**, both on by default:
  - `C`, **firefly clamp**: each sample's luminance is capped at 8× the current exposure's white point (biased; live mode only).
  - `V`, **fixed random sequence**: the random number generator is reseeded after every move, so noise stays put on screen instead of flickering.
  - `G`: denoiser on / off.

## 8. Command line additions

| Option | |
|---|---|
| `-D` | OptiX denoiser |
| `-K <r> <g> <b>` | constant sky radiance |
| `-x <stops>`, `-T`, `-W <white>` | exposure, filmic, highlight compression |
| scene path | `.glb` / `.gltf` accepted |
| `-U` | live-mode 2x upscaling (needs `-D`) |

`-a <batch> <tol>` (adaptive sampling) predates `8ce8795`, but it matters more now. A full list is in [HOTKEYS.md](HOTKEYS.md#command-line-options).

## 9. Bug fixes along the way (affect all scenes)

- **Shadow acne far from the origin (Dominion's striped monolith):** bounce and shadow rays used to start a fixed 1e-4 off the surface. About 3000 units from the origin, adjacent floats are 2.4e-4 apart, so that offset could round back onto the surface. The ray then hit its own triangle, giving black and white stripes and chevrons on large flat faces. Rays now start a few float steps out along the geometric normal (`offset_ray`, from *Ray Tracing Gems* ch. 6), so the gap grows with the coordinates. The baked textures were never at fault.
- **Double-sided surfaces:** shading and geometric normals are flipped toward the incoming ray. Bounce and shadow rays start along the geometric normal, and directions below the real surface are rejected. This fixed missing light on back faces and light leaking through thin walls.
- **NaN / black pixels:** `curand_uniform` can return exactly 1.0, which gives a cosine sample with pdf 0. Those paths now stop.
- **Adaptive sampling stuck at black:** fixed with the rule of three (section 2). The first version applied it only to all-zero pixels. A pixel with a faint glimmer of light took the interval branch instead and could stop after 32 samples; on Dominion that left 237 lit pixels black. Applying it to every pixel fixes that (0 left at 2048 spp) for about 4% more samples. Background pixels in the Cornell box still stop at 32.
- **Hotkeys:** a crash on an empty BVH selection stack and the progress display timer were fixed.
- According to the glTF README, COLLADA output is unchanged: `CBbunny.dae` matches the old render to within 0.05/255 on average.

## 10. glTF PBR materials and normal maps

- **BSDF:** `PBRBSDF` ([bsdf.h](src/pathtracer/bsdf.h)), type `PBR` on the GPU. It's the glTF metallic-roughness model:
  - GGX specular, alpha = roughness², with height-correlated Smith shadowing and Schlick Fresnel. F0 is 0.04 for dielectrics and the base color for metals.
  - A Lambertian base weighted by (1 − F) × (1 − metallic).
  - Sampling picks the GGX lobe (visible normals, Heitz 2018) or a cosine sample, and uses the combined pdf of both.
  - Light sampling evaluates the BSDF per light direction (`bsdf_f(shade, wo, wi)`), so highlights from lights are correct.
- **Textures:** base color × `baseColorFactor`; the metallic-roughness texture (G = roughness, B = metallic) × the factors. Linear textures (normal, metallic-roughness) skip the sRGB decode.
- **Normal maps** (`normalTexture` and `scale`): the tangent frame comes from each triangle's position and UV derivatives (`dpdu`, `dpdv` from `__closesthit__radiance`). The bitangent is flipped because glTF's v axis points down. The map is applied on the surface's original side, then flipped toward the ray. A perturbed normal facing away from the viewer is bent back.
- **Mirror and glass** now render on the GPU (`bsdf_sample_delta`). A mirror reflects with its color. Glass picks reflection or refraction by exact dielectric Fresnel, handles total internal reflection, and scales by eta² on refraction. Delta bounces skip light sampling, so an emitter seen through or in them counts directly (`after_delta`). The loader no longer turns smooth metals into mirrors; they're PBR with low roughness.
- **COLLADA:** `MicrofacetBSDF` (CS184's conductor) now maps to a fully metallic PBR material with F0 computed from eta and k, instead of rendering black on the GPU.
- **Bake script** (`tools/blender_bake_for_gltf.py`): also bakes, per material group:
  - a **tangent-space normal map** (skipped when flat);
  - **roughness** and **metallic** at half size, packed into one glTF metallic-roughness image, or stored as constant factors when uniform;
  - metal base colors through an emission bake, because Cycles' diffuse color pass is black for metals.
  - Ambient Occlusion nodes are baked as unoccluded.
  - `glb/large/VoG_pbr_q.glb` is VoG baked this way at `--scale 0.25`.
- More detail is in [src/scene/gltf/README.md](src/scene/gltf/README.md).

## 11. Many lights: one shadow ray per hit

**Before:** `bounce()` traced a shadow ray to **every** light at every hit. Dominion has 281 lights (26 point, 152 spot, 103 area), so each bounce cost 281+ shadow rays.

**Now:** each hit traces one shadow ray, chosen in two steps:
1. **Pick table** (`build_light_pick_table`, [gpu_scene.cu](src/pathtracer/gpu_scene.cu)). Each light's selection probability is half its share of emitted power and half uniform. No single light's weight may exceed 4× the mean. Without that cap, one Dominion point light took 63% of the picks. Sun and sky lights get the mean weight. Stored as `pick_pmf` / `pick_cdf` in `GPULight`, searched with a binary search.
2. **Resampled importance sampling** (RIS, Talbot et al. 2005, in `bounce()`). Draw 32 candidate lights from the table, each with a point on it. Weigh each candidate by its unshadowed contribution at this hit (falloff, spot cone, BSDF, cosine) divided by its pdf. Keep one in proportion to that weight, and trace only its shadow ray. Candidates cost no ray traversal.

Power alone can't know which lights actually reach a point. Picking one light by power alone, without RIS, was about 38× faster but full of speckle, because nearby area lights were picked about 0.1% of the time. RIS fixes that.

`-l` (samples per area light) now means how many shadow rays to trace per hit.

**Result**, Dominion default camera, 960×540, 256 spp:

| | Time | Mean (linear) |
|---|---|---|
| All lights (old) | 18.0 s | 0.4611 |
| RIS, 32 candidates | 1.25 s | 0.4609 |

Same brightness, similar noise at equal samples, 14× faster. Single-light scenes (Cornell box) are unchanged.

## 12. Smaller speedups

- **Russian roulette based on throughput** (section 2). Bright paths keep going, nearly black ones stop.
- **sRGB decode by table:** a 256-entry `__constant__` table, filled in at compile time, replaces 12 `powf` calls per bilinear color lookup.
- **`--use_fast_math`** on the `optix_ir` target in [CMakeLists.txt](CMakeLists.txt): faster `powf`, `expf`, `sqrtf` and division in all shading code.

## 13. Live-mode 2x upscaling (`-U` / `U`)

In live mode the path tracer can trace at half the window size in each direction (a quarter of the rays). OptiX's `TEMPORAL_UPSCALE2X` denoiser then denoises the image and scales it back up, much like DLSS Super Resolution with Ray Reconstruction. Real DLSS isn't possible here: NGX only offers it through D3D and Vulkan, not CUDA.

- Needs the denoiser (`-D` or `G`), since the denoiser does the upscaling. Live mode only.
- Measured on an RTX 5090 at 1280×720: Sponza went from about 44 fps to about 101 fps.
- Details (OptiX buffer sizing rules, the two temporal denoisers, display cropping): [NOTES_OPTIX_UPSCALING.md](NOTES_OPTIX_UPSCALING.md).

## 14. Small additions

- **Zoom:** `9` / `0` narrow or widen the vertical field of view by 5° (`Camera::set_v_fov`), in Render and live mode. A glTF file's FOV is updated to match, so resizing doesn't undo it.
- **Edit mode is a GPU preview** (replaces the OpenGL mesh-edit view). It runs the live-mode loop with `debug_shading` set: camera rays only, a hit shows its normal as `n × 0.5 + 0.5` and a miss the ray direction, matching the CPU `PathTracer::normal_shading` / `debug_shading`. No denoiser, upscaling or tone curve; at most 16 spp. WASD / mouse look / scroll speed work as in live mode. `R` renders and `F` starts live mode from wherever you flew to. The GPU scene is now uploaded once, at load (`set_up_pathtracer`), instead of on every `R`. Mesh editing and hover selection are gone with the OpenGL view; the GL scene is still built, for `get_static_scene`. Dominion's preview traces in about 9 ms at 16 spp (960×540).
- **Info panels** (Render and live mode, `I` toggles): top left shows samples per pixel (done / target), light samples per hit and bounces; top right shows FPS (plus ms per sample in live mode), the traced and displayed resolution, and whether denoising and upscaling are on. Upscaling also says why it isn't running (needs the denoiser, or live mode only). Drawn with the existing `OSDText` overlay (`Application::draw_render_info`, data from `RaytracedRenderer::render_info`).
- **Stop key `P`:** ends a full render early (the partial image stays and `S` saves it) or leaves live mode. Until `R`, the setting keys (`[` `]`, `+` `-`, `.` `,`, `9` `0`, ...) only change values instead of restarting a render on every press.
- **Sample-count image on the GPU:** saving a render also writes `<name>_rate.png`, the per-pixel sample counts from adaptive sampling. GPU renders didn't fill it in before; `render_sample_counts` now copies the counts from `s12.z`.

---

## Gotchas and known limitations

- **The CPU path lags behind:** `PBRBSDF`'s CPU `f` / `sample_f` only cover the diffuse part, and normal maps are GPU only. The CPU-only options (`-t`, `-H`) don't affect GPU renders.
- **`tools/` is in `.gitignore`.** The Blender scripts the glTF README refers to (`blender_bake_for_gltf.py`, `make_test_gltf.py`, `blender_glb_*.py`) exist only on the machine that wrote them. Commit them if other people need them.
- **Large assets are gitignored:**
  - `glb/large/` (Sponza, `marathon_menu.glb`, baked Dominion) and `blend/` aren't in the repo.
  - Sponza's lights all had intensity 0 in the file; they were given non-zero values locally.
  - Sponza also needs its `.bin` and `textures/` next to `sponza.gltf`.
- **Baking huge `.blend` files:** use `--scale 0.25` or lower. At full scale Dominion (169 atlases, most of them 8192²) ran out of RAM, and the result wouldn't have fit in GPU memory anyway.
- **Instancing is flattened:** each instance gets its own copy of its triangles on the GPU.
- **Emissive triangles aren't light-sampled.** They're only found by bounce rays, so small emitters are noisy.
- **Light picking ignores distance:** RIS sorts out each hit's 32 candidates, but a light that is never among them is never sampled. Scenes with thousands of lights would want a light tree.
- The temporal denoiser, clamp and fixed sequence compile and are wired in, but haven't been tuned on real scenes yet.
