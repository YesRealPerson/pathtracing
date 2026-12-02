# AI Iteration beyond base path tracing

We effectively made all of homework 3's functionality for .dae files by hand.
However, we wanted to expand to get to real time(ish) ray tracing in a scene.
For this we wanted more complex scenes, glTF files; and faster rendering, replacing our handwritten implementation with NVIDIA's OptiX (which should be much more optimized for our hardware).

We considered that the primary goal of our project was to make our own implementation of a GPU accelerated path tracer, thus these changes simply build upon the structure we've already made.

However, there are some changes to features we implemented such as adaptive sampling and russian roulette for higher render quality as well as light sampling for speed.

Below is a summary of the primary Claude-assisted changes.

1. **OptiX** replaces our CUDA BVH build and scene intersection.
2. **glTF (`.glb` / `.gltf`)** scenes load next to COLLADA, with textures,
   alpha cut-outs and physical light units.
3. Interactive fly-through "live-mode"
4. More BSDFs (mirror, glass)
5. Normal maps

For usage, see [HOTKEYS.md](HOTKEYS.md) (all keys and command line options).
For glTF loader internals, see [src/scene/gltf/README.md](src/scene/gltf/README.md).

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

**How the scene data had to change for OptiX:**

*What we had.* One flat array, `GPUPrimitive[]`, mixed triangles and spheres. Each entry had a `type` tag, the three positions (or the sphere's center and radius packed into `a` and `b.x`), three normals and a `bsdf_id`. Next to it was our own `GPUBVHNode[]`: each node stored its bounding box, the indices of its two children, and for leaves a `start` / `count` range into the primitive array. The CPU builder reordered the primitives so every leaf's range was contiguous. On the GPU, `intersect_scene` popped nodes off a 64-entry stack, tested the box, and at a leaf looped over its primitives, checking `type` to call the triangle or sphere test. One data layout did everything: the BVH, the intersection tests and the shading all read the same struct.

*What OptiX wants instead.* OptiX never sees our structs. It builds and owns the BVH itself; we only hand it plain geometry buffers, one buffer per kind of geometry, and get back an opaque handle. So `optix_build_accel` copies `GPUPrimitive[]` back to the host once and splits it:
- **Triangles** become a bare `float3` vertex buffer, three vertices per triangle, no normals, UVs or material ids (OptiX only needs positions to intersect).
- **Spheres** become a buffer of centers plus a separate buffer of radii.
- Each of those becomes its own **GAS** ("geometry acceleration structure"): OptiX's BVH over one kind of geometry. One GAS can't hold both triangles and spheres, which is why there are two.
- The two GASes are joined under an **IAS** ("instance acceleration structure"), a small top level with them as its two instances (identity transforms). Every ray traces the IAS. This two-level split replaces our single tree with mixed leaves.
- The vertex / center / radius buffers are freed right after the build; the GAS keeps its own copy. Each GAS is then compacted to shrink it.

*Getting back to our data.* Because OptiX numbers primitives from 0 inside each GAS, and reorders them internally, a hit's `optixGetPrimitiveIndex()` no longer points into `GPUPrimitive[]`. Two small tables, `triangle_prim_ids` and `sphere_prim_ids`, map "triangle *i* of the triangle GAS" back to its index in the original array. `__closesthit__radiance` uses them and then reads normals, UVs and material from `GPUPrimitive[]` as before. So the full per-primitive data still lives in our array (now kept in scene order, since our builder's reordering is gone), and OptiX holds a second, positions-only copy for traversal.

*Per-primitive behaviour goes through the SBT.* With our own traversal, any per-triangle special case was just an `if` in the loop. In OptiX, what runs on a hit is chosen by the **shader binding table** (SBT): a list of hit records, each naming the closest-hit / any-hit programs to run. Each instance in the IAS says where its records start (`sbtOffset`), and the triangle GAS has two records:
- Record 0, opaque triangles: flagged `DISABLE_ANYHIT`, so traversal stays entirely on the RT cores and costs nothing extra.
- Record 1, triangles whose material uses alpha: runs `__anyhit__alpha` during traversal.
- A per-triangle `sbtIndexOffset` buffer (0 or 1, built by looking up each triangle's material) picks which one applies. Spheres have their own single record.

Everything is rebuilt on each scene upload (`optix_build_accel`).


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
  - `GLScene::TriMesh` (`gl_scene/tri_mesh.*`): the OpenGL preview mesh. Still built (the path tracer's scene is made from the GL scene), but no longer drawn: Edit mode is a GPU preview now (section 15).
  - `SceneObjects::MeshData`: shared through a `shared_ptr` between the preview mesh and the path tracer mesh, so the vertices exist once on the host.
- **Textures:**
  - Base color and emissive textures, with `KHR_texture_transform`, decoded in parallel. Only images that are actually used get decoded.
  - On the GPU they're one flat array of RGBA8 texels plus a per-texture table. Sampling is bilinear, with sRGB decoded through a table and repeat / clamp / mirror wrapping. There are no mipmaps.
  - Defined in [src/scene/texture.h](src/scene/texture.h).
- **Materials:** glTF materials map to PBR (GGX metallic-roughness, section 10), glass or emission. All of them render on the GPU. A material that emits and also has textures (screens, signs) is a diffuse surface that also emits, and its emission counts when a bounce ray hits it (`emit_indirect`). COLLADA emitters don't do that, because the CS184 scenes already put an area light on top of their emissive quads.
- **Alpha:** `alphaMode` MASK (cutoff) and BLEND (stochastic: skipped with probability 1 − alpha) are tested during traversal, so decals are see-through for camera, bounce and shadow rays alike. The random number is a hash of the ray and the triangle, so the closest-hit and shadow queries for one ray agree.
- **Camera:** the file's first perspective camera is used, and its field of view is kept at any `-r` or window size.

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
- **How the motion vectors are computed** (`motion_vectors` in [gpu_optix.cu](src/pathtracer/gpu_optix.cu)). The denoiser needs to know, for each pixel, where the same piece of the scene was on screen last frame, so it can reuse the old denoised result there. A path tracer has no rasterizer to supply this, so we reproject:
  1. **Record the first hit.** `__raygen__render` writes each pixel's world-space first hit point, `o + t·d` of the camera ray, into `first_pos`. It is overwritten each sample, not summed, so it's the latest sample's point. A camera ray that hits nothing stores a point 10⁶ units along the ray, which acts as "at infinity", so sky pixels get the motion of pure camera rotation.
  2. **Remember the old camera.** After each denoise, the camera used for that frame is saved as `prev_cam`.
  3. **Project into the old camera.** For pixel (x, y), the kernel takes `v = first_pos − prev.pos` and expresses it in the previous camera's frame by dotting with the columns of `prev.c2w` (right, up, backward), giving `lx, ly, lz`. In front of the camera `lz` is negative.
  4. **Back to pixels.** This is the inverse of `camera_ray`: `px = (lx / −lz / tan_half_hfov + 1) / 2 · w`, and likewise `py` with the vertical FOV and `h`. That is where the point sat on the previous frame's screen.
  5. **The vector** is the current pixel center minus that position: `(x + 0.5 − px, y + 0.5 − py)`, in pixels. A point that was behind the previous camera (`lz ≥ 0`) gets zero motion.
  
  The flow is always at the traced resolution, also when upscaling. On the first frame of a sequence, or after a reset, there is no history, so the flow is zeroed. Only the camera moves in live mode, so the vectors are exact for the scene's (static) geometry. Reflections and refractions move with the mirror or glass surface rather than with what they show, so they may smear slightly while the camera moves.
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

Press `F` in Edit or Render mode. The keys are in [HOTKEYS.md](HOTKEYS.md). Edit mode's preview (section 15) runs on the same loop.

- It runs on the GUI thread, one `live_frame()` per displayed frame, with no worker thread. That lets the camera move between frames without locking.
- Each frame traces as many samples as fit in an **8 ms budget**, adding to the same accumulator. It stops at `-s` samples per pixel.
- Any camera move restarts accumulation from zero.
- Movement:
  - `Camera::fly`: WASD, Q/E, Shift for 4× speed, scroll to change speed.
  - `Camera::look_by`: left drag turns the camera in place (first-person, not orbiting).
- `R` starts a full render from the current view. `F` (or `P`) leaves live mode and keeps the last image as a finished render, so `S` saves it.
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

- **Zoom:** `9` / `0` narrow or widen the vertical field of view by 5° (`Camera::set_v_fov`), in the preview, Render and live mode. A glTF file's FOV is updated to match, so resizing doesn't undo it.
- **Sample-count image on the GPU:** saving a render also writes `<name>_rate.png`, the per-pixel sample counts from adaptive sampling. GPU renders didn't fill it in before; `render_sample_counts` now copies the counts from `s12.z`.

## 15. UI: GPU preview, info panels, stop key

**Edit mode is a GPU preview.** It replaces the OpenGL mesh-edit view, which was slow on big glTF scenes and could only edit half-edge meshes (glTF meshes skip those).
- It is the live-mode loop (`start_live(true)`) with `GPUSceneView::debug_shading` set. Camera rays only: a hit shows its normal as `n × 0.5 + 0.5`, a miss shows the ray direction. That matches the CPU `PathTracer::normal_shading` / `debug_shading`. The normal is the surface's own, not the one flipped toward the camera, so backfaces read like on the CPU.
- No lighting, denoiser, upscaling or tone curve; it stops at 16 spp of antialiasing while the camera is still. Dominion traces in about 9 ms at 16 spp (960×540).
- Same controls as live mode: WASD / Q / E, Shift, left-drag look, scroll for speed, `Space`, `9` / `0`. `R` renders and `F` starts live mode from wherever you flew to; `E` comes back.
- The sample, light-sample and bounce keys only set values for the next render (shown in the info panel). Lens and focus keys show in the preview.
- The GPU scene is uploaded once, at load (`set_up_pathtracer`), instead of on every `R` from Edit mode, so switching modes no longer re-uploads big scenes.
- Gone with the OpenGL view: mesh editing (upsample, flip, split, collapse, ...), hover selection and the edit HUD.
- `PT_DEBUG_NORMALS=1` gives the same shading in a full render or `-f`.

**Info panels** (`I` toggles; Edit, Render and live mode), drawn with the existing `OSDText` overlay (`Application::draw_render_info`, data from `RaytracedRenderer::render_info`):
- Top left: samples per pixel (done / target, marked live or stopped), light samples per hit, bounces. In the preview: the settings for the next render.
- Top right: FPS (plus ms per sample in live mode), traced and displayed resolution, denoiser on / off, upscaling on / off. Upscaling also says why it isn't running (needs the denoiser, or live mode only).

**Stop key `P`:** ends a full render after the current sample (the partial image stays, and `S` saves it) or leaves live mode. Until `R`, the setting keys (`[` `]`, `+` `-`, `.` `,`, `9` `0`, lens, focus) only change values instead of restarting the GPU on every press. The left panel says so.