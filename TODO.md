# TODO

Open work in the GPU path tracer. Every item is a `// TODO` comment in the
code with the details. The list is in suggested order: items near the top
block the ones below them.

The original CS184 CPU starter TODOs (`camera.cpp`, `pathtracer.cpp`,
`bsdf.cpp`, `bvh.cpp`, `bbox.cpp`, the CPU `sphere.cpp` functions, and so on)
are not listed here.

## 1. Required for correct images

These are stubs. Until they are filled in, renders are wrong or empty.

- [ ] **`finish_hit`** in [src/pathtracer/gpu_intersect.cuh](src/pathtracer/gpu_intersect.cuh)
  Fill in the shading data for the closest hit from the barycentrics
  `hit.b1`, `hit.b2`:
  - `hit.ng`: the unit face normal, flipped to point against the ray.
  - `hit.n`: the interpolated vertex normal (`p.na`, `p.nb`, `p.nc`),
    normalized and flipped to the same side as `hit.ng`.
  - `hit.u`, `hit.v`: the interpolated UVs (`p.ta`, `p.tb`, `p.tc`).

  This blocks everything else. Right now every hit gets the same fixed
  normal, so all lighting is wrong.

- [ ] **`intersect_sphere`** in [src/pathtracer/gpu_intersect.cuh](src/pathtracer/gpu_intersect.cuh)
  Ray-sphere intersection. `p.a` is the origin, `p.b.x` the radius and
  `p.b.y` the radius squared. `finish_hit` also needs a sphere branch for
  `n` / `ng`. Until this is written, spheres are invisible.

## 2. Textures (glTF)

- [ ] **`Triangle::createGPU`** in [src/scene/triangle.cpp](src/scene/triangle.cpp)
  Copy `uv1`..`uv3` into `ta`, `tb`, `tc`.
- [ ] **`sample_texture`** in [src/pathtracer/gpu_render.cu](src/pathtracer/gpu_render.cu)
  Bilinear lookup: apply the texture transform `m[6]`, wrap the coordinates
  with `wrap_texel`, decode the texels with `texel_linear` and blend the
  four. It currently returns white.
- [ ] **`shade_hit`** in [src/pathtracer/gpu_render.cu](src/pathtracer/gpu_render.cu)
  Multiply `albedo` by the `base_tex` sample and `emission` by the
  `emit_tex` sample.
- [ ] **Alpha cutouts** in `intersect_triangle` in [src/pathtracer/gpu_intersect.cuh](src/pathtracer/gpu_intersect.cuh)
  Call `alpha_skips_hit(scene, p, prim_id, r, b1, b2)` and reject the hit
  if it returns true. Leaves, fences and decals depend on this.

## 3. Lights (glTF)

- [ ] **Point light falloff**: GPU `sample_L` in [src/pathtracer/gpu_render.cu](src/pathtracer/gpu_render.cu)
  and `PointLight::sample_L` in [src/scene/light.cpp](src/scene/light.cpp).
  When `inv_square` is set, divide by d² and, if `range > 0`, multiply by
  `clamp(1 - (d / range)^4, 0, 1)^2`.
- [ ] **Spot lights**: GPU `sample_L` (`GPU_LIGHT_SPOT`) and
  `SpotLight::sample_L` in [src/scene/light.cpp](src/scene/light.cpp).
  Same as the point light, times `t²`, where
  `t = clamp((-dot(dir, wi) - cos_outer) / (cos_inner - cos_outer), 0, 1)`.
- [ ] **Indirect emission** in the `render_kernel` loop in [src/pathtracer/gpu_render.cu](src/pathtracer/gpu_render.cu)
  glTF emitters have no matching area light. On later bounces, add
  `fr * shade.emission` when `shade.emit_indirect` is set, or emissive
  surfaces won't light the scene.

## 4. Robustness

- [ ] **Light leaks through thin walls** in `bounce` in [src/pathtracer/gpu_render.cu](src/pathtracer/gpu_render.cu)
  Also skip a light sample when `dot(hit.ng, wi) <= 0`, and offset shadow
  rays along `hit.ng` instead of `hit.n`.
- [ ] **Bad bounce samples** in the `render_kernel` loop in [src/pathtracer/gpu_render.cu](src/pathtracer/gpu_render.cu)
  End the path when `pdf <= 0` (this prevents NaN pixels) or when
  `dot(hit.ng, wiw) <= 0` (the direction would go through the surface).
  Offset the next ray along `hit.ng`.

## Reference

Branch `glb-solution` has a working implementation of every item above.
`git diff glb-solution -- <file>` shows how the solution differs from the
current code.
