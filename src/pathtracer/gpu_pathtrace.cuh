#ifndef CGL_GPU_PATHTRACE_CUH
#define CGL_GPU_PATHTRACE_CUH

/* UNREVIEWED CLAUDE CODE */
// Device-side path tracing, run by the OptiX raygen program in
// optix_programs.cu.
//
// Everything here was moved out of gpu_render.cu unchanged, except that the
// two scene queries now go through a "Tracer" template parameter instead of
// calling intersect_scene / has_intersection_scene directly. A Tracer is any
// struct with:
//
//   __device__ bool closest(GPURay r, GPUIntersect &hit) const;
//       nearest hit in [r.min_t, r.max_t]; fills hit (t, n, prim_id, bsdf_id)
//   __device__ bool any(GPURay r) const;
//       true if anything is hit in [r.min_t, r.max_t] (shadow rays)
//
// OptixTracer (optix_programs.cu) is the only one now. Keeping the shading
// code separate from how hits are found means this file needs no OptiX
// headers, and another hit-finding method could be swapped in again.
/* END UNREVIEWED CLAUDE CODE */

#include "gpu_intersect.cuh"
#include "CGL/vector2D.h"

#include <curand_kernel.h>

// large float offset
#define EPS_F2 1e-4f

namespace CGL
{

  // See Camera::generate_ray and GPU Camera
  __device__ inline GPURay camera_ray(const GPUCamera &c, float x, float y)
  {
    float xc = (2.f * x - 1.f) * c.tan_half_hfov;
    float yc = (2.f * y - 1.f) * c.tan_half_vfov;
    Vector3D d = (c.c2w * Vector3D(xc, yc, -1.f)).unit();
    return make_gpu_ray(c.pos, d, c.nclip, c.fclip);
  }

  __device__ inline bool gpu_coin_flip(curandStatePhilox4_32_10_t *rng, float chance)
  {
    return curand_uniform(rng) < chance;
  }

  // see UniformGridSampler2D
  __device__ inline Vector2D gpu_sample_grid_2d(curandStatePhilox4_32_10_t *rng)
  {
    return Vector2D(curand_uniform(rng), curand_uniform(rng));
  }

  // see CosineWeightedHemisphereSampler3D
  __device__ inline Vector3D gpu_sample_cosine_hemisphere(curandStatePhilox4_32_10_t *rng, float *pdf)
  {
    float Xi1 = curand_uniform(rng);
    float Xi2 = curand_uniform(rng);
    float r = sqrtf(Xi1);
    float theta = 2.f * PI_F * Xi2;
    float z = sqrtf(fmaxf(0.f, 1.f - Xi1));
    float s, c;
    sincosf(theta, &s, &c);
    *pdf = z / PI_F;
    return Vector3D(r * c, r * s, z);
  }

  // see UniformHemisphereSampler3D (pdf = 1 / 2pi)
  __device__ inline Vector3D gpu_sample_uniform_hemisphere(curandStatePhilox4_32_10_t *rng)
  {
    float z = curand_uniform(rng); // cos(theta)
    float sinTheta = sqrtf(fmaxf(0.f, 1.f - z * z));
    float phi = 2.f * PI_F * curand_uniform(rng);
    float s, c;
    sincosf(phi, &s, &c);
    return Vector3D(c * sinTheta, s * sinTheta, z);
  }

  // See SceneLight::sample_L implementations in light.cpp
  // p is the hit point (world space); wi is returned in world space
  __device__ inline Vector3D sample_L(const GPULight &L, curandStatePhilox4_32_10_t *rng,
                                      const Vector3D &p, Vector3D *wi,
                                      float *distToLight, float *pdf)
  {
    switch (L.type)
    {
    case GPU_LIGHT_POINT:
    case GPU_LIGHT_SPOT:
    {
      Vector3D d = L.position - p;
      float d2 = d.norm2();
      *distToLight = sqrtf(d2);
      *wi = d / *distToLight;
      *pdf = 1.f;
      Vector3D rad = L.radiance;
      if (L.inv_square)
      {
        // radiance holds intensity (glTF candela * color): E = I / d^2,
        // windowed to zero at `range` as the glTF spec recommends.
        float att = 1.f / fmaxf(d2, 1e-8f);
        if (L.range > 0.f)
        {
          float q = d2 / (L.range * L.range); // (d / range)^2
          float w = fminf(fmaxf(1.f - q * q, 0.f), 1.f);
          att *= w * w;
        }
        rad = rad * att;
      }
      if (L.type == GPU_LIGHT_SPOT)
      {
        // glTF smooth cone falloff between the inner and outer angle
        float cd = -dot(L.direction, *wi);
        float t = (cd - L.cos_outer) / fmaxf(L.cos_inner - L.cos_outer, 1e-4f);
        t = fminf(fmaxf(t, 0.f), 1.f);
        rad = rad * (t * t);
      }
      return rad;
    }
    case GPU_LIGHT_DIRECTIONAL:
    {
      *wi = L.direction;
      *distToLight = INFINITY;
      *pdf = 1.f;
      return L.radiance;
    }
    case GPU_LIGHT_AREA:
    {
      Vector2D s = gpu_sample_grid_2d(rng) - Vector2D(0.5f, 0.5f);
      Vector3D d = L.position + s.x * L.dim_x + s.y * L.dim_y - p;
      float cosTheta = dot(d, L.direction);
      float sqDist = d.norm2();
      float dist = sqrtf(sqDist);
      *wi = d / dist;
      *distToLight = dist;
      *pdf = sqDist / (L.area * fabsf(cosTheta));
      return cosTheta < 0.f ? L.radiance : Vector3D(0.f);
    }
    case GPU_LIGHT_HEMISPHERE:
    {
      Vector3D s = gpu_sample_uniform_hemisphere(rng);
      *wi = s.x * L.dim_x + s.y * L.dim_y + s.z * L.direction;
      *distToLight = INFINITY;
      *pdf = 1.f / (2.f * PI_F);
      return L.radiance;
    }
    default: // Bad light
      *wi = Vector3D(0.f);
      *distToLight = 0.f;
      *pdf = 1.f;
      return Vector3D(0.f);
    }
  }
  // ---- Textures --------------------------------------------------------------

  __device__ inline int wrap_texel(int i, int n, int mode)
  {
    if (mode == TEX_WRAP_CLAMP)
      return min(max(i, 0), n - 1);
    if (mode == TEX_WRAP_MIRROR)
    {
      int period = 2 * n;
      int k = i % period;
      if (k < 0)
        k += period;
      return k < n ? k : period - 1 - k;
    }
    int k = i % n; // repeat
    return k < 0 ? k + n : k;
  }

  // sRGB byte -> linear float. (Computed inline: this code runs in the OptiX
  // module, which can't see a __constant__ table set up from gpu_render.cu.)
  __device__ inline float srgb_to_linear(uint32_t byte)
  {
    float c = byte * (1.f / 255.f);
    return c <= 0.04045f ? c * (1.f / 12.92f) : powf((c + 0.055f) * (1.f / 1.055f), 2.4f);
  }

  __device__ inline Vector3D texel_linear(uint32_t t)
  {
    return Vector3D(srgb_to_linear(t & 0xff),
                    srgb_to_linear((t >> 8) & 0xff),
                    srgb_to_linear((t >> 16) & 0xff));
  }

  // Bilinear lookup with the slot's KHR_texture_transform applied. Filtering
  // happens in linear space. (No mipmaps: the many samples per pixel already
  // average the texture over each pixel's footprint.)
  __device__ inline Vector3D sample_texture(const GPUSceneView &scene, const GPUTexRef &ref,
                                            float u, float v)
  {
    const GPUTexture &tex = scene.textures[ref.tex];
    float tu = ref.m[0] * u + ref.m[1] * v + ref.m[2];
    float tv = ref.m[3] * u + ref.m[4] * v + ref.m[5];
    if (!isfinite(tu) || !isfinite(tv))
      return Vector3D(1.f);

    float x = tu * tex.w - 0.5f, y = tv * tex.h - 0.5f;
    float fx = floorf(x), fy = floorf(y);
    float ax = x - fx, ay = y - fy;
    // keep the integer math in range for huge (tiled) UVs
    int ix = (int)fmodf(fx, (float)(tex.w * 1024)), iy = (int)fmodf(fy, (float)(tex.h * 1024));
    int x0 = wrap_texel(ix, tex.w, tex.wrap_s), x1 = wrap_texel(ix + 1, tex.w, tex.wrap_s);
    int y0 = wrap_texel(iy, tex.h, tex.wrap_t), y1 = wrap_texel(iy + 1, tex.h, tex.wrap_t);

    const uint32_t *px = scene.texels + tex.offset;
    Vector3D c00 = texel_linear(px[(size_t)y0 * tex.w + x0]);
    Vector3D c10 = texel_linear(px[(size_t)y0 * tex.w + x1]);
    Vector3D c01 = texel_linear(px[(size_t)y1 * tex.w + x0]);
    Vector3D c11 = texel_linear(px[(size_t)y1 * tex.w + x1]);
    return (c00 * (1.f - ax) + c10 * ax) * (1.f - ay) + (c01 * (1.f - ax) + c11 * ax) * ay;
  }

  // ---- Alpha (cut-out) testing ------------------------------------------------

  // Bilinear lookup of a texture's alpha channel (stored linear, 0..255).
  __device__ inline float sample_alpha(const GPUSceneView &scene, const GPUTexRef &ref,
                                       float u, float v)
  {
    const GPUTexture &tex = scene.textures[ref.tex];
    float tu = ref.m[0] * u + ref.m[1] * v + ref.m[2];
    float tv = ref.m[3] * u + ref.m[4] * v + ref.m[5];
    if (!isfinite(tu) || !isfinite(tv))
      return 1.f;
    float x = tu * tex.w - 0.5f, y = tv * tex.h - 0.5f;
    float fx = floorf(x), fy = floorf(y);
    float ax = x - fx, ay = y - fy;
    int ix = (int)fmodf(fx, (float)(tex.w * 1024)), iy = (int)fmodf(fy, (float)(tex.h * 1024));
    int x0 = wrap_texel(ix, tex.w, tex.wrap_s), x1 = wrap_texel(ix + 1, tex.w, tex.wrap_s);
    int y0 = wrap_texel(iy, tex.h, tex.wrap_t), y1 = wrap_texel(iy + 1, tex.h, tex.wrap_t);
    const uint32_t *px = scene.texels + tex.offset;
    float a00 = (float)(px[(size_t)y0 * tex.w + x0] >> 24);
    float a10 = (float)(px[(size_t)y0 * tex.w + x1] >> 24);
    float a01 = (float)(px[(size_t)y1 * tex.w + x0] >> 24);
    float a11 = (float)(px[(size_t)y1 * tex.w + x1] >> 24);
    return ((a00 * (1.f - ax) + a10 * ax) * (1.f - ay) + (a01 * (1.f - ax) + a11 * ax) * ay) *
           (1.f / 255.f);
  }

  __device__ inline uint32_t hash_u32(uint32_t x)
  {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
  }

  // True if this candidate hit falls on a transparent texel and the ray should
  // pass through. Run by __anyhit__alpha (optix_programs.cu) for triangles
  // whose material has an alpha mode. (b1, b2) are the hit's barycentrics and
  // (o, d) the ray. BLEND uses a hash of the ray and triangle as its random
  // number: every query with the same ray (closest hit or shadow) agrees, and
  // jittered camera rays / new bounce directions average to the coverage.
  __device__ inline bool alpha_skips_hit(const GPUSceneView &scene, const GPUPrimitive &p,
                                         int prim_id, const Vector3D &o, const Vector3D &d,
                                         float b1, float b2)
  {
    const GPUBSDF &b = scene.bsdfs[p.bsdf_id];
    if (b.alpha_mode == GPU_ALPHA_OPAQUE)
      return false;
    float alpha = b.alpha_factor;
    if (b.base_tex.tex >= 0)
    {
      const float a = 1.f - b1 - b2;
      alpha *= sample_alpha(scene, b.base_tex, a * p.ta.u + b1 * p.tb.u + b2 * p.tc.u,
                            a * p.ta.v + b1 * p.tb.v + b2 * p.tc.v);
    }
    if (b.alpha_mode == GPU_ALPHA_MASK)
      return alpha < b.alpha_cutoff;
    if (alpha >= 1.f)
      return false;
    uint32_t h = hash_u32((uint32_t)prim_id * 0x9e3779b9u);
    h = hash_u32(h ^ __float_as_uint(o.x));
    h = hash_u32(h ^ __float_as_uint(o.y));
    h = hash_u32(h ^ __float_as_uint(o.z));
    h = hash_u32(h ^ __float_as_uint(d.x));
    h = hash_u32(h ^ __float_as_uint(d.y) ^ (__float_as_uint(d.z) << 7));
    return (h >> 8) * (1.f / 16777216.f) >= alpha;
  }

  // ---- Materials -------------------------------------------------------------

  // A BSDF evaluated at one hit point (textures applied).
  struct GPUShade
  {
    BSDFType_t type;    // copied from the GPUBSDF
    Vector3D albedo;    // diffuse reflectance
    Vector3D emission;  // emitted radiance
    bool emitter_only;  // EMISSIVE: the path stops here
    bool emit_indirect; // emission also counts on bounce rays
  };

  __device__ inline GPUShade shade_hit(const GPUSceneView &scene, const GPUIntersect &hit)
  {
    const GPUBSDF &b = scene.bsdfs[hit.bsdf_id];
    GPUShade s;
    s.type = b.type;
    s.emitter_only = b.type == EMISSIVE;
    s.emit_indirect = b.emit_indirect != 0;
    s.albedo = s.emitter_only ? Vector3D(0.f) : b.reflectance;
    s.emission = b.radiance;
    if (b.base_tex.tex >= 0 && !s.emitter_only)
      s.albedo = s.albedo * sample_texture(scene, b.base_tex, hit.u, hit.v);
    if (b.emit_tex.tex >= 0)
      s.emission = s.emission * sample_texture(scene, b.emit_tex, hit.u, hit.v);
    return s;
  }

  // Note function signature needs to change if we add other materials
  // For sample_f too
  __device__ inline Vector3D bsdf_f(const GPUShade &s)
  {
    switch (s.type)
    {
    case EMISSIVE:
      return Vector3D(0.f);
    case DIFFUSE:
      return s.albedo / PI_F;
    default:
      return Vector3D(0.f);
    }
  }

  __device__ inline Vector3D bsdf_sample_f(const GPUShade &s, curandStatePhilox4_32_10_t *rng,
                                           Vector3D *wi, float *pdf)
  {
    switch (s.type)
    {
    case EMISSIVE:
    case DIFFUSE:
      *wi = gpu_sample_cosine_hemisphere(rng, pdf);
      return bsdf_f(s);
    default:
      *pdf = 0.f;
      return Vector3D(0.f);
    }
  }

  // See bsdf.cpp make_coord_space
  __device__ inline void gpu_make_coord_space(Matrix3x3 &o2w, const Vector3D n)
  {
    Vector3D z = Vector3D(n.x, n.y, n.z);
    Vector3D h = z;
    if (fabsf(h.x) <= fabsf(h.y) && fabsf(h.x) <= fabsf(h.z))
      h.x = 1.0;
    else if (fabsf(h.y) <= fabsf(h.x) && fabsf(h.y) <= fabsf(h.z))
      h.y = 1.0;
    else
      h.z = 1.0;

    z.normalize();
    Vector3D y = cross(h, z);
    y.normalize();
    Vector3D x = cross(z, y);
    x.normalize();

    o2w[0] = x;
    o2w[1] = y;
    o2w[2] = z;
  }
  // Returns luminance at this point in the scene
  template <class Tracer>
  __device__ inline Vector3D bounce(const GPUSceneView &scene, const Tracer &tracer,
                                    curandStatePhilox4_32_10_t *rng,
                                    GPURay r, GPUIntersect hit, Vector3D fr)
  {
    // hit is garaunteed to be properly filled; fr is the BSDF value there
    Vector3D L_out(0.f);
    // One bounce
    const Vector3D hit_p = r.o + r.d * hit.t;
    for (int j = 0; j < scene.num_lights; j++)
    {
      const GPULight light = scene.lights[j];
      if (light.type == GPU_LIGHT_UNKNOWN)
        continue;
      Vector3D out, wi;
      float dist, pdf;
      int n = scene.ns_area_light;
      if (light.type == GPU_LIGHT_POINT || light.type == GPU_LIGHT_DIRECTIONAL ||
          light.type == GPU_LIGHT_SPOT)
        n = 1;
      for (int i = 0; i < n; i++)
      {
        Vector3D L = sample_L(light, rng, hit_p, &wi, &dist, &pdf);
        // light is behind the surface (geometric check stops light leaking
        // through thin double-sided walls; shading check for the cosine)
        float theta = dot(hit.n, wi);
        if (theta <= 0.f || dot(hit.ng, wi) <= 0.f)
          continue;
        // Offset along the geometric normal, on the side the ray came from
        GPURay i2l = make_gpu_ray(hit_p + EPS_F2 * hit.ng, wi, 0.f, dist - EPS_F2);
        // Nothign blocking th elight
        if (!tracer.any(i2l))
          out += fr * L * theta / pdf;
      }
      L_out += out / n;
    }
    return L_out;
  }

  // One camera sample for pixel (x, y), traced through up to max_ray_depth
  // bounces. This is the old render_kernel body, minus the thread-index and
  // RNG-state bookkeeping, which __raygen__render does.
  //
  // first_albedo / first_normal (optional) receive the denoiser's guide values:
  // the albedo and world-space shading normal of the surface the camera ray
  // hits first, or 0 if it hits nothing. They tell the denoiser where edges
  // and texture detail are, so it doesn't blur them away with the noise.
  // first_pos (optional) receives the world-space first hit point, or a point
  // far along the camera ray on a miss (for the live denoiser's motion vectors).
  template <class Tracer>
  __device__ inline Vector3D trace_pixel(const GPUSceneView &scene, const Tracer &tracer,
                                         const GPUCamera &cam, int x, int y, int w, int h,
                                         curandStatePhilox4_32_10_t *rng,
                                         Vector3D *first_albedo = nullptr,
                                         Vector3D *first_normal = nullptr,
                                         Vector3D *first_pos = nullptr)
  {
    float xOfst = curand_uniform(rng);
    float yOfst = curand_uniform(rng);
    GPURay r = camera_ray(cam, (x + xOfst) / w, (y + yOfst) / h);
    int depth = scene.max_ray_depth;
    Vector3D L_out = Vector3D(0.f);
    GPUIntersect hit;
    Vector3D fr = Vector3D(1.f);
    if (first_albedo) *first_albedo = Vector3D(0.f);
    if (first_normal) *first_normal = Vector3D(0.f);
    if (first_pos) *first_pos = r.o + r.d * 1e6f; // "at infinity" until something is hit

    while (depth > 0)
    {
      if (!tracer.closest(r, hit))
      {
        // Escaped the scene: constant sky (-K). Only found by BSDF sampling
        // (no light sampling for it), so nothing is counted twice.
        if (!scene.debug_albedo)
          L_out += fr * scene.sky;
        break;
      }

      const GPUShade shade = shade_hit(scene, hit);
      if (depth == scene.max_ray_depth)
      {
        // Denoiser guides. Lights have no albedo, so use their color clamped
        // to [0, 1] instead (what NVIDIA recommends for emitters).
        if (first_albedo)
          *first_albedo = shade.emitter_only
                              ? Vector3D(fminf(shade.emission.x, 1.f), fminf(shade.emission.y, 1.f),
                                         fminf(shade.emission.z, 1.f))
                              : shade.albedo;
        if (first_normal)
          *first_normal = hit.n;
        if (first_pos)
          *first_pos = r.o + r.d * hit.t;
      }
      if (scene.debug_albedo)
      {
        L_out = shade.albedo; // texture debugging: base color, no lighting
        break;
      }
      if (depth == scene.max_ray_depth)
        L_out += shade.emission;      // seen directly (fr == 1 here)
      else if (shade.emit_indirect)
        L_out += fr * shade.emission; // reached by a bounce: lights the scene
      if (shade.emitter_only)
        break;

      // Russian Roulette

      if (depth < scene.max_ray_depth - 1)
      {
        if (gpu_coin_flip(rng, 0.35f))
          break;
        fr = fr / 0.65f;
      }

      // Light at hit point, initial hit has fr of 1
      L_out += fr * bounce(scene, tracer, rng, r, hit, bsdf_f(shade));

      // Change of Basis stuff
      Matrix3x3 o2w;
      gpu_make_coord_space(o2w, hit.n);

      Vector3D hit_p = r.o + r.d * hit.t;

      // Setup for next iter
      Vector3D wi;
      float pdf;
      Vector3D nextf = bsdf_sample_f(shade, rng, &wi, &pdf);
      Vector3D wiw = o2w * wi;
      float theta = dot(hit.n, wiw);
      // pdf == 0 happens when curand_uniform returns exactly 1.0 (grazing
      // sample); 0 / 0 would put a NaN (black pixel) in the accumulator.
      // A direction below the actual surface would go through it.
      if (pdf <= 0.f || dot(hit.ng, wiw) <= 0.f)
        break;
      fr = fr *nextf *theta / pdf;
      r = make_gpu_ray(hit_p + EPS_F2 * hit.ng, wiw, 0.f, INF_F);
      depth--;
    }
    return L_out;
  }

} // namespace CGL

#endif // CGL_GPU_PATHTRACE_CUH
