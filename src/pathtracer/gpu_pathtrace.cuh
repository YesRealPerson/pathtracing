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
    {
      Vector3D d = L.position - p;
      *distToLight = d.norm();
      *wi = d / *distToLight;
      *pdf = 1.f;
      return L.radiance;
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
  // Note function signature needs to change if we add other materials
  // For sample_f too
  __device__ inline Vector3D bsdf_f(GPUBSDF bsdf)
  {
    switch (bsdf.type)
    {
    case EMISSIVE:
      return Vector3D(0.f);
    case DIFFUSE:
      return bsdf.reflectance / PI_F;
    default:
      return Vector3D(0.f);
    }
  }

  __device__ inline Vector3D bsdf_sample_f(GPUBSDF bsdf, curandStatePhilox4_32_10_t *rng,
                                           Vector3D *wi, float *pdf)
  {
    Vector3D f = bsdf_f(bsdf);
    switch (bsdf.type)
    {
    case EMISSIVE:
    case DIFFUSE:
      *wi = gpu_sample_cosine_hemisphere(rng, pdf);
      return bsdf_f(bsdf);
    default:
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
                                    GPURay r, GPUIntersect hit)
  {
    // hit is garaunteed to be properly filled
    Vector3D L_out(0.f);
    // One bounce
    const Vector3D hit_p = r.o + r.d * hit.t;
    Vector3D fr = bsdf_f(scene.bsdfs[hit.bsdf_id]);
    for (int j = 0; j < scene.num_lights; j++)
    {
      const GPULight light = scene.lights[j];
      if (light.type == GPU_LIGHT_UNKNOWN)
        continue;
      Vector3D out, wi;
      float dist, pdf;
      int n = scene.ns_area_light;
      if (light.type == GPU_LIGHT_POINT || light.type == GPU_LIGHT_DIRECTIONAL)
        n = 1;
      for (int i = 0; i < n; i++)
      {
        Vector3D L = sample_L(light, rng, hit_p, &wi, &dist, &pdf);
        GPURay i2l = make_gpu_ray(hit_p + EPS_F2 * hit.n, wi, 0.f, dist - EPS_F2); // origin at hit point, random direction
        // Nothign blocking th elight
        if (!tracer.any(i2l))
        {
          // both need to be in object coords
          float theta = dot(hit.n, wi);
          if (theta < 0)
            continue; // light is behind the surface
          out += fr * L * theta / pdf;
        }
      }
      L_out += out / n;
    }
    return L_out;
  }

  // One camera sample for pixel (x, y), traced through up to max_ray_depth
  // bounces. This is the old render_kernel body, minus the thread-index and
  // RNG-state bookkeeping, which __raygen__render does.
  template <class Tracer>
  __device__ inline Vector3D trace_pixel(const GPUSceneView &scene, const Tracer &tracer,
                                         const GPUCamera &cam, int x, int y, int w, int h,
                                         curandStatePhilox4_32_10_t *rng)
  {
    float xOfst = curand_uniform(rng);
    float yOfst = curand_uniform(rng);
    GPURay r = camera_ray(cam, (x + xOfst) / w, (y + yOfst) / h);
    int depth = scene.max_ray_depth;
    Vector3D L_out = Vector3D(0.f);
    GPUIntersect hit;
    Vector3D fr = Vector3D(1.f);

    while (depth > 0)
    {
      if (!tracer.closest(r, hit))
        break;

      if (depth == scene.max_ray_depth)
        L_out += scene.bsdfs[hit.bsdf_id].radiance;
      if (scene.bsdfs[hit.bsdf_id].type == EMISSIVE)
        break;

      // Russian Roulette

      if (depth < scene.max_ray_depth - 1)
      {
        if (gpu_coin_flip(rng, 0.35f))
          break;
        fr = fr / 0.65f;
      }

      // Light at hit point, initial hit has fr of 1
      L_out += fr * bounce(scene, tracer, rng, r, hit);

      // Change of Basis stuff
      Matrix3x3 o2w;
      gpu_make_coord_space(o2w, hit.n);
      Matrix3x3 w2o = o2w.T();

      Vector3D hit_p = r.o + r.d * hit.t;
      Vector3D w_out = w2o * (-r.d);

      // Setup for next iter
      Vector3D wi;
      float pdf;
      Vector3D nextf = bsdf_sample_f(scene.bsdfs[hit.bsdf_id], rng, &wi, &pdf);
      Vector3D wiw = o2w * wi;
      float theta = dot(hit.n, wiw);
      fr = fr *nextf *theta / pdf;
      r = make_gpu_ray(hit_p + EPS_F2 * wiw, wiw, 0.f, INF_F);
      depth--;
    }
    return L_out;
  }

} // namespace CGL

#endif // CGL_GPU_PATHTRACE_CUH
