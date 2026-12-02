/* UNREVIEWED CLAUDE CODE */
// OptiX device programs. This file is NOT compiled into the executable like
// the other .cu files: CMake compiles it to OptiX-IR (optix_programs.optixir),
// embeds those bytes into the program, and gpu_optix.cu hands them to OptiX at
// runtime, which compiles them for the GPU together with its own traversal code.
//
// Programs (OptiX finds them by these exact names):
//   __raygen__render       one launch index per pixel (like a CUDA kernel's
//                          one thread per pixel); runs trace_pixel
//   __closesthit__radiance runs once for the nearest hit (triangle or sphere);
//                          reports which primitive, t, and for triangles
//                          the barycentrics
//   __miss__radiance       ray hit nothing (payload keeps its "miss" value)
//   __miss__shadow         shadow ray hit nothing -> not occluded
//
// BVH traversal and the ray-triangle / ray-sphere tests happen inside
// optixTrace(), between these programs: triangles on the RT cores, spheres
// with OptiX's built-in sphere intersection program (see gpu_optix.cu).

#include <optix.h>

#include "gpu_pathtrace.cuh"
#include "gpu_optix_params.h"

// Filled by optixLaunch from the host's OptixLaunchParams. The name must match
// pipelineLaunchParamsVariableName in gpu_optix.cu.
// Declared as raw bytes because __constant__ variables can't have
// constructors, and Vector3D / Matrix3x3 have them. lp() reads it as the
// real struct.
extern "C" {
__constant__ __align__(16) unsigned char params[sizeof(CGL::OptixLaunchParams)];
}

namespace CGL
{
  __device__ inline const OptixLaunchParams &lp()
  {
    return *reinterpret_cast<const OptixLaunchParams *>(params);
  }

  static constexpr unsigned int MISS = 0xFFFFFFFFu;

  __device__ inline float3 to_float3(const Vector3D &v) { return make_float3(v.x, v.y, v.z); }

  // A ray with a NaN direction or an empty [min_t, max_t] range should just
  // miss. OptiX calls those invalid rays (undefined behavior), so filter them
  // out first.
  __device__ inline bool valid_ray(const GPURay &r)
  {
    return !isnan(r.d.x + r.d.y + r.d.z) && r.max_t >= r.min_t;
  }

  // Scene queries for trace_pixel (gpu_pathtrace.cuh), answered by OptiX.
  struct OptixTracer
  {
    // Closest hit. Payload registers carry the result back from
    // __closesthit__radiance: p0 = index into scene.primitives (MISS if
    // nothing hit), p1 = t, p2/p3 = barycentrics (triangles only). Floats
    // travel as their bit patterns.
    __device__ bool closest(GPURay r, GPUIntersect &hit) const
    {
      hit.prim_id = -1;
      hit.t = r.max_t;
      if (!valid_ray(r))
        return false;

      unsigned int p0 = MISS, p1 = 0, p2 = 0, p3 = 0;
      optixTrace(lp().handle, to_float3(r.o), to_float3(r.d),
                 r.min_t, r.max_t, 0.f /* rayTime */,
                 OptixVisibilityMask(255),
                 OPTIX_RAY_FLAG_NONE, // any-hit only runs on alpha-tested triangles
                 0 /* SBT offset */, 1 /* SBT stride */, 0 /* miss index: radiance */,
                 p0, p1, p2, p3);
      if (p0 == MISS)
        return false;

      int prim_id = (int)p0;
      const GPUPrimitive &p = lp().scene.primitives[prim_id];
      hit.t = __uint_as_float(p1);
      hit.u = hit.v = 0.f;
      hit.dpdu = hit.dpdv = Vector3D(0.f);
      if (p.type == GPU_PRIM_SPHERE)
      {
        // Sphere normal: from the center (p.a) out through the hit point,
        // same as Sphere::normal. It is also the geometric normal.
        Vector3D hit_p = r.o + hit.t * r.d;
        hit.n = (hit_p - p.a).unit();
        hit.ng = hit.n;
      }
      else
      {
        // Smooth normal: interpolate the vertex normals. OptiX's barycentrics
        // (b1, b2) weight vertices b and c; vertex a gets 1 - b1 - b2.
        float b1 = __uint_as_float(p2);
        float b2 = __uint_as_float(p3);
        float alpha = 1.f - b1 - b2;

        Vector3D ng = cross(p.b - p.a, p.c - p.a);
        float ng_len = ng.norm();
        hit.ng = ng_len > 0.f ? ng / ng_len : Vector3D(0.f, 1.f, 0.f);

        Vector3D n = alpha * p.na + b1 * p.nb + b2 * p.nc;
        float n_len = n.norm();
        hit.n = n_len > 0.f ? n / n_len : hit.ng;

        hit.u = alpha * p.ta.u + b1 * p.tb.u + b2 * p.tc.u;
        hit.v = alpha * p.ta.v + b1 * p.tb.v + b2 * p.tc.v;

        // dP/du, dP/dv for normal maps (per triangle, from its UVs)
        const Vector3D e1 = p.b - p.a, e2 = p.c - p.a;
        const float du1 = p.tb.u - p.ta.u, dv1 = p.tb.v - p.ta.v;
        const float du2 = p.tc.u - p.ta.u, dv2 = p.tc.v - p.ta.v;
        const float det = du1 * dv2 - du2 * dv1;
        if (fabsf(det) > 1e-12f)
        {
          const float inv = 1.f / det;
          hit.dpdu = (e1 * dv2 - e2 * dv1) * inv;
          hit.dpdv = (e2 * du1 - e1 * du2) * inv;
        }
      }
      // Entering or leaving: judged by the shading normal, which points out of
      // closed meshes (vertex normals) and out of spheres, before any flip
      hit.front = dot(hit.n, r.d) < 0.f;
      // Flip both normals to face the incoming ray, so double-sided surfaces
      // (all glTF exports from Blender) shade correctly from either side.
      if (dot(hit.ng, r.d) > 0.f)
        hit.ng = -hit.ng;
      hit.flipped = dot(hit.n, hit.ng) < 0.f;
      if (hit.flipped)
        hit.n = -hit.n;
      hit.prim_id = prim_id;
      hit.bsdf_id = p.bsdf_id;
      return true;
    }

    // Any hit (shadow rays). Assume occluded; __miss__shadow clears it.
    // TERMINATE_ON_FIRST_HIT stops at the first triangle found, and
    // DISABLE_CLOSESTHIT skips the closest-hit program since we only need yes/no.
    // Hits that __anyhit__alpha ignores (transparent texels) don't count as
    // the first hit, so light passes through cut-outs.
    __device__ bool any(GPURay r) const
    {
      if (!valid_ray(r))
        return false;

      unsigned int occluded = 1;
      optixTrace(lp().handle, to_float3(r.o), to_float3(r.d),
                 r.min_t, r.max_t, 0.f,
                 OptixVisibilityMask(255),
                 OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
                 0, 1, 1 /* miss index: shadow */,
                 occluded);
      return occluded != 0;
    }
  };

} // namespace CGL

using namespace CGL;

extern "C" __global__ void __raygen__render()
{
  // optixLaunch is exactly w x h, so every index is a valid pixel (no bounds
  // check needed, unlike a CUDA grid rounded up to whole blocks)
  const uint3 idx = optixGetLaunchIndex();
  int x = (int)idx.x, y = (int)idx.y;
  int id = y * lp().w + x;
  if (lp().converge[id])
    return;

  curandStatePhilox4_32_10_t rng = lp().states[id];
  Vector3D albedo, normal, pos;
  Vector3D L_out = trace_pixel(lp().scene, OptixTracer{}, lp().cam,
                               x, y, lp().w, lp().h, &rng, &albedo, &normal, &pos);
  // Firefly clamp (live mode): rare, very bright samples (a lucky bounce
  // into a light, Russian roulette's 1/p boosts) would otherwise sit in
  // the average for many frames and get smeared into blobs by the denoiser
  if (lp().scene.clamp_max > 0.f)
  {
    float lum = L_out.illum();
    if (lum > lp().scene.clamp_max)
      L_out = L_out * (lp().scene.clamp_max / lum);
  }
  lp().accum[id] += L_out;
  // Denoiser guides: summed per sample like accum, averaged in optix_denoise
  lp().albedo_accum[id] += albedo;
  lp().normal_accum[id] += normal;
  lp().first_pos[id] = pos; // latest sample only (motion vectors)

  // Adaptive sampling: track (s1, s2, # samples) and stop the pixel once the
  // 95% confidence interval is within maxTolerance.
  //
  // The statistics use the sample's brightness *as displayed*: exposure, then
  // a soft tone curve x / (1 + x). On raw radiance, rare very bright samples
  // (a bounce that finds an emitter, Russian roulette's 1/p boosts) are
  // 100-1000x the mean and make the variance so large that pixels almost
  // never pass (Rapture: none at 1024 spp). Tone-mapped, a firefly counts as
  // ~1, so the test tracks noise you can actually see. Only the statistics
  // change; the accumulated color and sample counts are untouched.
  Vector3D sigma = lp().s12[id]; // (s1, s2, # of itrs)
  float shown = fmaxf(L_out.illum(), 0.f) * lp().scene.adapt_exposure;
  float lum = shown / (1.f + shown);
  sigma += Vector3D(lum, lum * lum, 1);
  float n = sigma.z;
  if (((int)n) % lp().scene.samples_per_batch == 0 && n > 1)
  {
    float s1 = sigma.x;
    float s2 = sigma.y;
    float s = (s2 - s1 * s1 / n) / (n - 1);
    s = fmaxf(s, 0.f);
    s = sqrtf(s);
    float mu = s1 / n;
    float I = 1.96f * (s / sqrt(n));
    // Two tests, both against the same allowed error: relative, but never
    // less than tol * 0.05 absolute (5% of a near-black pixel is far below
    // what the display can show).
    //  1. 95% confidence interval of the samples seen so far.
    //  2. Light not seen yet ("rule of three"): if a kind of sample hasn't
    //     come up in n tries, the 95% upper bound on its chance is 3/n. The
    //     tone-mapped lum is below 1, so such samples could still add up to
    //     3/n to the mean. The CI can't see them: a pixel lit only by rare
    //     paths (one nearby light among hundreds, a caustic) has tiny
    //     variance until the first one lands, and used to stop near black
    //     after 32 samples (Dominion: 237 lit pixels left black).
    //     All-zero pixels are the mu = 0 case of the same test.
    //     Skipped while every camera ray has missed the scene (first-hit
    //     normal sum still 0): those samples are just the constant sky, so
    //     there is nothing rare to wait for.
    const float allowed = lp().scene.maxTolerance * fmaxf(mu, 0.05f);
    const Vector3D nsum = lp().normal_accum[id];
    const bool all_missed = nsum.x == 0.f && nsum.y == 0.f && nsum.z == 0.f;
    bool done = I <= allowed && (all_missed || 3.f / n <= allowed);
    if (done)
    {
      lp().converge[id] = true;
    }
  }
  lp().s12[id] = sigma;
  lp().states[id] = rng;
}

// Alpha-tested triangles only (HIT_TRIANGLES_ALPHA in gpu_optix.cu). Runs for
// every candidate hit during traversal, for both closest-hit and shadow rays;
// optixIgnoreIntersection() makes OptiX act as if the triangle wasn't there
// at this point and keep looking.
extern "C" __global__ void __anyhit__alpha()
{
  const int prim_id = lp().triangle_prim_ids[optixGetPrimitiveIndex()];
  const GPUPrimitive &p = lp().scene.primitives[prim_id];
  const float2 b = optixGetTriangleBarycentrics();
  const float3 o = optixGetWorldRayOrigin();
  const float3 d = optixGetWorldRayDirection();
  if (alpha_skips_hit(lp().scene, p, prim_id, Vector3D(o.x, o.y, o.z),
                      Vector3D(d.x, d.y, d.z), b.x, b.y))
    optixIgnoreIntersection();
}

// Used by all hit groups (triangles and spheres)
extern "C" __global__ void __closesthit__radiance()
{
  // optixGetPrimitiveIndex() counts within this GAS only; map it back to
  // scene.primitives with the table for this geometry type
  unsigned int idx = optixGetPrimitiveIndex();
  if (optixGetPrimitiveType() == OPTIX_PRIMITIVE_TYPE_SPHERE)
  {
    optixSetPayload_0((unsigned int)lp().sphere_prim_ids[idx]);
  }
  else
  {
    const float2 b = optixGetTriangleBarycentrics();
    optixSetPayload_0((unsigned int)lp().triangle_prim_ids[idx]);
    optixSetPayload_2(__float_as_uint(b.x));
    optixSetPayload_3(__float_as_uint(b.y));
  }
  optixSetPayload_1(__float_as_uint(optixGetRayTmax())); // t of this hit
}

extern "C" __global__ void __miss__radiance()
{
  // Nothing to do: payload 0 is still MISS
}

extern "C" __global__ void __miss__shadow()
{
  optixSetPayload_0(0); // not occluded
}
/* END UNREVIEWED CLAUDE CODE */
