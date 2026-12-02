#ifndef CGL_GPU_INTERSECT_CUH
#define CGL_GPU_INTERSECT_CUH

#include "gpu_scene.h"

namespace CGL
{

  // Device-friendly ray. (CGL::Ray's constructors aren't __device__, and the
  // ray needs nothing more than this.)
  struct GPURay
  {
    Vector3D o, d;
    float min_t, max_t;
  };

  // Replaces CGL::Intersection, which holds Primitive*/BSDF* host pointers.
  struct GPUIntersect
  {
    float t;
    Vector3D n;  // shading normal, flipped to the side the ray came from
    Vector3D ng; // geometric normal, same side as n
    float u, v;  // interpolated texture coordinates (0 if the mesh has none)
    int prim_id; // index into scene.primitives (-1 = miss)
    int bsdf_id; // copied from the primitive
    bool front;  // ray hit the outside (n pointed against it before flipping):
                 // entering the object. Glass uses it to pick the IOR ratio.
    bool flipped; // n was negated to face the ray (normal maps undo this)
    // Triangle position derivatives with respect to the texture coordinates
    // (0 for spheres and meshes without usable UVs). Normal maps build their
    // tangent frame from these.
    Vector3D dpdu, dpdv;
  };

  __device__ inline GPURay make_gpu_ray(Vector3D o, Vector3D d,
                                        float min_t = 0.f, float max_t = INFINITY)
  {
    GPURay r;
    r.o = o;
    r.d = d;
    r.min_t = min_t;
    r.max_t = max_t;
    return r;
  }

  // UNREVIEWED CLAUDE CODE: intersect_triangle / intersect_sphere /
  // intersect_bbox and the BVH traversal (intersect_scene,
  // has_intersection_scene) were removed. OptiX finds hits now; see
  // OptixTracer in optix_programs.cu.

} // namespace CGL

#endif // CGL_GPU_INTERSECT_CUH
