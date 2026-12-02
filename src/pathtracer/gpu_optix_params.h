#ifndef CGL_GPU_OPTIX_PARAMS_H
#define CGL_GPU_OPTIX_PARAMS_H

/* UNREVIEWED CLAUDE CODE */
// Launch parameters shared by the OptiX host code (gpu_optix.cu) and the
// OptiX device programs (optix_programs.cu). This plays the role of CUDA
// kernel arguments: the host copies one of these to the GPU before each
// optixLaunch, and the device programs read it as `params`.

#include "gpu_scene.h"

#include <optix_types.h>

struct curandStatePhilox4_32_10; // see gpu_render.h

namespace CGL {

struct OptixLaunchParams {
  GPUSceneView scene;                // primitives, BSDFs, lights, settings
  GPUCamera cam;
  Vector3D *accum;                   // GPURenderBuffers::d_out
  Vector3D *s12;                     // GPURenderBuffers::s12 (adaptive sampling)
  bool *converge;                    // GPURenderBuffers::converge
  Vector3D *albedo_accum;            // GPURenderBuffers::albedo (denoiser guide)
  Vector3D *normal_accum;            // GPURenderBuffers::normal (denoiser guide)
  Vector3D *first_pos;               // GPURenderBuffers::first_pos (motion vectors)
  curandStatePhilox4_32_10 *states;  // GPURenderBuffers::states
  int w, h;
  OptixTraversableHandle handle;     // OptiX's BVH over scene.primitives (the IAS)
  // OptiX numbers triangles and spheres separately (each from 0, in their own
  // GAS). These map those numbers back to indices into scene.primitives.
  const int *triangle_prim_ids;
  const int *sphere_prim_ids;
};

} // namespace CGL
/* END UNREVIEWED CLAUDE CODE */

#endif // CGL_GPU_OPTIX_PARAMS_H
