#ifndef CGL_GPU_OPTIX_H
#define CGL_GPU_OPTIX_H

// The path tracing code is in gpu_pathtrace.cuh; OptiX finds the ray hits:
// it builds the BVH and traverses it on the RT cores.

#include "gpu_scene.h"
#include "gpu_render.h"

namespace CGL {

// Opaque: OptiX context, compiled programs, pipeline, and the scene's
// acceleration structure. Defined in gpu_optix.cu.
struct GPUOptixState;

// Creates the OptiX context and compiles the pipeline. One-time cost.
GPUOptixState *optix_create();
void optix_destroy(GPUOptixState *state);

// Builds OptiX's acceleration structure (its BVH) over the scene's triangles.
// Call after every GPUScene::upload.
void optix_build_accel(GPUOptixState *state, const GPUSceneView &scene);

// Traces one sample per pixel and adds it into buf.d_out. Blocks until done.
// buf must be set up by render_init.
void optix_render(GPUOptixState *state, const GPUSceneView &scene,
                  const GPUCamera cam, GPURenderBuffers &buf);

// Runs the OptiX AI denoiser on what buf has accumulated so far, guided by
// the first-hit albedo and normal, and writes w*h averaged, denoised pixels
// to host_out. A drop-in replacement for render_readback.
void optix_denoise(GPUOptixState *state, const GPURenderBuffers &buf, Vector3D *host_out);

// Same, but leaves the result on the GPU and returns it (a w*h device image,
// valid until the next denoise call), e.g. to pass to render_tonemap.
// Returns nullptr if buf isn't set up.
const Vector3D *optix_denoise_device(GPUOptixState *state, const GPURenderBuffers &buf);

// Temporally stable version for live mode: also uses the previous call's
// output, warped by motion vectors computed from the camera change (cam is
// this frame's camera), so the result doesn't boil while the camera moves.
// reset = true starts a new sequence (no history), e.g. after toggling the
// denoiser on or entering live mode. Returns a device image of the render
// size (buf.w x buf.h), valid until the call after next.
//
// upscale = true also upscales 2x (OptiX's TEMPORAL_UPSCALE2X model, the same
// idea as DLSS Super Resolution): the result is (2 buf.w) x (2 buf.h), so the
// render can be done at half the display size in each direction (1/4 of the
// rays). Each model keeps its own history.
const Vector3D *optix_denoise_temporal(GPUOptixState *state, const GPURenderBuffers &buf,
                                       const GPUCamera &cam, bool reset, bool upscale = false);

} // namespace CGL

#endif // CGL_GPU_OPTIX_H
