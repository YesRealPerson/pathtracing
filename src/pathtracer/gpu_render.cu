#include "gpu_render.h"
#include "CGL/vector3D.h"

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <curand.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

// From CUDA docs
#define CUDA_CALL(x)                                  \
  do                                                  \
  {                                                   \
    if ((x) != cudaSuccess)                           \
    {                                                 \
      printf("Error at %s:%d\n", __FILE__, __LINE__); \
      exit(1);                                        \
    }                                                 \
  } while (0)
namespace CGL
{

  /* UNREVIEWED CLAUDE CODE */
  // The CUDA render kernel (render_kernel / render()) was removed: rendering
  // is done by OptiX now (optix_render in gpu_optix.cu, which runs
  // trace_pixel from gpu_pathtrace.cuh). This file just manages the buffers
  // OptiX renders into: the accumulator and the per-pixel RNG states.
  /* END UNREVIEWED CLAUDE CODE */

  // Setup randoms per pixel
  __global__ void curand_setup(curandStatePhilox4_32_10_t *states, int w, int h)
  {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
      return;
    int id = y * w + x;
    // seed, subsequence(?), offset, state
    curand_init(184, id, 0, &states[id]);
  }

  // 16x16 block of 256 threads
  // Each "warp" is 32 threads, so blocks should be a multiple of 32
  // GPUs cap resident threads, 4080 super caps at 1536
  // largest same size block would be 16x16
  static const dim3 kBlock(16, 16);

  // Number of blocks needed to cover the entire image
  static inline dim3 grid_for(int w, int h)
  {
    return dim3((w + kBlock.x - 1) / kBlock.x, (h + kBlock.y - 1) / kBlock.y);
  }

  void render_free(GPURenderBuffers &buf)
  {
    if (buf.states)
      CUDA_CALL(cudaFree(buf.states));
    if (buf.d_out)
      CUDA_CALL(cudaFree(buf.d_out));
    if (buf.s12)
      CUDA_CALL(cudaFree(buf.s12));
    if (buf.converge)
      CUDA_CALL(cudaFree(buf.converge));
    if (buf.albedo)
      CUDA_CALL(cudaFree(buf.albedo));
    if (buf.normal)
      CUDA_CALL(cudaFree(buf.normal));
    buf.states = nullptr;
    buf.d_out = nullptr;
    buf.s12 = nullptr;
    buf.converge = nullptr;
    buf.albedo = nullptr;
    buf.normal = nullptr;
    buf.w = buf.h = 0;
  }

  void render_init(GPURenderBuffers &buf, int w, int h)
  {
    if (w <= 0 || h <= 0)
      return;
    // Already set up at this size: keep the RNG streams going, just reset
    // the accumulator for a fresh render
    size_t pixels = (size_t)w * h;
    if (buf.states && buf.d_out && buf.w == w && buf.h == h)
    {
      CUDA_CALL(cudaMemset(buf.d_out, 0, pixels * sizeof(Vector3D)));
      CUDA_CALL(cudaMemset(buf.s12, 0, pixels * sizeof(Vector3D)));
      CUDA_CALL(cudaMemset(buf.converge, 0, pixels * sizeof(bool)));
      CUDA_CALL(cudaMemset(buf.albedo, 0, pixels * sizeof(Vector3D)));
      CUDA_CALL(cudaMemset(buf.normal, 0, pixels * sizeof(Vector3D)));
      return;
    }

    render_free(buf);
    CUDA_CALL(cudaMalloc(&buf.states, pixels * sizeof(curandStatePhilox4_32_10_t)));
    CUDA_CALL(cudaMalloc(&buf.d_out, pixels * sizeof(Vector3D)));
    CUDA_CALL(cudaMemset(buf.d_out, 0, pixels * sizeof(Vector3D)));
    CUDA_CALL(cudaMalloc(&buf.s12, pixels * sizeof(Vector3D)));
    CUDA_CALL(cudaMemset(buf.s12, 0, pixels * sizeof(Vector3D)));
    CUDA_CALL(cudaMalloc(&buf.converge, pixels * sizeof(bool)));
    CUDA_CALL(cudaMemset(buf.converge, 0, pixels * sizeof(bool)));
    CUDA_CALL(cudaMalloc(&buf.albedo, pixels * sizeof(Vector3D)));
    CUDA_CALL(cudaMemset(buf.albedo, 0, pixels * sizeof(Vector3D)));
    CUDA_CALL(cudaMalloc(&buf.normal, pixels * sizeof(Vector3D)));
    CUDA_CALL(cudaMemset(buf.normal, 0, pixels * sizeof(Vector3D)));
    buf.w = w;
    buf.h = h;

    curand_setup<<<grid_for(w, h), kBlock>>>(buf.states, w, h);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaDeviceSynchronize());
  }

  void render_readback(const GPURenderBuffers &buf, Vector3D *host_out)
  {
    if (!buf.d_out || !buf.s12)
      return;
    size_t pixels = (size_t)buf.w * buf.h;
    CUDA_CALL(cudaMemcpy(host_out, buf.d_out, pixels * sizeof(Vector3D),
                         cudaMemcpyDeviceToHost));
    // s12 lives on the device; copy it back to read per-pixel sample counts
    std::vector<Vector3D> s12(pixels);
    CUDA_CALL(cudaMemcpy(s12.data(), buf.s12, pixels * sizeof(Vector3D),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < pixels; i++)
    {
      float n = s12[i].z; // number of samples actually taken
      host_out[i] = n > 0.f ? host_out[i] * (1.f / n) : Vector3D(0.f);
    }
  }

} // namespace CGL
