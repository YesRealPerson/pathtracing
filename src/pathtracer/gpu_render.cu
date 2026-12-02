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
    if (buf.first_pos)
      CUDA_CALL(cudaFree(buf.first_pos));
    buf.first_pos = nullptr;
    if (buf.rgba)
      CUDA_CALL(cudaFree(buf.rgba));
    buf.rgba = nullptr;
    if (buf.display_rgba)
      CUDA_CALL(cudaFree(buf.display_rgba));
    buf.display_rgba = nullptr;
    buf.display_px = 0;
    buf.w = buf.h = 0;
  }

  void render_init(GPURenderBuffers &buf, int w, int h, bool reseed)
  {
    if (w <= 0 || h <= 0)
      return;
    // Already set up at this size: keep the RNG streams going (or restart
    // them, if asked), just reset the accumulator for a fresh render
    size_t pixels = (size_t)w * h;
    if (buf.states && buf.d_out && buf.w == w && buf.h == h)
    {
      if (reseed)
      {
        curand_setup<<<grid_for(w, h), kBlock>>>(buf.states, w, h);
        CUDA_CALL(cudaGetLastError());
      }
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
    CUDA_CALL(cudaMalloc(&buf.first_pos, pixels * sizeof(Vector3D)));
    CUDA_CALL(cudaMemset(buf.first_pos, 0, pixels * sizeof(Vector3D)));
    CUDA_CALL(cudaMalloc(&buf.rgba, pixels * sizeof(unsigned int)));
    buf.w = w;
    buf.h = h;

    curand_setup<<<grid_for(w, h), kBlock>>>(buf.states, w, h);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaDeviceSynchronize());
  }

  void render_sample_counts(const GPURenderBuffers &buf, int *host_out)
  {
    if (!buf.s12)
      return;
    size_t pixels = (size_t)buf.w * buf.h;
    std::vector<Vector3D> s12(pixels);
    CUDA_CALL(cudaMemcpy(s12.data(), buf.s12, pixels * sizeof(Vector3D),
                         cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < pixels; i++)
      host_out[i] = (int)(s12[i].z + 0.5f); // s12.z = samples this pixel took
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

  // ---------------------------------------------------------------------------
  // GPU tone mapping. Every step mirrors HDRImageBuffer::toColor and
  // ImageBuffer::update_pixel (util/image.h), so the GPU and CPU paths give
  // the same image; keep them in sync if one changes.
  // ---------------------------------------------------------------------------

  // Narkowicz's fit of the ACES filmic curve (maps [0, inf) to [0, 1))
  __device__ inline float aces(float v)
  {
    v = fmaxf(v, 0.f);
    return (v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f);
  }

  // Gamma-encode one channel and clamp to [0, 1], with the same comparisons
  // as std::max(0, std::min(x, 1)) so NaN ends up the same as on the CPU
  __device__ inline float encode(float v)
  {
    float g = powf(v, 1.f / 2.2f);
    g = (1.f < g) ? 1.f : g;  // std::min(g, 1)
    return (0.f < g) ? g : 0.f; // std::max(0, g)
  }

  // One thread per output pixel i of a w x h image. The source pixel is at
  // the same (x, y) in an image whose rows are src_w pixels long (src_w = w
  // unless tone mapping part of a bigger image).
  __global__ void tonemap_kernel(const Vector3D *accum, const Vector3D *s12,
                                 const Vector3D *linear, int src_w, int w, GPUToneMap tm,
                                 unsigned int *rgba, int pixels)
  {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels)
      return;
    int src = (i / w) * src_w + i % w;

    // Pixel value: already averaged, or the sum / this pixel's sample count
    Vector3D s;
    if (linear)
      s = linear[src];
    else
    {
      float n = s12[src].z;
      s = n > 0.f ? accum[src] * (1.f / n) : Vector3D(0.f);
    }

    // Exposure: sqrt(2^level) with level = 1, times the -x multiplier
    const float exposure = sqrtf(2.f) * tm.scale;
    float lr = s.x * exposure, lg = s.y * exposure, lb = s.z * exposure;

    if (tm.white > 0.f)
    {
      // Highlight compression (extended Reinhard on luminance), RGB scaled
      // by the same factor so hue is kept
      float Y = 0.2126f * lr + 0.7152f * lg + 0.0722f * lb;
      if (Y > 0.f)
      {
        float k = (1.f + Y / (tm.white * tm.white)) / (1.f + Y);
        lr *= k; lg *= k; lb *= k;
      }
    }
    if (tm.filmic)
    {
      lr = aces(lr); lg = aces(lg); lb = aces(lb);
    }

    // Pack like ImageBuffer::update_pixel: 0xAABBGGRR, truncating * 255
    unsigned int r = (unsigned int)(fminf(fmaxf(encode(lr), 0.f), 1.f) * 255);
    unsigned int g = (unsigned int)(fminf(fmaxf(encode(lg), 0.f), 1.f) * 255);
    unsigned int b = (unsigned int)(fminf(fmaxf(encode(lb), 0.f), 1.f) * 255);
    rgba[i] = 0xFF000000u | (b << 16) | (g << 8) | r;
  }

  void render_tonemap(GPURenderBuffers &buf, const Vector3D *linear,
                      const GPUToneMap &tm, unsigned int *host_out)
  {
    if (!buf.d_out || !buf.s12 || !buf.rgba)
      return;
    int pixels = buf.w * buf.h;
    tonemap_kernel<<<(pixels + 255) / 256, 256>>>(buf.d_out, buf.s12, linear, buf.w, buf.w,
                                                  tm, buf.rgba, pixels);
    CUDA_CALL(cudaGetLastError());
    // Only the finished 8-bit image crosses to the CPU (4 bytes per pixel,
    // instead of 2 x 12 bytes for the accumulator + sample counts)
    CUDA_CALL(cudaMemcpy(host_out, buf.rgba, (size_t)pixels * sizeof(unsigned int),
                         cudaMemcpyDeviceToHost));
  }

  void render_tonemap_image(GPURenderBuffers &buf, const Vector3D *linear, int src_w,
                            int w, int h, const GPUToneMap &tm, unsigned int *host_out)
  {
    if (!linear || w <= 0 || h <= 0)
      return;
    size_t pixels = (size_t)w * h;
    if (buf.display_px < pixels)
    {
      if (buf.display_rgba)
        CUDA_CALL(cudaFree(buf.display_rgba));
      CUDA_CALL(cudaMalloc(&buf.display_rgba, pixels * sizeof(unsigned int)));
      buf.display_px = pixels;
    }
    tonemap_kernel<<<(unsigned)((pixels + 255) / 256), 256>>>(nullptr, nullptr, linear, src_w,
                                                              w, tm, buf.display_rgba,
                                                              (int)pixels);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaMemcpy(host_out, buf.display_rgba, pixels * sizeof(unsigned int),
                         cudaMemcpyDeviceToHost));
  }

  void copy_image_to_host(const Vector3D *dev, int src_w, int w, int h, Vector3D *host_out)
  {
    if (!dev || w <= 0 || h <= 0)
      return;
    // 2D copy: each of the h rows is w pixels, read from rows src_w apart
    CUDA_CALL(cudaMemcpy2D(host_out, (size_t)w * sizeof(Vector3D), dev,
                           (size_t)src_w * sizeof(Vector3D), (size_t)w * sizeof(Vector3D), h,
                           cudaMemcpyDeviceToHost));
  }

} // namespace CGL
