#ifndef CGL_GPU_RENDER_H
#define CGL_GPU_RENDER_H

// Host-callable entry points for GPU rendering. Safe to include from .cpp.

#include "gpu_scene.h"

// Forward declaration so .cpp files don't need curand_kernel.h
// (curandStatePhilox4_32_10_t is a typedef of this struct).
struct curandStatePhilox4_32_10;

namespace CGL {

// Device buffers that persist across optix_render() calls.
struct GPURenderBuffers {
  curandStatePhilox4_32_10 *states = nullptr; // one RNG state per pixel
  Vector3D *d_out = nullptr;                  // device frame buffer
  Vector3D *s12 = nullptr;                    // per pixel (s1, s2, # samples)
  bool *converge = nullptr;                   // per pixel: adaptive sampling done
  // Denoiser guides, summed like d_out (one value per sample): the albedo and
  // the shading normal of the surface each camera ray hit first
  Vector3D *albedo = nullptr;
  Vector3D *normal = nullptr;
  // World-space point the latest camera ray hit first (far along the ray on a
  // miss). Overwritten, not summed. Live mode reprojects it into the previous
  // frame's camera to get motion vectors for the temporal denoiser.
  Vector3D *first_pos = nullptr;
  // Display image written by render_tonemap: one packed 8-bit RGBA pixel per
  // entry, same layout as ImageBuffer::data
  unsigned int *rgba = nullptr;
  // Display image for render_tonemap_image, when the display size differs
  // from the render size (live mode's 2x upscaling). Grown on demand.
  unsigned int *display_rgba = nullptr;
  size_t display_px = 0;
  int w = 0, h = 0;
};

// Display settings for render_tonemap; same meaning as PathTracer's
// exposure / filmic / white (see HDRImageBuffer::toColor)
struct GPUToneMap {
  float scale = 1.f;   // linear exposure multiplier, 2^stops (-x)
  bool filmic = false; // ACES filmic curve (-T)
  float white = 0.f;   // highlight compression white point (-W), 0 = off
};

// Prepares buf for a new w x h render: allocates the accumulation buffer +
// RNG states and seeds them if the size changed, and always zeroes the
// accumulator. At an unchanged size the RNG streams keep advancing, unless
// reseed is set: then they restart from their initial seeds, so the n-th
// sample after this call uses the same random numbers every time (live mode:
// the noise pattern stays put on screen instead of flickering).
void render_init(GPURenderBuffers &buf, int w, int h, bool reseed = false);

// Frees everything render_init allocated. Safe to call on empty buffers.
void render_free(GPURenderBuffers &buf);

// Copies the accumulator to host_out (w*h entries), each pixel divided by the
// number of samples it actually took (adaptive sampling stops pixels early).
void render_readback(const GPURenderBuffers &buf, Vector3D *host_out);

// Copies each pixel's sample count (w*h entries; fewer than -s where adaptive
// sampling stopped the pixel early), e.g. into PathTracer::sampleCountBuffer
// for the _rate.png image.
void render_sample_counts(const GPURenderBuffers &buf, int *host_out);

// Tone maps the image on the GPU (exactly what HDRImageBuffer::toColor does on
// the CPU) and copies only the final 8-bit RGBA pixels (w*h entries) to
// host_out, e.g. ImageBuffer::data. The source is `linear` if given (a w*h
// device image that is already averaged, like optix_denoise_device's output),
// otherwise buf's accumulator divided by each pixel's sample count.
void render_tonemap(GPURenderBuffers &buf, const Vector3D *linear,
                    const GPUToneMap &tm, unsigned int *host_out);

// Same, for an averaged device image that isn't the render size: tone maps
// the top-left w x h pixels of `linear`, whose rows are src_w pixels long
// (e.g. live mode's 2x upscaled image, which is 1 pixel wider / taller than
// the window when the window size is odd), into host_out (w*h entries).
void render_tonemap_image(GPURenderBuffers &buf, const Vector3D *linear, int src_w,
                          int w, int h, const GPUToneMap &tm, unsigned int *host_out);

// Copies the top-left w x h pixels of a device image whose rows are src_w
// pixels long to host_out (w*h entries).
void copy_image_to_host(const Vector3D *dev, int src_w, int w, int h, Vector3D *host_out);

} // namespace CGL

#endif // CGL_GPU_RENDER_H
