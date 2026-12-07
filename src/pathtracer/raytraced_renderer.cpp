#include "raytraced_renderer.h"
#include "gpu_render.h"
#include "bsdf.h"
#include "pathtracer/ray.h"

#include <stack>
#include <chrono>
#include <random>
#include <algorithm>
#include <sstream>

#include "CGL/CGL.h"
#include "CGL/vector3D.h"
#include "CGL/matrix3x3.h"
#include "CGL/lodepng.h"

#include "GL/glew.h"

#include "scene/sphere.h"
#include "scene/triangle.h"
#include "scene/light.h"

using namespace CGL::SceneObjects;

using std::min;
using std::max;

namespace CGL {

/**
 * Raytraced Renderer is a render controller that in this case.
 * It controls a path tracer to produce an rendered image from the input parameters.
 *
 * A pathtracer with BVH accelerator and BVH visualization capabilities.
 * It is always in exactly one of the following states:
 * -> INIT: is missing some data needed to be usable, like a camera or scene.
 * -> READY: fully configured, but not rendering.
 * -> VISUALIZE: visualizatiNG BVH aggregate.
 * -> RENDERING: rendering a scene.
 * -> DONE: completed rendering a scene.
 */
RaytracedRenderer::RaytracedRenderer(size_t ns_aa,
                       size_t max_ray_depth, bool isAccumBounces, size_t ns_area_light,
                       size_t ns_diff, size_t ns_glsy, size_t ns_refr,
                       size_t num_threads,
                       size_t samples_per_batch,
                       float max_tolerance,
                       HDRImageBuffer* envmap,
                       bool direct_hemisphere_sample,
                       string filename,
                       double lensRadius,
                       double focalDistance) {
  state = INIT;

  pt = new PathTracer();

  pt->ns_aa = ns_aa;                                        // Number of samples per pixel
  pt->max_ray_depth = max_ray_depth;                        // Maximum recursion ray depth
  pt->isAccumBounces = isAccumBounces;                      // Accumulate Bounces Along Path
  pt->ns_area_light = ns_area_light;                        // Number of samples for area light
  pt->ns_diff = ns_diff;                                    // Number of samples for diffuse surface
  pt->ns_glsy = ns_diff;                                    // Number of samples for glossy surface
  pt->ns_refr = ns_refr;                                    // Number of samples for refraction
  pt->samplesPerBatch = samples_per_batch;                  // Number of samples per batch
  pt->maxTolerance = max_tolerance;                         // Maximum tolerance for early termination
  pt->direct_hemisphere_sample = direct_hemisphere_sample;  // Whether to use direct hemisphere sampling vs. Importance Sampling

  this->lensRadius = lensRadius;
  this->focalDistance = focalDistance;

  this->filename = filename;

  if (envmap) {
    pt->envLight = new EnvironmentLight(envmap);
  } else {
    pt->envLight = NULL;
  }

  bvh = NULL;
  scene = NULL;
  camera = NULL;

  show_rays = true;

  imageTileSize = 32;                     // Size of the rendering tile.
  numWorkerThreads = num_threads;         // Number of threads
  workerThreads.resize(numWorkerThreads);
}

/**
 * Destructor.
 * Frees all the internal resources used by the pathtracer.
 */
RaytracedRenderer::~RaytracedRenderer() {
  continueRaytracing = false;
  if (gpu_thread.joinable()) gpu_thread.join();
  delete bvh;
  delete pt;
  render_free(gpu_buffers);
  optix_destroy(optix); // UNREVIEWED CLAUDE CODE

}

/* UNREVIEWED CLAUDE CODE */
// Called after every GPUScene::upload (application.cpp set_up_pathtracer).
// This is where OptiX builds its BVH over the new scene, so that cost stays
// out of the render timer. The OptiX pipeline is created on first use.
void RaytracedRenderer::set_gpu_scene(GPUScene* gs) {
  gpu_scene = gs;
  if (!gs) return;
  if (!optix) optix = optix_create();
  optix_build_accel(optix, gs->view());
}
/* END UNREVIEWED CLAUDE CODE */

/**
 * If in the INIT state, configures the pathtracer to use the given scene. If
 * configuration is done, transitions to the READY state.
 * This DOES take ownership of the scene, and therefore deletes it if a new
 * scene is later passed in.
 * \param scene pointer to the new scene to be rendered
 */
void RaytracedRenderer::set_scene(Scene *scene) {

  if (state != INIT) {
    return;
  }

  if (this->scene != nullptr) {
    delete scene;
    delete bvh;
    bvh = NULL;
    while (!selectionHistory.empty()) selectionHistory.pop();
  }

  if (pt->envLight != nullptr) {
    scene->lights.push_back(pt->envLight);
  }

  this->scene = scene;
  // The CPU BVH is only needed by the BVH visualizer and autofocus (rendering
  // is on the GPU), so it is built on first use: see ensure_accel().

  if (has_valid_configuration()) {
    state = READY;
  }
}

/**
 * If in the INIT state, configures the pathtracer to use the given camera. If
 * configuration is done, transitions to the READY state.
 * This DOES NOT take ownership of the camera, and doesn't delete it ever.
 * \param camera the camera to use in rendering
 */
void RaytracedRenderer::set_camera(Camera *camera) {

  if (state != INIT) {
    return;
  }

  camera->focalDistance = focalDistance;
  camera->lensRadius = lensRadius;
  this->camera = camera;

  if (has_valid_configuration()) {
    state = READY;
  }
}

/**
 * Sets the pathtracer's frame size. If in a running state (VISUALIZE,
 * RENDERING, or DONE), transitions to READY b/c a changing window size
 * would invalidate the output. If in INIT and configuration is done,
 * transitions to READY.
 * \param width width of the frame
 * \param height height of the frame
 */
void RaytracedRenderer::set_frame_size(size_t width, size_t height) {
  // A window resize during live mode stays live, at the new size
  const bool was_live = state == LIVE;
  if (state != INIT && state != READY) {
    stop();
  }

  frame_w = width;
  frame_h = height;

  frameBuffer.resize(width, height);
  cell_tl = Vector2D(0,0); 
  cell_br = Vector2D(width, height);
  render_cell = false;

  pt->set_frame_size(width, height);

  if (has_valid_configuration()) {
    state = READY;
    if (was_live)
      start_live(live_preview);
  }
}

bool RaytracedRenderer::has_valid_configuration() {
  return scene && camera;
}

/**
 * Update result on screen.
 * If the pathtracer is in RENDERING or DONE, it will display the result in
 * its frame buffer. If the pathtracer is in VISUALIZE mode, it will draw
 * the BVH visualization with OpenGL.
 */
void RaytracedRenderer::update_screen() {
  // Display rate for the info panel, updated about twice a second
  fps_frames++;
  const double since = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                     fps_timer).count();
  if (since >= 0.5) {
    fps_value = fps_frames / since;
    fps_frames = 0;
    fps_timer = std::chrono::steady_clock::now();
  }

  switch (state) {
    case INIT:
    case READY:
      break;
    case VISUALIZE:
      visualize_accel();
      break;
    case RENDERING:
      glDrawPixels(frameBuffer.w, frameBuffer.h, GL_RGBA,
                   GL_UNSIGNED_BYTE, &frameBuffer.data[0]);
      if (render_cell)
        visualize_cell();
      break;
    case DONE:
      glDrawPixels(frameBuffer.w, frameBuffer.h, GL_RGBA,
                   GL_UNSIGNED_BYTE, &frameBuffer.data[0]);
      if (render_cell)
        visualize_cell();
      break;
    case LIVE:
      live_frame(); // renders more samples, then draws
      break;
  }
}

/**
 * Transitions from any running state to READY.
 */
void RaytracedRenderer::stop() {
  switch (state) {
    case INIT:
    case READY:
      break;
    case VISUALIZE:
      while (selectionHistory.size() > 1) {
        selectionHistory.pop();
      }
      state = READY;
      break;
    case RENDERING:
      continueRaytracing = false;
    case DONE:
      if (gpu_thread.joinable()) gpu_thread.join();
      state = READY;
      break;
    case LIVE:
      // Nothing running in the background: live frames run on this thread
      state = READY;
      break;
  }
}

/**
 * If the pathtracer is in READY, delete all internal data, transition to INIT.
 */
void RaytracedRenderer::clear() {
  if (state != READY) return;
  delete bvh;
  bvh = NULL;
  scene = NULL;
  camera = NULL;
  while (!selectionHistory.empty()) selectionHistory.pop();
  frameBuffer.resize(0, 0);
  state = INIT;
  render_cell = false;

  pt->clear();
}

/**
 * If the pathtracer is in READY, transition to VISUALIZE.
 */
void RaytracedRenderer::start_visualizing() {
  if (state != READY) {
    return;
  }
  ensure_accel();
  state = VISUALIZE;
}

void RaytracedRenderer::ensure_accel() {
  if (!bvh && scene) build_accel();
}

/**
 * If the pathtracer is in READY, transition to RENDERING.
 */
void RaytracedRenderer::start_raytracing() {
  if (state != READY) return;

  rayLog.clear();
  workQueue.clear();

  state = RENDERING;
  continueRaytracing = true;
  workerDoneCount = 0;

  size_t width = frameBuffer.w;
  size_t height = frameBuffer.h;

  pt->clear();
  pt->set_frame_size(width, height);

  pt->bvh = bvh;
  pt->camera = camera;
  pt->scene = scene;

  // If there is no GPU scene or there is nothing in the BVH
  if (!gpu_scene || !optix || gpu_scene->num_primitives == 0) { // UNREVIEWED CLAUDE CODE
    fprintf(stderr, "[PathTracer] No GPU scene uploaded; nothing to render.\n");
    state = DONE;
    // Notifies render to file to print result
    cv_done.notify_one();
    return;
  }

  frameBuffer.clear();
  // Ensure thread finished previous job
  if (gpu_thread.joinable()) gpu_thread.join();
  // Spawn GPU thread
  gpu_thread = std::thread(&RaytracedRenderer::raytrace_gpu, this);
}

void RaytracedRenderer::sync_gpu_settings() {
  // Sync render settings
  // Need to just replace Raytraced Renderer at some point ngl
  // But then again this is quite literally just stapling on CUDA
  // So it's okay if its a bit messy
  gpu_scene->ns_aa = pt->ns_aa;
  gpu_scene->max_ray_depth = pt->max_ray_depth;
  gpu_scene->ns_area_light = pt->ns_area_light;
  gpu_scene->samples_per_batch = pt->samplesPerBatch;
  gpu_scene->maxTolerance = (float)pt->maxTolerance;
  gpu_scene->adapt_exposure = pt->exposure; // convergence judged as displayed
  {
    const char* dbg = getenv("PT_DEBUG_ALBEDO"); // texture debug view
    gpu_scene->debug_albedo = (dbg && dbg[0] == '1') ? 1 : 0;
    const char* nrm = getenv("PT_DEBUG_NORMALS"); // the preview's shading, full render
    gpu_scene->debug_shading = (nrm && nrm[0] == '1') ? 1 : 0;
  }
  gpu_scene->clamp_max = 0.f; // unbiased for full renders; live_frame sets its own
  gpu_scene->sky = sky;
  gpu_scene->fog_density = fog_on ? fog_density : 0.f;
  gpu_scene->fog_albedo = fog_albedo;
  gpu_scene->fog_g = fog_g;
}

// ---------------------------------------------------------------------------
// Live mode (UNREVIEWED CLAUDE CODE)
//
// Interactive rendering for flying around with WASD. Unlike start_raytracing,
// there is no worker thread: live_frame() runs on the GUI thread once per
// displayed frame (from update_screen), so the Application can move the
// camera between frames without any locking. Each frame traces as many
// samples as fit in a time budget, adding them to the same accumulator, so
// the image keeps getting cleaner while the camera is still. When the camera
// moves, live_camera_moved() makes the next frame start from zero again.
// The image is denoised (if on) and tone mapped on the GPU every frame.
// ---------------------------------------------------------------------------

// Tracing time to aim for per frame (ms). The rest of a 60 Hz frame (16.7 ms)
// goes to denoising, tone mapping, the copy to the CPU and glDrawPixels.
static const double kLiveTraceBudgetMs = 8.0;
static const int kLiveMaxSamplesPerFrame = 32;
// Firefly clamp: a sample's luminance is capped at this many times the
// brightness that displays as white at the current exposure
static const float kLiveClampWhites = 8.f;

void RaytracedRenderer::start_live(bool preview) {
  if (state != READY) return;
  if (!gpu_scene || !optix || gpu_scene->num_primitives == 0) {
    fprintf(stderr, "[PathTracer] No GPU scene uploaded; live mode needs the GPU.\n");
    return;
  }
  sync_gpu_settings();
  live_preview = preview;
  gpu_scene->debug_shading = preview ? 1 : 0;
  pt->set_frame_size(frameBuffer.w, frameBuffer.h); // sampleBuffer, for stop_live
  live_reset = true;
  live_show = true;
  live_dn_reset = true;
  live_ms_per_spp = 0.0;
  live_stats_frames = 0;
  live_stats_timer = std::chrono::steady_clock::now();
  state = LIVE;
  if (preview) {
    fprintf(stdout,
            "[PathTracer] Preview (normals). WASD move, Q/E down/up, Shift faster,\n"
            "             left-drag look, scroll = speed, Space = reset view,\n"
            "             R = full render, F = live mode with lighting, I = info panels\n");
    fflush(stdout);
    return;
  }
  fprintf(stdout,
          "[PathTracer] Live mode (denoiser %s). WASD move, Q/E down/up, Shift faster,\n"
          "             left-drag look, scroll = speed, Space = reset view,\n"
          "             G = toggle denoiser, R = full render from here, F = leave live mode\n"
          "             C = firefly clamp (%s), V = fixed random sequence (%s),\n"
          "             U = 2x upscaling with the denoiser (%s)\n",
          denoise ? "on" : "off", live_clamp ? "on" : "off", live_fixed_seed ? "on" : "off",
          upscale ? "on" : "off");
  fflush(stdout);
}

void RaytracedRenderer::stop_live() {
  if (state != LIVE) return;
  // Keep the last image on screen as a finished render (DONE): copy the HDR
  // image to sampleBuffer so the exposure / tone keys work on it like on any
  // finished render, and S can save it.
  const int w = (int)frameBuffer.w, h = (int)frameBuffer.h;
  if (gpu_buffers.w != w || gpu_buffers.h != h) {
    // Traced at half size (2x upscaling): upscale the last samples once more
    // (same camera, so it's the image on screen, settled a little further)
    const Vector3D *up = optix_denoise_temporal(optix, gpu_buffers, camera->to_gpu(),
                                                live_dn_reset, true);
    copy_image_to_host(up, 2 * gpu_buffers.w, w, h, pt->sampleBuffer.data.data());
  } else if (denoise)
    optix_denoise(optix, gpu_buffers, pt->sampleBuffer.data.data());
  else
    render_readback(gpu_buffers, pt->sampleBuffer.data.data());
  // Per-pixel sample counts for the _rate.png image (adaptive sampling)
  if (pt->sampleCountBuffer.size() == (size_t)gpu_buffers.w * gpu_buffers.h)
    render_sample_counts(gpu_buffers, pt->sampleCountBuffer.data());
  state = DONE;
  fprintf(stdout, "\n[PathTracer] Left live mode (%d spp in the last image)\n", live_spp);
  fflush(stdout);
}

void RaytracedRenderer::toggle_denoise() {
  denoise = !denoise;
  live_show = true;
  live_dn_reset = true; // the history (if any) is from before it was turned off
  fprintf(stdout, "\n[PathTracer] Denoiser %s\n", denoise ? "on" : "off");
  fflush(stdout);
  // A render in progress picks the flag up at its next display update (and
  // uses it for the final image); a finished one is re-read here
  if (state == DONE)
    show_finished_gpu_image();
}

// The accumulated samples of the last GPU render are still on the GPU after
// it finishes (or is stopped with P), so a finished image can be read back
// again, denoised or not, without re-rendering. sampleBuffer gets the result,
// so S saves it and the exposure / tone keys work on it as usual.
void RaytracedRenderer::show_finished_gpu_image() {
  if (!optix || !gpu_buffers.d_out)
    return;
  const int w = (int)frameBuffer.w, h = (int)frameBuffer.h;
  if (gpu_buffers.w != w || gpu_buffers.h != h) {
    // Live mode's last image, traced at half size and upscaled: the
    // un-upscaled samples can't be shown at full size
    fprintf(stdout, "[PathTracer] This image came from live mode's 2x upscaling; "
                    "press R to re-render at full size to compare.\n");
    fflush(stdout);
    return;
  }
  if (denoise)
    optix_denoise(optix, gpu_buffers, pt->sampleBuffer.data.data());
  else
    render_readback(gpu_buffers, pt->sampleBuffer.data.data());
  pt->write_to_framebuffer(frameBuffer, 0, 0, frameBuffer.w, frameBuffer.h);
}

void RaytracedRenderer::toggle_live_clamp() {
  live_clamp = !live_clamp;
  live_reset = true; // the accumulated samples were taken with the old setting
  fprintf(stdout, "\n[Live] Firefly clamp %s\n", live_clamp ? "on" : "off");
  fflush(stdout);
}

void RaytracedRenderer::toggle_live_fixed_seed() {
  live_fixed_seed = !live_fixed_seed;
  live_reset = true;
  fprintf(stdout, "\n[Live] Fixed random sequence %s\n", live_fixed_seed ? "on" : "off");
  fflush(stdout);
}

void RaytracedRenderer::toggle_upscale() {
  upscale = !upscale;
  live_show = true;
  live_dn_reset = true; // the other model's history (if any) is stale
  fprintf(stdout, "\n[Live] 2x upscaling %s%s\n", upscale ? "on" : "off",
          upscale && !denoise ? " (needs the denoiser: press G)" : "");
  fflush(stdout);
}

// Turns fog on with the -F settings, or a default that shows light shafts
// when -F wasn't given
void RaytracedRenderer::fog_turn_on() {
  fog_on = true;
  if (fog_density <= 0.f) {
    fog_density = 1.f;
    fog_albedo = Vector3D(0.9f);
    fog_g = 0.6f;
  }
}

// Copies the fog settings to the GPU scene and reports them. Live mode
// doesn't re-sync settings every frame, so the GPU copy is set here.
void RaytracedRenderer::fog_changed() {
  if (gpu_scene) {
    gpu_scene->fog_density = fog_on ? fog_density : 0.f;
    gpu_scene->fog_albedo = fog_albedo;
    gpu_scene->fog_g = fog_g;
  }
  live_reset = true; // the accumulated samples were taken with the old setting
  if (fog_on)
    fprintf(stdout, "\n[PathTracer] Fog on (density %g, albedo %g, g %g)\n", fog_density,
            fog_albedo.x, fog_g);
  else
    fprintf(stdout, "\n[PathTracer] Fog off\n");
  fflush(stdout);
}

void RaytracedRenderer::toggle_fog() {
  if (fog_on && fog_density > 0.f)
    fog_on = false;
  else
    fog_turn_on();
  fog_changed();
}

void RaytracedRenderer::adjust_fog_density(float factor) {
  if (!(fog_on && fog_density > 0.f))
    fog_turn_on(); // first press turns the fog on at its current density
  else
    fog_density = std::min(std::max(fog_density * factor, 0.01f), 100.f);
  fog_changed();
}

void RaytracedRenderer::adjust_fog_g(float delta) {
  if (!(fog_on && fog_density > 0.f))
    fog_turn_on();
  // -F allows +-0.99; the keys stop at +-0.9 (one step short of that range
  // rounding to 1, where Henyey-Greenstein degenerates into a single direction)
  const float g = std::min(std::max(fog_g + delta, -0.9f), 0.9f);
  fog_g = std::round(g * 100.f) / 100.f;
  fog_changed();
}

void RaytracedRenderer::adjust_fog_albedo(float delta) {
  if (!(fog_on && fog_density > 0.f))
    fog_turn_on();
  const float a = std::min(std::max(fog_albedo.x + delta, 0.f), 1.f);
  fog_albedo = Vector3D(std::round(a * 100.f) / 100.f); // no 0.8999999 drift
  fog_changed();
}

void RaytracedRenderer::live_frame() {
  const int w = (int)frameBuffer.w, h = (int)frameBuffer.h;
  if (w <= 0 || h <= 0) return;

  // 2x upscaling (only with the denoiser, which does the upscaling): trace
  // at half the window size in each direction, rounded up, so 1/4 of the
  // rays. The upscaled image is the window size, or 1 pixel bigger.
  const bool up = upscale && denoise && !live_preview; // preview: never
  const int rw = up ? (w + 1) / 2 : w, rh = up ? (h + 1) / 2 : h;

  // Camera moved (or first frame, or the render size changed): start
  // accumulating from zero. With the fixed random sequence, the RNG restarts
  // too, so every frame after a move draws the same random numbers and the
  // noise doesn't flicker.
  if (live_reset || gpu_buffers.w != rw || gpu_buffers.h != rh) {
    if (gpu_buffers.w != rw || gpu_buffers.h != rh)
      live_ms_per_spp = 0.0; // was measured at the other size
    render_init(gpu_buffers, rw, rh, live_fixed_seed); // zeroes; (re)allocates on a size change
    live_spp = 0;
    live_reset = false;
  }

  // Firefly clamp, relative to what the current exposure shows as white
  gpu_scene->clamp_max =
      live_clamp && !live_preview ? kLiveClampWhites / std::max(pt->exposure, 1e-6f) : 0.f;

  // -s caps the samples per pixel; once reached, the frame is final until
  // the camera moves, and the GPU idles
  // (preview: 16 is plenty to antialias normals)
  const int target = std::max(1, live_preview ? std::min((int)pt->ns_aa, 16) : (int)pt->ns_aa);
  if (live_spp < target) {
    // As many samples as fit in the budget, using the measured cost per
    // sample (1 on the very first frame, before there is a measurement)
    int n = live_ms_per_spp > 0.0 ? (int)(kLiveTraceBudgetMs / live_ms_per_spp) : 1;
    n = std::max(1, std::min(n, std::min(kLiveMaxSamplesPerFrame, target - live_spp)));

    const GPUSceneView view = gpu_scene->view();
    const GPUCamera cam = camera->to_gpu();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; i++)
      optix_render(optix, view, cam, gpu_buffers); // blocks until done
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
    // Smoothed, so one slow frame doesn't make the next one tiny
    double per = ms / n;
    live_ms_per_spp = live_ms_per_spp > 0.0 ? 0.8 * live_ms_per_spp + 0.2 * per : per;
    live_spp += n;
    live_show = true;
  }

  // New samples or new tone settings: refresh the displayed image
  if (live_show) {
    // Temporal denoiser: blends in the previous frame's result (warped by the
    // camera motion), so the low-sample frames while moving don't boil
    const Vector3D *linear = nullptr;
    if (denoise && !live_preview) {
      linear = optix_denoise_temporal(optix, gpu_buffers, camera->to_gpu(), live_dn_reset, up);
      live_dn_reset = false;
    }
    GPUToneMap tm;
    tm.scale = pt->exposure;
    tm.filmic = pt->filmic;
    tm.white = pt->white;
    if (live_preview) { // normal colors are already display values
      tm.scale = 1.f;
      tm.filmic = false;
      tm.white = 0.f;
    }
    if (up) // upscaled image: (2 rw) x (2 rh), shown cropped to the window
      render_tonemap_image(gpu_buffers, linear, 2 * rw, w, h, tm, frameBuffer.data.data());
    else
      render_tonemap(gpu_buffers, linear, tm, frameBuffer.data.data());
    live_show = false;
  }

  glDrawPixels(frameBuffer.w, frameBuffer.h, GL_RGBA, GL_UNSIGNED_BYTE, &frameBuffer.data[0]);

  // Status line about twice a second
  live_stats_frames++;
  double since = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                               live_stats_timer).count();
  if (since >= 0.5) {
    fprintf(stdout, "\r[Live] %5.1f fps | %4d spp | %.2f ms per spp | %dx%d%s     ",
            live_stats_frames / since, live_spp, live_ms_per_spp, rw, rh,
            up ? " -> 2x" : "");
    fflush(stdout);
    live_stats_frames = 0;
    live_stats_timer = std::chrono::steady_clock::now();
  }
}

void RaytracedRenderer::stop_render() {
  if (state == RENDERING)
    continueRaytracing = false; // raytrace_gpu's loop checks this every sample
  else if (state == LIVE)
    stop_live();
}

RaytracedRenderer::RenderInfo RaytracedRenderer::render_info() const {
  RenderInfo r;
  const State st = state;
  r.live = st == LIVE;
  r.preview = r.live && live_preview;
  r.rendering = st == RENDERING;
  r.active = r.live || r.rendering || st == DONE;
  r.spp_target = (int)pt->ns_aa;
  r.spp_done = r.live ? live_spp : gpu_spp_done.load();
  r.area_samples = (int)pt->ns_area_light;
  r.max_depth = (int)pt->max_ray_depth;
  r.out_w = (int)frameBuffer.w;
  r.out_h = (int)frameBuffer.h;
  r.denoise = denoise && !r.preview;
  r.upscale = upscale;
  // Upscaling runs only in live mode, and only with the denoiser (it does
  // the upscaling); see live_frame
  r.upscale_active = r.live && !r.preview && upscale && denoise;
  r.trace_w = r.upscale_active ? (r.out_w + 1) / 2 : r.out_w;
  r.trace_h = r.upscale_active ? (r.out_h + 1) / 2 : r.out_h;
  r.fog = fog_on ? fog_density : 0.f;
  r.fog_albedo = fog_albedo.x;
  r.fog_g = fog_g;
  r.fps = fps_value;
  r.ms_per_spp = r.live ? live_ms_per_spp : 0.0;
  return r;
}

void RaytracedRenderer::raytrace_gpu() {
  size_t w = frameBuffer.w, h = frameBuffer.h;

  fprintf(stdout, "[PathTracer] Rendering on GPU (OptiX)...\n"); fflush(stdout);
  Timer timer;
  timer.start();

  sync_gpu_settings();
  // -f -D -U (UNREVIEWED CLAUDE CODE): trace at half size in each direction
  // (1/4 of the rays) and let the denoiser upscale 2x, like live mode
  const bool up = file_upscale && denoise;
  const int rw = up ? ((int)w + 1) / 2 : (int)w, rh = up ? ((int)h + 1) / 2 : (int)h;
  if (up)
    fprintf(stdout, "[PathTracer] Tracing at %dx%d, denoiser upscales 2x to %zux%zu\n", rw, rh, w, h);
  render_init(gpu_buffers, rw, rh); // (re)allocates if size changed, zeroes accumulator
  const GPUSceneView view = gpu_scene->view();
  const GPUCamera cam = camera->to_gpu();
  const int ns_aa = std::max(1, (int)pt->ns_aa);
  gpu_spp_done = 0;

  // Shows the image so far: denoised if -D is on, then tone mapped on the GPU
  // straight into frameBuffer. Only the final 8-bit pixels come back to the
  // CPU; the HDR image never does. Reads exposure / filmic / white each time,
  // so key presses during a render show up at the next update.
  auto show = [&]() {
    GPUToneMap tm;
    tm.scale = pt->exposure;
    tm.filmic = pt->filmic;
    tm.white = pt->white;
    if (up) { // (2 rw) x (2 rh) upscaled image, cropped to w x h
      const Vector3D *linear = optix_denoise_temporal(optix, gpu_buffers, cam, true, true);
      render_tonemap_image(gpu_buffers, linear, 2 * rw, (int)w, (int)h, tm, frameBuffer.data.data());
      return;
    }
    const Vector3D *linear = denoise ? optix_denoise_device(optix, gpu_buffers) : nullptr;
    render_tonemap(gpu_buffers, linear, tm, frameBuffer.data.data());
  };

  Timer display;
  display.start();

  for (int s = 0; s < ns_aa; s++) {
    if (!continueRaytracing) {
      fprintf(stdout, "Rendering stopped!");
      break; // stop() was called
    }
    optix_render(optix, view, cam, gpu_buffers); // UNREVIEWED CLAUDE CODE
    gpu_spp_done = s + 1;
    display.stop();  // Timer::duration() is last start() -> last stop(), so stop() first
    if(display.duration() > 0.25){
      show();
      fprintf(stdout, "\r[PathTracer] Progress: %5.1f%% (%d/%d spp)",
              100.0 * (s+1) / ns_aa, (s+1), ns_aa);
      fflush(stdout);
      display.start();
    }
  }
  display.stop();
  fprintf(stdout, "\n");
  {
    Timer shown;
    shown.start();
    show();
    shown.stop();
    fprintf(stdout, "[PathTracer] %s on GPU (%.4fs)\n",
            denoise ? "Denoised + tone mapped" : "Tone mapped", shown.duration());
  }

  timer.stop();
  // Camera rays only (one per pixel per sample); shadow rays aren't counted
  double camera_rays = (double)rw * rh * ns_aa;
  fprintf(stdout, "[PathTracer] Done! (%.4fs, %.2f M camera rays/s)\n", timer.duration(), camera_rays / timer.duration() / 1e6);
  fflush(stdout);

  // Also keep the finished HDR image on the CPU (one copy, not timed above):
  // the exposure / filmic / white keys re-tone-map a finished render from
  // sampleBuffer without the GPU (see the 'x' / 't' / 'n' / 'm' keys).
  if (up)
    copy_image_to_host(optix_denoise_temporal(optix, gpu_buffers, cam, true, true),
                       2 * rw, (int)w, (int)h, pt->sampleBuffer.data.data());
  else if (denoise)
    optix_denoise(optix, gpu_buffers, pt->sampleBuffer.data.data());
  else
    render_readback(gpu_buffers, pt->sampleBuffer.data.data());
  // Per-pixel sample counts for the _rate.png image (adaptive sampling)
  if (pt->sampleCountBuffer.size() == (size_t)gpu_buffers.w * gpu_buffers.h)
    render_sample_counts(gpu_buffers, pt->sampleCountBuffer.data());

  {
    // critical section for state change
    lock_guard<std::mutex> lk(m_done);
    state = DONE;
  }
  cv_done.notify_one();
}

void RaytracedRenderer::render_to_file(string filename, size_t x, size_t y, size_t dx, size_t dy) {
  if (x == -1) {
    file_upscale = upscale; // -U also applies here, with -D (see raytrace_gpu)
    unique_lock<std::mutex> lk(m_done);
    start_raytracing();
    cv_done.wait(lk, [this]{ return state == DONE; });
    lk.unlock();
    save_image(filename);
    fprintf(stdout, "[PathTracer] Job completed.\n");
  } else {
    render_cell = true;
    cell_tl = Vector2D(x,y);
    cell_br = Vector2D(x+dx,y+dy);
    ImageBuffer buffer;
    raytrace_cell(buffer);
    save_image(filename, &buffer);
    fprintf(stdout, "[PathTracer] Cell job completed.\n");
  }
}


void RaytracedRenderer::build_accel() {

  // collect primitives //
  fprintf(stdout, "[PathTracer] Collecting primitives... "); fflush(stdout);
  timer.start();
  vector<Primitive *> primitives;
  for (SceneObject *obj : scene->objects) {
    const vector<Primitive *> &obj_prims = obj->get_primitives();
    primitives.reserve(primitives.size() + obj_prims.size());
    primitives.insert(primitives.end(), obj_prims.begin(), obj_prims.end());
  }
  timer.stop();
  fprintf(stdout, "Done! (%.4f sec)\n", timer.duration());

  // build BVH //
  fprintf(stdout, "[PathTracer] Building BVH from %lu primitives... ", primitives.size()); 
  fflush(stdout);
  timer.start();
  bvh = new BVHAccel(primitives);
  timer.stop();
  fprintf(stdout, "Done! (%.4f sec)\n", timer.duration());

  // initial visualization //
  selectionHistory.push(bvh->get_root());
}

void RaytracedRenderer::visualize_accel() const {

  glPushAttrib(GL_ENABLE_BIT);
  glDisable(GL_LIGHTING);
  glLineWidth(1);
  glEnable(GL_DEPTH_TEST);

  // hardcoded color settings
  Color cnode = Color(.5, .5, .5); float cnode_alpha = 0.25f;
  Color cnode_hl = Color(1., .25, .0); float cnode_hl_alpha = 0.6f;
  Color cnode_hl_child = Color(1., 1., 1.); float cnode_hl_child_alpha = 0.6f;

  Color cprim_hl_left = Color(.6, .6, 1.); float cprim_hl_left_alpha = 1.f;
  Color cprim_hl_right = Color(.8, .8, 1.); float cprim_hl_right_alpha = 1.f;
  Color cprim_hl_edges = Color(0., 0., 0.); float cprim_hl_edges_alpha = 0.5f;

  BVHNode *selected = selectionHistory.top();

  // render solid geometry (with depth offset)
  glPolygonOffset(1.0, 1.0);
  glEnable(GL_POLYGON_OFFSET_FILL);

  if (selected->isLeaf()) {
    bvh->draw(selected, cprim_hl_left, cprim_hl_left_alpha);
  } else {
    bvh->draw(selected->l, cprim_hl_left, cprim_hl_left_alpha);
    bvh->draw(selected->r, cprim_hl_right, cprim_hl_right_alpha);
  }

  glDisable(GL_POLYGON_OFFSET_FILL);

  // draw geometry outline
  bvh->drawOutline(selected, cprim_hl_edges, cprim_hl_edges_alpha);

  // keep depth buffer check enabled so that mesh occluded bboxes, but
  // disable depth write so that bboxes don't occlude each other.
  glDepthMask(GL_FALSE);

  // create traversal stack
  stack<BVHNode *> tstack;

  // push initial traversal data
  tstack.push(bvh->get_root());

  // draw all BVH bboxes with non-highlighted color
  while (!tstack.empty()) {

    BVHNode *current = tstack.top();
    tstack.pop();

    current->bb.draw(cnode, cnode_alpha);
    if (current->l) tstack.push(current->l);
    if (current->r) tstack.push(current->r);
  }

  // draw selected node bbox and primitives
  if (selected->l) selected->l->bb.draw(cnode_hl_child, cnode_hl_child_alpha);
  if (selected->r) selected->r->bb.draw(cnode_hl_child, cnode_hl_child_alpha);

  glLineWidth(3.f);
  selected->bb.draw(cnode_hl, cnode_hl_alpha);

  // now perform visualization of the rays
  if (show_rays) {
      glLineWidth(1.f);
      glBegin(GL_LINES);

      for (size_t i=0; i<rayLog.size(); i+=500) {

          const static double VERY_LONG = 10e4;
          double ray_t = VERY_LONG;

          // color rays that are hits yellow
          // and rays this miss all geometry red
          if (rayLog[i].hit_t >= 0.0) {
              ray_t = rayLog[i].hit_t;
              glColor4f(1.f, 1.f, 0.f, 0.1f);
          } else {
              glColor4f(1.f, 0.f, 0.f, 0.1f);
          }

          Vector3D end = rayLog[i].o + ray_t * rayLog[i].d;

          glVertex3f(rayLog[i].o[0], rayLog[i].o[1], rayLog[i].o[2]);
          glVertex3f(end[0], end[1], end[2]);
      }
      glEnd();
  }

  glDepthMask(GL_TRUE);
  glPopAttrib();
}

void RaytracedRenderer::visualize_cell() const {
  glPushAttrib(GL_VIEWPORT_BIT);
  glViewport(0, 0, frameBuffer.w, frameBuffer.h);

  glMatrixMode(GL_PROJECTION);
  glPushMatrix();
  glLoadIdentity();
  glOrtho(0, frameBuffer.w, frameBuffer.h, 0, 0, 1);

  glMatrixMode(GL_MODELVIEW);
  glPushMatrix();
  glLoadIdentity();
  glTranslatef(0, 0, -1);

  glColor4f(1.0, 0.0, 0.0, 0.8);
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_LIGHTING);

  // Draw the Red Rectangle.
  glBegin(GL_LINE_LOOP);
  glVertex2f(cell_tl.x, frameBuffer.h-cell_br.y);
  glVertex2f(cell_br.x, frameBuffer.h-cell_br.y);
  glVertex2f(cell_br.x, frameBuffer.h-cell_tl.y);
  glVertex2f(cell_tl.x, frameBuffer.h-cell_tl.y);
  glEnd();

  glMatrixMode(GL_PROJECTION);
  glPopMatrix();

  glMatrixMode(GL_MODELVIEW);
  glPopMatrix();

  glPopAttrib();

  glEnable(GL_LIGHTING);
  glEnable(GL_DEPTH_TEST);
}

/**
 * If the pathtracer is in VISUALIZE, handle key presses to traverse the bvh.
 */
void RaytracedRenderer::key_press(int key) {
  // The CPU BVH (and so the selection history) only exists once the BVH
  // visualizer has been opened; in render mode the stack is empty.
  BVHNode *current = selectionHistory.empty() ? nullptr : selectionHistory.top();
  switch (key) {
  case ']':
    pt->ns_aa *=2;
    fprintf(stdout, "[PathTracer] Samples per pixel changed to %lu\n", pt->ns_aa);
    //tm_key = clamp(tm_key + 0.02f, 0.0f, 1.0f);
    break;
  case '[':
    //tm_key = clamp(tm_key - 0.02f, 0.0f, 1.0f);
    pt->ns_aa /=2;
    if (pt->ns_aa < 1) pt->ns_aa = 1;
    fprintf(stdout, "[PathTracer] Samples per pixel changed to %lu\n", pt->ns_aa);
    break;
  case '=': case '+':
    pt->ns_area_light *= 2;
    fprintf(stdout, "[PathTracer] Area light sample count increased to %zu.\n", pt->ns_area_light);
    break;
  case '-': case '_':
    if (pt->ns_area_light > 1) pt->ns_area_light /= 2;
    fprintf(stdout, "[PathTracer] Area light sample count decreased to %zu.\n", pt->ns_area_light);
    break;
  case '.': case '>':
    pt->max_ray_depth++;
    fprintf(stdout, "[PathTracer] Max ray depth increased to %zu.\n", pt->max_ray_depth);
    break;
  case ',': case '<':
    if (pt->max_ray_depth) pt->max_ray_depth--;
    fprintf(stdout, "[PathTracer] Max ray depth decreased to %zu.\n", pt->max_ray_depth);
    break;
  case 'h': case 'H':
    pt->direct_hemisphere_sample = !pt->direct_hemisphere_sample;
    fprintf(stdout, "[PathTracer] Toggled direct lighting to %s\n", (pt->direct_hemisphere_sample ? "uniform hemisphere sampling" : "importance light sampling"));
    break;
  case 'k': case 'K':
    pt->camera->lensRadius = std::max(pt->camera->lensRadius - 0.05, 0.0);
    fprintf(stdout, "[PathTracer] Camera lens radius reduced to %f.\n", pt->camera->lensRadius);
    break;
  case 'l': case 'L':
    pt->camera->lensRadius = pt->camera->lensRadius + 0.05;
    fprintf(stdout, "[PathTracer] Camera lens radius increased to %f.\n", pt->camera->lensRadius);
    break;
  case ';':
    pt->camera->focalDistance = std::max(pt->camera->focalDistance - 0.1, 0.0);
    fprintf(stdout, "[PathTracer] Camera focal distance reduced to %f.\n", pt->camera->focalDistance);
    break;
  case '\'':
    pt->camera->focalDistance = pt->camera->focalDistance + 0.1;
    fprintf(stdout, "[PathTracer] Camera focal distance increased to %f.\n", pt->camera->focalDistance);
    break;
  case KEYBOARD_UP:
    if (current && current != bvh->get_root()) {
        selectionHistory.pop();
    }
    break;
  case KEYBOARD_LEFT:
    if (current && current->l) {
        selectionHistory.push(current->l);
    }
    break;
  case KEYBOARD_RIGHT:
    if (current && current->r) {
        selectionHistory.push(current->r);
    }
    break;

  case 'C':
    render_cell = !render_cell;
    if (render_cell)
      fprintf(stdout, "[PathTracer] Now in cell render mode.\n");
    else
      fprintf(stdout, "[PathTracer] No longer in cell render mode.\n");
    break;

  case 'z': case 'Z':
  case 'x': case 'X':
  case 't': case 'T':
  case 'n': case 'N':
  case 'm': case 'M': {
    if (key == 't' || key == 'T') {
      pt->filmic = !pt->filmic;
    } else if (key == 'n' || key == 'N') {
      // compress more: lower white point (first press turns it on)
      pt->white = pt->white > 0.f ? std::max(pt->white * 0.5f, 0.25f) : 16.f;
    } else if (key == 'm' || key == 'M') {
      // compress less: higher white point, off past 64
      if (pt->white > 0.f) pt->white = pt->white * 2.f > 64.f ? 0.f : pt->white * 2.f;
    } else {
      pt->exposure *= (key == 'x' || key == 'X') ? sqrtf(2.f) : sqrtf(0.5f);
    }
    if (pt->white > 0.f)
      fprintf(stdout, "[PathTracer] Exposure %+.1f stops, filmic %s, highlight white point %g\n",
              log2f(pt->exposure), pt->filmic ? "on" : "off", pt->white);
    else
      fprintf(stdout, "[PathTracer] Exposure %+.1f stops, filmic %s, highlight compression off\n",
              log2f(pt->exposure), pt->filmic ? "on" : "off");
    // A finished image is re-tonemapped from its samples right away; a render
    // in progress picks the new settings up at its next display update.
    if (state == DONE)
      pt->write_to_framebuffer(frameBuffer, 0, 0, frameBuffer.w, frameBuffer.h);
    else if (state == LIVE)
      live_show = true; // re-tone-map on the GPU next frame
    break;
  }

  case 'y': case 'Y':
    toggle_fog();
    break;
  case '1': case '2': // fog density /1.25, *1.25
    adjust_fog_density(key == '1' ? 1.f / 1.25f : 1.25f);
    break;
  case '3': case '4': // fog albedo -0.05, +0.05
    adjust_fog_albedo(key == '3' ? -0.05f : 0.05f);
    break;
  case '5': case '6': // fog anisotropy g -0.1, +0.1
    adjust_fog_g(key == '5' ? -0.1f : 0.1f);
    break;

  case 'a': case 'A':
    show_rays = !show_rays;
  default:
    return;
  }
}

/** DEPRECIATED
 * Raytrace a tile of the scene and update the frame buffer. Is run
 * in a worker thread.
 */
void RaytracedRenderer::raytrace_tile(int tile_x, int tile_y,
                               int tile_w, int tile_h) {
  size_t w = frame_w;
  size_t h = frame_h;

  size_t tile_start_x = tile_x;
  size_t tile_start_y = tile_y;

  size_t tile_end_x = std::min(tile_start_x + tile_w, w);
  size_t tile_end_y = std::min(tile_start_y + tile_h, h);

  size_t tile_idx_x = tile_x / imageTileSize;
  size_t tile_idx_y = tile_y / imageTileSize;
  size_t num_samples_tile = tile_samples[tile_idx_x + tile_idx_y * num_tiles_w];

  for (size_t y = tile_start_y; y < tile_end_y; y++) {
    if (!continueRaytracing) return;
    for (size_t x = tile_start_x; x < tile_end_x; x++) {
      pt->raytrace_pixel(x, y);
    }
  }

  tile_samples[tile_idx_x + tile_idx_y * num_tiles_w] += 1;

  pt->write_to_framebuffer(frameBuffer, tile_start_x, tile_start_y, tile_end_x, tile_end_y);
}

void RaytracedRenderer::raytrace_cell(ImageBuffer& buffer) {
  size_t tile_start_x = cell_tl.x;
  size_t tile_start_y = cell_tl.y;

  size_t tile_end_x = cell_br.x;
  size_t tile_end_y = cell_br.y;

  size_t w = tile_end_x - tile_start_x;
  size_t h = tile_end_y - tile_start_y;
  HDRImageBuffer sb(w, h);
  buffer.resize(w,h);

  stop();
  render_cell = true;
  {
    unique_lock<std::mutex> lk(m_done);
    start_raytracing();
    cv_done.wait(lk, [this]{ return state == DONE; });
    lk.unlock();
  }

  for (size_t y = tile_start_y; y < tile_end_y; y++) {
    for (size_t x = tile_start_x; x < tile_end_x; x++) {
      buffer.data[w*(y-tile_start_y)+(x-tile_start_x)] = frameBuffer.data[x+y*frame_w];
    }
  }
}

void RaytracedRenderer::autofocus(Vector2D loc) {
  ensure_accel();
  pt->bvh = bvh;
  pt->autofocus(loc);
}

// DEPRECIATED
void RaytracedRenderer::worker_thread() {

  Timer timer;
  timer.start();

  WorkItem work;
  while (continueRaytracing && workQueue.try_get_work(&work)) {
    raytrace_tile(work.tile_x, work.tile_y, work.tile_w, work.tile_h);
    { 
      lock_guard<std::mutex> lk(m_done);
      ++tilesDone;
      cout << "\r[PathTracer] Rendering... " << int((double)tilesDone/tilesTotal * 100) << '%';
      cout.flush();
    }
  }

  workerDoneCount++;
  if (!continueRaytracing && workerDoneCount == numWorkerThreads) {
    timer.stop();
    fprintf(stdout, "\n[PathTracer] Rendering canceled!\n");
    state = READY;
  }

  if (continueRaytracing && workerDoneCount == numWorkerThreads) {
    timer.stop();
    fprintf(stdout, "\r[PathTracer] Rendering... 100%%! (%.4fs)\n", timer.duration());
    if (bvh) { // (CPU path; the BVH is only built on demand now)
      fprintf(stdout, "[PathTracer] BVH traced %llu rays.\n", bvh->total_rays);
      fprintf(stdout, "[PathTracer] Average speed %.4f million rays per second.\n", (double)bvh->total_rays / timer.duration() * 1e-6);
      fprintf(stdout, "[PathTracer] Averaged %f intersection tests per ray.\n", (((double)bvh->total_isects)/bvh->total_rays));
    }

    lock_guard<std::mutex> lk(m_done);
    state = DONE;
    cv_done.notify_one();
  }
}

void RaytracedRenderer::save_image(string filename, ImageBuffer* buffer) {

  if (state != DONE) return;

  if (!buffer)
    buffer = &frameBuffer;

  if (filename == "") {
    time_t rawtime;
    time (&rawtime);

    time_t t = time(nullptr);
    tm *lt = localtime(&t);
    stringstream ss;
    ss << this->filename << "_screenshot_" << lt->tm_mon+1 << "-" << lt->tm_mday << "_" 
      << lt->tm_hour << "-" << lt->tm_min << "-" << lt->tm_sec << ".png";
    filename = ss.str();  
  }

  uint32_t* frame = &buffer->data[0];
  size_t w = buffer->w;
  size_t h = buffer->h;
  uint32_t* frame_out = new uint32_t[w * h];
  for(size_t i = 0; i < h; ++i) {
    memcpy(frame_out + i * w, frame + (h - i - 1) * w, 4 * w);
  }
  
  for (size_t i = 0; i < w * h; ++i) {
    frame_out[i] |= 0xFF000000;
  }

  fprintf(stderr, "[PathTracer] Saving to file: %s... ", filename.c_str());
  lodepng::encode(filename, (unsigned char*) frame_out, w, h);
  fprintf(stderr, "Done!\n");
  
  delete[] frame_out;

  save_sampling_rate_image(filename);
}

void RaytracedRenderer::save_sampling_rate_image(string filename) {
  size_t w = frameBuffer.w;
  size_t h = frameBuffer.h;
  ImageBuffer outputBuffer(w, h);

  for (int x = 0; x < w; x++) {
      for (int y = 0; y < h; y++) {
          float samplingRate = pt->sampleCountBuffer[y * w + x] * 1.0f / pt->ns_aa;

          Color c;
          if (samplingRate <= 0.5) {
              float r = (0.5 - samplingRate) / 0.5;
              c = Color(0.0f, 0.0f, 1.0f) * r + Color(0.0f, 1.0f, 0.0f) * (1.0 - r);
          } else {
              float r = (1.0 - samplingRate) / 0.5;
              c = Color(0.0f, 1.0f, 0.0f) * r + Color(1.0f, 0.0f, 0.0f) * (1.0 - r);
          }
          outputBuffer.update_pixel(c, x, h - 1 - y);
      }
  }
  uint32_t* frame_out = new uint32_t[w * h];
  
  for (size_t i = 0; i < w * h; ++i) {
    uint32_t out_color_hex = 0;
    frame_out[i] = outputBuffer.data.data()[i];
    frame_out[i] |= 0xFF000000;
  }

  lodepng::encode(filename.substr(0,filename.size()-4) + "_rate.png", (unsigned char*) frame_out, w, h);
  
  delete[] frame_out;
}

}  // namespace CGL
