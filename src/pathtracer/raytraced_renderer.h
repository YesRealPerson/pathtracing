#ifndef CGL_RAYTRACER_H
#define CGL_RAYTRACER_H

#include <stack>
#include <chrono>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <vector>
#include <algorithm>

#include "CGL/timer.h"

#include "scene/bvh.h"
#include "pathtracer/camera.h"
#include "pathtracer/sampler.h"
#include "util/image.h"
#include "util/work_queue.h"
#include "pathtracer/intersection.h"

#include "application/renderer.h"

#include "scene/scene.h"
using CGL::SceneObjects::Scene;

#include "scene/environment_light.h"
using CGL::SceneObjects::EnvironmentLight;

using CGL::SceneObjects::BVHNode;
using CGL::SceneObjects::BVHAccel;

#include "pathtracer.h"
#include "pathtracer/gpu_scene.h"
#include "pathtracer/gpu_render.h"
#include "pathtracer/gpu_optix.h"

namespace CGL {

struct WorkItem {

  // Default constructor.
  WorkItem() : WorkItem(0, 0, 0, 0) { }

  WorkItem(int x, int y, int w, int h)
      : tile_x(x), tile_y(y), tile_w(w), tile_h(h) {}

  int tile_x;
  int tile_y;
  int tile_w;
  int tile_h;

};

/**
 * A pathtracer with BVH accelerator and BVH visualization capabilities.
 * It is always in exactly one of the following states:
 * -> INIT: is missing some data needed to be usable, like a camera or scene.
 * -> READY: fully configured, but not rendering.
 * -> VISUALIZE: visualizatiNG BVH aggregate.
 * -> RENDERING: rendering a scene.
 * -> DONE: completed rendering a scene.
 */
class RaytracedRenderer : public OfflineRenderer {
public:

  /**
   * Default constructor.
   * Creates a new pathtracer instance.
   */
  RaytracedRenderer(size_t ns_aa = 1, 
             size_t max_ray_depth = 4, bool is_accumulate_bounces =false, size_t ns_area_light = 1,
             size_t ns_diff = 1, size_t ns_glsy = 1, size_t ns_refr = 1,
             size_t num_threads = 1,
             size_t samples_per_batch = 32,
             float max_tolerance = 0.05f,
             HDRImageBuffer* envmap = NULL,
             bool direct_hemisphere_sample = false,
             string filename = "",
             double lensRadius = 0.25,
             double focalDistance = 4.7);

  /**
   * Destructor.
   * Frees all the internal resources used by the pathtracer.
   */
  ~RaytracedRenderer();

  /**
   * If in the INIT state, configures the pathtracer to use the given scene. If
   * configuration is done, transitions to the READY state.
   * This DOES take ownership of the scene, and therefore deletes it if a new
   * scene is later passed in.
   * \param scene pointer to the new scene to be rendered
   */
  void set_scene(Scene* scene);

  /**
   * If in the INIT state, configures the pathtracer to use the given camera. If
   * configuration is done, transitions to the READY state.
   * This DOES NOT take ownership of the camera, and doesn't delete it ever.
   * \param camera the camera to use in rendering
   */
  void set_camera(Camera* camera);

  /**
   * Scene data already uploaded to the GPU. Does NOT take ownership.
   * start_raytracing renders from this (GPU-only).
   */
  void set_gpu_scene(GPUScene* gs);

  /**
   * Exposure in stops (the -x option): the image is scaled by 2^ev before
   * gamma / clamping. 0 = unchanged.
   */
  void set_exposure(float ev) { pt->exposure = powf(2.0f, ev); }

  /**
   * Use the ACES filmic tone curve instead of clipping highlights (-T).
   */
  void set_filmic(bool on) { pt->filmic = on; }

  /**
   * Run the OptiX AI denoiser on the GPU render before display / saving (-D).
   */
  void set_denoise(bool on) { denoise = on; }

  /**
   * Live mode 2x upscaling (-U, U key): while the denoiser is on, trace at
   * half the window size in each direction and let OptiX's temporal upscaling
   * denoiser fill in the rest (the DLSS Super Resolution idea).
   */
  void set_upscale(bool on) { upscale = on; }

  /** Constant sky radiance for rays that leave the scene (-K, GPU only). */
  void set_sky(const Vector3D &s) { sky = s; }

  /**
   * Homogeneous fog filling the scene's bounding box (-F, GPU only).
   * density: optical thickness across the box diagonal (0 = off);
   * albedo: fraction of light scattered rather than absorbed, per channel;
   * g: Henyey-Greenstein anisotropy in (-1, 1), > 0 scatters forward.
   */
  void set_fog(float density, const Vector3D &albedo, float g) {
    fog_density = density;
    fog_albedo = albedo;
    fog_g = g;
  }

  /**
   * Highlight compression white point (-W): brightness at this value maps to
   * white and brighter values roll off smoothly, hue kept. 0 = off.
   */
  void set_white(float w) { pt->white = w; }

  /**
   * Sets the pathtracer's frame size. If in a running state (VISUALIZE,
   * RENDERING, or DONE), transitions to READY b/c a changing window size
   * would invalidate the output. If in INIT and configuration is done,
   * transitions to READY.
   * \param width width of the frame
   * \param height height of the frame
   */
  void set_frame_size(size_t width, size_t height);

  /**
   * Update result on screen.
   * If the pathtracer is in RENDERING or DONE, it will display the result in
   * its frame buffer. If the pathtracer is in VISUALIZE mode, it will draw
   * the BVH visualization with OpenGL.
   */
  void update_screen();

  /**
   * Transitions from any running state to READY.
   */
  void stop();

  /**
   * If the pathtracer is in READY, delete all internal data, transition to INIT.
   */
  void clear();

  /**
   * If the pathtracer is in RENDER, set the camera focal distance to the vector.
   */
  void autofocus(Vector2D loc);

  /**
   * If the pathtracer is in READY, transition to VISUALIZE.
   */
  void start_visualizing();

  /**
   * If the pathtracer is in READY, transition to RENDERING.
   */
  void start_raytracing();

  /**
   * Live (interactive) mode, GPU only (UNREVIEWED CLAUDE CODE). From READY,
   * renders a few samples every displayed frame on the calling (GUI) thread,
   * accumulating while the camera is still. stop_live() leaves it, keeping the
   * last image as a finished render (DONE).
   */
  /**
   * preview = Edit mode's view: the same fly-around live loop, but camera rays
   * only, shaded like PathTracer::normal_shading / debug_shading (no lighting,
   * no denoiser or upscaling, neutral tone mapping, at most 16 spp).
   */
  void start_live(bool preview = false);
  bool is_preview() const { return state == LIVE && live_preview; }
  void stop_live();
  /**
   * P key: stop tracing but keep the image on screen. A full render ends
   * early (the GPU thread finishes the current sample, shows the partial
   * image and goes to DONE, so S still saves it); live mode is left as with F.
   */
  void stop_render();
  bool is_live() const { return state == LIVE; }

  /** What the on-screen info panels show (Application::draw_render_info). */
  struct RenderInfo {
    bool active = false;      ///< rendering, finished or live (something on screen)
    bool live = false;
    bool preview = false;     ///< Edit mode's normal-shaded preview
    bool rendering = false;   ///< full render still running
    int spp_done = 0;         ///< samples per pixel so far (passes; adaptive
                              ///< sampling may stop some pixels sooner)
    int spp_target = 0;       ///< -s
    int area_samples = 0;     ///< -l: light samples per hit
    int max_depth = 0;        ///< -m: bounces
    int trace_w = 0, trace_h = 0; ///< size actually traced
    int out_w = 0, out_h = 0;     ///< size shown
    bool denoise = false;
    bool upscale = false;         ///< upscaling requested (-U / U)
    bool upscale_active = false;  ///< ...and actually running (live + denoiser)
    float fog = 0.f;              ///< fog density in use (0 = off)
    float fog_albedo = 0.f;       ///< fog albedo (grey)
    float fog_g = 0.f;            ///< fog anisotropy
    double fps = 0.0;             ///< frames drawn per second
    double ms_per_spp = 0.0;      ///< live mode: tracing cost of one sample
  };
  RenderInfo render_info() const;
  /** The camera moved: the next live frame starts accumulating from zero. */
  void live_camera_moved() { live_reset = true; }
  /**
   * Turn the OptiX denoiser on / off (G). Live mode: from the next frame. A
   * render in progress: from its next display update. A finished render: its
   * image is read back from the GPU again, denoised or not, and re-shown.
   */
  void toggle_denoise();
  /** Live mode: toggle the firefly clamp / the fixed random sequence. */
  void toggle_live_clamp();
  void toggle_live_fixed_seed();
  /** Turn live mode's 2x upscaling on / off (see set_upscale). */
  void toggle_upscale();
  /**
   * Turn the fog on / off (Y). Without -F, turning it on uses
   * density 1, albedo 0.9, g 0.6.
   */
  void toggle_fog();
  /**
   * Fog density x factor (1 / 2 keys) and albedo + delta, clamped to [0, 1]
   * (3 / 4 keys), and anisotropy g + delta, clamped to [-0.9, 0.9] (5 / 6
   * keys). Each turns the fog on first if it's off.
   */
  void adjust_fog_density(float factor);
  void adjust_fog_albedo(float delta);
  void adjust_fog_g(float delta);

  void render_to_file(std::string filename, size_t x, size_t y, size_t dx, size_t dy);

  void raytrace_cell(ImageBuffer& buffer);

  /**
   * If the pathtracer is in VISUALIZE, handle key presses to traverse the bvh.
   */
  void key_press(int key);

  /**
   * Save rendered result to png file.
   */
  void save_image(std::string filename="", ImageBuffer* buffer=NULL);

  /**
   * Save sampling rates to png file.
   */
  void save_sampling_rate_image(std::string filename);

 private:

  /**
   * Used in initialization.
   */
  bool has_valid_configuration();

  /**
   * Render the full frame on the GPU (synchronously) and transition to DONE.
   */
  void raytrace_gpu();

  /**
   * Build acceleration structures.
   */
  void build_accel();

  /**
   * Build the CPU BVH if it hasn't been built yet. Only the visualizer and
   * autofocus need it; GPU rendering uses GPUScene's own BVH.
   */
  void ensure_accel();

  /**
   * Visualize acceleration structures.
   */
  void visualize_accel() const;

  void visualize_cell() const;

  /**
   * Raytrace a tile of the scene and update the frame buffer. Is run
   * in a worker thread.
   */
  void raytrace_tile(int tile_x, int tile_y, int tile_w, int tile_h);

  /**
   * Implementation of a ray tracer worker thread
   */
  void worker_thread();

  enum State {
    INIT,               ///< to be initialized
    READY,              ///< initialized ready to do stuff
    VISUALIZE,          ///< visualizing BVH accelerator aggregate
    RENDERING,          ///< started but not completed raytracing
    DONE,               ///< started and completed raytracing
    LIVE                ///< interactive GPU rendering, one batch per frame
  };

  /** Copies -s, -m, -l, -a etc. into gpu_scene before a GPU render. */
  void sync_gpu_settings();
  /** One live-mode frame: trace, denoise, tone map, draw (GUI thread). */
  void live_frame();

  std::atomic<int> gpu_spp_done{0}; ///< full GPU render: samples finished so far
  // Display rate for the info panel: frames drawn by update_screen, smoothed
  int fps_frames = 0;
  double fps_value = 0.0;
  std::chrono::steady_clock::time_point fps_timer = std::chrono::steady_clock::now();

  PathTracer *pt;

  // Configurables //

  std::atomic<State> state; ///< current state (written by the GPU render thread too)
  Scene* scene;         ///< current scene
  Camera* camera;       ///< current camera

  // GPU //
  GPUScene* gpu_scene = nullptr; ///< not owned
  GPURenderBuffers gpu_buffers;  ///< owned; device frame buffer + RNG states
  std::thread gpu_thread;        ///< runs raytrace_gpu(); joined by stop()
  GPUOptixState* optix = nullptr; ///< owned; created by set_gpu_scene (UNREVIEWED CLAUDE CODE)
  std::atomic<bool> denoise{false}; ///< -D / G: show / save the OptiX-denoised image
                                   ///< (read by the GPU render thread too)
  bool upscale = false;           ///< -U: live mode renders at half size, upscaled 2x
  /// -f with -D -U: the windowless render also traces at half size and lets
  /// the denoiser upscale 2x (set by render_to_file). (UNREVIEWED CLAUDE CODE)
  bool file_upscale = false;
  Vector3D sky;                   ///< -K: constant sky radiance (0 = black)
  float fog_density = 0.f;        ///< -F: see set_fog
  Vector3D fog_albedo = Vector3D(1.f);
  float fog_g = 0.f;
  bool fog_on = true;             ///< Y: fog shown (when fog_density > 0)
  void show_finished_gpu_image(); ///< re-read a finished render (see toggle_denoise)
  void fog_turn_on();             ///< fog_on, with a default density if none
  void fog_changed();             ///< push fog settings to the GPU, restart live

  // Live mode //
  bool live_preview = false;      ///< live mode is the Edit-mode preview
  bool live_reset = true;         ///< camera moved: restart accumulation next frame
  bool live_show = true;          ///< frameBuffer needs a re-tone-map
  bool live_dn_reset = true;      ///< temporal denoiser: start a new sequence (no history)
  bool live_clamp = true;         ///< clamp firefly samples (C in live mode)
  bool live_fixed_seed = true;    ///< same random sequence after every move (V in live mode)
  int live_spp = 0;               ///< samples per pixel since the camera last moved
  double live_ms_per_spp = 0.0;   ///< smoothed tracing cost of one sample per pixel
  int live_stats_frames = 0;      ///< frames since the last status line
  std::chrono::steady_clock::time_point live_stats_timer;

  // Integration state //

  vector<int> tile_samples; ///< current sample rate for tile
  size_t num_tiles_w;       ///< number of tiles along width of the image
  size_t num_tiles_h;       ///< number of tiles along height of the image

  size_t frame_w, frame_h;

  double lensRadius;
  double focalDistance;

  // Components //

  BVHAccel* bvh;                 ///< BVH accelerator aggregate
  ImageBuffer frameBuffer;       ///< frame buffer
  Timer timer;                   ///< performance test timer

  std::vector<int> sampleCountBuffer;   ///< sample count buffer

  // Internals //

  size_t numWorkerThreads;
  size_t imageTileSize;

  std::atomic<bool> continueRaytracing{false}; ///< rendering should continue (cleared by stop())
  std::vector<std::thread*> workerThreads;  ///< pool of worker threads
  std::atomic<int> workerDoneCount;         ///< worker threads management
  WorkQueue<WorkItem> workQueue;            ///< queue of work for the workers
  std::condition_variable cv_done;
  std::mutex m_done;
  size_t tilesDone;
  size_t tilesTotal;

  // Visualizer Controls //

  std::stack<BVHNode*> selectionHistory;  ///< node selection history
  std::vector<LoggedRay> rayLog;          ///< ray tracing log
  bool show_rays;                         ///< show rays from raylog
  
  std::string filename;
};

}  // namespace CGL

#endif  // CGL_RAYTRACER_H
