#ifndef CGL_APPLICATION_H
#define CGL_APPLICATION_H

// STL
#include <string>
#include <chrono>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <string>
#include <vector>

// libCGL
#include "CGL/CGL.h"
#include "CGL/renderer.h"
#include "CGL/osdtext.h"

// COLLADA
#include "scene/collada/collada.h"
#include "scene/collada/light_info.h"
#include "scene/collada/sphere_info.h"
#include "scene/collada/polymesh_info.h"
#include "scene/collada/material_info.h"

// MeshEdit
#include "scene/gl_scene/scene.h"
#include "util/halfEdgeMesh.h"
#include "application/meshEdit.h"

// RaytracedRenderer
#include "scene/scene.h"
#include "pathtracer/raytraced_renderer.h"
#include "util/image.h"

// Shared modules
#include "pathtracer/camera.h"
#include "pathtracer/gpu_scene.h"

using namespace std;

namespace CGL {

  class VisualDebugger;

struct AppConfig {

  AppConfig () {

    pathtracer_ns_aa = 1;
    pathtracer_max_ray_depth = 1;
    pathtracer_accumulate_bounces = true;
    pathtracer_ns_area_light = 1;

    pathtracer_ns_diff = 1;
    pathtracer_ns_glsy = 1;
    pathtracer_ns_refr = 1;

    pathtracer_num_threads = 1;
    pathtracer_envmap = NULL;

    pathtracer_samples_per_patch = 32;
    pathtracer_max_tolerance = 0.05f;
    pathtracer_direct_hemisphere_sample = false;

    pathtracer_filename = "";
    pathtracer_lensRadius = 0.0;
    pathtracer_focalDistance = 4.7;
  }

  size_t pathtracer_ns_aa;
  size_t pathtracer_max_ray_depth;
  bool pathtracer_accumulate_bounces; // whether we accumulate light bounce or only sample from the last bounce
  size_t pathtracer_ns_area_light;

  size_t pathtracer_ns_diff;
  size_t pathtracer_ns_glsy;
  size_t pathtracer_ns_refr;

  size_t pathtracer_num_threads;
  HDRImageBuffer* pathtracer_envmap;

  float pathtracer_max_tolerance;
  size_t pathtracer_samples_per_patch;

  bool pathtracer_direct_hemisphere_sample;

  string pathtracer_filename;

  double pathtracer_lensRadius;
  double pathtracer_focalDistance;

  float pathtracer_exposure_ev = 0.0f; ///< -x: image exposure in stops
  bool pathtracer_filmic = false;      ///< -T: ACES filmic tone curve
  float pathtracer_white = 0.0f;       ///< -W: highlight white point (0 = off)
  bool pathtracer_denoise = false;     ///< -D: OptiX AI denoiser on the result
  bool pathtracer_upscale = false;     ///< -U: live mode 2x upscaling (with the denoiser)
  Vector3D pathtracer_sky = Vector3D(0.0); ///< -K: constant sky radiance (GPU)
  float pathtracer_fog_density = 0.0f;     ///< -F: fog density (0 = off, GPU)
  float pathtracer_fog_albedo = 0.9f;      ///< -F: fog scattering albedo
  float pathtracer_fog_g = 0.0f;           ///< -F: fog anisotropy
};

class Application : public Renderer {
 public:

  Application(AppConfig config, bool gl = true);

  ~Application();

  void init();
  void render();
  void resize(size_t w, size_t h);

  std::string name();
  std::string info();

  void cursor_event( float x, float y );
  void scroll_event( float offset_x, float offset_y );
  void mouse_event( int key, int event, unsigned char mods );
  void keyboard_event( int key, int event, unsigned char mods  );

  void load(Collada::SceneInfo* sceneInfo);
  void render_to_file(std::string filename, size_t x, size_t y, size_t dx, size_t dy) { 
    set_up_pathtracer();
    renderer->render_to_file(filename, x, y, dx, dy); 
  }

  void load_camera(std::string filename) {
    camera.load_settings(filename);
    renderer->live_camera_moved(); // the preview restarts from the new view
  }

  enum Mode {
    EDIT_MODE,
    RENDER_MODE,
    VISUALIZE_MODE
  };

private:

  VisualDebugger* debugger;

  Mode mode;

  void to_edit_mode();
  void set_up_pathtracer();

  GLScene::Scene *scene;
  RaytracedRenderer* renderer;
  GPUScene gpu_scene; // data to be copied to GPU

  // View Frustrum Variables.
  // On resize, the aspect ratio is changed. On reset_camera, the position and
  // orientation are reset but NOT the aspect ratio.
  Camera camera;
  Camera canonicalCamera;

  // Set when the scene file has an exact camera (glTF): resize() then keeps
  // the file's field of view instead of the window's pixel focal length.
  bool keep_file_fov = false;
  Collada::CameraInfo file_camera_info;

  size_t screenW;
  size_t screenH;

  // Length of diagonal of bounding box for the mesh.
  // Guranteed to not have the camera occlude with the mes.
  double canonical_view_distance;

  // Rate of translation on scrolling.
  double scroll_rate;

  // Live mode fly controls (UNREVIEWED CLAUDE CODE). Keys are tracked as
  // held / not held because GLFW only reports presses and releases, and the
  // camera should move every frame a key is down, scaled by frame time.
  bool key_held[512] = {};  // indexed by GLFW key code
  double fly_speed = 1.0;   // world units per second, set from the scene size
  std::chrono::steady_clock::time_point last_fly_update;
  void update_fly_camera(); // moves the camera from the held keys

  /*
    Called whenever the camera fov or screenW/screenH changes.
  */
  void set_projection_matrix();

  /**
   * Fills the DrawStyle structs.
   */
  void initialize_style();

  /**
   * Update draw styles properly given the current view distance.
   */
  void update_style();

  /**
   * Reads and combines the current modelview and projection matrices.
   */
  Matrix4x4 get_world_to_3DH();

  // Initialization functions to get the opengl cooking with oil.
  void init_camera(Collada::CameraInfo& camera, const Matrix4x4& transform);
  GLScene::SceneLight *init_light(Collada::LightInfo& light, const Matrix4x4& transform);
  GLScene::SceneObject *init_sphere(Collada::SphereInfo& polymesh, const Matrix4x4& transform);
  GLScene::SceneObject *init_polymesh(Collada::PolymeshInfo& polymesh, const Matrix4x4& transform);
  void init_material(Collada::MaterialInfo& material);

  void set_scroll_rate();

  // Resets the camera to the canonical initial view position.
  void reset_camera();
  /** Zoom: vertical FOV + delta degrees (9 / 0 keys in Render and live mode). */
  void change_fov(double delta_degrees);

  // Rendering functions.
  void update_gl_camera();

  // style for elements that are neither hovered nor selected
  GLScene::DrawStyle defaultStyle;
  GLScene::DrawStyle hoverStyle;
  GLScene::DrawStyle selectStyle;

  // Internal event system //

  float mouseX, mouseY;
  enum e_mouse_button {
    LEFT   = MOUSE_LEFT,
    RIGHT  = MOUSE_RIGHT,
    MIDDLE = MOUSE_MIDDLE
  };

  bool leftDown;
  bool rightDown;
  bool middleDown;

  // Event handling //

  void mouse_pressed(e_mouse_button b);   // Mouse pressed.
  void mouse_released(e_mouse_button b);  // Mouse Released.
  void mouse1_dragged(float x, float y);  // Left Mouse Dragged.
  void mouse2_dragged(float x, float y);  // Right Mouse Dragged.
  void mouse_moved(float x, float y);     // Mouse Moved.

  // OSD text manager //
  OSDText textManager;
  Color text_color;
  vector<int> messages;

  // Coordinate System //
  bool show_coordinates;
  void draw_coordinates();

  // HUD //
  bool show_hud;
  void draw_hud();
  inline void draw_string(float x, float y,
    string str, size_t size, const Color& c);

  // Render-mode info panels (I toggles): settings on the left, performance
  // on the right
  bool show_render_info = true;
  void draw_render_info();
  // P stopped the render: setting keys change values without re-rendering
  // until R (so several can be changed without restarting the GPU each time)
  bool render_held = false;
  // The GPU scene is uploaded once (set_up_pathtracer), at load
  bool pathtracer_ready = false;

  bool gl_window;

  std::string filename;

}; // class Application

} // namespace CGL

  #endif // CGL_APPLICATION_H
