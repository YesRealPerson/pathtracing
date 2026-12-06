#include "application.h"

#include "scene/gl_scene/ambient_light.h"
#include "scene/gl_scene/environment_light.h"
#include "scene/gl_scene/directional_light.h"
#include "scene/gl_scene/area_light.h"
#include "scene/gl_scene/point_light.h"
#include "scene/gl_scene/spot_light.h"
#include "scene/gl_scene/sphere.h"
#include "scene/gl_scene/mesh.h"
#include "scene/gl_scene/tri_mesh.h"

using Collada::CameraInfo;
using Collada::LightInfo;
using Collada::MaterialInfo;
using Collada::PolymeshInfo;
using Collada::SceneInfo;
using Collada::SphereInfo;

namespace CGL {

Application::Application(AppConfig config, bool gl) {
  gl_window = gl;
  renderer = new RaytracedRenderer (
    config.pathtracer_ns_aa,
    config.pathtracer_max_ray_depth,
    config.pathtracer_accumulate_bounces,
    config.pathtracer_ns_area_light,
    config.pathtracer_ns_diff,
    config.pathtracer_ns_glsy,
    config.pathtracer_ns_refr,
    config.pathtracer_num_threads,
    config.pathtracer_samples_per_patch,
    config.pathtracer_max_tolerance,
    config.pathtracer_envmap,
    config.pathtracer_direct_hemisphere_sample,
    config.pathtracer_filename,
    config.pathtracer_lensRadius,
    config.pathtracer_focalDistance
  );
  renderer->set_exposure(config.pathtracer_exposure_ev);
  renderer->set_filmic(config.pathtracer_filmic);
  renderer->set_white(config.pathtracer_white);
  renderer->set_denoise(config.pathtracer_denoise);
  renderer->set_upscale(config.pathtracer_upscale);
  renderer->set_sky(config.pathtracer_sky);
  renderer->set_fog(config.pathtracer_fog_density, Vector3D(config.pathtracer_fog_albedo),
                    config.pathtracer_fog_g);
  filename = config.pathtracer_filename;
}

Application::~Application() {

  delete debugger;

  delete renderer;

}

void visual_debugger(GLScene::Scene** parent_scene, Application::Mode* current_mode);

void Application::init() {
  if (gl_window) {

    debugger = new VisualDebugger(&this->scene, (int*)&this->mode);

    textManager.init(use_hdpi);
    text_color = Color(1.0, 1.0, 1.0);

    // Setup all the basic internal state to default values,
    // as well as some basic OpenGL state (like depth testing
    // and lighting).

    // Set the integer bit vector representing which keys are down.
    leftDown   = false;
    rightDown  = false;
    middleDown = false;

    show_coordinates = true;
    show_hud = true;

    // Lighting needs to be explicitly enabled.
    glEnable(GL_LIGHTING);

    // Enable anti-aliasing and circular points.
    glEnable( GL_LINE_SMOOTH );
    glEnable( GL_POLYGON_SMOOTH );
    glEnable(GL_POINT_SMOOTH);
    glHint( GL_LINE_SMOOTH_HINT, GL_NICEST );
    glHint( GL_POLYGON_SMOOTH_HINT, GL_NICEST );
    glHint(GL_POINT_SMOOTH_HINT,GL_NICEST);

    // Initialize styles (colors, line widths, etc.) that will be used
    // to draw different types of mesh elements in various situations.
    initialize_style();
  }

  mode = EDIT_MODE;
  scene = nullptr;


  // Make a dummy camera so resize() doesn't crash before the scene has been
  // loaded.
  // NOTE: there's a chicken-and-egg problem here, because loadScene
  // requires init, and init requires init_camera (which is only called by
  // loadScene).
  screenW = 800; screenH = 600; // Default value
  CameraInfo cameraInfo;
  cameraInfo.hFov = 50;
  cameraInfo.vFov = 35;
  cameraInfo.nClip = 0.01;
  cameraInfo.fClip = 100;
  camera.configure(cameraInfo, screenW, screenH);
}

void Application::initialize_style() {
  // Colors.
  defaultStyle.halfedgeColor = Color( 0.3, 0.3, 0.3);
    hoverStyle.halfedgeColor = Color( 0.6, 0.6, 0.6);
   selectStyle.halfedgeColor = Color( 1.0, 1.0, 1.0);

  defaultStyle.faceColor = Color( 0.3, 0.3, 0.3);
    hoverStyle.faceColor = Color( 0.6, 0.6, 0.6);
   selectStyle.faceColor = Color( 1.0, 1.0, 1.0);

  defaultStyle.edgeColor = Color( 0.3, 0.3, 0.3);
    hoverStyle.edgeColor = Color( 0.6, 0.6, 0.6);
   selectStyle.edgeColor = Color( 1.0, 1.0, 1.0);

  defaultStyle.vertexColor = Color( 0.3, 0.3, 0.3);
    hoverStyle.vertexColor = Color( 0.6, 0.6, 0.6);
   selectStyle.vertexColor = Color( 1.0, 1.0, 1.0);

  // Primitive sizes.
  defaultStyle.strokeWidth = 1.0;
    hoverStyle.strokeWidth = 2.0;
   selectStyle.strokeWidth = 2.0;

  defaultStyle.vertexRadius = 4.0;
    hoverStyle.vertexRadius = 8.0;
   selectStyle.vertexRadius = 8.0;
}

void Application::update_style() {

  float view_distance = (camera.position() - camera.view_point()).norm();
  float scale_factor = canonical_view_distance / view_distance;

    hoverStyle.strokeWidth = 2.0 * scale_factor;
   selectStyle.strokeWidth = 2.0 * scale_factor;

    hoverStyle.vertexRadius = 8.0 * scale_factor;
   selectStyle.vertexRadius = 8.0 * scale_factor;
}

void Application::render() {
  if (renderer->is_live()) // live mode and the Edit-mode preview
    update_fly_camera();
  update_gl_camera();
  switch (mode) {
    case EDIT_MODE:   // GPU preview: the live loop with normal shading
    case RENDER_MODE:
      renderer->update_screen();
      if (show_render_info) draw_render_info();
      break;
    case VISUALIZE_MODE:
      if (show_coordinates) draw_coordinates();
      renderer->update_screen();
      break;
  }

  debugger->render();
}

void Application::update_gl_camera() {

  // Call resize() every time we draw, since it doesn't seem
  // to get called by the Viewer upon initial window creation
  // (this should probably be fixed!).
  GLint view[4];
  glGetIntegerv(GL_VIEWPORT, view);
  if (view[2] != screenW || view[3] != screenH) {
    resize(view[2], view[3]);
  }

  // Control the camera to look at the mesh.
  glMatrixMode(GL_MODELVIEW);
  glLoadIdentity();

  const Vector3D& c = camera.position();
  const Vector3D& r = camera.view_point();
  const Vector3D& u = camera.up_dir();

  gluLookAt(c.x, c.y, c.z,
            r.x, r.y, r.z,
            u.x, u.y, u.z);
}

void Application::resize(size_t w, size_t h) {
  screenW = w;
  screenH = h;
  if (keep_file_fov) {
    // Re-fit the file's FOV to the new aspect ratio (position is untouched).
    camera.configure(file_camera_info, w, h);
    canonicalCamera.configure(file_camera_info, w, h);
  } else {
    camera.set_screen_size(w, h);
  }
  if (gl_window) {
    textManager.resize(w, h);
    set_projection_matrix();
  }

  if (pathtracer_ready) {
    renderer->set_frame_size(w, h); // stays live (preview or not) if it was
  }
}

void Application::set_projection_matrix() {
  glMatrixMode(GL_PROJECTION);
  glLoadIdentity();
  gluPerspective(camera.v_fov(),
                 camera.aspect_ratio(),
                 camera.near_clip(),
                 camera.far_clip());
}

string Application::name() {
  return "renderer";
}

string Application::info() {
  switch (mode) {
    case EDIT_MODE:
      return "Preview";
      break;
    case RENDER_MODE:
    case VISUALIZE_MODE:
      return "renderer";
      break;
  }
  return "";
}

void Application::load(SceneInfo* sceneInfo) {

  vector<Collada::Node>& nodes = sceneInfo->nodes;
  vector<GLScene::SceneLight *> lights;
  vector<GLScene::SceneObject *> objects;

  // save camera position to update camera control later
  CameraInfo *c = nullptr;
  Vector3D c_pos = Vector3D();
  Vector3D c_dir = Vector3D();

  int len = nodes.size();
  for (int i = 0; i < len; i++) {
    Collada::Node& node = nodes[i];
    Collada::Instance *instance = node.instance;
    const Matrix4x4& transform = node.transform;

    switch(instance->type) {
      case Collada::Instance::CAMERA:
        c = static_cast<CameraInfo*>(instance);
        c_pos = (transform * Vector4D(c_pos,1)).to3D();
        c_dir = (transform * Vector4D(c->view_dir,1)).to3D().unit();
        init_camera(*c, transform);
        break;
      case Collada::Instance::LIGHT:
      {
        lights.push_back(
          init_light(static_cast<LightInfo&>(*instance), transform));
        break;
      }
      case Collada::Instance::SPHERE:
        objects.push_back(
          init_sphere(static_cast<SphereInfo&>(*instance), transform));
        break;
      case Collada::Instance::POLYMESH:
        objects.push_back(
          init_polymesh(static_cast<PolymeshInfo&>(*instance), transform));
        break;
      case Collada::Instance::TRIMESH:
        objects.push_back(new GLScene::TriMesh(
          static_cast<Collada::TriMeshInfo&>(*instance), transform));
        break;
      case Collada::Instance::MATERIAL:
        init_material(static_cast<MaterialInfo&>(*instance));
        break;
     }
  }

  scene = new GLScene::Scene(objects, lights);
  scene->textures = sceneInfo->textures;

  const BBox& bbox = scene->get_bbox();
  if (!bbox.empty()) {

    Vector3D target = bbox.centroid();
    canonical_view_distance = bbox.extent.norm() / 2 * 1.5;

    double view_distance = canonical_view_distance * 2;
    double min_view_distance = canonical_view_distance / 10.0;
    double max_view_distance = canonical_view_distance * 20.0;

    if (c && c->has_world_pose) {
      // Exact camera from the file (glTF). The camera is an orbit camera, so
      // put the orbit target straight ahead of the saved position; the view
      // then starts exactly where the file says and orbits around that point.
      c_dir = -c->world_view_dir.unit();  // direction from target to camera
      view_distance = canonical_view_distance;
      target = c->world_position - c_dir * view_distance;
      keep_file_fov = true;
      file_camera_info = *c;
    }

    canonicalCamera.place(target,
                          acos(c_dir.y),
                          atan2(c_dir.x, c_dir.z),
                          view_distance,
                          min_view_distance,
                          max_view_distance);

    camera.place(target,
                acos(c_dir.y),
                atan2(c_dir.x, c_dir.z),
                view_distance,
                min_view_distance,
                max_view_distance);

    set_scroll_rate();
  }

  // set default draw styles for meshEdit -
  scene->set_draw_styles(&defaultStyle, &hoverStyle, &selectStyle);

  // Edit mode is a GPU preview (normal shading, fly around), so the GPU
  // scene is uploaded now, once. Without a window (-f) render_to_file does it.
  if (gl_window) {
    set_up_pathtracer();
    renderer->start_live(true);
    last_fly_update = std::chrono::steady_clock::now();
  }

}

void Application::init_camera(CameraInfo& cameraInfo,
                              const Matrix4x4& transform) {
  camera.configure(cameraInfo, screenW, screenH);
  canonicalCamera.configure(cameraInfo, screenW, screenH);
  if (gl_window)
    set_projection_matrix();
}

void Application::reset_camera() {
  camera.copy_placement(canonicalCamera);
}

void Application::change_fov(double delta_degrees) {
  camera.set_v_fov(camera.v_fov() + delta_degrees);
  if (keep_file_fov) {
    // resize() re-fits the file's FOV, so make the new one stick
    file_camera_info.vFov = camera.v_fov();
    file_camera_info.hFov = camera.h_fov();
  }
  if (gl_window)
    set_projection_matrix();
  fprintf(stdout, "\n[Camera] FOV %.1f deg vertical, %.1f deg horizontal\n",
          camera.v_fov(), camera.h_fov());
  fflush(stdout);
}

GLScene::SceneLight *Application::init_light(LightInfo& light,
                                        const Matrix4x4& transform) {
  switch(light.light_type) {
    case Collada::LightType::NONE:
      break;
    case Collada::LightType::AMBIENT:
      return new GLScene::AmbientLight(light);
    case Collada::LightType::DIRECTIONAL:
      return new GLScene::DirectionalLight(light, transform);
    case Collada::LightType::AREA:
      return new GLScene::AreaLight(light, transform);
    case Collada::LightType::POINT:
      return new GLScene::PointLight(light, transform);
    case Collada::LightType::SPOT:
      return new GLScene::SpotLight(light, transform);
    default:
      break;
  }
  return nullptr;
}

/**
 * The transform is assumed to be composed of translation, rotation, and
 * scaling, where the scaling is uniform across the three dimensions; these
 * assumptions are necessary to ensure the sphere is still spherical. Rotation
 * is ignored since it's a sphere, translation is determined by transforming the
 * origin, and scaling is determined by transforming an arbitrary unit vector.
 */
GLScene::SceneObject *Application::init_sphere(
    SphereInfo& sphere, const Matrix4x4& transform) {
  const Vector3D& position = (transform * Vector4D(0, 0, 0, 1)).projectTo3D();
  double scale = (transform * Vector4D(1, 0, 0, 0)).to3D().norm();
  return new GLScene::Sphere(sphere, position, scale);
}

GLScene::SceneObject *Application::init_polymesh(
    PolymeshInfo& polymesh, const Matrix4x4& transform) {
  return new GLScene::Mesh(polymesh, transform);
}

// Live mode: move the camera by the WASD / Q / E keys held down, scaled by
// the time since the last frame so speed doesn't depend on the frame rate.
// (UNREVIEWED CLAUDE CODE)
void Application::update_fly_camera() {
  auto now = std::chrono::steady_clock::now();
  double dt = std::chrono::duration<double>(now - last_fly_update).count();
  last_fly_update = now;
  dt = std::min(dt, 0.1); // after a stall, don't jump far

  // GLFW key codes for letters are their uppercase ASCII values
  double right = (key_held['D'] ? 1 : 0) - (key_held['A'] ? 1 : 0);
  double forward = (key_held['W'] ? 1 : 0) - (key_held['S'] ? 1 : 0);
  double up = (key_held['E'] ? 1 : 0) - (key_held['Q'] ? 1 : 0);
  if (right == 0 && forward == 0 && up == 0)
    return;

  const bool fast = key_held[340] || key_held[344]; // GLFW_KEY_LEFT_SHIFT / RIGHT_SHIFT
  const double step = fly_speed * (fast ? 4.0 : 1.0) * dt;
  camera.fly(right * step, up * step, forward * step);
  renderer->live_camera_moved();
}

void Application::set_scroll_rate() {
  scroll_rate = canonical_view_distance / 10;
  // Live mode: cross a quarter of the scene's view distance per second
  fly_speed = canonical_view_distance / 4;
}

void Application::init_material(MaterialInfo& material) {
  // TODO : Support Materials.
}

void Application::cursor_event(float x, float y) {
  if (leftDown && !middleDown && !rightDown) {
    mouse1_dragged(x, y);
  } else if (!leftDown && !middleDown && rightDown) {
    mouse2_dragged(x, y);
  } else if (!leftDown && !middleDown && !rightDown) {
    mouse_moved(x, y);
  }

  mouseX = x;
  mouseY = y;
}

void Application::scroll_event(float offset_x, float offset_y) {

  update_style();

  switch(mode) {
    case VISUALIZE_MODE:
      camera.move_forward(-offset_y * scroll_rate);
      break;
    case EDIT_MODE:
    case RENDER_MODE:
      if (renderer->is_live()) {
        // Live mode: the wheel sets the fly speed
        fly_speed *= pow(1.25, offset_y);
        fprintf(stdout, "\n[Live] Fly speed %.3g units/s\n", fly_speed);
        fflush(stdout);
      }
      break;
  }
}

void Application::mouse_event(int key, int event, unsigned char mods) {
  switch(event) {
    case EVENT_PRESS:
      switch(key) {
        case MOUSE_LEFT:
          mouse_pressed(LEFT);
          break;
        case MOUSE_RIGHT:
          mouse_pressed(RIGHT);
          break;
        case MOUSE_MIDDLE:
          mouse_pressed(MIDDLE);
          break;
      }
      break;
    case EVENT_RELEASE:
      switch(key) {
        case MOUSE_LEFT:
          mouse_released(LEFT);
          break;
        case MOUSE_RIGHT:
          mouse_released(RIGHT);
          break;
        case MOUSE_MIDDLE:
          mouse_released(MIDDLE);
          break;
      }
      break;
  }
}

void Application::keyboard_event(int key, int event, unsigned char mods) {
  // Held keys for live mode's fly controls (presses, repeats and releases
  // all arrive here)
  if (key >= 0 && key < (int)(sizeof(key_held) / sizeof(key_held[0]))) {
    if (event == EVENT_PRESS) key_held[key] = true;
    else if (event == EVENT_RELEASE) key_held[key] = false;
  }

  // Live mode keys (UNREVIEWED CLAUDE CODE). WASD / Q / E / Shift are read
  // every frame from key_held by update_fly_camera, so they aren't here.
  if (mode == RENDER_MODE && renderer->is_live()) {
    if (event != EVENT_PRESS) return;
    switch (key) {
      case 'F': // leave live mode, keeping the last image
        renderer->stop_live();
        break;
      case 'R': // full-quality render from the current view
        render_held = false;
        renderer->stop();
        renderer->start_raytracing();
        break;
      case 'P': // stop: leave live mode, keep the image, hold re-renders
        renderer->stop_render();
        render_held = true;
        break;
      case 'I':
        show_render_info = !show_render_info;
        break;
      case 'G':
        renderer->toggle_denoise();
        break;
      case 'C': // firefly clamp on / off
        renderer->toggle_live_clamp();
        break;
      case 'V': // fixed random sequence on / off
        renderer->toggle_live_fixed_seed();
        break;
      case 'U': // 2x upscaling (render at half size) on / off
        renderer->toggle_upscale();
        break;
      case 'Y': // fog on / off
      case '1': case '2': // fog density
      case '3': case '4': // fog albedo
      case '5': case '6': // fog anisotropy
        renderer->key_press(key);
        break;
      case ' ':
        reset_camera();
        renderer->live_camera_moved();
        break;
      case '9': case '0': // zoom in (narrower FOV) / out
        change_fov(key == '9' ? -5.0 : 5.0);
        renderer->live_camera_moved();
        break;
      // exposure / tone curve: same as in a finished render
      case 'Z': case 'X': case 'T': case 'N': case 'M':
        renderer->key_press(key);
        break;
    }
    return;
  }

  switch (mode) {
    case RENDER_MODE:
      if (event == EVENT_PRESS) {
        switch (key) {
          case 'f': case 'F': // fly around in live mode (GPU)
            render_held = false;
            renderer->stop();
            renderer->start_live();
            last_fly_update = std::chrono::steady_clock::now();
            break;
          case 'e': case 'E':
            to_edit_mode();
            break;
          case 'v': case 'V':
            renderer->stop();
            renderer->start_visualizing();
            mode = VISUALIZE_MODE;
            break;
          case 's': case 'S':
            renderer->save_image();
            break;
          case '[': case ']':
          case '+': case '=':
          case '-': case '_':
          case '.': case '>':
          case ',': case '<':
          case 'h': case 'H':
          case 'k': case 'K':
          case 'l': case 'L':
          case ';': case '\'':
          case 'y': case 'Y': // fog on / off
          case '1': case '2': // fog density
          case '3': case '4': // fog albedo
          case '5': case '6': // fog anisotropy
            if (render_held) { // stopped with P: just change the value
              renderer->key_press(key);
              break;
            }
            renderer->stop();
            renderer->key_press(key);
            renderer->start_raytracing();
            break;
          case 'g': case 'G': // denoiser on / off: no re-render needed
            renderer->toggle_denoise();
            break;
          case 'p': case 'P': // stop the render, keep the image so far
            renderer->stop_render();
            render_held = true;
            break;
          case 'i': case 'I':
            show_render_info = !show_render_info;
            break;
          case 'C':
          // exposure / tone curve: display only, no re-render
          case 'z': case 'Z':
          case 'x': case 'X':
          case 't': case 'T':
          case 'n': case 'N':
          case 'm': case 'M':
            renderer->key_press(key);
            break;
          case 'r': case 'R':
            render_held = false;
            renderer->stop();
            renderer->start_raytracing();
            break;
          case 'd': case 'D':
            camera.dump_settings(filename + "_cam_settings.txt");
            break;
          case '9': case '0': // zoom in (narrower FOV) / out, re-render
            if (render_held) {
              change_fov(key == '9' ? -5.0 : 5.0);
              break;
            }
            renderer->stop();
            change_fov(key == '9' ? -5.0 : 5.0);
            renderer->start_raytracing();
            break;
        }
      }
      break;
    case VISUALIZE_MODE:
      if (event == EVENT_PRESS) {
        switch(key) {
          case 'e': case 'E':
            to_edit_mode();
            break;
          case 'r': case 'R':
            renderer->stop();
            renderer->start_raytracing();
            mode = RENDER_MODE;
            break;
          case ' ':
            reset_camera();
            break;
          default:
            renderer->key_press(key);
        }
      }
      break;
    case EDIT_MODE:
      // Preview (normal shading). WASD / Q / E move (update_fly_camera), so
      // they aren't here. The setting keys only change values (shown in the
      // info panel) for the next full render.
      if (event == EVENT_PRESS) {
        switch(key) {
          case 'r': case 'R': // full render from here
            renderer->stop();
            mode = RENDER_MODE;
            render_held = false;
            renderer->start_raytracing();
            break;
          case 'f': case 'F': // live mode with lighting
            renderer->stop();
            mode = RENDER_MODE;
            render_held = false;
            renderer->start_live();
            last_fly_update = std::chrono::steady_clock::now();
            break;
          case 'v': case 'V':
            renderer->stop();
            renderer->start_visualizing();
            mode = VISUALIZE_MODE;
            break;
          case ' ':
            reset_camera();
            renderer->live_camera_moved();
            break;
          case 'i': case 'I':
            show_render_info = !show_render_info;
            break;
          case '9': case '0': // zoom in (narrower FOV) / out
            change_fov(key == '9' ? -5.0 : 5.0);
            renderer->live_camera_moved();
            break;
          case '[': case ']':
          case '+': case '=':
          case '-': case '_':
          case '.': case '>':
          case ',': case '<':
          case 'y': case 'Y': // fog on / off, for the next render
          case '1': case '2': // fog density, for the next render
          case '3': case '4': // fog albedo, for the next render
          case '5': case '6': // fog anisotropy, for the next render
            renderer->key_press(key);
            break;
          case 'k': case 'K': // lens radius / focal distance show in the preview
          case 'l': case 'L':
          case ';': case '\'':
            renderer->key_press(key);
            renderer->live_camera_moved();
            break;
          default:
            break;
        }
      }
      break;
  }
}

void Application::mouse_pressed(e_mouse_button b) {
  switch (b) {
    case LEFT:
      if (mode == EDIT_MODE) {
        if (scene->has_hover()) {
          scene->confirm_selection();
        } else {
          scene->invalidate_selection();
        }
      } else if (mode == RENDER_MODE && renderer->render_cell) {
        renderer->cell_tl = Vector2D(mouseX, screenH - mouseY);
        renderer->cell_br = renderer->cell_tl;
      }
      leftDown = true;
      break;
    case RIGHT:
      rightDown = true;
      break;
    case MIDDLE:
      middleDown = true;
      break;
  }
}

void Application::mouse_released(e_mouse_button b) {
  switch (b) {
    case LEFT:
      leftDown = false;
      if (mode == RENDER_MODE && renderer->render_cell) {
        Vector2D tl(max(0.f,min(renderer->cell_tl.x,renderer->cell_br.x)),
                    max(0.f,min(renderer->cell_tl.y,renderer->cell_br.y)));
        Vector2D br(min((float)screenW,max(renderer->cell_tl.x,renderer->cell_br.x)),
                    min((float)screenH,max(renderer->cell_tl.y,renderer->cell_br.y)));
        renderer->cell_tl = tl;
        renderer->cell_br = br;
        cout << "[renderer] Selected cell measures " << (int)(br.x-tl.x) << "x" << (int)(br.y-tl.y) << " pixels" << endl;
        renderer->stop();
        renderer->start_raytracing();
      }
      break;
    case RIGHT:
      if (mode == RENDER_MODE && !renderer->is_live()) {
        renderer->autofocus(Vector2D(mouseX, screenH - mouseY));
        renderer->stop();
        renderer->start_raytracing();
      }
      rightDown = false;
      break;
    case MIDDLE:
      middleDown = false;
      break;
  }
}

/*
  When in edit mode and there is a selection, move the selection.
  When in visualization mode, rotate.
*/
void Application::mouse1_dragged(float x, float y) {
  if (renderer->is_live()) { // live mode and the Edit-mode preview
    // Live mode: look around from where the camera is (same angle scale as
    // the orbit drag below)
    float dx = (x - mouseX);
    float dy = (y - mouseY);
    camera.look_by(-dy * (PI / screenH), -dx * (PI / screenW));
    renderer->live_camera_moved();
    return;
  }
  if (mode == RENDER_MODE) {
    renderer->cell_br = Vector2D(x, screenH - y);
    return;
  }
  float dx = (x - mouseX);
  float dy = (y - mouseY);

  if (mode == EDIT_MODE && scene->has_selection()) {
    scene->drag_selection(2 * dx / screenW, 2 * -dy / screenH,
                          get_world_to_3DH());
  } else {
    camera.rotate_by(-dy * (PI / screenH), -dx * (PI / screenW));
  }
}

/*
  When the mouse is dragged with the right button held down, translate.
*/
void Application::mouse2_dragged(float x, float y) {
  if (mode != VISUALIZE_MODE) return;
  float dx = (x - mouseX);
  float dy = (y - mouseY);

  // don't negate y because up is down.
  camera.move_by(-dx, dy, canonical_view_distance);
}

void Application::mouse_moved(float x, float y) {
  // Hover selection belonged to the old OpenGL mesh-edit view; the GPU
  // preview that replaced it has no selection.
}

void Application::to_edit_mode() {
  if (mode == EDIT_MODE) return;
  renderer->stop();
  render_held = false;
  mode = EDIT_MODE;
  renderer->start_live(true); // the normal-shaded preview
  last_fly_update = std::chrono::steady_clock::now();
}

void Application::set_up_pathtracer() {
  if (pathtracer_ready) return; // the scene can't change after load
  pathtracer_ready = true;
  this->renderer->set_camera(&this->camera);
  SceneObjects::Scene* static_scene = this->scene->get_static_scene();
  this->renderer->set_scene(static_scene);
  this->gpu_scene.upload(static_scene);
  this->renderer->set_gpu_scene(&this->gpu_scene);
  
  renderer->set_frame_size(screenW, screenH);

}

Matrix4x4 Application::get_world_to_3DH() {
  Matrix4x4 P, M;
  glGetFloatv(GL_PROJECTION_MATRIX, &P(0, 0));
  glGetFloatv(GL_MODELVIEW_MATRIX, &M(0, 0));
  return P * M;
}

inline void Application::draw_string(float x, float y,
  string str, size_t size, const Color& c) {
  int line_index = textManager.add_line(( x * 2 / screenW) - 1.0,
                                        (-y * 2 / screenH) + 1.0,
                                        str, size, c);
  messages.push_back(line_index);
}

void Application::draw_coordinates() {

  glDisable(GL_DEPTH_TEST);
  glDisable(GL_LIGHTING);

  glBegin(GL_LINES);
  glColor4f(1.0f, 0.0f, 0.0f, 0.5f);
  glVertex3i(0,0,0);
  glVertex3i(1,0,0);

  glColor4f(0.0f, 1.0f, 0.0f, 0.5f);
  glVertex3i(0,0,0);
  glVertex3i(0,1,0);

  glColor4f(0.0f, 0.0f, 1.0f, 0.5f);
  glVertex3i(0,0,0);
  glVertex3i(0,0,1);

  glColor4f(0.5f, 0.5f, 0.5f, 0.5f);
  for (int x = 0; x <= 8; ++x) {
    glVertex3i(x - 4, 0, -4);
    glVertex3i(x - 4, 0,  4);
  }
  for (int z = 0; z <= 8; ++z) {
    glVertex3i(-4, 0, z - 4);
    glVertex3i( 4, 0, z - 4);
  }
  glEnd();

  glEnable(GL_LIGHTING);
  glEnable(GL_DEPTH_TEST);

}

void Application::draw_render_info() {
  const RaytracedRenderer::RenderInfo info = renderer->render_info();
  if (!info.active) return;

  const float k = use_hdpi ? 2.f : 1.f; // screenW / screenH are in framebuffer pixels
  const size_t size = 16;
  const float line = 22 * k, pad = 10 * k, margin = 12 * k;
  const float lw = 420 * k, rw = 330 * k; // panel widths
  char buf[160];

  // -- Left: render settings
  std::vector<std::string> left;
  if (info.preview) {
    left.push_back("Preview: normals  (R render, F live)");
    snprintf(buf, sizeof(buf), "Samples   %d spp next render", info.spp_target);
  } else if (info.live)
    snprintf(buf, sizeof(buf), "Samples   %d / %d spp (live)", info.spp_done, info.spp_target);
  else if (info.rendering)
    snprintf(buf, sizeof(buf), "Samples   %d / %d spp", info.spp_done, info.spp_target);
  else if (info.spp_done < info.spp_target)
    snprintf(buf, sizeof(buf), "Samples   %d / %d spp (stopped)", info.spp_done, info.spp_target);
  else
    snprintf(buf, sizeof(buf), "Samples   %d spp", info.spp_done);
  left.push_back(buf);
  if (render_held && !info.live && !info.rendering && info.spp_done != info.spp_target) {
    snprintf(buf, sizeof(buf), "  next render: %d spp", info.spp_target);
    left.push_back(buf);
  }
  snprintf(buf, sizeof(buf), "Light     %d sample%s per hit", info.area_samples,
           info.area_samples == 1 ? "" : "s");
  left.push_back(buf);
  snprintf(buf, sizeof(buf), "Bounces   %d", info.max_depth);
  left.push_back(buf);
  if (info.fog > 0.f)
    snprintf(buf, sizeof(buf), "Fog       density %.3g, albedo %.2g, g %.2g", info.fog,
             info.fog_albedo, info.fog_g);
  else
    snprintf(buf, sizeof(buf), "Fog       off  (Y; 1-6 adjust)");
  left.push_back(buf);
  if (render_held && !info.rendering)
    left.push_back("Stopped: keys change settings, R renders");

  // -- Right: performance
  std::vector<std::string> right;
  if (info.live)
    snprintf(buf, sizeof(buf), "FPS       %.1f  (%.2f ms/spp)", info.fps, info.ms_per_spp);
  else
    snprintf(buf, sizeof(buf), "FPS       %.1f", info.fps);
  right.push_back(buf);
  if (info.trace_w != info.out_w || info.trace_h != info.out_h)
    snprintf(buf, sizeof(buf), "Res       %dx%d -> %dx%d", info.trace_w, info.trace_h,
             info.out_w, info.out_h);
  else
    snprintf(buf, sizeof(buf), "Res       %dx%d", info.out_w, info.out_h);
  right.push_back(buf);
  snprintf(buf, sizeof(buf), "Denoise   %s", info.denoise ? "on" : "off");
  right.push_back(buf);
  snprintf(buf, sizeof(buf), "Upscale   %s",
           info.upscale_active ? "on (2x)"
           : !info.upscale     ? "off"
           : !info.denoise     ? "on, needs denoiser (G)"
                               : "on (live mode only)");
  right.push_back(buf);

  // -- Translucent backgrounds, then the text on top
  const float lx = margin, ly = margin;
  const float rx = screenW - margin - rw, ry = margin;
  const float lh = 2 * pad + left.size() * line, rh = 2 * pad + right.size() * line;

  glPushAttrib(GL_ENABLE_BIT | GL_VIEWPORT_BIT | GL_CURRENT_BIT);
  glViewport(0, 0, screenW, screenH);
  glMatrixMode(GL_PROJECTION);
  glPushMatrix();
  glLoadIdentity();
  glOrtho(0, screenW, screenH, 0, 0, 1);
  glMatrixMode(GL_MODELVIEW);
  glPushMatrix();
  glLoadIdentity();
  glTranslatef(0, 0, -1);
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_LIGHTING);
  glDisable(GL_TEXTURE_2D);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  glColor4f(0.f, 0.f, 0.f, 0.6f);
  glBegin(GL_QUADS);
  glVertex3f(lx, ly, 0);          glVertex3f(lx, ly + lh, 0);
  glVertex3f(lx + lw, ly + lh, 0); glVertex3f(lx + lw, ly, 0);
  glVertex3f(rx, ry, 0);          glVertex3f(rx, ry + rh, 0);
  glVertex3f(rx + rw, ry + rh, 0); glVertex3f(rx + rw, ry, 0);
  glEnd();
  glMatrixMode(GL_PROJECTION);
  glPopMatrix();
  glMatrixMode(GL_MODELVIEW);
  glPopMatrix();

  textManager.clear();
  messages.clear();
  // draw_string's y is the text baseline
  for (size_t i = 0; i < left.size(); i++)
    draw_string(lx + pad, ly + pad + (i + 0.75f) * line, left[i], size, text_color);
  for (size_t i = 0; i < right.size(); i++)
    draw_string(rx + pad, ry + pad + (i + 0.75f) * line, right[i], size, text_color);
  textManager.render();
  glPopAttrib();
}

void Application::draw_hud() {
  textManager.clear();
  messages.clear();

  const size_t size = 16;
  const float x0 = use_hdpi ? screenW - 300 * 2 : screenW - 300;
  const float y0 = use_hdpi ? 128 : 64;
  const int inc  = use_hdpi ? 48  : 24;
  float y = y0 + inc - size;

  // No selection --> no messages.
  if (!scene->has_selection()) {
    draw_string(x0, y, "No mesh feature is selected", size, text_color);
    y += inc;
  } else {
    GLScene::SelectionInfo *selectionInfo = scene->get_selection_info();
    for (const string& s : selectionInfo->info) {
      size_t split = s.find_first_of(":");
      if (split != string::npos) {
        split++;
        string s1 = s.substr(0,split);
        string s2 = s.substr(split);
        draw_string(x0, y, s1, size, text_color);
        draw_string(x0 + (use_hdpi ? 150 : 75 ), y, s2, size, text_color);
      } else {
        draw_string(x0, y, s, size, text_color);
      }
      y += inc;
    }
  }

  // -- First draw a lovely black rectangle.

  glPushAttrib(GL_VIEWPORT_BIT);
  glViewport(0, 0, screenW, screenH);

  glMatrixMode(GL_PROJECTION);
  glPushMatrix();
  glLoadIdentity();
  glOrtho(0, screenW, screenH, 0, 0, 1);

  glMatrixMode(GL_MODELVIEW);
  glPushMatrix();
  glLoadIdentity();
  glTranslatef(0, 0, -1);

  // -- Black with opacity .8;

  glColor4f(0.0, 0.0, 0.0, 0.8);

  float min_x = x0 - 32;
  float min_y = y0 - 32;
  float max_x = screenW;
  float max_y = y;

  float z = 0.0;

  glDisable(GL_DEPTH_TEST);
  glDisable(GL_LIGHTING);

  glBegin(GL_QUADS);

  glVertex3f(min_x, min_y, z);
  glVertex3f(min_x, max_y, z);
  glVertex3f(max_x, max_y, z);
  glVertex3f(max_x, min_y, z);
  glEnd();

  glMatrixMode(GL_PROJECTION);
  glPopMatrix();

  glMatrixMode(GL_MODELVIEW);
  glPopMatrix();

  glPopAttrib();

  glEnable(GL_LIGHTING);
  glEnable(GL_DEPTH_TEST);

  textManager.render();
}

} // namespace CGL
