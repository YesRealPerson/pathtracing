#ifndef CGL_GPU_SCENE_H
#define CGL_GPU_SCENE_H

#include "CGL/CGL.h"
#include "CGL/vector3D.h"
#include "CGL/matrix3x3.h"

#include "scene/texture.h"

#include <cstdint>
#include <vector>

namespace CGL {

class BSDF;
namespace SceneObjects { class Primitive; struct Scene; }

typedef enum PrimType {
  GPU_PRIM_TRIANGLE = 0,
  GPU_PRIM_SPHERE   = 1,
} PrimType_t;

typedef struct GPUFloat2 {
  float u, v;
} GPUFloat2_t;

// Reusable primitive struct
// Triangle a,b,c = p1,p2,p3   na,nb,nc = n1,n2,n3   ta,tb,tc = uv1,uv2,uv3
// Sphere a = origin  b.x = r, b.y = r^2
typedef struct GPUPrimitive {
  PrimType_t type;
  Vector3D a, b, c;
  Vector3D na, nb, nc;
  GPUFloat2 ta, tb, tc; // texture coordinates (0 if the mesh has none)
  int bsdf_id; // index for BSDF list
} GPUPrimitive_t;

// Camera information to generate new rays
typedef struct GPUCamera {
  Vector3D pos;
  Matrix3x3 c2w;
  float tan_half_hfov, tan_half_vfov;
  float nclip, fclip;
} GPUCamera_t;

// MIRROR and GLASS are delta (perfectly specular) BSDFs: no light sampling
// at their hits, one scattered direction per sample
typedef enum BSDFType{
  EMISSIVE,
  DIFFUSE,
  MIRROR, // reflectance = mirror color
  GLASS,  // reflectance = transmittance (tint), ior below
  // glTF metallic-roughness: GGX microfacet specular (Smith masking, Schlick
  // Fresnel) over a Lambertian diffuse base. reflectance = base color;
  // metallic / roughness below, multiplied by mr_tex (G = roughness,
  // B = metallic) when present. Not a delta BSDF.
  PBR
} BSDFType_t;

// One texture in the scene (UNREVIEWED CLAUDE CODE): a mipmapped CUDA array,
// usually block-compressed (see scene/texture_compress.h), read through CUDA
// texture objects. The texture unit does the decompression, the bilinear and
// trilinear filtering and the wrap mode. Two objects share the image: `obj`
// returns the stored values, `obj_srgb` decodes sRGB color to linear. (Typed
// as unsigned long long, which is what cudaTextureObject_t is, so this header
// doesn't need the CUDA headers.)
typedef struct GPUTexture {
  unsigned long long obj, obj_srgb;
  int w, h;     // level 0 size, in texels
  int format;   // TexFormat; BC5 normal maps store only x and y
} GPUTexture_t;
// GPUTexture::format of BC5 normal maps (TEX_FMT_BC5 in texture_compress.h)
#define GPU_TEX_FMT_BC5 3

// A material slot's texture reference, including KHR_texture_transform:
//   uv' = (m[0] u + m[1] v + m[2],  m[3] u + m[4] v + m[5])
// tex < 0 means "no texture".
typedef struct GPUTexRef {
  int tex;
  float m[6];
} GPUTexRef_t;

inline GPUTexRef gpu_no_texture() {
  GPUTexRef r;
  r.tex = -1;
  r.m[0] = 1; r.m[1] = 0; r.m[2] = 0;
  r.m[3] = 0; r.m[4] = 1; r.m[5] = 0;
  return r;
}

// glTF alphaMode. MASK: a hit is skipped where alpha < cutoff. BLEND: skipped
// with probability 1 - alpha (stochastic, like Cycles' dithered transparency).
enum GPUAlphaMode {
  GPU_ALPHA_OPAQUE = 0,
  GPU_ALPHA_MASK   = 1,
  GPU_ALPHA_BLEND  = 2,
};

// Only takes CosineWeightedHemisphereSampler3D
// reflectance is multiplied by base_tex, radiance by emit_tex (when present).
// A DIFFUSE BSDF may have nonzero radiance (textured emitters such as screens).
typedef struct GPUBSDF {
  BSDFType_t type;
  Vector3D reflectance, radiance;
  GPUTexRef base_tex, emit_tex;
  // 1: emission also counts when reached by an indirect (bounce) ray, so the
  // surface lights the scene. Set for glTF emitters, which have no separate
  // light. COLLADA emitters keep 0: the CS184 scenes put an area light on top
  // of their emissive quads, and counting both would double the light.
  int emit_indirect;
  int alpha_mode;      // GPUAlphaMode; alpha comes from base_tex's alpha channel
  float alpha_cutoff;  // MASK only
  float alpha_factor;  // baseColorFactor.a
  float ior;           // GLASS: index of refraction (outside is 1)
  float metallic;      // PBR only
  float roughness;     // PBR only: perceptual roughness (GGX alpha = roughness^2)
  GPUTexRef mr_tex;    // PBR: metallic-roughness texture (linear, G/B channels)
  // Tangent-space normal map (linear, glTF/OpenGL convention: +Y = up in the
  // image), any non-emitter type. Tangents come from the triangle's UVs.
  GPUTexRef normal_tex;
  float normal_scale;  // glTF normalTexture.scale
} GPUBSDF_t;

typedef enum GPULightType {
  GPU_LIGHT_POINT       = 0,
  GPU_LIGHT_DIRECTIONAL = 1,
  GPU_LIGHT_AREA        = 2,
  GPU_LIGHT_HEMISPHERE  = 3,
  GPU_LIGHT_UNKNOWN     = 4,
  GPU_LIGHT_SPOT        = 5,
} GPULightType_t;

typedef struct GPULight {
  GPULightType_t type;
  Vector3D radiance;
  Vector3D position;
  Vector3D direction;   // spot: the axis the light shines along
  Vector3D dim_x, dim_y;
  float area;
  // Point / spot only. inv_square = 0 keeps the old CS184 behaviour (no
  // distance falloff); glTF lights set it. range > 0 fades the light to zero
  // at that distance (glTF's recommended window).
  int inv_square;
  float range;
  float cos_inner, cos_outer; // spot cone
  // Light selection (set by GPUScene::upload, see light_pick_weight): each
  // shading point samples ONE light, picked with probability pick_pmf.
  // pick_cdf is the running sum up to and including this light.
  float pick_pmf, pick_cdf;
} GPULight_t;

// Pointers/information needed for GPU kernels
typedef struct GPUSceneView {
  const GPUPrimitive* primitives;
  const GPUBSDF*      bsdfs; // indexed by GPUPrimitive::bsdf_id
  const GPULight*     lights;
  const GPUTexture*   textures;
  int num_primitives;
  int num_bsdfs;
  int num_lights;

  // Render settings
  int ns_aa;          // camera rays per pixel
  int max_ray_depth;  // maximum ray depth
  int ns_area_light;  // samples per area light
  int samples_per_batch; // samples between adaptive sampling convergence checks
  float maxTolerance;    // adaptive sampling convergence tolerance
  float adapt_exposure;  // linear exposure (-x), so the convergence test sees
                         // brightness as displayed

  // Debug: 1 = output the textured base color at the first hit instead of
  // lighting (set with the environment variable PT_DEBUG_ALBEDO=1).
  int debug_albedo;
  // Preview (Edit mode): 1 = camera rays only, the GPU version of
  // PathTracer::normal_shading / debug_shading: a hit shows its surface
  // normal as n * 0.5 + 0.5, a miss shows the ray direction.
  int debug_shading;

  // Firefly clamp: each camera sample's luminance is capped at this value
  // (color scaled down, hue kept). 0 = off. Biased, so live mode only.
  float clamp_max;

  // Constant sky radiance seen by rays that leave the scene (-K). 0 = black.
  Vector3D sky;

  // Homogeneous fog (-F), filling the box [fog_min, fog_max] (the scene's
  // bounding box). Bounded so the sun and the sky still get in: in fog that
  // fills all space, nothing at infinite distance would reach the scene.
  float fog_sigma_t;   // extinction per world unit; 0 = no fog
  Vector3D fog_albedo; // scattering / extinction, per channel
  float fog_g;         // Henyey-Greenstein anisotropy (-1 back, 0 even, 1 forward)
  Vector3D fog_min, fog_max;
} GPUSceneView_t;

struct GPUScene {
  GPUPrimitive* primitives = nullptr;
  size_t num_primitives = 0;

  size_t ns_aa = 1;          // camera rays per pixel
  size_t max_ray_depth = 1;  // maximum ray depth
  size_t ns_area_light = 1;  // samples per area light
  size_t samples_per_batch = 32; // samples between adaptive sampling convergence checks
  float maxTolerance = 0.05f;    // adaptive sampling convergence tolerance
  float adapt_exposure = 1.f;    // see GPUSceneView::adapt_exposure
  int debug_albedo = 0;          // see GPUSceneView::debug_albedo
  int debug_shading = 0;         // see GPUSceneView::debug_shading
  float clamp_max = 0.f;         // see GPUSceneView::clamp_max
  Vector3D sky = Vector3D(0.f);  // see GPUSceneView::sky
  // Fog density (-F): the fog's optical thickness across the scene's
  // bounding box diagonal, so the same value looks alike in any scene
  // (1: about 63% of light crossing the whole scene is lost). 0 = no fog.
  float fog_density = 0.f;              // see GPUSceneView::fog_*
  Vector3D fog_albedo = Vector3D(1.f);
  float fog_g = 0.f;
  // Bounding box of the uploaded primitives (set by upload)
  Vector3D bbox_min = Vector3D(0.f), bbox_max = Vector3D(0.f);

  GPUBSDF* bsdfs = nullptr; // indexed by GPUPrimitive::bsdf_id
  size_t num_bsdfs = 0;

  GPULight* lights = nullptr;
  size_t num_lights = 0;

  // Textures stay on the device across upload() calls (re-entering render
  // mode rebuilds the geometry, but the textures never change).
  GPUTexture* textures = nullptr;
  size_t num_textures = 0;
  const TextureSet* uploaded_textures = nullptr; // identity of what's on device
  // What the device holds for them (UNREVIEWED CLAUDE CODE): one mipmapped
  // array per image (cudaMipmappedArray_t), two texture objects per texture
  std::vector<void*> tex_arrays;
  std::vector<unsigned long long> tex_objects;
  size_t tex_bytes = 0;      // device memory of the arrays
  size_t tex_rgba8_bytes = 0; // what level 0 alone would take as plain RGBA8
  // How the uploaded materials use each texture (TexUsage bits, indexed like
  // TextureSet::textures). Filled by upload(primitives), read by
  // upload_textures to pick each image's format.
  std::vector<unsigned> tex_usage;

  GPUScene() = default;
  ~GPUScene() { free(); free_textures(); }
  // Unironically useful information
  // Copy constructor
  // GPUScene stores a lot of pointers into GPU memory
  // When we call free or destructor we free GPU memory
  // Then copy pointers become stale

  // Removing the copy constructor makes copies into compile errors
  // Such as pass by value pushing to a vector

  // If we were to pass the GPU scene into the kernel it would copy it
  // Then upon launching the kernel we copy the value passed and send it to GPU
  // So as soon as this is done we call ~GPUScene on the copy
  // which in current implmentation frees GPU memory
  // Hence why we have the view struct
  GPUScene(const GPUScene&) = delete;
  GPUScene& operator=(const GPUScene&) = delete;

  // Convert primitives to GPU equivalent and send them to the device.
  // (UNREVIEWED CLAUDE CODE: no BVH here anymore; OptiX builds its own over
  // these primitives, see optix_build_accel in gpu_optix.cu)
  void upload(const std::vector<SceneObjects::Primitive*>& primitives);

  /// Convenience: collect every primitive in `scene` and upload, then upload
  /// the scene's lights and textures.
  void upload(const SceneObjects::Scene* scene);

  // Uploads a texture set unless it is already on the device. Releases the
  // host texel copy afterwards (the device copy is kept for the lifetime of
  // this GPUScene), so pass the same TextureSet object on later uploads.
  void upload_textures(TextureSet* set);

  GPUSceneView view() const {
    GPUSceneView v;
    v.primitives = primitives;
    v.bsdfs = bsdfs;
    v.lights = lights;
    v.textures = textures;
    v.num_primitives = (int)num_primitives;
    v.num_bsdfs = (int)num_bsdfs;
    v.num_lights = (int)num_lights;
    v.ns_aa = (int)ns_aa;
    v.max_ray_depth = (int)max_ray_depth;
    v.ns_area_light = (int)ns_area_light;
    v.samples_per_batch = (int)samples_per_batch;
    v.maxTolerance = maxTolerance;
    v.adapt_exposure = adapt_exposure;
    v.debug_albedo = debug_albedo;
    v.debug_shading = debug_shading;
    v.clamp_max = clamp_max;
    v.sky = sky;
    const float diag = (bbox_max - bbox_min).norm();
    v.fog_sigma_t = (fog_density > 0.f && diag > 0.f) ? fog_density / diag : 0.f;
    v.fog_albedo = fog_albedo;
    v.fog_g = fog_g;
    v.fog_min = bbox_min;
    v.fog_max = bbox_max;
    return v;
  }

  void free();          // primitives, BSDFs, lights
  void free_textures(); // textures
};

} // namespace CGL

#endif // CGL_GPU_SCENE_H
