#ifndef CGL_GPU_PATHTRACE_CUH
#define CGL_GPU_PATHTRACE_CUH

/* UNREVIEWED CLAUDE CODE */
// Device-side path tracing, run by the OptiX raygen program in
// optix_programs.cu.
//
// Everything here was moved out of gpu_render.cu unchanged, except that the
// two scene queries now go through a "Tracer" template parameter instead of
// calling intersect_scene / has_intersection_scene directly. A Tracer is any
// struct with:
//
//   __device__ bool closest(GPURay r, GPUIntersect &hit) const;
//       nearest hit in [r.min_t, r.max_t]; fills hit (t, n, prim_id, bsdf_id)
//   __device__ bool any(GPURay r) const;
//       true if anything is hit in [r.min_t, r.max_t] (shadow rays)
//
// OptixTracer (optix_programs.cu) is the only one now. Keeping the shading
// code separate from how hits are found means this file needs no OptiX
// headers, and another hit-finding method could be swapped in again.
/* END UNREVIEWED CLAUDE CODE */

#include "gpu_intersect.cuh"
#include "CGL/vector2D.h"

#include <curand_kernel.h>

// large float offset
#define EPS_F2 1e-4f

namespace CGL
{

  // Start point for a ray leaving a surface at p, on the side n points to.
  // A fixed offset (the old p + 1e-4 * n) is smaller than float precision
  // once coordinates reach the thousands (Dominion's are ~3000, where one
  // float step is 2.4e-4), so shadow rays started behind their own surface
  // and hit it: striped "shadow acne" on long thin triangles. This offsets
  // by a fixed number of float steps instead, so the gap scales with the
  // coordinates (Waechter & Binder, "A Fast and Robust Method for Avoiding
  // Self-Intersection", Ray Tracing Gems, ch. 6). Near the origin, where
  // float steps get tiny, it falls back to a small fixed offset.
  __device__ inline float offset_coord(float p, float n)
  {
    const float origin = 1.f / 32.f, float_scale = 1.f / 65536.f, int_scale = 256.f;
    if (fabsf(p) < origin)
      return p + float_scale * n;
    const int of = (int)(int_scale * n);
    return __int_as_float(__float_as_int(p) + (p < 0.f ? -of : of));
  }

  __device__ inline Vector3D offset_ray(const Vector3D &p, const Vector3D &n)
  {
    return Vector3D(offset_coord(p.x, n.x), offset_coord(p.y, n.y), offset_coord(p.z, n.z));
  }

  // See Camera::generate_ray and GPU Camera
  __device__ inline GPURay camera_ray(const GPUCamera &c, float x, float y)
  {
    float xc = (2.f * x - 1.f) * c.tan_half_hfov;
    float yc = (2.f * y - 1.f) * c.tan_half_vfov;
    Vector3D d = (c.c2w * Vector3D(xc, yc, -1.f)).unit();
    return make_gpu_ray(c.pos, d, c.nclip, c.fclip);
  }

  __device__ inline bool gpu_coin_flip(curandStatePhilox4_32_10_t *rng, float chance)
  {
    return curand_uniform(rng) < chance;
  }

  // see UniformGridSampler2D
  __device__ inline Vector2D gpu_sample_grid_2d(curandStatePhilox4_32_10_t *rng)
  {
    return Vector2D(curand_uniform(rng), curand_uniform(rng));
  }

  // see CosineWeightedHemisphereSampler3D
  __device__ inline Vector3D gpu_sample_cosine_hemisphere(curandStatePhilox4_32_10_t *rng, float *pdf)
  {
    float Xi1 = curand_uniform(rng);
    float Xi2 = curand_uniform(rng);
    float r = sqrtf(Xi1);
    float theta = 2.f * PI_F * Xi2;
    float z = sqrtf(fmaxf(0.f, 1.f - Xi1));
    float s, c;
    sincosf(theta, &s, &c);
    *pdf = z / PI_F;
    return Vector3D(r * c, r * s, z);
  }

  // see UniformHemisphereSampler3D (pdf = 1 / 2pi)
  __device__ inline Vector3D gpu_sample_uniform_hemisphere(curandStatePhilox4_32_10_t *rng)
  {
    float z = curand_uniform(rng); // cos(theta)
    float sinTheta = sqrtf(fmaxf(0.f, 1.f - z * z));
    float phi = 2.f * PI_F * curand_uniform(rng);
    float s, c;
    sincosf(phi, &s, &c);
    return Vector3D(c * sinTheta, s * sinTheta, z);
  }

  // See SceneLight::sample_L implementations in light.cpp
  // p is the hit point (world space); wi is returned in world space
  __device__ inline Vector3D sample_L(const GPULight &L, curandStatePhilox4_32_10_t *rng,
                                      const Vector3D &p, Vector3D *wi,
                                      float *distToLight, float *pdf)
  {
    switch (L.type)
    {
    case GPU_LIGHT_POINT:
    case GPU_LIGHT_SPOT:
    {
      Vector3D d = L.position - p;
      float d2 = d.norm2();
      *distToLight = sqrtf(d2);
      *wi = d / *distToLight;
      *pdf = 1.f;
      Vector3D rad = L.radiance;
      if (L.inv_square)
      {
        // radiance holds intensity (glTF candela * color): E = I / d^2,
        // windowed to zero at `range` as the glTF spec recommends.
        float att = 1.f / fmaxf(d2, 1e-8f);
        if (L.range > 0.f)
        {
          float q = d2 / (L.range * L.range); // (d / range)^2
          float w = fminf(fmaxf(1.f - q * q, 0.f), 1.f);
          att *= w * w;
        }
        rad = rad * att;
      }
      if (L.type == GPU_LIGHT_SPOT)
      {
        // glTF smooth cone falloff between the inner and outer angle
        float cd = -dot(L.direction, *wi);
        float t = (cd - L.cos_outer) / fmaxf(L.cos_inner - L.cos_outer, 1e-4f);
        t = fminf(fmaxf(t, 0.f), 1.f);
        rad = rad * (t * t);
      }
      return rad;
    }
    case GPU_LIGHT_DIRECTIONAL:
    {
      *wi = L.direction;
      *distToLight = INFINITY;
      *pdf = 1.f;
      return L.radiance;
    }
    case GPU_LIGHT_AREA:
    {
      Vector2D s = gpu_sample_grid_2d(rng) - Vector2D(0.5f, 0.5f);
      Vector3D d = L.position + s.x * L.dim_x + s.y * L.dim_y - p;
      float cosTheta = dot(d, L.direction);
      float sqDist = d.norm2();
      float dist = sqrtf(sqDist);
      *wi = d / dist;
      *distToLight = dist;
      *pdf = sqDist / (L.area * fabsf(cosTheta));
      return cosTheta < 0.f ? L.radiance : Vector3D(0.f);
    }
    case GPU_LIGHT_HEMISPHERE:
    {
      Vector3D s = gpu_sample_uniform_hemisphere(rng);
      *wi = s.x * L.dim_x + s.y * L.dim_y + s.z * L.direction;
      *distToLight = INFINITY;
      *pdf = 1.f / (2.f * PI_F);
      return L.radiance;
    }
    default: // Bad light
      *wi = Vector3D(0.f);
      *distToLight = 0.f;
      *pdf = 1.f;
      return Vector3D(0.f);
    }
  }
  // ---- Textures --------------------------------------------------------------

  __device__ inline int wrap_texel(int i, int n, int mode)
  {
    if (mode == TEX_WRAP_CLAMP)
      return min(max(i, 0), n - 1);
    if (mode == TEX_WRAP_MIRROR)
    {
      int period = 2 * n;
      int k = i % period;
      if (k < 0)
        k += period;
      return k < n ? k : period - 1 - k;
    }
    int k = i % n; // repeat
    return k < 0 ? k + n : k;
  }

  // sRGB byte -> linear float, by table: a bilinear sRGB lookup would
  // otherwise cost 12 powf calls. The table is initialized at compile time
  // (generated from the sRGB EOTF), so the OptiX module needs no host setup.
  static __constant__ const float k_srgb_to_linear[256] = {
      0.f, 0.000303526984f, 0.000607053967f, 0.000910580951f, 0.00121410793f, 0.00151763492f,
      0.0018211619f, 0.00212468888f, 0.00242821587f, 0.00273174285f, 0.00303526984f,
      0.00334653576f, 0.00367650732f, 0.00402471702f, 0.00439144204f, 0.00477695348f,
      0.0051815167f, 0.00560539162f, 0.00604883302f, 0.00651209079f, 0.00699541019f,
      0.00749903204f, 0.00802319299f, 0.00856812562f, 0.0091340587f, 0.00972121732f,
      0.010329823f, 0.010960094f, 0.0116122452f, 0.0122864884f, 0.0129830323f, 0.013702083f,
      0.0144438436f, 0.0152085144f, 0.0159962934f, 0.0168073758f, 0.0176419545f, 0.0185002201f,
      0.019382361f, 0.0202885631f, 0.0212190104f, 0.0221738848f, 0.0231533662f, 0.0241576324f,
      0.0251868596f, 0.0262412219f, 0.0273208916f, 0.0284260395f, 0.0295568344f, 0.0307134437f,
      0.0318960331f, 0.0331047666f, 0.0343398068f, 0.0356013149f, 0.0368894504f, 0.0382043716f,
      0.0395462353f, 0.0409151969f, 0.0423114106f, 0.0437350293f, 0.0451862044f, 0.0466650863f,
      0.0481718242f, 0.049706566f, 0.0512694584f, 0.052860647f, 0.0544802764f, 0.05612849f,
      0.0578054302f, 0.0595112382f, 0.0612460542f, 0.0630100177f, 0.0648032667f, 0.0666259386f,
      0.0684781698f, 0.0703600957f, 0.0722718507f, 0.0742135684f, 0.0761853815f, 0.0781874218f,
      0.0802198203f, 0.0822827071f, 0.0843762115f, 0.086500462f, 0.0886555863f, 0.0908417112f,
      0.0930589628f, 0.0953074666f, 0.0975873471f, 0.0998987282f, 0.102241733f, 0.104616484f,
      0.107023103f, 0.109461711f, 0.111932428f, 0.114435374f, 0.116970668f, 0.119538428f,
      0.122138772f, 0.124771818f, 0.12743768f, 0.130136477f, 0.132868322f, 0.13563333f,
      0.138431615f, 0.141263291f, 0.144128471f, 0.147027266f, 0.14995979f, 0.152926152f,
      0.155926464f, 0.158960835f, 0.162029376f, 0.165132195f, 0.1682694f, 0.171441101f,
      0.174647404f, 0.177888416f, 0.181164244f, 0.184474995f, 0.187820772f, 0.191201683f,
      0.19461783f, 0.19806932f, 0.201556254f, 0.205078736f, 0.20863687f, 0.212230757f,
      0.2158605f, 0.2195262f, 0.223227957f, 0.226965874f, 0.230740049f, 0.234550582f,
      0.238397574f, 0.242281122f, 0.246201327f, 0.250158285f, 0.254152094f, 0.258182853f,
      0.262250658f, 0.266355605f, 0.270497791f, 0.274677312f, 0.278894263f, 0.28314874f,
      0.287440838f, 0.29177065f, 0.296138271f, 0.300543794f, 0.304987314f, 0.309468923f,
      0.313988713f, 0.318546778f, 0.323143209f, 0.327778098f, 0.332451536f, 0.337163615f,
      0.341914425f, 0.346704056f, 0.3515326f, 0.356400144f, 0.36130678f, 0.366252596f,
      0.37123768f, 0.376262123f, 0.381326011f, 0.386429434f, 0.391572478f, 0.396755231f,
      0.40197778f, 0.407240212f, 0.412542613f, 0.417885071f, 0.42326767f, 0.428690497f,
      0.434153636f, 0.439657174f, 0.445201195f, 0.450785783f, 0.456411023f, 0.462077f,
      0.467783796f, 0.473531496f, 0.479320183f, 0.48514994f, 0.49102085f, 0.496932995f,
      0.502886458f, 0.508881321f, 0.514917665f, 0.520995573f, 0.527115126f, 0.533276404f,
      0.539479489f, 0.545724461f, 0.552011402f, 0.55834039f, 0.564711506f, 0.571124829f,
      0.57758044f, 0.584078418f, 0.590618841f, 0.597201788f, 0.603827339f, 0.610495571f,
      0.617206562f, 0.623960392f, 0.630757136f, 0.637596874f, 0.644479682f, 0.651405637f,
      0.658374817f, 0.665387298f, 0.672443157f, 0.67954247f, 0.686685312f, 0.693871761f,
      0.701101892f, 0.70837578f, 0.715693501f, 0.723055129f, 0.73046074f, 0.737910409f,
      0.74540421f, 0.752942217f, 0.760524505f, 0.768151147f, 0.775822218f, 0.783537792f,
      0.79129794f, 0.799102738f, 0.806952258f, 0.814846572f, 0.822785754f, 0.830769877f,
      0.838799012f, 0.846873232f, 0.854992608f, 0.863157213f, 0.871367119f, 0.879622397f,
      0.887923118f, 0.896269353f, 0.904661174f, 0.913098652f, 0.921581856f, 0.930110858f,
      0.938685728f, 0.947306537f, 0.955973353f, 0.964686248f, 0.97344529f, 0.98225055f,
      0.991102097f, 1.f
  };
  __device__ inline float srgb_to_linear(uint32_t byte)
  {
    return k_srgb_to_linear[byte & 0xff];
  }

  // srgb: color data (base color, emission). Otherwise the bytes are taken
  // as linear 0..1 (normal maps, metallic-roughness), as glTF specifies.
  __device__ inline Vector3D texel_linear(uint32_t t, bool srgb)
  {
    if (!srgb)
      return Vector3D((t & 0xff) * (1.f / 255.f), ((t >> 8) & 0xff) * (1.f / 255.f),
                      ((t >> 16) & 0xff) * (1.f / 255.f));
    return Vector3D(srgb_to_linear(t & 0xff),
                    srgb_to_linear((t >> 8) & 0xff),
                    srgb_to_linear((t >> 16) & 0xff));
  }

  // Bilinear lookup with the slot's KHR_texture_transform applied. Filtering
  // happens in linear space. (No mipmaps: the many samples per pixel already
  // average the texture over each pixel's footprint.)
  __device__ inline Vector3D sample_texture(const GPUSceneView &scene, const GPUTexRef &ref,
                                            float u, float v, bool srgb = true)
  {
    const GPUTexture &tex = scene.textures[ref.tex];
    float tu = ref.m[0] * u + ref.m[1] * v + ref.m[2];
    float tv = ref.m[3] * u + ref.m[4] * v + ref.m[5];
    if (!isfinite(tu) || !isfinite(tv))
      return Vector3D(1.f);

    float x = tu * tex.w - 0.5f, y = tv * tex.h - 0.5f;
    float fx = floorf(x), fy = floorf(y);
    float ax = x - fx, ay = y - fy;
    // keep the integer math in range for huge (tiled) UVs
    int ix = (int)fmodf(fx, (float)(tex.w * 1024)), iy = (int)fmodf(fy, (float)(tex.h * 1024));
    int x0 = wrap_texel(ix, tex.w, tex.wrap_s), x1 = wrap_texel(ix + 1, tex.w, tex.wrap_s);
    int y0 = wrap_texel(iy, tex.h, tex.wrap_t), y1 = wrap_texel(iy + 1, tex.h, tex.wrap_t);

    const uint32_t *px = scene.texels + tex.offset;
    Vector3D c00 = texel_linear(px[(size_t)y0 * tex.w + x0], srgb);
    Vector3D c10 = texel_linear(px[(size_t)y0 * tex.w + x1], srgb);
    Vector3D c01 = texel_linear(px[(size_t)y1 * tex.w + x0], srgb);
    Vector3D c11 = texel_linear(px[(size_t)y1 * tex.w + x1], srgb);
    return (c00 * (1.f - ax) + c10 * ax) * (1.f - ay) + (c01 * (1.f - ax) + c11 * ax) * ay;
  }

  // ---- Alpha (cut-out) testing ------------------------------------------------

  // Bilinear lookup of a texture's alpha channel (stored linear, 0..255).
  __device__ inline float sample_alpha(const GPUSceneView &scene, const GPUTexRef &ref,
                                       float u, float v)
  {
    const GPUTexture &tex = scene.textures[ref.tex];
    float tu = ref.m[0] * u + ref.m[1] * v + ref.m[2];
    float tv = ref.m[3] * u + ref.m[4] * v + ref.m[5];
    if (!isfinite(tu) || !isfinite(tv))
      return 1.f;
    float x = tu * tex.w - 0.5f, y = tv * tex.h - 0.5f;
    float fx = floorf(x), fy = floorf(y);
    float ax = x - fx, ay = y - fy;
    int ix = (int)fmodf(fx, (float)(tex.w * 1024)), iy = (int)fmodf(fy, (float)(tex.h * 1024));
    int x0 = wrap_texel(ix, tex.w, tex.wrap_s), x1 = wrap_texel(ix + 1, tex.w, tex.wrap_s);
    int y0 = wrap_texel(iy, tex.h, tex.wrap_t), y1 = wrap_texel(iy + 1, tex.h, tex.wrap_t);
    const uint32_t *px = scene.texels + tex.offset;
    float a00 = (float)(px[(size_t)y0 * tex.w + x0] >> 24);
    float a10 = (float)(px[(size_t)y0 * tex.w + x1] >> 24);
    float a01 = (float)(px[(size_t)y1 * tex.w + x0] >> 24);
    float a11 = (float)(px[(size_t)y1 * tex.w + x1] >> 24);
    return ((a00 * (1.f - ax) + a10 * ax) * (1.f - ay) + (a01 * (1.f - ax) + a11 * ax) * ay) *
           (1.f / 255.f);
  }

  __device__ inline uint32_t hash_u32(uint32_t x)
  {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
  }

  // True if this candidate hit falls on a transparent texel and the ray should
  // pass through. Run by __anyhit__alpha (optix_programs.cu) for triangles
  // whose material has an alpha mode. (b1, b2) are the hit's barycentrics and
  // (o, d) the ray. BLEND uses a hash of the ray and triangle as its random
  // number: every query with the same ray (closest hit or shadow) agrees, and
  // jittered camera rays / new bounce directions average to the coverage.
  __device__ inline bool alpha_skips_hit(const GPUSceneView &scene, const GPUPrimitive &p,
                                         int prim_id, const Vector3D &o, const Vector3D &d,
                                         float b1, float b2)
  {
    const GPUBSDF &b = scene.bsdfs[p.bsdf_id];
    if (b.alpha_mode == GPU_ALPHA_OPAQUE)
      return false;
    float alpha = b.alpha_factor;
    if (b.base_tex.tex >= 0)
    {
      const float a = 1.f - b1 - b2;
      alpha *= sample_alpha(scene, b.base_tex, a * p.ta.u + b1 * p.tb.u + b2 * p.tc.u,
                            a * p.ta.v + b1 * p.tb.v + b2 * p.tc.v);
    }
    if (b.alpha_mode == GPU_ALPHA_MASK)
      return alpha < b.alpha_cutoff;
    if (alpha >= 1.f)
      return false;
    uint32_t h = hash_u32((uint32_t)prim_id * 0x9e3779b9u);
    h = hash_u32(h ^ __float_as_uint(o.x));
    h = hash_u32(h ^ __float_as_uint(o.y));
    h = hash_u32(h ^ __float_as_uint(o.z));
    h = hash_u32(h ^ __float_as_uint(d.x));
    h = hash_u32(h ^ __float_as_uint(d.y) ^ (__float_as_uint(d.z) << 7));
    return (h >> 8) * (1.f / 16777216.f) >= alpha;
  }

  // ---- Materials -------------------------------------------------------------

  // A BSDF evaluated at one hit point (textures applied).
  struct GPUShade
  {
    BSDFType_t type;    // copied from the GPUBSDF
    Vector3D albedo;    // diffuse reflectance / PBR base color
    Vector3D emission;  // emitted radiance
    bool emitter_only;  // EMISSIVE: the path stops here
    bool emit_indirect; // emission also counts on bounce rays
    float ior;          // GLASS only
    float metallic;     // PBR only
    float alpha;        // PBR only: GGX alpha (roughness^2, clamped)
    Vector3D n;         // shading normal after normal mapping (faces the ray)
  };

  // Smallest GGX alpha. Below this the lobe is so narrow that float math
  // breaks down; 1e-3 is still visually a perfect mirror.
#define GPU_MIN_GGX_ALPHA 1e-3f

  // Tangent-space normal map -> world shading normal. hit.n faces the ray;
  // the tangent frame is built for the unflipped side (where the map was
  // authored) and the result is flipped back. Tangent = dP/du orthogonalized
  // against n; bitangent = cross(n, T), with its sign chosen so it points
  // "up" in the image (glTF's v runs down the image, so up is -dP/dv). That
  // matches glTF's MikkTSpace convention for unmirrored UVs and also handles
  // mirrored ones.
  __device__ inline Vector3D apply_normal_map(const GPUSceneView &scene, const GPUBSDF &b,
                                              const GPUIntersect &hit, const Vector3D &wo)
  {
    if (hit.dpdu.norm2() == 0.f)
      return hit.n;
    const Vector3D n0 = hit.flipped ? -hit.n : hit.n;
    Vector3D t = hit.dpdu - n0 * dot(n0, hit.dpdu);
    const float tl = t.norm();
    if (!(tl > 0.f))
      return hit.n;
    t = t / tl;
    Vector3D bt = cross(n0, t);
    if (dot(bt, hit.dpdv) > 0.f)
      bt = -bt;

    Vector3D c = sample_texture(scene, b.normal_tex, hit.u, hit.v, false);
    float x = (2.f * c.x - 1.f) * b.normal_scale;
    float y = (2.f * c.y - 1.f) * b.normal_scale;
    float z = 2.f * c.z - 1.f;
    Vector3D n = t * x + bt * y + n0 * z;
    float nl = n.norm();
    if (!(nl > 0.f))
      return hit.n;
    n = n / nl;
    if (hit.flipped)
      n = -n;
    // A perturbed normal facing away from the viewer makes the surface go
    // black (every direction is "below" it). Bend it back until the viewer
    // is just above its horizon.
    const float k = dot(n, wo);
    if (k < 0.02f)
      n = (n + wo * (0.02f - k)).unit();
    return n;
  }

  // wo: direction back toward the previous vertex (world space, unit)
  __device__ inline GPUShade shade_hit(const GPUSceneView &scene, const GPUIntersect &hit,
                                       const Vector3D &wo)
  {
    const GPUBSDF &b = scene.bsdfs[hit.bsdf_id];
    GPUShade s;
    s.type = b.type;
    s.emitter_only = b.type == EMISSIVE;
    s.emit_indirect = b.emit_indirect != 0;
    s.albedo = s.emitter_only ? Vector3D(0.f) : b.reflectance;
    s.emission = b.radiance;
    s.ior = b.ior > 0.f ? b.ior : 1.5f;
    s.n = hit.n;
    if (b.base_tex.tex >= 0 && !s.emitter_only)
      s.albedo = s.albedo * sample_texture(scene, b.base_tex, hit.u, hit.v);
    if (b.emit_tex.tex >= 0)
      s.emission = s.emission * sample_texture(scene, b.emit_tex, hit.u, hit.v);
    if (b.normal_tex.tex >= 0 && !s.emitter_only)
      s.n = apply_normal_map(scene, b, hit, wo);

    s.metallic = 0.f;
    s.alpha = 1.f;
    if (b.type == PBR)
    {
      float metallic = b.metallic, roughness = b.roughness;
      if (b.mr_tex.tex >= 0)
      {
        Vector3D mr = sample_texture(scene, b.mr_tex, hit.u, hit.v, false);
        roughness *= mr.y;
        metallic *= mr.z;
      }
      s.metallic = fminf(fmaxf(metallic, 0.f), 1.f);
      roughness = fminf(fmaxf(roughness, 0.f), 1.f);
      s.alpha = fmaxf(roughness * roughness, GPU_MIN_GGX_ALPHA);
    }
    return s;
  }

  // ---- GGX microfacet (PBR) --------------------------------------------------
  // All directions in the local shading frame (z = shading normal), unit,
  // both pointing away from the surface.

  __device__ inline float ggx_D(float nh, float a2)
  {
    float d = nh * nh * (a2 - 1.f) + 1.f;
    return a2 / (PI_F * d * d);
  }

  // Smith Lambda for GGX
  __device__ inline float ggx_lambda(const Vector3D &w, float a2)
  {
    float c2 = w.z * w.z;
    float t2 = fmaxf(1.f - c2, 0.f) / fmaxf(c2, 1e-12f); // tan^2
    return 0.5f * (sqrtf(1.f + a2 * t2) - 1.f);
  }

  __device__ inline float schlick_weight(float c)
  {
    float m = fminf(fmaxf(1.f - c, 0.f), 1.f);
    float m2 = m * m;
    return m2 * m2 * m;
  }

  // glTF 2.0 metallic-roughness BRDF (spec appendix B), with a
  // height-correlated Smith masking term:
  //   dielectric: Lambert * (1 - F(0.04)) + specular * F(0.04)
  //   metal:      specular * F(base color)
  //   mixed by metallic
  __device__ inline Vector3D pbr_f(const GPUShade &s, const Vector3D &wo, const Vector3D &wi)
  {
    if (wo.z <= 0.f || wi.z <= 0.f)
      return Vector3D(0.f);
    Vector3D h = wo + wi;
    float hl = h.norm();
    if (!(hl > 0.f))
      return Vector3D(0.f);
    h = h / hl;
    const float a2 = s.alpha * s.alpha;
    const float vh = fmaxf(dot(wo, h), 0.f);
    const float fw = schlick_weight(vh);
    const float D = ggx_D(h.z, a2);
    const float G = 1.f / (1.f + ggx_lambda(wo, a2) + ggx_lambda(wi, a2));
    const float spec = D * G / (4.f * wo.z * wi.z);

    const float F_d = 0.04f + 0.96f * fw;                         // dielectric
    const Vector3D F_m = s.albedo + (Vector3D(1.f) - s.albedo) * fw; // metal
    const Vector3D dielectric = s.albedo * ((1.f - F_d) / PI_F) + Vector3D(spec * F_d);
    const Vector3D metal = F_m * spec;
    return dielectric * (1.f - s.metallic) + metal * s.metallic;
  }

  // Chance of sampling the specular lobe instead of the diffuse one: roughly
  // each lobe's share of the reflected energy, kept away from 0 and 1 so
  // neither lobe is starved.
  __device__ inline float pbr_spec_prob(const GPUShade &s)
  {
    const float lum = fmaxf(s.albedo.illum(), 0.f);
    const float ws = 0.04f * (1.f - s.metallic) + fmaxf(lum, 0.04f) * s.metallic;
    const float wd = (1.f - s.metallic) * 0.96f * lum;
    if (wd <= 0.f)
      return 1.f;
    return fminf(fmaxf(ws / (ws + wd), 0.25f), 0.9f);
  }

  // Combined pdf (solid angle) of sampling wi: visible-normal GGX for the
  // specular lobe, cosine for the diffuse one
  __device__ inline float pbr_pdf(const GPUShade &s, const Vector3D &wo, const Vector3D &wi)
  {
    if (wo.z <= 0.f || wi.z <= 0.f)
      return 0.f;
    Vector3D h = (wo + wi).unit();
    const float a2 = s.alpha * s.alpha;
    // VNDF: pdf_h = G1(wo) max(0, wo.h) D(h) / wo.z; reflection Jacobian 1 / (4 wo.h)
    const float G1 = 1.f / (1.f + ggx_lambda(wo, a2));
    const float pdf_spec = G1 * ggx_D(h.z, a2) / (4.f * wo.z);
    const float pdf_diff = wi.z / PI_F;
    const float ps = pbr_spec_prob(s);
    return ps * pdf_spec + (1.f - ps) * pdf_diff;
  }

  // Heitz 2018, "Sampling the GGX Distribution of Visible Normals"
  __device__ inline Vector3D ggx_sample_vndf(const Vector3D &wo, float a, float u1, float u2)
  {
    Vector3D vh = Vector3D(a * wo.x, a * wo.y, wo.z).unit();
    float lensq = vh.x * vh.x + vh.y * vh.y;
    Vector3D t1 = lensq > 0.f ? Vector3D(-vh.y, vh.x, 0.f) / sqrtf(lensq) : Vector3D(1.f, 0.f, 0.f);
    Vector3D t2 = cross(vh, t1);
    float r = sqrtf(u1);
    float sn, cs;
    sincosf(2.f * PI_F * u2, &sn, &cs);
    float p1 = r * cs, p2 = r * sn;
    float sv = 0.5f * (1.f + vh.z);
    p2 = (1.f - sv) * sqrtf(fmaxf(1.f - p1 * p1, 0.f)) + sv * p2;
    Vector3D nh = t1 * p1 + t2 * p2 + vh * sqrtf(fmaxf(0.f, 1.f - p1 * p1 - p2 * p2));
    return Vector3D(a * nh.x, a * nh.y, fmaxf(nh.z, 1e-6f)).unit();
  }

  // Note function signature needs to change if we add other materials
  // For sample_f too
  // wo, wi in the local shading frame (z = shading normal)
  __device__ inline Vector3D bsdf_f(const GPUShade &s, const Vector3D &wo, const Vector3D &wi)
  {
    switch (s.type)
    {
    case EMISSIVE:
      return Vector3D(0.f);
    case DIFFUSE:
      return s.albedo / PI_F;
    case PBR:
      return pbr_f(s, wo, wi);
    default:
      return Vector3D(0.f);
    }
  }

  __device__ inline Vector3D bsdf_sample_f(const GPUShade &s, curandStatePhilox4_32_10_t *rng,
                                           const Vector3D &wo, Vector3D *wi, float *pdf)
  {
    switch (s.type)
    {
    case EMISSIVE:
    case DIFFUSE:
      *wi = gpu_sample_cosine_hemisphere(rng, pdf);
      return bsdf_f(s, wo, *wi);
    case PBR:
    {
      if (wo.z <= 0.f)
      {
        *pdf = 0.f;
        return Vector3D(0.f);
      }
      if (curand_uniform(rng) < pbr_spec_prob(s))
      {
        Vector3D h = ggx_sample_vndf(wo, s.alpha, curand_uniform(rng), curand_uniform(rng));
        *wi = h * (2.f * dot(wo, h)) - wo;
      }
      else
      {
        float unused;
        *wi = gpu_sample_cosine_hemisphere(rng, &unused);
      }
      *pdf = pbr_pdf(s, wo, *wi);
      return pbr_f(s, wo, *wi);
    }
    default:
      *pdf = 0.f;
      return Vector3D(0.f);
    }
  }

  __device__ inline bool is_delta(const GPUShade &s)
  {
    return s.type == MIRROR || s.type == GLASS;
  }

  // Delta (perfectly specular) BSDFs: MIRROR and smooth GLASS. There is one
  // possible direction per choice, so instead of f and a pdf this returns the
  // path weight f * cos / pdf directly and sets *wi (world space, unit).
  // *transmit is true when the ray goes through the surface (refraction), so
  // the next ray must start on the far side.
  //
  // d is the incoming ray direction (unit). hit.n faces the incoming ray;
  // hit.front says whether the ray is entering the object (outside -> inside).
  __device__ inline Vector3D bsdf_sample_delta(const GPUShade &s, const GPUIntersect &hit,
                                               const Vector3D &d,
                                               curandStatePhilox4_32_10_t *rng,
                                               Vector3D *wi, bool *transmit)
  {
    const Vector3D n = s.n; // == hit.n unless normal-mapped
    const float cos_i = fminf(fmaxf(-dot(d, n), 0.f), 1.f);
    const Vector3D reflected = (d + 2.f * cos_i * n).unit();
    *transmit = false;
    if (s.type == MIRROR)
    {
      *wi = reflected;
      return s.albedo;
    }

    // GLASS. eta = n_incident / n_transmitted (outside is air, 1.0)
    const float eta = hit.front ? 1.f / s.ior : s.ior;
    const float sin2_t = eta * eta * fmaxf(0.f, 1.f - cos_i * cos_i);
    if (sin2_t >= 1.f)
    {
      *wi = reflected; // total internal reflection
      return Vector3D(1.f);
    }
    const float cos_t = sqrtf(1.f - sin2_t);
    // Exact Fresnel reflectance for unpolarized light at a dielectric
    const float rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    const float rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    const float F = 0.5f * (rs * rs + rp * rp);
    // Reflect with probability F, refract otherwise. Choosing by F makes the
    // Fresnel factor cancel against the pdf, so the weight is just the color.
    if (curand_uniform(rng) < F)
    {
      *wi = reflected; // reflection off glass is untinted
      return Vector3D(1.f);
    }
    *wi = (eta * d + (eta * cos_i - cos_t) * n).unit();
    *transmit = true;
    // Radiance is compressed into a smaller solid angle on the dense side:
    // scale by eta^2 (cancels out over an enter + leave pair)
    return s.albedo * (eta * eta);
  }

  // See bsdf.cpp make_coord_space
  __device__ inline void gpu_make_coord_space(Matrix3x3 &o2w, const Vector3D n)
  {
    Vector3D z = Vector3D(n.x, n.y, n.z);
    Vector3D h = z;
    if (fabsf(h.x) <= fabsf(h.y) && fabsf(h.x) <= fabsf(h.z))
      h.x = 1.0;
    else if (fabsf(h.y) <= fabsf(h.x) && fabsf(h.y) <= fabsf(h.z))
      h.y = 1.0;
    else
      h.z = 1.0;

    z.normalize();
    Vector3D y = cross(h, z);
    y.normalize();
    Vector3D x = cross(z, y);
    x.normalize();

    o2w[0] = x;
    o2w[1] = y;
    o2w[2] = z;
  }
  // Returns luminance at this point in the scene
  // World -> local shading frame (o2w columns are the frame's axes)
  __device__ inline Vector3D to_local(const Matrix3x3 &o2w, const Vector3D &w)
  {
    return Vector3D(dot(w, o2w[0]), dot(w, o2w[1]), dot(w, o2w[2]));
  }

  // ---- Homogeneous fog (-F) (UNREVIEWED CLAUDE CODE) ----------------------------------------------
  // The fog fills the box [scene.fog_min, scene.fog_max] with constant
  // extinction sigma_t and per-channel albedo (sigma_s / sigma_t).

  // Clips the segment o + t d, t in [tmin, tmax], to the fog box. Returns
  // false if it misses the box or there is no fog.
  __device__ inline bool fog_span(const GPUSceneView &scene, const Vector3D &o, const Vector3D &d,
                                  float tmin, float tmax, float *t0, float *t1)
  {
    if (!(scene.fog_sigma_t > 0.f))
      return false;
    float a = tmin, b = tmax;
    const float oo[3] = {o.x, o.y, o.z}, dd[3] = {d.x, d.y, d.z};
    const float lo[3] = {scene.fog_min.x, scene.fog_min.y, scene.fog_min.z};
    const float hi[3] = {scene.fog_max.x, scene.fog_max.y, scene.fog_max.z};
    for (int i = 0; i < 3; i++)
    {
      const float inv = 1.f / dd[i]; // +-inf for an axis-parallel ray: fine
      float ta = (lo[i] - oo[i]) * inv, tb = (hi[i] - oo[i]) * inv;
      if (ta > tb) { const float tmp = ta; ta = tb; tb = tmp; }
      a = fmaxf(a, ta); // fmaxf drops the NaN of 0 * inf (origin on a slab plane)
      b = fminf(b, tb);
    }
    *t0 = a;
    *t1 = b;
    return a < b;
  }

  // Fraction of light that crosses the fog between o and o + dist * d
  __device__ inline float fog_transmittance(const GPUSceneView &scene, const Vector3D &o,
                                            const Vector3D &d, float dist)
  {
    float t0, t1;
    if (!fog_span(scene, o, d, 0.f, dist, &t0, &t1))
      return 1.f;
    return expf(-scene.fog_sigma_t * (t1 - t0));
  }

  // Henyey-Greenstein phase function. cos_t is the cosine between the
  // incoming ray's direction and the new direction (g > 0: mostly forward).
  __device__ inline float hg_phase(float g, float cos_t)
  {
    const float denom = 1.f + g * g - 2.f * g * cos_t;
    return (1.f - g * g) / (4.f * PI_F * denom * sqrtf(fmaxf(denom, 1e-12f)));
  }

  // Samples a new direction around d (unit) in proportion to hg_phase, so the
  // path weight phase / pdf is exactly 1.
  __device__ inline Vector3D hg_sample(float g, const Vector3D &d, curandStatePhilox4_32_10_t *rng)
  {
    const float u1 = curand_uniform(rng), u2 = curand_uniform(rng);
    float cos_t;
    if (fabsf(g) < 1e-3f)
      cos_t = 1.f - 2.f * u1;
    else
    {
      const float sq = (1.f - g * g) / (1.f + g - 2.f * g * u1);
      cos_t = (1.f + g * g - sq * sq) / (2.f * g);
    }
    cos_t = fminf(fmaxf(cos_t, -1.f), 1.f);
    const float sin_t = sqrtf(fmaxf(0.f, 1.f - cos_t * cos_t));
    float s, c;
    sincosf(2.f * PI_F * u2, &s, &c);
    Matrix3x3 f;
    gpu_make_coord_space(f, d);
    return f * Vector3D(sin_t * c, sin_t * s, cos_t);
  }

  // Direct light at point p, one shadow ray per light sample. o is where the
  // shadow rays start (p nudged off a surface, or p itself in fog).
  // eval(wi) gives the unshadowed scattering factor toward unit direction wi
  // (BSDF * cosine on a surface, the phase function in fog), or 0 where light
  // from wi can't arrive. Light lost to fog along the shadow ray is included.
  template <class Tracer, class Eval>
  __device__ inline Vector3D sample_lights(const GPUSceneView &scene, const Tracer &tracer,
                                           curandStatePhilox4_32_10_t *rng,
                                           const Vector3D &p, const Vector3D &o,
                                           const Eval &eval)
  {
    Vector3D L_out(0.f);
    if (scene.num_lights == 0)
      return L_out;
    const Vector3D hit_p = p;
    const int RIS_CANDIDATES = min(32, scene.num_lights);
    for (int s = 0; s < scene.ns_area_light; s++)
    {
      float w_sum = 0.f, phat_sel = 0.f, dist_sel = 0.f;
      Vector3D c_sel(0.f), wi_sel(0.f);
      for (int k = 0; k < RIS_CANDIDATES; k++)
      {
        const float u = curand_uniform(rng); // (0, 1]
        int lo = 0, hi = scene.num_lights - 1;
        while (lo < hi) // first light with pick_cdf >= u
        {
          const int mid = (lo + hi) >> 1;
          if (scene.lights[mid].pick_cdf < u)
            lo = mid + 1;
          else
            hi = mid;
        }
        const GPULight &light = scene.lights[lo];
        if (light.type == GPU_LIGHT_UNKNOWN || light.pick_pmf <= 0.f)
          continue;
        Vector3D wi;
        float dist, pdf;
        const Vector3D L = sample_L(light, rng, hit_p, &wi, &dist, &pdf);
        if (!(pdf > 0.f))
          continue;
        const Vector3D e = eval(wi);
        if (e.x <= 0.f && e.y <= 0.f && e.z <= 0.f)
          continue;
        // fog dimming is part of the target, so lights hidden deep in fog
        // are picked less often
        const Vector3D c = e * L * fog_transmittance(scene, hit_p, wi, dist);
        const float phat = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
        if (!(phat > 0.f))
          continue;
        const float w = phat / (light.pick_pmf * pdf);
        if (!isfinite(w))
          continue;
        w_sum += w;
        if (curand_uniform(rng) * w_sum <= w)
        {
          c_sel = c;
          phat_sel = phat;
          wi_sel = wi;
          dist_sel = dist;
        }
      }
      if (phat_sel <= 0.f)
        continue;
      // Start just off the surface; stop just short of the light, by the
      // same scale-aware amount (an emitter's own surface must not block it)
      const float d_end =
          isfinite(dist_sel) ? fmaxf(dist_sel * (1.f - 1e-5f) - EPS_F2, 0.f) : dist_sel;
      if (!tracer.any(make_gpu_ray(o, wi_sel, 0.f, d_end)))
        L_out += c_sel * (w_sum / (RIS_CANDIDATES * phat_sel));
    }
    L_out = L_out / (float)scene.ns_area_light;
    return L_out;
  }

  // Direct light at a surface hit
  template <class Tracer>
  __device__ inline Vector3D bounce(const GPUSceneView &scene, const Tracer &tracer,
                                    curandStatePhilox4_32_10_t *rng,
                                    GPURay r, GPUIntersect hit, const GPUShade &shade,
                                    const Matrix3x3 &o2w, const Vector3D &wo_local)
  {
    // hit is garaunteed to be properly filled; the BSDF is evaluated per
    // light direction (microfacet lobes depend on it)
    const Vector3D hit_p = r.o + r.d * hit.t;
    return sample_lights(scene, tracer, rng, hit_p, offset_ray(hit_p, hit.ng),
                         [&](const Vector3D &wi) -> Vector3D {
                           // light is behind the surface (geometric check stops
                           // light leaking through thin double-sided walls;
                           // shading check for the cosine)
                           const float theta = dot(hit.n, wi);
                           if (theta <= 0.f || dot(hit.ng, wi) <= 0.f)
                             return Vector3D(0.f);
                           return bsdf_f(shade, wo_local, to_local(o2w, wi)) * theta;
                         });
  }

  // One camera sample for pixel (x, y), traced through up to max_ray_depth
  // bounces. This is the old render_kernel body, minus the thread-index and
  // RNG-state bookkeeping, which __raygen__render does.
  //
  // first_albedo / first_normal (optional) receive the denoiser's guide values:
  // the albedo and world-space shading normal of the surface the camera ray
  // hits first, or 0 if it hits nothing. They tell the denoiser where edges
  // and texture detail are, so it doesn't blur them away with the noise.
  // first_pos (optional) receives the world-space first hit point, or a point
  // far along the camera ray on a miss (for the live denoiser's motion vectors).
  template <class Tracer>
  __device__ inline Vector3D trace_pixel(const GPUSceneView &scene, const Tracer &tracer,
                                         const GPUCamera &cam, int x, int y, int w, int h,
                                         curandStatePhilox4_32_10_t *rng,
                                         Vector3D *first_albedo = nullptr,
                                         Vector3D *first_normal = nullptr,
                                         Vector3D *first_pos = nullptr)
  {
    float xOfst = curand_uniform(rng);
    float yOfst = curand_uniform(rng);
    GPURay r = camera_ray(cam, (x + xOfst) / w, (y + yOfst) / h);
    int depth = scene.max_ray_depth;
    Vector3D L_out = Vector3D(0.f);
    GPUIntersect hit;
    Vector3D fr = Vector3D(1.f);
    if (first_albedo) *first_albedo = Vector3D(0.f);
    if (first_normal) *first_normal = Vector3D(0.f);
    if (first_pos) *first_pos = r.o + r.d * 1e6f; // "at infinity" until something is hit
    // The previous bounce was off a mirror / through glass. No light was
    // sampled there, so emitters reached by this ray must count.
    bool after_delta = false;

    // Fog is skipped in the debug views
    const bool fog = scene.fog_sigma_t > 0.f && !scene.debug_shading && !scene.debug_albedo;

    while (depth > 0)
    {
      const bool found = tracer.closest(r, hit);

      // Fog (UNREVIEWED CLAUDE CODE): pick how far the ray gets before it scatters (exponential with
      // rate sigma_t, i.e. in proportion to the transmittance). If that is
      // before the surface, the path scatters in the fog; otherwise it goes on
      // to the surface (or the sky). The chance of getting there is the
      // transmittance itself, so that branch needs no extra weight.
      float f0, f1;
      if (fog && fog_span(scene, r.o, r.d, r.min_t, found ? hit.t : r.max_t, &f0, &f1))
      {
        const float ts = f0 - logf(curand_uniform(rng)) / scene.fog_sigma_t; // u in (0, 1]
        if (ts < f1)
        {
          const Vector3D p = r.o + r.d * ts;
          if (depth == scene.max_ray_depth)
          {
            // Denoiser guides: fog has no surface; its albedo and a normal
            // facing the camera keep it from being treated as sky
            if (first_albedo) *first_albedo = scene.fog_albedo;
            if (first_normal) *first_normal = -r.d;
            if (first_pos) *first_pos = p;
          }
          // scattering / extinction: the fraction not absorbed
          fr = fr * scene.fog_albedo;
          // Russian roulette, as for surfaces
          if (depth < scene.max_ray_depth - 1)
          {
            const float survive = fminf(fmaxf(fr.x, fmaxf(fr.y, fr.z)), 0.95f);
            if (survive <= 0.f || curand_uniform(rng) > survive)
              break;
            fr = fr / survive;
          }
          const Vector3D d_in = r.d;
          const float g = scene.fog_g;
          L_out += fr * sample_lights(scene, tracer, rng, p, p,
                                      [&](const Vector3D &wi) -> Vector3D {
                                        return Vector3D(hg_phase(g, dot(d_in, wi)));
                                      });
          // Continue in a phase-sampled direction (weight phase / pdf = 1).
          // Lights were sampled here, so emitters hit next count only if
          // they light the scene (as after a diffuse bounce).
          r = make_gpu_ray(p, hg_sample(g, d_in, rng), 0.f, INF_F);
          after_delta = false;
          depth--;
          continue;
        }
      }

      if (!found)
      {
        if (scene.debug_shading) // PathTracer::debug_shading: ray direction
        {
          const Vector3D v(fabsf(r.d.x), fabsf(r.d.y), 0.f);
          L_out = v.norm2() > 0.f ? v.unit() : Vector3D(0.f); // straight along z: black
          break;
        }
        // Escaped the scene: constant sky (-K). Only found by BSDF sampling
        // (no light sampling for it), so nothing is counted twice.
        if (!scene.debug_albedo)
          L_out += fr * scene.sky;
        break;
      }

      if (scene.debug_shading) // PathTracer::normal_shading
      {
        // The surface's own normal, not the one flipped toward the ray
        const Vector3D n = hit.flipped ? -hit.n : hit.n;
        L_out = n * 0.5f + Vector3D(0.5f);
        if (first_normal)
          *first_normal = hit.n;
        break;
      }
      const GPUShade shade = shade_hit(scene, hit, -r.d);
      hit.n = shade.n; // normal-mapped shading normal from here on
      if (depth == scene.max_ray_depth)
      {
        // Denoiser guides. Lights have no albedo, so use their color clamped
        // to [0, 1] instead (what NVIDIA recommends for emitters).
        if (first_albedo)
          *first_albedo = shade.emitter_only
                              ? Vector3D(fminf(shade.emission.x, 1.f), fminf(shade.emission.y, 1.f),
                                         fminf(shade.emission.z, 1.f))
                              : shade.albedo;
        if (first_normal)
          *first_normal = hit.n;
        if (first_pos)
          *first_pos = r.o + r.d * hit.t;
      }
      if (scene.debug_albedo)
      {
        L_out = shade.albedo; // texture debugging: base color, no lighting
        break;
      }
      if (depth == scene.max_ray_depth)
        L_out += shade.emission;      // seen directly (fr == 1 here)
      else if (shade.emit_indirect || after_delta)
        L_out += fr * shade.emission; // reached by a bounce: lights the scene
      if (shade.emitter_only)
        break;

      // Mirror / glass: no light sampling (a delta BSDF can't be hit by a
      // sampled light direction), no Russian roulette (keeps paths through
      // thick glass alive); just continue in the one scattered direction
      if (is_delta(shade))
      {
        Vector3D wi;
        bool transmit;
        fr = fr * bsdf_sample_delta(shade, hit, r.d, rng, &wi, &transmit);
        const Vector3D hit_p = r.o + r.d * hit.t;
        // hit.ng faces the incoming ray: refracted rays start on the far side
        r = make_gpu_ray(offset_ray(hit_p, transmit ? -hit.ng : hit.ng), wi, 0.f, INF_F);
        after_delta = true;
        depth--;
        continue;
      }
      after_delta = false;

      // Russian roulette, from the third hit on: a path survives with
      // probability equal to its throughput (capped at 0.95), so paths that
      // can still carry a lot of light keep going and nearly black ones stop.
      if (depth < scene.max_ray_depth - 1)
      {
        const float survive = fminf(fmaxf(fr.x, fmaxf(fr.y, fr.z)), 0.95f);
        if (survive <= 0.f || curand_uniform(rng) > survive)
          break;
        fr = fr / survive;
      }

      // Change of Basis stuff
      Matrix3x3 o2w;
      gpu_make_coord_space(o2w, hit.n);
      const Vector3D wo = to_local(o2w, -r.d);

      // Light at hit point, initial hit has fr of 1
      L_out += fr * bounce(scene, tracer, rng, r, hit, shade, o2w, wo);

      Vector3D hit_p = r.o + r.d * hit.t;

      // Setup for next iter
      Vector3D wi;
      float pdf;
      Vector3D nextf = bsdf_sample_f(shade, rng, wo, &wi, &pdf);
      Vector3D wiw = o2w * wi;
      float theta = dot(hit.n, wiw);
      // pdf == 0 happens when curand_uniform returns exactly 1.0 (grazing
      // sample); 0 / 0 would put a NaN (black pixel) in the accumulator.
      // A direction below the actual surface would go through it.
      if (pdf <= 0.f || dot(hit.ng, wiw) <= 0.f)
        break;
      fr = fr *nextf *theta / pdf;
      r = make_gpu_ray(offset_ray(hit_p, hit.ng), wiw, 0.f, INF_F);
      depth--;
    }
    return L_out;
  }

} // namespace CGL

#endif // CGL_GPU_PATHTRACE_CUH
