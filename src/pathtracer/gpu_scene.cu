#include "gpu_scene.h"

#include "scene/scene.h"
#include "scene/object.h"
#include "scene/primitive.h"
#include "scene/sphere.h"
#include "pathtracer/bsdf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <unordered_map>

// From cuda docs
#define CUDA_CALL(x) do { if((x) != cudaSuccess) { \
    printf("Error at %s:%d\n",__FILE__,__LINE__); \
    exit(1);}} while(0)

namespace CGL
{

  using namespace SceneObjects;

  namespace
  {

    template <typename T>
    void upload_array(T **dst, const std::vector<T> &src)
    {
      *dst = nullptr;
      if (src.empty())
        return;
      CUDA_CALL(cudaMalloc(dst, sizeof(T) * src.size()));
      CUDA_CALL(cudaMemcpy(*dst, src.data(), sizeof(T) * src.size(), cudaMemcpyHostToDevice));
    }

    // Rough emitted power, used only to decide how often a light is picked
    // (any positive weights give an unbiased result; closer to the light's
    // real share of the illumination means less noise).
    float light_pick_weight(const GPULight_t &l)
    {
      const float lum = 0.2126f * l.radiance.x + 0.7152f * l.radiance.y + 0.0722f * l.radiance.z;
      switch (l.type)
      {
      case GPU_LIGHT_AREA:
        return lum * l.area * PI_F; // one-sided Lambertian emitter
      case GPU_LIGHT_POINT:
        return lum * 4.f * PI_F;
      case GPU_LIGHT_SPOT: // solid angle of the cone (midway between inner and outer)
        return lum * 2.f * PI_F * (1.f - 0.5f * (l.cos_inner + l.cos_outer));
      default:
        return 0.f; // infinite lights and unknown: handled by the caller
      }
    }

    // Fills pick_pmf / pick_cdf. Each shading point samples one light instead
    // of all of them (Dominion has 281), dividing by its pick probability.
    // Power ignores distance, range and occlusion, so it is only a rough
    // prior: no light's weight may exceed 4x the mean (Dominion: one point
    // light had 63% of the power), and half of all picks are uniform. The
    // RIS step in bounce() then weighs the candidates by their actual
    // contribution at the shading point. Infinite lights (sun, sky) have no
    // finite power; each gets the mean weight.
    void build_light_pick_table(std::vector<GPULight_t> &lights)
    {
      const size_t n = lights.size();
      if (n == 0)
        return;
      std::vector<float> w(n);
      double finite = 0.0;
      int n_infinite = 0, n_valid = 0;
      for (size_t i = 0; i < n; i++)
      {
        w[i] = light_pick_weight(lights[i]);
        finite += w[i];
        if (lights[i].type == GPU_LIGHT_DIRECTIONAL || lights[i].type == GPU_LIGHT_HEMISPHERE)
          n_infinite++;
        if (lights[i].type != GPU_LIGHT_UNKNOWN)
          n_valid++;
      }
      const int n_finite = n_valid - n_infinite;
      const float mean = n_finite > 0 && finite > 0.0 ? (float)(finite / n_finite) : 1.f;
      for (size_t i = 0; i < n; i++)
      {
        if (lights[i].type == GPU_LIGHT_DIRECTIONAL || lights[i].type == GPU_LIGHT_HEMISPHERE)
          w[i] = mean;
        w[i] = fminf(w[i], 4.f * mean);
      }
      double total = 0.0;
      for (float x : w)
        total += x;
      double cdf = 0.0;
      for (size_t i = 0; i < n; i++)
      {
        float pmf = 0.f;
        if (lights[i].type != GPU_LIGHT_UNKNOWN)
          pmf = total > 0.0 ? (float)(0.5 * w[i] / total + 0.5 / n_valid)
                            : 1.f / n_valid;
        cdf += pmf;
        lights[i].pick_pmf = pmf;
        lights[i].pick_cdf = (float)cdf;
      }
      lights[n - 1].pick_cdf = 2.f; // catch rounding: the last light ends the search
    }

    double mb(size_t bytes) { return bytes / (1024.0 * 1024.0); }
  }

  void GPUScene::upload(const std::vector<Primitive *> &primitives)
  {
    // frees any primitives that were in the GPU (textures are kept)
    this->free();
    if (primitives.empty())
      return;

    // BSDFs are deduplicated by pointer: every primitive of a mesh (and every
    // mesh sharing a material) points at the same GPUBSDF.
    std::vector<GPUBSDF_t> GPUbsdfs;
    std::unordered_map<BSDF *, int> uniqueBSDF;
    auto bsdf_id = [&](BSDF *b) -> int {
      auto it = uniqueBSDF.find(b);
      if (it != uniqueBSDF.end())
        return it->second;
      GPUBSDF_t gb{};
      gb.mr_tex = gpu_no_texture(); // zero-init would mean "texture 0"
      gb.metallic = 0.f;
      gb.roughness = 1.f;
      b->createGPU(&gb);
      if (gb.type != EMISSIVE) {
        gb.normal_tex = b->normal_tex;
        gb.normal_scale = b->gpu_normal_scale;
      } else {
        gb.normal_tex = gpu_no_texture();
      }
      gb.base_tex = b->base_color_tex;
      gb.emit_tex = b->emission_tex;
      if (gb.type != EMISSIVE)
        gb.radiance += b->gpu_emission;
      gb.emit_indirect = b->gpu_emission_indirect ? 1 : 0;
      gb.alpha_mode = b->gpu_alpha_mode;
      gb.alpha_cutoff = b->gpu_alpha_cutoff;
      gb.alpha_factor = b->gpu_alpha_factor;
      int id = (int)GPUbsdfs.size();
      GPUbsdfs.push_back(gb);
      uniqueBSDF.emplace(b, id);
      return id;
    };

    // Build GPU prim list (UNREVIEWED CLAUDE CODE: in scene order now; OptiX
    // builds its own BVH over this array in optix_build_accel, so the prims
    // no longer need to be reordered)
    std::vector<GPUPrimitive_t> GPUprims;
    GPUprims.reserve(primitives.size());
    for (Primitive *p : primitives)
    {
      GPUPrimitive_t gp{};
      p->createGPU(&gp); // Fills in vectors and type
      gp.bsdf_id = bsdf_id(p->get_bsdf());
      GPUprims.push_back(gp);
    }

    // Scene bounding box (the fog volume, see GPUSceneView::fog_min)
    {
      Vector3D lo(INF_F), hi(-INF_F);
      auto grow = [&](const Vector3D &q) {
        lo = Vector3D(fminf(lo.x, q.x), fminf(lo.y, q.y), fminf(lo.z, q.z));
        hi = Vector3D(fmaxf(hi.x, q.x), fmaxf(hi.y, q.y), fmaxf(hi.z, q.z));
      };
      for (const GPUPrimitive_t &gp : GPUprims)
      {
        if (gp.type == GPU_PRIM_SPHERE)
        {
          const Vector3D r(gp.b.x);
          grow(gp.a - r);
          grow(gp.a + r);
        }
        else
        {
          grow(gp.a);
          grow(gp.b);
          grow(gp.c);
        }
      }
      this->bbox_min = lo;
      this->bbox_max = hi;
    }

    upload_array(&this->primitives, GPUprims);
    this->num_primitives = GPUprims.size();
    upload_array(&this->bsdfs, GPUbsdfs);
    this->num_bsdfs = GPUbsdfs.size();

    fprintf(stdout, "[GPUScene] Uploaded %zu primitives\n", this->num_primitives);
  }

  // Collect all primitives in scene and upload
  void GPUScene::upload(const Scene *scene)
  {
    auto t0 = std::chrono::steady_clock::now();

    std::vector<Primitive *> primitives;
    for (SceneObject *obj : scene->objects)
    {
      const vector<Primitive *> &obj_prims = obj->get_primitives();
      primitives.reserve(primitives.size() + obj_prims.size());
      primitives.insert(primitives.end(), obj_prims.begin(), obj_prims.end());
    }
    this->upload(primitives);
    for (Primitive *p : primitives)
      delete p;

    // ---- Lights (after upload(primitives), which calls free()) ----------------
    std::vector<GPULight_t> GPUlights;
    GPUlights.reserve(scene->lights.size());
    for (SceneLight *l : scene->lights)
    {
      GPULight_t gl;
      l->createGPU(&gl);
      if (gl.type == GPU_LIGHT_UNKNOWN)
        fprintf(stderr, "[GPUScene] Unimplemented GPU light!.\n");
      GPUlights.push_back(gl);
    }
    build_light_pick_table(GPUlights);
    upload_array(&this->lights, GPUlights);
    this->num_lights = GPUlights.size();

    // ---- Textures ------------------------------------------------------------
    upload_textures(scene->textures.get());

    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
    size_t b_prims = num_primitives * sizeof(GPUPrimitive_t);
    size_t b_tex = num_texels * sizeof(uint32_t) + num_textures * sizeof(GPUTexture_t);
    fprintf(stdout,
            "[GPUScene] Primitives %.1f MB, %zu textures %.1f MB "
            "(%.0f ms); total %.1f MB\n",
            mb(b_prims), num_textures, mb(b_tex), ms, mb(b_prims + b_tex));
  }

  void GPUScene::upload_textures(TextureSet *set)
  {
    if (set == uploaded_textures)
      return; // already resident (or both null)
    free_textures();
    if (!set || set->textures.empty())
      return;

    // One flat texel array; each image gets an offset. Several textures
    // (image + wrap mode) may point at the same image.
    std::vector<long long> image_offset(set->images.size(), 0);
    size_t total = 0;
    for (size_t i = 0; i < set->images.size(); i++)
    {
      image_offset[i] = (long long)total;
      total += set->images[i].rgba.size();
    }

    std::vector<GPUTexture_t> textures;
    for (const TextureSampler &t : set->textures)
    {
      const TextureImage &img = set->images[t.image];
      textures.push_back({image_offset[t.image], img.w, img.h, t.wrap_s, t.wrap_t});
    }

    CUDA_CALL(cudaMalloc(&this->texels, sizeof(uint32_t) * std::max<size_t>(total, 1)));
    for (size_t i = 0; i < set->images.size(); i++)
    {
      const std::vector<uint32_t> &px = set->images[i].rgba;
      if (!px.empty())
        CUDA_CALL(cudaMemcpy(this->texels + image_offset[i], px.data(),
                             sizeof(uint32_t) * px.size(), cudaMemcpyHostToDevice));
    }
    upload_array(&this->textures, textures);
    this->num_textures = textures.size();
    this->num_texels = total;

    // The device copy lives as long as this GPUScene; drop the host copy.
    for (TextureImage &img : set->images)
      std::vector<uint32_t>().swap(img.rgba);
    uploaded_textures = set;
  }

  void GPUScene::free()
  {
    CUDA_CALL(cudaFree(this->primitives));
    CUDA_CALL(cudaFree(this->bsdfs));
    CUDA_CALL(cudaFree(this->lights));
    this->primitives = nullptr;
    this->num_primitives = 0;
    this->bsdfs = nullptr;
    this->num_bsdfs = 0;
    this->lights = nullptr;
    this->num_lights = 0;
  }

  void GPUScene::free_textures()
  {
    CUDA_CALL(cudaFree(this->textures));
    CUDA_CALL(cudaFree(this->texels));
    this->textures = nullptr;
    this->num_textures = 0;
    this->texels = nullptr;
    this->num_texels = 0;
    this->uploaded_textures = nullptr;
  }

} // namespace CGL
