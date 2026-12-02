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
      b->createGPU(&gb);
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
