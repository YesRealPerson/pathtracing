#include "gpu_scene.h"

#include "scene/scene.h"
#include "scene/object.h"
#include "scene/primitive.h"
#include "scene/sphere.h"
#include "pathtracer/bsdf.h"
#include "scene/texture_compress.h"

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

    // How each texture is used, so upload_textures can pick its format
    // (UNREVIEWED CLAUDE CODE)
    this->tex_usage.clear();
    auto use = [&](const GPUTexRef &r, unsigned bits) {
      if (r.tex < 0)
        return;
      if ((size_t)r.tex >= this->tex_usage.size())
        this->tex_usage.resize(r.tex + 1, 0u);
      this->tex_usage[r.tex] |= bits;
    };
    for (const GPUBSDF_t &b : GPUbsdfs)
    {
      use(b.base_tex, TEX_USE_SRGB | (b.alpha_mode != GPU_ALPHA_OPAQUE ? TEX_USE_ALPHA : 0u));
      use(b.emit_tex, TEX_USE_SRGB);
      use(b.normal_tex, TEX_USE_NORMAL);
      if (b.type == PBR)
        use(b.mr_tex, TEX_USE_LINEAR);
    }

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
    size_t b_tex = tex_bytes + num_textures * sizeof(GPUTexture_t);
    fprintf(stdout,
            "[GPUScene] Primitives %.1f MB, %zu textures %.1f MB "
            "(%.0f ms); total %.1f MB\n",
            mb(b_prims), num_textures, mb(b_tex), ms, mb(b_prims + b_tex));
  }

  // UNREVIEWED CLAUDE CODE: block-compressed, mipmapped CUDA arrays read
  // through texture objects (see scene/texture_compress.h)
  void GPUScene::upload_textures(TextureSet *set)
  {
    if (set == uploaded_textures)
      return; // already resident (or both null)
    free_textures();
    if (!set || set->textures.empty())
      return;
    auto t0 = std::chrono::steady_clock::now();

    const char *unc = getenv("PT_TEX_UNCOMPRESSED");
    const bool compress = !(unc && unc[0] == '1');

    // An image's usage is everything any texture (sampler) on it is used for
    std::vector<unsigned> image_usage(set->images.size(), 0u);
    for (size_t t = 0; t < set->textures.size(); t++)
      if (t < tex_usage.size() && set->textures[t].image >= 0)
        image_usage[set->textures[t].image] |= tex_usage[t];

    size_t free_before = 0, total_mem = 0;
    CUDA_CALL(cudaMemGetInfo(&free_before, &total_mem));
    std::vector<cudaMipmappedArray_t> arrays(set->images.size(), nullptr);
    std::vector<int> formats(set->images.size(), TEX_FMT_RGBA8);
    size_t count[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < set->images.size(); i++)
    {
      TextureImage &img = set->images[i];
      if (img.w <= 0 || img.h <= 0 || img.rgba.empty())
        continue;
      const int format = choose_texture_format(image_usage[i], compress);
      const EncodedTexture enc = encode_texture(img, format, image_usage[i]);
      // The host copy is no longer needed once encoded
      std::vector<uint32_t>().swap(img.rgba);
      if (enc.levels.empty())
        continue;

      cudaChannelFormatDesc fd;
      switch (format)
      {
      case TEX_FMT_BC1: fd = cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed1>(); break;
      case TEX_FMT_BC3: fd = cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed3>(); break;
      case TEX_FMT_BC5: fd = cudaCreateChannelDesc<cudaChannelFormatKindUnsignedBlockCompressed5>(); break;
      default:          fd = cudaCreateChannelDesc<uchar4>(); break;
      }
      cudaMipmappedArray_t mip = nullptr;
      CUDA_CALL(cudaMallocMipmappedArray(&mip, &fd, make_cudaExtent(img.w, img.h, 0),
                                         (unsigned)enc.levels.size()));
      for (size_t l = 0; l < enc.levels.size(); l++)
      {
        const EncodedLevel &lv = enc.levels[l];
        cudaArray_t level = nullptr;
        CUDA_CALL(cudaGetMipmappedArrayLevel(&level, mip, (unsigned)l));
        // BC formats copy whole rows of 4x4 blocks
        CUDA_CALL(cudaMemcpy2DToArray(level, 0, 0, lv.data.data(), lv.row_bytes, lv.row_bytes,
                                      lv.rows, cudaMemcpyHostToDevice));
        tex_bytes += lv.data.size();
      }
      tex_rgba8_bytes += (size_t)img.w * img.h * 4;
      arrays[i] = mip;
      formats[i] = format;
      count[format]++;
      tex_arrays.push_back(mip);
    }

    auto address_mode = [](int wrap) {
      return wrap == TEX_WRAP_CLAMP    ? cudaAddressModeClamp
             : wrap == TEX_WRAP_MIRROR ? cudaAddressModeMirror
                                       : cudaAddressModeWrap;
    };
    std::vector<GPUTexture_t> textures;
    for (const TextureSampler &t : set->textures)
    {
      GPUTexture_t g = {};
      g.format = TEX_FMT_RGBA8;
      if (t.image >= 0 && arrays[t.image])
      {
        const TextureImage &img = set->images[t.image];
        g.w = img.w;
        g.h = img.h;
        g.format = formats[t.image];
        cudaResourceDesc rd = {};
        rd.resType = cudaResourceTypeMipmappedArray;
        rd.res.mipmap.mipmap = arrays[t.image];
        cudaTextureDesc td = {};
        td.addressMode[0] = address_mode(t.wrap_s);
        td.addressMode[1] = address_mode(t.wrap_t);
        td.filterMode = cudaFilterModeLinear;       // bilinear within a level
        td.mipmapFilterMode = cudaFilterModeLinear; // and between levels
        td.readMode = cudaReadModeNormalizedFloat;  // bytes -> [0, 1]
        td.normalizedCoords = 1;
        td.maxMipmapLevelClamp = 1000.f; // the array's own level count limits it
        cudaTextureObject_t obj = 0, obj_srgb = 0;
        CUDA_CALL(cudaCreateTextureObject(&obj, &rd, &td, nullptr));
        if (g.format == TEX_FMT_BC5)
          obj_srgb = obj; // normal maps are never read as color
        else
        {
          td.sRGB = 1; // the texture unit decodes sRGB before filtering
          CUDA_CALL(cudaCreateTextureObject(&obj_srgb, &rd, &td, nullptr));
          tex_objects.push_back(obj_srgb);
        }
        tex_objects.push_back(obj);
        g.obj = obj;
        g.obj_srgb = obj_srgb;
      }
      textures.push_back(g);
    }
    upload_array(&this->textures, textures);
    this->num_textures = textures.size();
    uploaded_textures = set;

    size_t free_after = 0;
    CUDA_CALL(cudaMemGetInfo(&free_after, &total_mem));
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    // GPU memory as the driver reports it (includes allocation padding)
    fprintf(stdout,
            "[GPUScene] Textures: %zu images (%zu BC1, %zu BC3, %zu BC5, %zu RGBA8), "
            "mipmapped: %.1f MB on the GPU (data %.1f MB; plain RGBA8 without mips "
            "would be %.1f MB), encoded in %.0f ms\n",
            arrays.size(), count[TEX_FMT_BC1], count[TEX_FMT_BC3], count[TEX_FMT_BC5],
            count[TEX_FMT_RGBA8],
            mb(free_before > free_after ? free_before - free_after : 0), mb(tex_bytes),
            mb(tex_rgba8_bytes), ms);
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
    for (unsigned long long o : tex_objects)
      CUDA_CALL(cudaDestroyTextureObject((cudaTextureObject_t)o));
    for (void *a : tex_arrays)
      CUDA_CALL(cudaFreeMipmappedArray((cudaMipmappedArray_t)a));
    tex_objects.clear();
    tex_arrays.clear();
    tex_bytes = tex_rgba8_bytes = 0;
    CUDA_CALL(cudaFree(this->textures));
    this->textures = nullptr;
    this->num_textures = 0;
    this->uploaded_textures = nullptr;
  }

} // namespace CGL
