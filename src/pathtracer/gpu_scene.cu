#include "gpu_scene.h"

#include "scene/scene.h"
#include "scene/primitive.h"
#include "scene/triangle.h"
#include "scene/sphere.h"

#include <cuda_runtime.h>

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

  void GPUScene::upload(const std::vector<Primitive *> &primitives)
  {
    // frees any primitives that were in the GPU
    this->free();
    if (primitives.empty())
      return;

    // Build GPU prim list (UNREVIEWED CLAUDE CODE: in scene order now; OptiX
    // builds its own BVH over this array in optix_build_accel, so the prims
    // no longer need to be reordered)
    std::vector<GPUPrimitive_t> GPUprims;
    std::vector<GPUBSDF_t> GPUbsdfs;
    int nextId = 0;
    std::unordered_map<BSDF *, int> uniqueBSDF;
    GPUprims.reserve(primitives.size());
    for (Primitive *p : primitives)
    {
      GPUPrimitive_t gp;
      p->createGPU(&gp); // Fills in vectors and type
      BSDF *BSDFp = p->get_bsdf();
      auto id = uniqueBSDF.find(BSDFp);
      // If new bsdf
      if (id == uniqueBSDF.end())
      {
        // Insert it with next available id
        uniqueBSDF.insert({BSDFp, nextId});
        // Set primitive bsdf id
        gp.bsdf_id = nextId++;
        // Convert and push to GPUbsdfs
        // Index should match with id
        GPUBSDF_t gb;
        BSDFp->createGPU(&gb);
        GPUbsdfs.push_back(gb);
      }
      else
      {
        // otherwise just get id and set it
        gp.bsdf_id = id->second;
      }
      GPUprims.push_back(gp);
    }

    CUDA_CALL(cudaMalloc(&this->primitives, sizeof(GPUPrimitive_t) * GPUprims.size()));
    CUDA_CALL(cudaMemcpy(this->primitives, GPUprims.data(), sizeof(GPUPrimitive_t) * GPUprims.size(), cudaMemcpyHostToDevice));
    
    this->num_primitives = GPUprims.size();

    CUDA_CALL(cudaMalloc(&this->bsdfs, sizeof(GPUBSDF_t) * GPUbsdfs.size()));
    CUDA_CALL(cudaMemcpy(this->bsdfs, GPUbsdfs.data(), sizeof(GPUBSDF_t) * GPUbsdfs.size(), cudaMemcpyHostToDevice));

    this->num_bsdfs = GPUbsdfs.size();

    fprintf(stdout, "Uploaded %zu primitives\n", this->num_primitives);
  }

  // Collect all primitives in scene and upload
  void GPUScene::upload(const Scene *scene)
  {
    std::vector<Primitive *> primitives;
    for (SceneObject *obj : scene->objects)
    {
      const vector<Primitive *> &obj_prims = obj->get_primitives();
      primitives.reserve(primitives.size() + obj_prims.size());
      primitives.insert(primitives.end(), obj_prims.begin(), obj_prims.end());
    }
    this->upload(primitives);
    for (Primitive* p : primitives) delete p;

    // Lights (after upload(primitives), which calls free())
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
    if (!GPUlights.empty())
    {
        CUDA_CALL(cudaMalloc(&this->lights, sizeof(GPULight_t) * GPUlights.size()));
        CUDA_CALL(cudaMemcpy(this->lights, GPUlights.data(), sizeof(GPULight_t) * GPUlights.size(), cudaMemcpyHostToDevice));
    }
    this->num_lights = GPUlights.size();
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

} // namespace CGL
