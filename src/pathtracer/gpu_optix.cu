/* UNREVIEWED CLAUDE CODE */
// Host side of the OptiX backend. See gpu_optix.h for the interface and
// optix_programs.cu for the device programs.
//
// OptiX setup, in the order it happens:
//   1. Context         optixInit loads OptiX from the NVIDIA driver
//   2. Modules         our compiled device programs (embedded OptiX-IR), plus
//                      OptiX's built-in sphere intersection program
//   3. Program groups  which function plays which role (raygen, miss, hit)
//   4. Pipeline        the program groups linked together
//   5. SBT             "shader binding table": tells optixLaunch/optixTrace
//                      where each program's record is. Our records carry no
//                      data, just the header OptiX fills in.
//   6. Acceleration structures, rebuilt for every scene upload:
//        GAS ("geometry acceleration structure") = OptiX's BVH over one kind
//        of geometry. A GAS holds only one primitive type, so there are two:
//        one over the triangles, one over the spheres.
//        IAS ("instance acceleration structure") = a tiny top level whose two
//        children ("instances") are those GASes. optixTrace traces the IAS.
// Then optix_render = copy launch params to the GPU + optixLaunch.

#include "gpu_optix.h"
#include "gpu_optix_params.h"

#include <cuda_runtime.h>
#include <optix.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>
// Defines the table of OptiX function pointers that optixInit fills in.
// Must be included in exactly one source file.
#include <optix_function_table_definition.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// The compiled optix_programs.cu, generated at build time (see CMakeLists.txt)
extern "C" const unsigned char optix_ir_data[];
extern "C" const size_t optix_ir_size;

#define OPTIX_CHECK(call)                                                   \
  do {                                                                      \
    OptixResult res_ = (call);                                              \
    if (res_ != OPTIX_SUCCESS) {                                            \
      fprintf(stderr, "[OptiX] %s failed: %s (%s:%d)\n", #call,             \
              optixGetErrorName(res_), __FILE__, __LINE__);                 \
      exit(1);                                                              \
    }                                                                       \
  } while (0)

// Same as OPTIX_CHECK, but also prints the compiler/linker log OptiX filled in
#define OPTIX_CHECK_LOG(call)                                               \
  do {                                                                      \
    log_size = sizeof(log);                                                 \
    OptixResult res_ = (call);                                              \
    if (res_ != OPTIX_SUCCESS) {                                            \
      fprintf(stderr, "[OptiX] %s failed: %s (%s:%d)\n%s\n", #call,         \
              optixGetErrorName(res_), __FILE__, __LINE__, log);            \
      exit(1);                                                              \
    }                                                                       \
  } while (0)

#define CUDA_CHECK(call)                                                    \
  do {                                                                      \
    cudaError_t err_ = (call);                                              \
    if (err_ != cudaSuccess) {                                              \
      fprintf(stderr, "[OptiX] %s failed: %s (%s:%d)\n", #call,             \
              cudaGetErrorString(err_), __FILE__, __LINE__);                \
      exit(1);                                                              \
    }                                                                       \
  } while (0)

namespace CGL {

// An SBT record is a 32-byte header (filled by optixSbtRecordPackHeader,
// identifies the program) optionally followed by per-record data. We pass
// everything through launch params instead, so ours are header-only.
struct __align__(OPTIX_SBT_RECORD_ALIGNMENT) EmptyRecord {
  char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

// Hit group SBT records. Each instance in the IAS says where its geometry's
// records start (OptixInstance::sbtOffset). The triangle GAS uses two
// consecutive records and each triangle picks one with its SBT index offset:
// opaque triangles (any-hit disabled, stays in hardware) or alpha-tested ones
// (runs __anyhit__alpha). See optix_build_accel.
enum HitRecord {
  HIT_TRIANGLES = 0,       // opaque triangles
  HIT_TRIANGLES_ALPHA = 1, // triangles whose material has an alpha mode
  HIT_SPHERES = 2,
  NUM_HIT_RECORDS = 3
};

// Build flags must be identical for the sphere GAS build and the built-in
// sphere intersection module (optixBuiltinISModuleGet), so share them.
// PREFER_FAST_TRACE: spend more build time for a faster BVH.
// ALLOW_COMPACTION: lets us shrink each GAS after the build.
static const unsigned int GAS_BUILD_FLAGS =
    OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;

// One OptiX BVH and the GPU memory holding it
struct AccelStructure {
  OptixTraversableHandle handle = 0;
  CUdeviceptr buffer = 0;
  size_t size = 0;
};

// A temporal (live mode) denoiser and the buffers it keeps between frames.
// Each frame also takes the previous frame's output and internal guide layer,
// so the outputs and guide layers are ping-ponged.
// scale 1: OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV, output = input size.
// scale 2: OPTIX_DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X, output 2x the input
// in each direction. The output, previous output and internal guide layers
// are at the output size; the color, albedo, normal and flow inputs stay at
// the input size.
struct TemporalDenoiser {
  int scale = 1;
  OptixDenoiser dn = nullptr;
  int w = 0, h = 0;                    // input size
  CUdeviceptr state = 0, scratch = 0;
  size_t state_size = 0, scratch_size = 0;
  size_t guide_px = 0;                 // bytes per pixel of an internal guide layer
  CUdeviceptr guide[2] = {0, 0};       // internal guide layers (output size)
  Vector3D *out[2] = {nullptr, nullptr}; // denoised outputs (output size)
  float *flow = nullptr;               // motion vectors, 2 floats per input pixel
  int cur = 0;                         // index written by the next frame
  bool have_prev = false;              // out[1 - cur] is a valid previous frame
  GPUCamera prev_cam;                  // camera of that previous frame
};

struct GPUOptixState {
  OptixDeviceContext context = nullptr;
  OptixModule module = nullptr;        // our programs (optix_programs.cu)
  OptixModule sphere_module = nullptr; // OptiX's built-in sphere intersection
  OptixProgramGroup raygen_pg = nullptr;
  OptixProgramGroup miss_radiance_pg = nullptr;
  OptixProgramGroup miss_shadow_pg = nullptr;
  OptixProgramGroup hit_triangle_pg = nullptr;
  OptixProgramGroup hit_triangle_alpha_pg = nullptr;
  OptixProgramGroup hit_sphere_pg = nullptr;
  OptixPipeline pipeline = nullptr;

  OptixShaderBindingTable sbt = {};
  CUdeviceptr d_raygen_record = 0;
  CUdeviceptr d_miss_records = 0; // [radiance, shadow]
  CUdeviceptr d_hit_records = 0;  // indexed by HitRecord

  // Per scene
  AccelStructure triangle_gas, sphere_gas, ias;
  CUdeviceptr d_instances = 0;
  int *d_triangle_prim_ids = nullptr; // triangle GAS index -> scene.primitives index
  int *d_sphere_prim_ids = nullptr;   // sphere GAS index   -> scene.primitives index

  OptixLaunchParams *d_params = nullptr;

  // AI denoiser (optix_denoise). Created on first use; its memory is sized
  // for one resolution, so it is set up again when the size changes.
  OptixDenoiser denoiser = nullptr;
  int dn_w = 0, dn_h = 0;
  CUdeviceptr dn_state = 0, dn_scratch = 0;
  size_t dn_state_size = 0, dn_scratch_size = 0;
  // Averaged inputs and the output, one Vector3D (3 floats) per pixel
  Vector3D *dn_color = nullptr, *dn_albedo = nullptr, *dn_normal = nullptr,
           *dn_output = nullptr;

  // Temporal denoisers for live mode (optix_denoise_temporal). Both share the
  // averaged inputs above. tdn denoises at the render size; udn also
  // upscales 2x (the DLSS-style path: trace a quarter of the pixels).
  TemporalDenoiser tdn{1};
  TemporalDenoiser udn{2};
};

static void log_callback(unsigned int level, const char *tag, const char *message, void *)
{
  fprintf(stderr, "[OptiX][%u][%s] %s\n", level, tag, message);
}

static double seconds_since(std::chrono::steady_clock::time_point t0)
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

GPUOptixState *optix_create()
{
  auto t0 = std::chrono::steady_clock::now();
  GPUOptixState *s = new GPUOptixState();
  char log[4096];
  size_t log_size;

  // 1. Context. cudaFree(0) makes sure the CUDA context exists; passing 0 as
  // the CUcontext tells OptiX to use the current one (the one cudaMalloc uses).
  CUDA_CHECK(cudaFree(0));
  OptixResult init = optixInit();
  if (init != OPTIX_SUCCESS) {
    fprintf(stderr, "[OptiX] optixInit failed: %s. The NVIDIA driver may be too old "
                    "for OptiX %d.%d.\n", optixGetErrorName(init),
            OPTIX_VERSION / 10000, (OPTIX_VERSION % 10000) / 100);
    exit(1);
  }
  OptixDeviceContextOptions ctx_options = {};
  ctx_options.logCallbackFunction = &log_callback;
  ctx_options.logCallbackLevel = 2; // 1 = fatal, 2 = errors, 3 = warnings, 4 = info
  OPTIX_CHECK(optixDeviceContextCreate(0, &ctx_options, &s->context));

  // 2. Modules
  OptixModuleCompileOptions module_options = {};
  module_options.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
  module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
  module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;

  OptixPipelineCompileOptions pipeline_options = {};
  pipeline_options.usesMotionBlur = 0;
  // Trace against an IAS whose instances are GASes (one level of instancing)
  pipeline_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
  pipeline_options.numPayloadValues = 4;   // prim id, t, 2 barycentrics
  pipeline_options.numAttributeValues = 2; // triangle barycentrics
  pipeline_options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
  pipeline_options.pipelineLaunchParamsVariableName = "params";
  pipeline_options.usesPrimitiveTypeFlags =
      OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE | OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE;

  OPTIX_CHECK_LOG(optixModuleCreate(s->context, &module_options, &pipeline_options,
                                    (const char *)optix_ir_data, optix_ir_size,
                                    log, &log_size, &s->module));

  // Triangles are intersected by the RT cores with no program of ours.
  // Spheres need an intersection program, and OptiX provides one: this
  // fetches it as a module we can put in the sphere hit group.
  OptixBuiltinISOptions sphere_is_options = {};
  sphere_is_options.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_SPHERE;
  sphere_is_options.usesMotionBlur = 0;
  sphere_is_options.buildFlags = GAS_BUILD_FLAGS;
  OPTIX_CHECK(optixBuiltinISModuleGet(s->context, &module_options, &pipeline_options,
                                      &sphere_is_options, &s->sphere_module));

  // 3. Program groups
  OptixProgramGroupOptions pg_options = {};
  OptixProgramGroupDesc desc[6] = {};
  desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
  desc[0].raygen.module = s->module;
  desc[0].raygen.entryFunctionName = "__raygen__render";
  desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
  desc[1].miss.module = s->module;
  desc[1].miss.entryFunctionName = "__miss__radiance";
  desc[2].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
  desc[2].miss.module = s->module;
  desc[2].miss.entryFunctionName = "__miss__shadow";
  // A hit group = what runs when a ray hits a given kind of geometry. All use
  // the same closest-hit program (it checks the primitive type). Only
  // alpha-tested triangles have an any-hit program; everything else is
  // opaque and never leaves the hardware traversal.
  desc[3].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; // triangles: built-in hardware test
  desc[3].hitgroup.moduleCH = s->module;
  desc[3].hitgroup.entryFunctionNameCH = "__closesthit__radiance";
  desc[4].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; // alpha-tested triangles
  desc[4].hitgroup.moduleCH = s->module;
  desc[4].hitgroup.entryFunctionNameCH = "__closesthit__radiance";
  desc[4].hitgroup.moduleAH = s->module;
  desc[4].hitgroup.entryFunctionNameAH = "__anyhit__alpha";
  desc[5].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; // spheres: built-in sphere test
  desc[5].hitgroup.moduleCH = s->module;
  desc[5].hitgroup.entryFunctionNameCH = "__closesthit__radiance";
  desc[5].hitgroup.moduleIS = s->sphere_module;
  desc[5].hitgroup.entryFunctionNameIS = nullptr; // built-in modules have no name

  OptixProgramGroup pgs[6];
  OPTIX_CHECK_LOG(optixProgramGroupCreate(s->context, desc, 6, &pg_options,
                                          log, &log_size, pgs));
  s->raygen_pg = pgs[0];
  s->miss_radiance_pg = pgs[1];
  s->miss_shadow_pg = pgs[2];
  s->hit_triangle_pg = pgs[3];
  s->hit_triangle_alpha_pg = pgs[4];
  s->hit_sphere_pg = pgs[5];

  // 4. Pipeline. maxTraceDepth = 1: optixTrace is only called from raygen,
  // never from inside a hit/miss program, so traces never nest.
  OptixPipelineLinkOptions link_options = {};
  link_options.maxTraceDepth = 1;
  OPTIX_CHECK_LOG(optixPipelineCreate(s->context, &pipeline_options, &link_options,
                                      pgs, 6, log, &log_size, &s->pipeline));

  OptixStackSizes stack_sizes = {};
  for (OptixProgramGroup pg : pgs)
    OPTIX_CHECK(optixUtilAccumulateStackSizes(pg, &stack_sizes, s->pipeline));
  unsigned int dc_from_traversal, dc_from_state, continuation;
  OPTIX_CHECK(optixUtilComputeStackSizes(&stack_sizes, 1, 0, 0, &dc_from_traversal,
                                         &dc_from_state, &continuation));
  OPTIX_CHECK(optixPipelineSetStackSize(s->pipeline, dc_from_traversal, dc_from_state,
                                        continuation, 2 /* IAS -> GAS */));

  // 5. Shader binding table
  EmptyRecord raygen_record, miss_records[2], hit_records[NUM_HIT_RECORDS];
  OPTIX_CHECK(optixSbtRecordPackHeader(s->raygen_pg, &raygen_record));
  OPTIX_CHECK(optixSbtRecordPackHeader(s->miss_radiance_pg, &miss_records[0]));
  OPTIX_CHECK(optixSbtRecordPackHeader(s->miss_shadow_pg, &miss_records[1]));
  OPTIX_CHECK(optixSbtRecordPackHeader(s->hit_triangle_pg, &hit_records[HIT_TRIANGLES]));
  OPTIX_CHECK(optixSbtRecordPackHeader(s->hit_triangle_alpha_pg, &hit_records[HIT_TRIANGLES_ALPHA]));
  OPTIX_CHECK(optixSbtRecordPackHeader(s->hit_sphere_pg, &hit_records[HIT_SPHERES]));

  CUDA_CHECK(cudaMalloc((void **)&s->d_raygen_record, sizeof(raygen_record)));
  CUDA_CHECK(cudaMalloc((void **)&s->d_miss_records, sizeof(miss_records)));
  CUDA_CHECK(cudaMalloc((void **)&s->d_hit_records, sizeof(hit_records)));
  CUDA_CHECK(cudaMemcpy((void *)s->d_raygen_record, &raygen_record, sizeof(raygen_record), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy((void *)s->d_miss_records, miss_records, sizeof(miss_records), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy((void *)s->d_hit_records, hit_records, sizeof(hit_records), cudaMemcpyHostToDevice));

  s->sbt.raygenRecord = s->d_raygen_record;
  s->sbt.missRecordBase = s->d_miss_records;
  s->sbt.missRecordStrideInBytes = sizeof(EmptyRecord);
  s->sbt.missRecordCount = 2;
  s->sbt.hitgroupRecordBase = s->d_hit_records;
  s->sbt.hitgroupRecordStrideInBytes = sizeof(EmptyRecord);
  s->sbt.hitgroupRecordCount = NUM_HIT_RECORDS;

  CUDA_CHECK(cudaMalloc((void **)&s->d_params, sizeof(OptixLaunchParams)));

  fprintf(stdout, "[OptiX] Pipeline ready (OptiX %d.%d, %.3f s)\n",
          OPTIX_VERSION / 10000, (OPTIX_VERSION % 10000) / 100, seconds_since(t0));
  return s;
}

static void free_accel(AccelStructure &a)
{
  if (a.buffer)
    CUDA_CHECK(cudaFree((void *)a.buffer));
  a = AccelStructure();
}

static void free_scene(GPUOptixState *s)
{
  free_accel(s->triangle_gas);
  free_accel(s->sphere_gas);
  free_accel(s->ias);
  if (s->d_instances)
    CUDA_CHECK(cudaFree((void *)s->d_instances));
  if (s->d_triangle_prim_ids)
    CUDA_CHECK(cudaFree(s->d_triangle_prim_ids));
  if (s->d_sphere_prim_ids)
    CUDA_CHECK(cudaFree(s->d_sphere_prim_ids));
  s->d_instances = 0;
  s->d_triangle_prim_ids = nullptr;
  s->d_sphere_prim_ids = nullptr;
}

static void free_denoiser_buffers(GPUOptixState *s)
{
  cudaFree((void *)s->dn_state);
  cudaFree((void *)s->dn_scratch);
  cudaFree(s->dn_color);
  cudaFree(s->dn_albedo);
  cudaFree(s->dn_normal);
  cudaFree(s->dn_output);
  s->dn_state = s->dn_scratch = 0;
  s->dn_state_size = s->dn_scratch_size = 0;
  s->dn_color = s->dn_albedo = s->dn_normal = s->dn_output = nullptr;
  s->dn_w = s->dn_h = 0;
}

static void free_temporal_buffers(TemporalDenoiser &t)
{
  cudaFree((void *)t.state);
  cudaFree((void *)t.scratch);
  for (int i = 0; i < 2; i++)
  {
    cudaFree((void *)t.guide[i]);
    cudaFree(t.out[i]);
    t.guide[i] = 0;
    t.out[i] = nullptr;
  }
  cudaFree(t.flow);
  t.state = t.scratch = 0;
  t.state_size = t.scratch_size = t.guide_px = 0;
  t.flow = nullptr;
  t.w = t.h = 0;
  t.have_prev = false;
}

void optix_destroy(GPUOptixState *s)
{
  if (!s)
    return;
  free_denoiser_buffers(s);
  if (s->denoiser)
    optixDenoiserDestroy(s->denoiser);
  for (TemporalDenoiser *t : {&s->tdn, &s->udn})
  {
    free_temporal_buffers(*t);
    if (t->dn)
      optixDenoiserDestroy(t->dn);
  }
  free_scene(s);
  cudaFree(s->d_params);
  cudaFree((void *)s->d_raygen_record);
  cudaFree((void *)s->d_miss_records);
  cudaFree((void *)s->d_hit_records);
  optixPipelineDestroy(s->pipeline);
  optixProgramGroupDestroy(s->raygen_pg);
  optixProgramGroupDestroy(s->miss_radiance_pg);
  optixProgramGroupDestroy(s->miss_shadow_pg);
  optixProgramGroupDestroy(s->hit_triangle_pg);
  optixProgramGroupDestroy(s->hit_triangle_alpha_pg);
  optixProgramGroupDestroy(s->hit_sphere_pg);
  optixModuleDestroy(s->module);
  optixModuleDestroy(s->sphere_module);
  optixDeviceContextDestroy(s->context);
  delete s;
}

// Copies a host vector into a new GPU buffer
template <class T>
static T *upload_vector(const std::vector<T> &v)
{
  T *d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, sizeof(T) * v.size()));
  CUDA_CHECK(cudaMemcpy(d, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice));
  return d;
}

// Builds one acceleration structure (GAS or IAS) from a single build input.
// compact: shrink it after the build (worth it for GASes, which are large)
static AccelStructure build_accel(OptixDeviceContext context, const OptixBuildInput &input,
                                  unsigned int build_flags, bool compact)
{
  OptixAccelBuildOptions options = {};
  options.buildFlags = build_flags;
  options.operation = OPTIX_BUILD_OPERATION_BUILD;

  OptixAccelBufferSizes sizes;
  OPTIX_CHECK(optixAccelComputeMemoryUsage(context, &options, &input, 1, &sizes));

  void *d_temp = nullptr, *d_output = nullptr;
  size_t *d_compacted_size = nullptr;
  CUDA_CHECK(cudaMalloc(&d_temp, sizes.tempSizeInBytes));
  CUDA_CHECK(cudaMalloc(&d_output, sizes.outputSizeInBytes));
  CUDA_CHECK(cudaMalloc(&d_compacted_size, sizeof(size_t)));

  OptixAccelEmitDesc emit = {};
  emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
  emit.result = (CUdeviceptr)d_compacted_size;

  AccelStructure a;
  OPTIX_CHECK(optixAccelBuild(context, 0 /* stream */, &options, &input, 1,
                              (CUdeviceptr)d_temp, sizes.tempSizeInBytes,
                              (CUdeviceptr)d_output, sizes.outputSizeInBytes,
                              &a.handle, compact ? &emit : nullptr, compact ? 1 : 0));
  CUDA_CHECK(cudaFree(d_temp));
  a.buffer = (CUdeviceptr)d_output;
  a.size = sizes.outputSizeInBytes;

  if (compact) {
    size_t compacted_size;
    CUDA_CHECK(cudaMemcpy(&compacted_size, d_compacted_size, sizeof(size_t), cudaMemcpyDeviceToHost));
    if (compacted_size < sizes.outputSizeInBytes) {
      void *d_compacted = nullptr;
      CUDA_CHECK(cudaMalloc(&d_compacted, compacted_size));
      OPTIX_CHECK(optixAccelCompact(context, 0, a.handle, (CUdeviceptr)d_compacted,
                                    compacted_size, &a.handle));
      CUDA_CHECK(cudaFree(d_output));
      a.buffer = (CUdeviceptr)d_compacted;
      a.size = compacted_size;
    }
  }
  CUDA_CHECK(cudaFree(d_compacted_size));
  CUDA_CHECK(cudaDeviceSynchronize());
  return a;
}

void optix_build_accel(GPUOptixState *s, const GPUSceneView &scene)
{
  free_scene(s);
  if (scene.num_primitives == 0)
    return;
  auto t0 = std::chrono::steady_clock::now();

  // Split the scene's primitives by type. The primitive array only exists on
  // the GPU now, so copy it back once (a one-time cost per scene load).
  // OptiX numbers primitives per GAS starting at 0, so also record each one's
  // index in scene.primitives; the closest-hit program maps back with these.
  std::vector<GPUPrimitive> prims(scene.num_primitives);
  CUDA_CHECK(cudaMemcpy(prims.data(), scene.primitives,
                        sizeof(GPUPrimitive) * prims.size(), cudaMemcpyDeviceToHost));

  // Materials, to see which triangles need the alpha test
  std::vector<GPUBSDF> bsdfs(scene.num_bsdfs);
  if (!bsdfs.empty())
    CUDA_CHECK(cudaMemcpy(bsdfs.data(), scene.bsdfs,
                          sizeof(GPUBSDF) * bsdfs.size(), cudaMemcpyDeviceToHost));

  std::vector<float3> triangle_vertices; // 3 per triangle
  std::vector<int> triangle_prim_ids;
  // Per triangle: 0 = opaque record, 1 = alpha-tested record (added to the
  // instance's sbtOffset, so HIT_TRIANGLES or HIT_TRIANGLES_ALPHA)
  std::vector<unsigned int> triangle_sbt_index;
  bool any_alpha = false;
  std::vector<float3> sphere_centers;
  std::vector<float> sphere_radii;
  std::vector<int> sphere_prim_ids;
  for (int i = 0; i < (int)prims.size(); i++) {
    const GPUPrimitive &p = prims[i];
    if (p.type == GPU_PRIM_TRIANGLE) {
      triangle_vertices.push_back(make_float3(p.a.x, p.a.y, p.a.z));
      triangle_vertices.push_back(make_float3(p.b.x, p.b.y, p.b.z));
      triangle_vertices.push_back(make_float3(p.c.x, p.c.y, p.c.z));
      triangle_prim_ids.push_back(i);
      bool alpha = p.bsdf_id >= 0 && p.bsdf_id < (int)bsdfs.size() &&
                   bsdfs[p.bsdf_id].alpha_mode != GPU_ALPHA_OPAQUE;
      triangle_sbt_index.push_back(alpha ? 1u : 0u);
      any_alpha |= alpha;
    } else if (p.type == GPU_PRIM_SPHERE) {
      sphere_centers.push_back(make_float3(p.a.x, p.a.y, p.a.z)); // see Sphere::createGPU
      sphere_radii.push_back(p.b.x);
      sphere_prim_ids.push_back(i);
    }
  }

  // DISABLE_ANYHIT: geometry is opaque, so OptiX never needs to call an
  // any-hit program and can stay entirely in hardware during traversal.
  // Alpha-tested triangles (the second triangle record) leave it off so
  // __anyhit__alpha runs for them.
  unsigned int geometry_flags[1] = {OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT};
  unsigned int triangle_flags[2] = {OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT,
                                    OPTIX_GEOMETRY_FLAG_NONE};
  std::vector<OptixInstance> instances;

  // Identity transform (row-major 3x4): the instances sit where the geometry is
  auto add_instance = [&](const AccelStructure &gas, unsigned int sbt_offset) {
    OptixInstance inst = {};
    const float identity[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    memcpy(inst.transform, identity, sizeof(identity));
    inst.instanceId = sbt_offset;
    inst.sbtOffset = sbt_offset; // which hit group record (HitRecord)
    inst.visibilityMask = 255;
    inst.flags = OPTIX_INSTANCE_FLAG_NONE;
    inst.traversableHandle = gas.handle;
    instances.push_back(inst);
  };

  if (!triangle_prim_ids.empty()) {
    float3 *d_vertices = upload_vector(triangle_vertices);
    CUdeviceptr vertex_buffer = (CUdeviceptr)d_vertices;

    OptixBuildInput input = {};
    input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    input.triangleArray.vertexStrideInBytes = sizeof(float3);
    input.triangleArray.numVertices = (unsigned int)triangle_vertices.size();
    input.triangleArray.vertexBuffers = &vertex_buffer;
    input.triangleArray.flags = triangle_flags;
    unsigned int *d_sbt_index = nullptr;
    if (any_alpha) {
      d_sbt_index = upload_vector(triangle_sbt_index);
      input.triangleArray.numSbtRecords = 2;
      input.triangleArray.sbtIndexOffsetBuffer = (CUdeviceptr)d_sbt_index;
      input.triangleArray.sbtIndexOffsetSizeInBytes = sizeof(unsigned int);
      input.triangleArray.sbtIndexOffsetStrideInBytes = sizeof(unsigned int);
    } else {
      input.triangleArray.numSbtRecords = 1; // all opaque
    }

    s->triangle_gas = build_accel(s->context, input, GAS_BUILD_FLAGS, true);
    CUDA_CHECK(cudaFree(d_vertices)); // the GAS keeps its own copy
    if (d_sbt_index)
      CUDA_CHECK(cudaFree(d_sbt_index));
    s->d_triangle_prim_ids = upload_vector(triangle_prim_ids);
    add_instance(s->triangle_gas, HIT_TRIANGLES);
  }

  if (!sphere_prim_ids.empty()) {
    float3 *d_centers = upload_vector(sphere_centers);
    float *d_radii = upload_vector(sphere_radii);
    CUdeviceptr center_buffer = (CUdeviceptr)d_centers;
    CUdeviceptr radius_buffer = (CUdeviceptr)d_radii;

    OptixBuildInput input = {};
    input.type = OPTIX_BUILD_INPUT_TYPE_SPHERES;
    input.sphereArray.vertexBuffers = &center_buffer;
    input.sphereArray.vertexStrideInBytes = sizeof(float3);
    input.sphereArray.numVertices = (unsigned int)sphere_centers.size();
    input.sphereArray.radiusBuffers = &radius_buffer;
    input.sphereArray.radiusStrideInBytes = sizeof(float);
    input.sphereArray.singleRadius = 0; // one radius per sphere
    input.sphereArray.flags = geometry_flags;
    input.sphereArray.numSbtRecords = 1;

    s->sphere_gas = build_accel(s->context, input, GAS_BUILD_FLAGS, true);
    CUDA_CHECK(cudaFree(d_centers));
    CUDA_CHECK(cudaFree(d_radii));
    s->d_sphere_prim_ids = upload_vector(sphere_prim_ids);
    add_instance(s->sphere_gas, HIT_SPHERES);
  }

  if (instances.empty())
    return; // no triangles or spheres

  // Top level over the one or two GASes
  s->d_instances = (CUdeviceptr)upload_vector(instances);
  OptixBuildInput input = {};
  input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
  input.instanceArray.instances = s->d_instances;
  input.instanceArray.numInstances = (unsigned int)instances.size();
  s->ias = build_accel(s->context, input, OPTIX_BUILD_FLAG_PREFER_FAST_TRACE, false);

  fprintf(stdout, "[OptiX] Built acceleration structures: %zu triangles (%.2f MB), "
                  "%zu spheres (%.2f MB) (%.3f s)\n",
          triangle_prim_ids.size(), s->triangle_gas.size / (1024.0 * 1024.0),
          sphere_prim_ids.size(), s->sphere_gas.size / (1024.0 * 1024.0), seconds_since(t0));
}

void optix_render(GPUOptixState *s, const GPUSceneView &scene,
                  const GPUCamera cam, GPURenderBuffers &buf)
{
  if (!buf.states || !buf.d_out || !buf.s12 || !buf.converge || !buf.first_pos ||
      !s->ias.handle)
    return;

  OptixLaunchParams params;
  params.scene = scene;
  params.cam = cam;
  params.accum = buf.d_out;
  params.s12 = buf.s12;
  params.converge = buf.converge;
  params.albedo_accum = buf.albedo;
  params.normal_accum = buf.normal;
  params.first_pos = buf.first_pos;
  params.states = buf.states;
  params.w = buf.w;
  params.h = buf.h;
  params.handle = s->ias.handle;
  params.triangle_prim_ids = s->d_triangle_prim_ids;
  params.sphere_prim_ids = s->d_sphere_prim_ids;
  CUDA_CHECK(cudaMemcpy(s->d_params, &params, sizeof(params), cudaMemcpyHostToDevice));

  // One raygen invocation per pixel (like a CUDA kernel's one thread per pixel)
  OPTIX_CHECK(optixLaunch(s->pipeline, 0 /* stream */, (CUdeviceptr)s->d_params,
                          sizeof(OptixLaunchParams), &s->sbt, buf.w, buf.h, 1));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
}

// ---------------------------------------------------------------------------
// Denoiser
// ---------------------------------------------------------------------------

// The render buffers hold per-pixel sums, and adaptive sampling stops pixels
// at different sample counts (s12.z), so divide each pixel by its own count
// to get the averages the denoiser expects. The averaged normal is made unit
// length again (averaging normals across an edge shortens them).
__global__ void average_for_denoiser(const Vector3D *color_sum, const Vector3D *albedo_sum,
                                     const Vector3D *normal_sum, const Vector3D *s12,
                                     Vector3D *color, Vector3D *albedo, Vector3D *normal,
                                     int pixels)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pixels)
    return;
  float n = s12[i].z;
  float inv = n > 0.f ? 1.f / n : 0.f;
  color[i] = color_sum[i] * inv;
  albedo[i] = albedo_sum[i] * inv;
  Vector3D nrm = normal_sum[i];
  float len = nrm.norm();
  normal[i] = len > 0.f ? nrm / len : Vector3D(0.f);
}

// Creates the denoiser on first use and (re)allocates its memory for w x h
static void ensure_denoiser(GPUOptixState *s, int w, int h)
{
  if (!s->denoiser)
  {
    // AOV is OptiX's current general-purpose model (HDR/LDR are deprecated
    // aliases of it). With it, the normal guide is in world space.
    OptixDenoiserOptions options = {};
    options.guideAlbedo = 1;
    options.guideNormal = 1;
    OPTIX_CHECK(optixDenoiserCreate(s->context, OPTIX_DENOISER_MODEL_KIND_AOV, &options,
                                    &s->denoiser));
  }
  if (s->dn_w == w && s->dn_h == h)
    return;

  free_denoiser_buffers(s);
  // The denoiser tells us how much memory it needs at this resolution:
  // state (kept between calls) and scratch (temporary, during a call)
  OptixDenoiserSizes sizes;
  OPTIX_CHECK(optixDenoiserComputeMemoryResources(s->denoiser, w, h, &sizes));
  s->dn_state_size = sizes.stateSizeInBytes;
  s->dn_scratch_size = sizes.withoutOverlapScratchSizeInBytes; // whole image, no tiles
  CUDA_CHECK(cudaMalloc((void **)&s->dn_state, s->dn_state_size));
  CUDA_CHECK(cudaMalloc((void **)&s->dn_scratch, s->dn_scratch_size));

  size_t bytes = (size_t)w * h * sizeof(Vector3D);
  CUDA_CHECK(cudaMalloc(&s->dn_color, bytes));
  CUDA_CHECK(cudaMalloc(&s->dn_albedo, bytes));
  CUDA_CHECK(cudaMalloc(&s->dn_normal, bytes));
  CUDA_CHECK(cudaMalloc(&s->dn_output, bytes));

  OPTIX_CHECK(optixDenoiserSetup(s->denoiser, 0 /* stream */, w, h, s->dn_state,
                                 s->dn_state_size, s->dn_scratch, s->dn_scratch_size));
  s->dn_w = w;
  s->dn_h = h;
}

// Describes a w x h buffer of Vector3D (3 floats per pixel) to OptiX
static OptixImage2D image_of(Vector3D *data, int w, int h)
{
  OptixImage2D img = {};
  img.data = (CUdeviceptr)data;
  img.width = w;
  img.height = h;
  img.pixelStrideInBytes = sizeof(Vector3D);
  img.rowStrideInBytes = w * sizeof(Vector3D);
  img.format = OPTIX_PIXEL_FORMAT_FLOAT3;
  return img;
}

const Vector3D *optix_denoise_device(GPUOptixState *s, const GPURenderBuffers &buf)
{
  if (!buf.d_out || !buf.s12 || !buf.albedo || !buf.normal)
    return nullptr;
  const int w = buf.w, h = buf.h, pixels = w * h;
  ensure_denoiser(s, w, h);

  // 1. Average the sums (color is linear HDR radiance, before exposure /
  //    tone mapping, which is what the denoiser was trained on)
  average_for_denoiser<<<(pixels + 255) / 256, 256>>>(buf.d_out, buf.albedo, buf.normal,
                                                      buf.s12, s->dn_color, s->dn_albedo,
                                                      s->dn_normal, pixels);
  CUDA_CHECK(cudaGetLastError());

  // 2. Denoise. One layer (the color image) plus the albedo + normal guides.
  OptixDenoiserLayer layer = {};
  layer.input = image_of(s->dn_color, w, h);
  layer.output = image_of(s->dn_output, w, h);

  OptixDenoiserGuideLayer guides = {};
  guides.albedo = image_of(s->dn_albedo, w, h);
  guides.normal = image_of(s->dn_normal, w, h);

  // hdrIntensity / hdrAverageColor left null: OptiX measures the image's
  // brightness itself. blendFactor 0 = fully denoised.
  OptixDenoiserParams params = {};
  OPTIX_CHECK(optixDenoiserInvoke(s->denoiser, 0 /* stream */, &params, s->dn_state,
                                  s->dn_state_size, &guides, &layer, 1 /* layers */,
                                  0, 0 /* input offset (for tiling) */, s->dn_scratch,
                                  s->dn_scratch_size));

  return s->dn_output;
}

// --- Temporal denoising (live mode) ---------------------------------------

// Motion vectors for the temporal denoiser: for each pixel, how far (in
// pixels) its content moved from the previous frame to this one. The pixel's
// first hit point is projected into the previous camera (the inverse of
// camera_ray in gpu_pathtrace.cuh), giving where it was on screen then.
// c2w's columns are the camera's orthonormal x, y and backward axes.
__global__ void motion_vectors(const Vector3D *first_pos, GPUCamera prev, int w, int h,
                               float *flow)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= w * h)
    return;
  int x = i % w, y = i / w;
  Vector3D v = first_pos[i] - prev.pos;
  float lx = dot(prev.c2w[0], v);
  float ly = dot(prev.c2w[1], v);
  float lz = dot(prev.c2w[2], v); // negative in front of the camera
  float fx = 0.f, fy = 0.f;
  if (lz < -1e-6f)
  {
    // camera_ray: x / w = (xc / tan_half_hfov + 1) / 2, with xc = lx / -lz
    float px = (lx / -lz / prev.tan_half_hfov + 1.f) * 0.5f * w;
    float py = (ly / -lz / prev.tan_half_vfov + 1.f) * 0.5f * h;
    fx = (x + 0.5f) - px;
    fy = (y + 0.5f) - py;
  }
  flow[2 * i] = fx;
  flow[2 * i + 1] = fy;
}

// Creates the temporal denoiser on first use and (re)allocates its memory
// for a w x h input. A size change also drops the history.
static void ensure_temporal(OptixDeviceContext context, TemporalDenoiser &t, int w, int h)
{
  if (!t.dn)
  {
    OptixDenoiserOptions options = {};
    options.guideAlbedo = 1;
    options.guideNormal = 1;
    const OptixDenoiserModelKind kind = t.scale == 2
                                            ? OPTIX_DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X
                                            : OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV;
    OPTIX_CHECK(optixDenoiserCreate(context, kind, &options, &t.dn));
  }
  if (t.w == w && t.h == h)
    return;

  free_temporal_buffers(t);
  // Sizes are asked for (and set up) at the input size; for the upscaler the
  // output-size buffers below are 4x as many pixels
  OptixDenoiserSizes sizes;
  OPTIX_CHECK(optixDenoiserComputeMemoryResources(t.dn, w, h, &sizes));
  t.state_size = sizes.stateSizeInBytes;
  t.scratch_size = sizes.withoutOverlapScratchSizeInBytes;
  t.guide_px = sizes.internalGuideLayerPixelSizeInBytes;
  CUDA_CHECK(cudaMalloc((void **)&t.state, t.state_size));
  CUDA_CHECK(cudaMalloc((void **)&t.scratch, t.scratch_size));

  const size_t in_pixels = (size_t)w * h;
  const size_t out_pixels = in_pixels * t.scale * t.scale;
  for (int i = 0; i < 2; i++)
  {
    CUDA_CHECK(cudaMalloc((void **)&t.guide[i], out_pixels * t.guide_px));
    CUDA_CHECK(cudaMemset((void *)t.guide[i], 0, out_pixels * t.guide_px));
    CUDA_CHECK(cudaMalloc(&t.out[i], out_pixels * sizeof(Vector3D)));
  }
  CUDA_CHECK(cudaMalloc(&t.flow, in_pixels * 2 * sizeof(float)));

  OPTIX_CHECK(optixDenoiserSetup(t.dn, 0 /* stream */, w, h, t.state, t.state_size,
                                 t.scratch, t.scratch_size));
  t.w = w;
  t.h = h;
  t.cur = 0;
  t.have_prev = false;
}

static OptixImage2D guide_layer_of(CUdeviceptr data, size_t px_bytes, int w, int h)
{
  OptixImage2D img = {};
  img.data = data;
  img.width = w;
  img.height = h;
  img.pixelStrideInBytes = (unsigned int)px_bytes;
  img.rowStrideInBytes = (unsigned int)(w * px_bytes);
  img.format = OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER;
  return img;
}

const Vector3D *optix_denoise_temporal(GPUOptixState *s, const GPURenderBuffers &buf,
                                       const GPUCamera &cam, bool reset, bool upscale)
{
  if (!buf.d_out || !buf.s12 || !buf.albedo || !buf.normal || !buf.first_pos)
    return nullptr;
  const int w = buf.w, h = buf.h, pixels = w * h;
  TemporalDenoiser &t = upscale ? s->udn : s->tdn;
  const int ow = w * t.scale, oh = h * t.scale; // output size
  ensure_denoiser(s, w, h); // the averaged input buffers
  ensure_temporal(s->context, t, w, h);
  const bool use_prev = t.have_prev && !reset;

  average_for_denoiser<<<(pixels + 255) / 256, 256>>>(buf.d_out, buf.albedo, buf.normal,
                                                      buf.s12, s->dn_color, s->dn_albedo,
                                                      s->dn_normal, pixels);
  CUDA_CHECK(cudaGetLastError());
  if (use_prev)
  {
    // In input pixels: the flow guide is at the input size
    motion_vectors<<<(pixels + 255) / 256, 256>>>(buf.first_pos, t.prev_cam, w, h, t.flow);
    CUDA_CHECK(cudaGetLastError());
  }
  else
  {
    CUDA_CHECK(cudaMemset(t.flow, 0, (size_t)pixels * 2 * sizeof(float)));
  }

  const int cur = t.cur, prev = 1 - cur;
  OptixDenoiserLayer layer = {};
  layer.input = image_of(s->dn_color, w, h);
  layer.output = image_of(t.out[cur], ow, oh);
  // First frame of a sequence: there is no previous output, so OptiX wants
  // the input in its place. The upscaler can't take that (wrong size); its
  // previous layers are ignored anyway (temporalModeUsePreviousLayers = 0),
  // so it gets the other, not yet valid, output buffer.
  layer.previousOutput = (use_prev || t.scale != 1) ? image_of(t.out[prev], ow, oh)
                                                     : layer.input;
  layer.type = OPTIX_DENOISER_AOV_TYPE_BEAUTY;

  OptixDenoiserGuideLayer guides = {};
  guides.albedo = image_of(s->dn_albedo, w, h);
  guides.normal = image_of(s->dn_normal, w, h);
  guides.flow = {};
  guides.flow.data = (CUdeviceptr)t.flow;
  guides.flow.width = w;
  guides.flow.height = h;
  guides.flow.pixelStrideInBytes = 2 * sizeof(float);
  guides.flow.rowStrideInBytes = w * 2 * sizeof(float);
  guides.flow.format = OPTIX_PIXEL_FORMAT_FLOAT2;
  guides.previousOutputInternalGuideLayer = guide_layer_of(t.guide[prev], t.guide_px, ow, oh);
  guides.outputInternalGuideLayer = guide_layer_of(t.guide[cur], t.guide_px, ow, oh);

  OptixDenoiserParams params = {};
  params.temporalModeUsePreviousLayers = use_prev ? 1 : 0;
  OPTIX_CHECK(optixDenoiserInvoke(t.dn, 0 /* stream */, &params, t.state, t.state_size,
                                  &guides, &layer, 1 /* layers */, 0, 0, t.scratch,
                                  t.scratch_size));

  t.prev_cam = cam;
  t.have_prev = true;
  t.cur = prev;
  return t.out[cur];
}

void optix_denoise(GPUOptixState *s, const GPURenderBuffers &buf, Vector3D *host_out)
{
  const Vector3D *denoised = optix_denoise_device(s, buf);
  if (!denoised)
    return;
  // Copy the result back (already averaged, like render_readback's output)
  CUDA_CHECK(cudaMemcpy(host_out, denoised, (size_t)buf.w * buf.h * sizeof(Vector3D),
                        cudaMemcpyDeviceToHost));
}

} // namespace CGL
/* END UNREVIEWED CLAUDE CODE */
