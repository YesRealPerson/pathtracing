# NOTE
This is a pure branch meaning nothing was directly written by Claude (with the exception of the CMake file).

## Acknowledgements
- Claude was used for getting started with understanding how to use CUDA.
- Claude also helped debug and, in the process, pointed out design flaws when it saw them. 
- Also it made the CMake file because I don't know how to do that.

## Important files
### gpu_scene
GPU versions for the following
1. Primitives
2. BVH Nodes
3. BSDFs
4. Lights
6. Camera
    - Introduces a to_gpu method for Camera to make GPUCamera structs.
7. Scenes

Regarding GPU scenes the GPUScene struct consolidates GPU primitives and GPU BVH nodes.

Primitives, BSDFs, and lights get to_gpu functions that turn them into their GPU equivalents. *(See the upload function)*

GPU kernels refer to this struct via a GPUSceneView which holds pointers to key information regarding the scene such as the list of primitives and the list of bvh nodes.

See the comment starting around the copy constructor for more information as to why we pass in a view rather than just the struct itself.
### gpu_render
The GPU render file holds GPU equivalents for a lot of existing CPU functions.

- `Camera::generate_ray`
- sampling functions
    - `UniformGirdSampler2D` (area lights)
    - `UniformSphereSampler3D` ()
    - `CosineWeightedHemisphereSampler3D` (diffuse BSDF `sample_f`)
    - `UniformHemisphereSampler3D` (emission BSDF `sample_f`)
- `sample_L`
    - Switches between types of lights and runs GPU equivalent `sample_L` functions.
- `bsdf_f`
    - Switches between BSDF types and runs GPU equivalent `f` functions.
- `curand_setup`
    - Calls `curand_init` with subsequence based of thread id (which is just its absolute position in the image)
- `render`
    - GPU kernel launch point
    - Mallocs space for `Vector3D`s and random generators per pixel
    - Sets up random states per pixel (see above)
    - Launches the kernel with enough 16x16 blocks to cover the image space
    - Copies result of kernel to memory
- `render_kernel`
    - Currently just zero and one bounce lighting
    - Ultimately very similar to CPU code just with GPU equivalents used instead.


### gpu_intersect
GPU versions for the following
1. Ray
2. Intersect
3. intersect_triangle
4. intersect_sphere
5. intersect_bbox
6. intersect_scene

## Important Changes
1. Replaced CPU rendering code for GPU code (see changes to application.cpp and raytraced_renderer.cpp, namely set_up_pathtracer, raytrace_gpu, and start_raytracing)
2. Added createGPU functions for all primitives, see comment in gpu_scene.h:19 
    - Notably BVHAccelerator is a Primitive subclass which has a degenerate createGPU function
        - Bandaid but who cares
