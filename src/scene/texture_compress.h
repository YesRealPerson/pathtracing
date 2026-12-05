#ifndef CGL_SCENE_TEXTURE_COMPRESS_H
#define CGL_SCENE_TEXTURE_COMPRESS_H

/* UNREVIEWED CLAUDE CODE */
// Mip chains and GPU block compression for scene textures. Runs on the CPU at
// texture upload (GPUScene::upload_textures); the GPU then samples the result
// through CUDA texture objects, which decode the blocks in hardware.
//
// Formats (bytes per texel, vs 4 for plain RGBA8):
//   BC1  0.5  RGB, 1-bit alpha unused here: opaque color, metallic-roughness
//   BC3  1    RGB + smooth alpha: base color of alpha-tested materials
//   BC5  1    two channels (x, y): normal maps; z is rebuilt in the shader
//   RGBA8 4   uncompressed, for comparison (PT_TEX_UNCOMPRESSED=1)
// Every format also gets a full mip chain (+1/3 memory), so distant
// surfaces read a pre-filtered level instead of aliasing.

#include "texture.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace CGL {

enum TexFormat : int {
  TEX_FMT_RGBA8 = 0,
  TEX_FMT_BC1   = 1,
  TEX_FMT_BC3   = 2,
  TEX_FMT_BC5   = 3,
};

// How materials use an image (several bits can be set: images are shared)
enum TexUsage : unsigned {
  TEX_USE_SRGB   = 1, // base color or emission: sRGB-encoded color
  TEX_USE_ALPHA  = 2, // base color of an alpha-tested (MASK / BLEND) material
  TEX_USE_NORMAL = 4, // tangent-space normal map
  TEX_USE_LINEAR = 8, // metallic-roughness: plain linear data
};

// One mip level in the layout cudaMemcpy2DToArray wants: `rows` rows of
// `row_bytes` each. For BC formats a row is one row of 4x4 blocks.
struct EncodedLevel {
  int w = 0, h = 0; // in texels
  size_t row_bytes = 0;
  int rows = 0;
  std::vector<uint8_t> data;
};

struct EncodedTexture {
  int format = TEX_FMT_RGBA8;
  std::vector<EncodedLevel> levels; // level 0 = full size, down to 1x1
};

// Picks the format for an image from its usage bits. compress = false gives
// RGBA8 (still mipmapped).
int choose_texture_format(unsigned usage, bool compress);

// Builds the mip chain of `img` (averaging color in linear space when the
// image holds sRGB color, renormalizing normal maps) and encodes every level
// to `format`. Uses all CPU cores for large levels.
EncodedTexture encode_texture(const TextureImage &img, int format, unsigned usage);

// Bytes per 4x4 block, or 0 for RGBA8
int texture_block_bytes(int format);

const char *texture_format_name(int format);

} // namespace CGL

/* END UNREVIEWED CLAUDE CODE */
#endif // CGL_SCENE_TEXTURE_COMPRESS_H
