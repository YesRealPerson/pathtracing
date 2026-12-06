#ifndef CGL_SCENE_TEXTURE_H
#define CGL_SCENE_TEXTURE_H

#include <cstdint>
#include <string>
#include <vector>

namespace CGL {

// Wrap modes, matching glTF / OpenGL sampler semantics.
enum TextureWrap : int {
  TEX_WRAP_REPEAT = 0,
  TEX_WRAP_CLAMP  = 1,
  TEX_WRAP_MIRROR = 2,
};

// How a TextureImage's texels are stored. (UNREVIEWED CLAUDE CODE)
enum TextureFormat : int {
  TEX_FMT_RGBA8 = 0, // `rgba`, uncompressed
  TEX_FMT_BC1   = 1, // `blocks`: DXT1, 8 bytes per 4x4 block, RGB only (opaque)
  TEX_FMT_BC3   = 2, // `blocks`: DXT5, 16 bytes per 4x4 block, RGB + alpha
};

/**
 * A decoded image, color in sRGB, alpha linear. Row 0 is the top of the
 * image, which is where glTF puts uv = (0, 0).
 *
 *   TEX_FMT_RGBA8: texel (x, y) is rgba[(y * w + x)], packed as 0xAABBGGRR
 *                  (little-endian bytes R, G, B, A).
 *   TEX_FMT_BC1/3: block-compressed (w and h are multiples of 4). `blocks`
 *                  holds (w / 4) * (h / 4) blocks, row-major, top row first.
 *                  The glTF loader compresses images this way by default
 *                  (8x / 4x smaller than RGBA8 on the GPU).
 */
struct TextureImage {
  std::string name;
  int w = 0, h = 0;
  int format = TEX_FMT_RGBA8;
  // Color space of R, G, B. true: sRGB color (base color, emission), decoded
  // to linear by the GPU before filtering. false: linear data (normal maps,
  // metallic-roughness), used as stored. An image a glTF uses both ways is
  // loaded twice, once per color space. (UNREVIEWED CLAUDE CODE)
  bool srgb = true;
  std::vector<uint32_t> rgba;
  std::vector<uint8_t> blocks;
};

/**
 * A texture as materials reference it: an image plus how to wrap it. Several
 * textures can share one image (glTF does this a lot).
 */
struct TextureSampler {
  int image = -1;
  int wrap_s = TEX_WRAP_REPEAT;
  int wrap_t = TEX_WRAP_REPEAT;
};

/**
 * All textures of a scene. Produced by the glTF loader, carried by the scene,
 * uploaded to the GPU by GPUScene. After the GPU upload the texel data is
 * released (see GPUScene::upload_textures), so `images[i].rgba` / `blocks`
 * may be empty while `w` / `h` / `format` stay valid.
 */
struct TextureSet {
  std::vector<TextureImage> images;
  std::vector<TextureSampler> textures;
};

} // namespace CGL

#endif // CGL_SCENE_TEXTURE_H
