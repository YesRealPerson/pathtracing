/* UNREVIEWED CLAUDE CODE */
// See texture_compress.h.

#include "texture_compress.h"

#define STB_DXT_IMPLEMENTATION
#define STB_DXT_STATIC
#include "gltf/stb_dxt.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>

namespace CGL {

namespace {

// Runs fn(i) for i in [0, n), split over the CPU cores in chunks. Small jobs
// run inline: thread start-up would cost more than the work.
template <class F>
void parallel_for(int n, F fn)
{
  const int chunk = 16;
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  if (n < 4 * chunk || hw == 1) {
    for (int i = 0; i < n; i++)
      fn(i);
    return;
  }
  const unsigned nt = std::min<unsigned>(hw, (unsigned)((n + chunk - 1) / chunk));
  std::atomic<int> next{0};
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < nt; t++)
    pool.emplace_back([&]() {
      for (int start; (start = next.fetch_add(chunk)) < n;)
        for (int i = start; i < std::min(start + chunk, n); i++)
          fn(i);
    });
  for (std::thread &th : pool)
    th.join();
}

// sRGB <-> linear for 8-bit color. Mips of sRGB images are averaged in linear
// space; averaging the encoded bytes would darken high-contrast detail.
struct SrgbTables {
  float to_linear[256];
  uint8_t to_srgb[4096]; // linear quantized to 12 bits
  SrgbTables()
  {
    for (int i = 0; i < 256; i++) {
      const float c = i / 255.f;
      to_linear[i] = c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
    }
    for (int i = 0; i < 4096; i++) {
      const float l = i / 4095.f;
      const float s = l <= 0.0031308f ? l * 12.92f : 1.055f * powf(l, 1.f / 2.4f) - 0.055f;
      to_srgb[i] = (uint8_t)std::min(255.f, std::max(0.f, s * 255.f + 0.5f));
    }
  }
};
const SrgbTables &srgb_tables()
{
  static const SrgbTables t;
  return t;
}

inline uint8_t ch(uint32_t p, int c) { return (uint8_t)(p >> (8 * c)); }
inline uint32_t pack(int r, int g, int b, int a)
{
  return (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
}
inline int to_byte(float v) { return (int)std::min(255.f, std::max(0.f, v * 255.f + 0.5f)); }

enum MipMode { MIP_PLAIN, MIP_SRGB, MIP_NORMAL };

// One mip level down: each texel averages a 2x2 square of the level above.
// Odd sizes round down, and the last row / column is clamped.
std::vector<uint32_t> downsample(const std::vector<uint32_t> &src, int w, int h, int nw, int nh,
                                 MipMode mode)
{
  std::vector<uint32_t> dst((size_t)nw * nh);
  const SrgbTables &T = srgb_tables();
  parallel_for(nh, [&](int y) {
    const int y0 = std::min(2 * y, h - 1), y1 = std::min(2 * y + 1, h - 1);
    for (int x = 0; x < nw; x++) {
      const int x0 = std::min(2 * x, w - 1), x1 = std::min(2 * x + 1, w - 1);
      const uint32_t q[4] = {src[(size_t)y0 * w + x0], src[(size_t)y0 * w + x1],
                             src[(size_t)y1 * w + x0], src[(size_t)y1 * w + x1]};
      float a = 0.f;
      for (uint32_t p : q)
        a += ch(p, 3);
      const int ab = (int)(a * 0.25f + 0.5f);
      if (mode == MIP_SRGB) {
        int out[3];
        for (int c = 0; c < 3; c++) {
          float l = 0.f;
          for (uint32_t p : q)
            l += T.to_linear[ch(p, c)];
          out[c] = T.to_srgb[std::min(4095, (int)(l * 0.25f * 4095.f + 0.5f))];
        }
        dst[(size_t)y * nw + x] = pack(out[0], out[1], out[2], ab);
      } else if (mode == MIP_NORMAL) {
        float n[3] = {0.f, 0.f, 0.f};
        for (uint32_t p : q)
          for (int c = 0; c < 3; c++)
            n[c] += ch(p, c) * (2.f / 255.f) - 1.f;
        float len = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (!(len > 0.f)) {
          n[0] = n[1] = 0.f;
          n[2] = len = 1.f;
        }
        dst[(size_t)y * nw + x] = pack(to_byte(n[0] / len * 0.5f + 0.5f),
                                       to_byte(n[1] / len * 0.5f + 0.5f),
                                       to_byte(n[2] / len * 0.5f + 0.5f), ab);
      } else {
        int out[3];
        for (int c = 0; c < 3; c++) {
          int s = 0;
          for (uint32_t p : q)
            s += ch(p, c);
          out[c] = (s + 2) / 4;
        }
        dst[(size_t)y * nw + x] = pack(out[0], out[1], out[2], ab);
      }
    }
  });
  return dst;
}

// Encodes one level (w x h, RGBA8) into `format`
EncodedLevel encode_level(const std::vector<uint32_t> &px, int w, int h, int format)
{
  EncodedLevel out;
  out.w = w;
  out.h = h;
  if (format == TEX_FMT_RGBA8) {
    out.row_bytes = (size_t)w * 4;
    out.rows = h;
    out.data.resize(px.size() * 4);
    memcpy(out.data.data(), px.data(), out.data.size());
    return out;
  }
  const int bx = (w + 3) / 4, by = (h + 3) / 4;
  const int bb = texture_block_bytes(format);
  out.row_bytes = (size_t)bx * bb;
  out.rows = by;
  out.data.resize(out.row_bytes * by);
  parallel_for(by, [&](int j) {
    uint8_t rgba[64], rg[32];
    for (int i = 0; i < bx; i++) {
      // Gather the 4x4 block; blocks hanging over the edge repeat the edge
      for (int yy = 0; yy < 4; yy++)
        for (int xx = 0; xx < 4; xx++) {
          const int x = std::min(4 * i + xx, w - 1), y = std::min(4 * j + yy, h - 1);
          const uint32_t p = px[(size_t)y * w + x];
          const int k = 4 * yy + xx;
          memcpy(&rgba[4 * k], &p, 4);
          rg[2 * k] = ch(p, 0);
          rg[2 * k + 1] = ch(p, 1);
        }
      uint8_t *dst = &out.data[(size_t)j * out.row_bytes + (size_t)i * bb];
      if (format == TEX_FMT_BC5)
        stb_compress_bc5_block(dst, rg);
      else
        stb_compress_dxt_block(dst, rgba, format == TEX_FMT_BC3 ? 1 : 0, STB_DXT_HIGHQUAL);
    }
  });
  return out;
}

} // namespace

int texture_block_bytes(int format)
{
  switch (format) {
  case TEX_FMT_BC1: return 8;
  case TEX_FMT_BC3:
  case TEX_FMT_BC5: return 16;
  default: return 0;
  }
}

const char *texture_format_name(int format)
{
  switch (format) {
  case TEX_FMT_BC1: return "BC1";
  case TEX_FMT_BC3: return "BC3";
  case TEX_FMT_BC5: return "BC5";
  default: return "RGBA8";
  }
}

int choose_texture_format(unsigned usage, bool compress)
{
  if (!compress)
    return TEX_FMT_RGBA8;
  if (usage & TEX_USE_NORMAL)
    // BC5 keeps only x and y, which is wrong for the same image used as color
    return (usage & ~TEX_USE_NORMAL) ? TEX_FMT_RGBA8 : TEX_FMT_BC5;
  if (usage & TEX_USE_ALPHA)
    return TEX_FMT_BC3;
  return TEX_FMT_BC1;
}

EncodedTexture encode_texture(const TextureImage &img, int format, unsigned usage)
{
  EncodedTexture out;
  out.format = format;
  if (img.w <= 0 || img.h <= 0 || img.rgba.size() < (size_t)img.w * img.h)
    return out;
  const MipMode mode = (usage & TEX_USE_NORMAL) ? MIP_NORMAL
                       : (usage & TEX_USE_SRGB) ? MIP_SRGB
                                                : MIP_PLAIN;
  std::vector<uint32_t> level = img.rgba;
  int w = img.w, h = img.h;
  while (true) {
    out.levels.push_back(encode_level(level, w, h, format));
    if (w == 1 && h == 1)
      break;
    const int nw = std::max(1, w / 2), nh = std::max(1, h / 2);
    level = downsample(level, w, h, nw, nh, mode);
    w = nw;
    h = nh;
  }
  return out;
}

} // namespace CGL
/* END UNREVIEWED CLAUDE CODE */
