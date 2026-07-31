// SPDX-License-Identifier: MIT
// Copyright (c) github.com/vblendpd

// Minimal texture container
// Loading is done with stb_image
// Pixels are stored pre-packed as 0x00RRGGBB per texel (the same layout the rasterizer color buffer uses)
// ToView() can hand the rasterizer a raw buffer it can gather texels from directly with _mm256_i32gather_epi32
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "Math.h"
#include "rasterizer.h"

struct Texture {
  int Width  = 0;
  int Height = 0;
  bool Valid = false;
  std::vector<uint32_t> Pixels; // row-major, top row first, 0x00RRGGBB per texel

  // Used via ToView() when the texture failed to load
  Vec3 FallbackColor = Vec3(1.0f, 1.0f, 1.0f);

  void SetFallbackColor(const Vec3& c) {
    FallbackColor = c;
  }

  // Loads an image file with stb_image and converts it to the packed format above
  bool LoadFromFile(const std::string& path);

  // Scalar reference sampler (nearest, repeat/wrap addressing)
  // Not used by the rasterizer (which gathers via ToView() instead)
  Vec3 SampleNearest(float u, float v) const;

  // Builds the raw-buffer view the AVX2 rasterizer gathers texels from pointer + dimensions
  TextureView ToView() const {
    TextureView v;
    v.Pixels        = Valid ? Pixels.data() : nullptr;
    v.Width         = Width;
    v.Height        = Height;
    v.FallbackColor = FallbackColor;
    return v;
  }
};
