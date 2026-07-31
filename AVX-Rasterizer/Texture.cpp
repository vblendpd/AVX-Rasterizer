// SPDX-License-Identifier: MIT
// Copyright (c) github.com/vblendpd

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "texture.h"
#include <cmath>

bool Texture::LoadFromFile(const std::string& path) {
  int w           = 0;
  int h           = 0;
  int srcChannels = 0;

  // Force 4 channels so every loaded image ends up in a uniform layout
  unsigned char* data = stbi_load(path.c_str(), &w, &h, &srcChannels, 4);
  if (!data) {
    Valid = false;
    Width = Height = 0;
    Pixels.clear();
    return false;
  }

  Width  = w;
  Height = h;
  Pixels.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
  for (int i = 0; i < w * h; i++) {
    unsigned char r = data[i * 4 + 0];
    unsigned char g = data[i * 4 + 1];
    unsigned char b = data[i * 4 + 2];

    // Alpha intentionally ignored
    Pixels[i] = (0xFFu << 24) | (static_cast<uint32_t>(r) << 16) | (static_cast<uint32_t>(g) << 8) | static_cast<uint32_t>(b);
  }
  stbi_image_free(data);

  Valid = true;
  return true;
}

Vec3 Texture::SampleNearest(float u, float v) const {
  if (!Valid || Width <= 0 || Height <= 0)
    return FallbackColor;

  // Repeat/wrap addressing: fold u,v into [0,1)
  u = u - std::floor(u);
  v = v - std::floor(v);

  int x = static_cast<int>(u * static_cast<float>(Width));
  int y = static_cast<int>(v * static_cast<float>(Height));
  if (x >= Width)
    x = Width - 1;
  if (y >= Height)
    y = Height - 1;
  if (x < 0)
    x = 0;
  if (y < 0)
    y = 0;

  const uint32_t px = Pixels[static_cast<size_t>(y) * Width + x];
  const float r     = static_cast<float>((px >> 16) & 0xFF) / 255.0f;
  const float g     = static_cast<float>((px >> 8) & 0xFF) / 255.0f;
  const float b     = static_cast<float>(px & 0xFF) / 255.0f;
  return Vec3(r, g, b);
}
