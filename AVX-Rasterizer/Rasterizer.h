// SPDX-License-Identifier: MIT
// Copyright (c) github.com/vblendpd

#pragma once
#include "Math.h"

struct Framebuffer {
  int Width             = 0;
  int Height            = 0;
  uint32_t* ColorBuffer = nullptr; // not owned (points into the DIB section bits)
  float* DepthBuffer    = nullptr; // owned by this struct

  void Init(int width, int height, uint32_t* externalColorBits) {
    Shutdown();
    Width       = width;
    Height      = height;
    ColorBuffer = externalColorBits;
    DepthBuffer = new float[static_cast<size_t>(width) * static_cast<size_t>(height)];
  }

  void Shutdown() {
    delete[] DepthBuffer;
    DepthBuffer = nullptr;
    ColorBuffer = nullptr;
    Width       = Height = 0;
  }

  void ClearDepth(float value = 1.0f) {
    for (int i = 0; i < Width * Height; i++)
      DepthBuffer[i] = value;
  }

  void ClearColor(uint32_t argb) {
    for (int i = 0; i < Width * Height; i++)
      ColorBuffer[i] = argb;
  }

  ~Framebuffer() {
    Shutdown();
  }
};

// Output of the vertex-shading stage: already projected and perspective in screen space
// with attributes pre-multiplied by 1/w so the rasterizer can do perspective-correct interpolation
struct VSOutput {
  float sx   = 0; // screen-space pixel coordinates (pixel centers at .5)
  float sy   = 0;
  float InvW = 0;         // 1 / clip.w
  float zNDC = 0;         // NDC depth in [0,1], linear in screen space (no /w needed)
  Vec3 ColorOverW;        // Gouraud-lit vertex color * InvW (used when no normal map is bound)
  Vec2 uvOverW;           // uv * InvW
  Vec3 AlbedoTintOverW;   // raw unlit vertex color * InvW
  Vec3 WorldPosOverW;     // world-space position * InvW
  Vec3 WorldNormalOverW;  // world-space normal * InvW
  Vec3 WorldTangentOverW; // world-space tangent * InvW
};

// Transforms one Vertex through model/view/projection + a directional light
VSOutput ShadeVertex(const struct Vertex& v, const Mat4& model, const Mat4& mvp, const Mat4& normalMat,
                     const Vec3& lightDir, int screenWidth, int screenHeight);

// Describes a texture as a flat gatherable buffer: a raw pointer + row-major dimensions
// Thisis what the AVX2 paths in rasterizer.cpp need since '_mm256_i32gather_epi32' requires base + offsets
struct TextureView {
  const uint32_t* Pixels = nullptr; // row-major, top row first, 0x00RRGGBB per texel
  int Width              = 0;
  int Height             = 0;
  Vec3 FallbackColor     = Vec3(1.0f, 1.0f, 1.0f); //whenever pixels == nullptr
};

class Rasterizer {
public:
  // Diffuse/albedo texture
  static void SetTexture(const TextureView& tex);
  static void ClearTexture();

  static void SetNormalMap(const TextureView& tex);
  static void ClearNormalMap();

  static void SetSpecularMap(const TextureView& tex);
  static void ClearSpecularMap();

  static void SetLighting(const Vec3& lightDir, const Vec3& cameraPos,
                          const Vec3& specularColor = Vec3(1.0f, 1.0f, 1.0f),
                          float ambient             = 0.15f, float diffuseStrength = 0.85f,
                          float specularStrength    = 0.4f, float shininess        = 32.0f);

  static void SetBackfaceCulling(bool enabled);

  static void DrawTriangle(Framebuffer& fb, const VSOutput& v0, const VSOutput& v1, const VSOutput& v2);
};
