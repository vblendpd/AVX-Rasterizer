// SPDX-License-Identifier: MIT
// Copyright (c) github.com/vblendpd

#include "mesh.h"
#include "rasterizer.h"
#include <algorithm>
#include <cmath>
#include <immintrin.h>

namespace {
  TextureView g_DiffuseView; // pixels == nullptr => not bound / no diffuse texture
  bool g_DiffuseBound = false;
  TextureView g_NormalMapView; // only meaningful when g_NormalMapBound
  bool g_NormalMapBound = false;
  TextureView g_SpecularView; // only meaningful when g_SpecularBound
  bool g_SpecularBound = false;

  bool g_BackfaceCullingEnabled = true;

  // Per-pixel lighting/material parameters (used only by the normal-mapped path)
  Vec3 g_LightDir          = Vec3(0.4f, -0.7f, 0.5f).Normalized();
  Vec3 g_CameraPos         = Vec3(0, 0, -6);
  Vec3 g_SpecularColor     = Vec3(1.0f, 1.0f, 1.0f);
  float g_Ambient          = 0.15f;
  float g_DiffuseStrength  = 0.85f;
  float g_SpecularStrength = 0.8f;
  float g_Shininess        = 32.0f;
}

void Rasterizer::SetTexture(const TextureView& tex) {
  g_DiffuseView  = tex;
  g_DiffuseBound = true;
}

void Rasterizer::ClearTexture() {
  g_DiffuseBound = false;
  g_DiffuseView  = TextureView{};
}

void Rasterizer::SetNormalMap(const TextureView& tex) {
  g_NormalMapView  = tex;
  g_NormalMapBound = true;
}

void Rasterizer::ClearNormalMap() {
  g_NormalMapBound = false;
  g_NormalMapView  = TextureView{};
}

void Rasterizer::SetSpecularMap(const TextureView& tex) {
  g_SpecularView  = tex;
  g_SpecularBound = true;
}

void Rasterizer::ClearSpecularMap() {
  g_SpecularBound = false;
  g_SpecularView  = TextureView{};
}

void Rasterizer::SetLighting(const Vec3& lightDir, const Vec3& cameraPos, const Vec3& specularColor,
                             float ambient, float diffuseStrength,
                             float specularStrength, float shininess) {
  g_LightDir         = lightDir;
  g_CameraPos        = cameraPos;
  g_SpecularColor    = specularColor;
  g_Ambient          = ambient;
  g_DiffuseStrength  = diffuseStrength;
  g_SpecularStrength = specularStrength;
  g_Shininess        = shininess;
}

void Rasterizer::SetBackfaceCulling(bool enabled) {
  g_BackfaceCullingEnabled = enabled;
}

VSOutput ShadeVertex(const Vertex& v, const Mat4& model, const Mat4& mvp, const Mat4& normalMat,
                     const Vec3& lightDir, int screenWidth, int screenHeight) {
  // Clip space position
  const Vec4 clip = mvp.MulVec4(Vec4(v.Pos, 1.0f));

  // World-space position normal & tangent (tangent re-orthogonalized against the normal)
  const Vec3 worldPos    = model.MulVec4(Vec4(v.Pos, 1.0f)).XYZ();
  const Vec3 worldNormal = normalMat.MulDir(v.Normal).Normalized();
  Vec3 worldTangent      = normalMat.MulDir(v.Tangent);
  worldTangent           = (worldTangent - worldNormal * Vec3::Dot(worldTangent, worldNormal)).Normalized();

  // Simple directional light + ambient term
  const float ndotl           = std::max(0.0f, Vec3::Dot(worldNormal, -lightDir));
  const float ambient         = 0.15f;
  const float diffuseStrength = 0.85f;
  Vec3 shaded                 = Clamp(v.Color * (ambient + diffuseStrength * ndotl));

  VSOutput out;
  const float invW = std::fabs(clip.w) > 1e-8f ? (1.0f / clip.w) : 0.0f;
  out.InvW         = invW;

  // Perspective divide -> NDC
  const float ndcX = clip.x * invW;
  const float ndcY = clip.y * invW;
  const float ndcZ = clip.z * invW; // already in [0,1] range (see Mat4::Perspective)

  // Viewport transform -> screen pixels
  out.sx   = (ndcX * 0.5f + 0.5f) * static_cast<float>(screenWidth);
  out.sy   = (1.0f - (ndcY * 0.5f + 0.5f)) * static_cast<float>(screenHeight); // flip Y: NDC up -> screen down
  out.zNDC = ndcZ;

  // Attributes pre-divided by w for perspective-correct interpolation
  out.ColorOverW        = shaded * invW;
  out.uvOverW           = v.UV * invW;
  out.AlbedoTintOverW   = v.Color * invW;
  out.WorldPosOverW     = worldPos * invW;
  out.WorldNormalOverW  = worldNormal * invW;
  out.WorldTangentOverW = worldTangent * invW;

  return out;
}

// Packs 8 lanes of clamped [0,1] float RGB into 0x00RRGGBB per pixel
// Returns a __m256i of packed 32-bit pixels
__m256i PackColor8(__m256 r, __m256 g, __m256 b) {
  const __m256 scale = _mm256_set1_ps(255.0f);
  const __m256 half  = _mm256_set1_ps(0.5f);
  const __m256 zero  = _mm256_setzero_ps();
  const __m256 one   = _mm256_set1_ps(1.0f);

  r = _mm256_min_ps(_mm256_max_ps(r, zero), one);
  g = _mm256_min_ps(_mm256_max_ps(g, zero), one);
  b = _mm256_min_ps(_mm256_max_ps(b, zero), one);

  __m256i ri = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(r, scale), half));
  __m256i gi = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(g, scale), half));
  __m256i bi = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(b, scale), half));

  __m256i alpha = _mm256_set1_epi32(0xFF);
  __m256i pixel = _mm256_or_si256(_mm256_or_si256(_mm256_slli_epi32(alpha, 24), _mm256_slli_epi32(ri, 16)),
                                  _mm256_or_si256(_mm256_slli_epi32(gi, 8), bi));
  return pixel;
}

// Reciprocal-sqrt: one Newton-Raphson step on top of the hardware rsqrt approximation
__m256 FastRsqrt(__m256 x) {
  __m256 y          = _mm256_rsqrt_ps(x);
  __m256 y2         = _mm256_mul_ps(y, y);
  __m256 xy2        = _mm256_mul_ps(x, y2);
  __m256 correction = _mm256_sub_ps(_mm256_set1_ps(1.5f), _mm256_mul_ps(_mm256_set1_ps(0.5f), xy2));
  return _mm256_mul_ps(y, correction);
}

// Normalizes an 8-lane 3-vector in place
// Guards against zero-length inputs (which would otherwise send rsqrt to +Inf and then 0*Inf -> NaN)
void Normalize3(__m256& x, __m256& y, __m256& z) {
  __m256 lenSq  = _mm256_add_ps(_mm256_mul_ps(x, x), _mm256_add_ps(_mm256_mul_ps(y, y), _mm256_mul_ps(z, z)));
  lenSq         = _mm256_max_ps(lenSq, _mm256_set1_ps(1e-12f));
  __m256 invLen = FastRsqrt(lenSq);
  x             = _mm256_mul_ps(x, invLen);
  y             = _mm256_mul_ps(y, invLen);
  z             = _mm256_mul_ps(z, invLen);
}

__m256 Dot3(__m256 ax, __m256 ay, __m256 az, __m256 bx, __m256 by, __m256 bz) {
  return _mm256_add_ps(_mm256_mul_ps(ax, bx), _mm256_add_ps(_mm256_mul_ps(ay, by), _mm256_mul_ps(az, bz)));
}

void Cross3(__m256 ax, __m256 ay, __m256 az, __m256 bx, __m256 by, __m256 bz, __m256& rx, __m256& ry, __m256& rz) {
  rx = _mm256_sub_ps(_mm256_mul_ps(ay, bz), _mm256_mul_ps(az, by));
  ry = _mm256_sub_ps(_mm256_mul_ps(az, bx), _mm256_mul_ps(ax, bz));
  rz = _mm256_sub_ps(_mm256_mul_ps(ax, by), _mm256_mul_ps(ay, bx));
}

__m256 FastLog2(__m256 x) {
  __m256i xi           = _mm256_castps_si256(x);
  __m256i mantissaBits = _mm256_and_si256(xi, _mm256_set1_epi32(0x007FFFFF));
  __m256i mxBits       = _mm256_or_si256(mantissaBits, _mm256_set1_epi32(0x3f000000));
  __m256 mx            = _mm256_castsi256_ps(mxBits);

  __m256 xAsFloat = _mm256_cvtepi32_ps(xi); // reinterprets the bit pattern as an integer, then converts
  __m256 y        = _mm256_mul_ps(xAsFloat, _mm256_set1_ps(1.1920928955078125e-7f));

  __m256 result = _mm256_sub_ps(y, _mm256_set1_ps(124.22551499f));
  result        = _mm256_sub_ps(result, _mm256_mul_ps(_mm256_set1_ps(1.498030302f), mx));
  __m256 denom  = _mm256_add_ps(_mm256_set1_ps(0.3520887068f), mx);
  result        = _mm256_sub_ps(result, _mm256_div_ps(_mm256_set1_ps(1.72587999f), denom));
  return result;
}

__m256 FastExp2(__m256 p) {
  __m256 clipp = _mm256_max_ps(p, _mm256_set1_ps(-126.0f));
  __m256 w     = _mm256_floor_ps(clipp);
  __m256 z     = _mm256_sub_ps(clipp, w);

  __m256 poly = _mm256_add_ps(clipp, _mm256_set1_ps(121.2740575f));
  poly        = _mm256_add_ps(poly, _mm256_div_ps(_mm256_set1_ps(27.7280233f), _mm256_sub_ps(_mm256_set1_ps(4.84252568f), z)));
  poly        = _mm256_sub_ps(poly, _mm256_mul_ps(_mm256_set1_ps(1.49012907f), z));

  __m256 scaled = _mm256_mul_ps(poly, _mm256_set1_ps(static_cast<float>(1 << 23)));
  __m256i asInt = _mm256_cvttps_epi32(scaled);
  return _mm256_castsi256_ps(asInt);
}

// x^exponent for x in [0,1], exponent a per-draw-call scalar constant (the specular shininess)
// Clamps x away from 0 first since FastLog2(0) is undefined
inline __m256 FastPow(__m256 x, float exponent) {
  __m256 xc = _mm256_max_ps(x, _mm256_set1_ps(1e-6f));
  __m256 l  = FastLog2(xc);
  return FastExp2(_mm256_mul_ps(l, _mm256_set1_ps(exponent)));
}

// Gathers 8 texels (nearest, repeat/wrap addressing) from a packed 0x00RRGGBB row-major buffer given 8-wide (u,v)
// Returns rgb in [0,1]
void GatherTexture(const TextureView& tex, __m256 u, __m256 v, __m256& r, __m256& g, __m256& b) {
  __m256 uw = _mm256_sub_ps(u, _mm256_floor_ps(u));
  __m256 vw = _mm256_sub_ps(v, _mm256_floor_ps(v));

  __m256 fx = _mm256_mul_ps(uw, _mm256_set1_ps(static_cast<float>(tex.Width)));
  __m256 fy = _mm256_mul_ps(vw, _mm256_set1_ps(static_cast<float>(tex.Height)));

  __m256i xi = _mm256_cvttps_epi32(fx);
  __m256i yi = _mm256_cvttps_epi32(fy);

  xi = _mm256_max_epi32(xi, _mm256_setzero_si256());
  xi = _mm256_min_epi32(xi, _mm256_set1_epi32(tex.Width - 1));
  yi = _mm256_max_epi32(yi, _mm256_setzero_si256());
  yi = _mm256_min_epi32(yi, _mm256_set1_epi32(tex.Height - 1));

  __m256i index  = _mm256_add_epi32(_mm256_mullo_epi32(yi, _mm256_set1_epi32(tex.Width)), xi);
  __m256i packed = _mm256_i32gather_epi32(reinterpret_cast<const int*>(tex.Pixels), index, 4);

  __m256i ri = _mm256_and_si256(_mm256_srli_epi32(packed, 16), _mm256_set1_epi32(0xFF));
  __m256i gi = _mm256_and_si256(_mm256_srli_epi32(packed, 8), _mm256_set1_epi32(0xFF));
  __m256i bi = _mm256_and_si256(packed, _mm256_set1_epi32(0xFF));

  const __m256 inv255 = _mm256_set1_ps(1.0f / 255.0f);
  r                   = _mm256_mul_ps(_mm256_cvtepi32_ps(ri), inv255);
  g                   = _mm256_mul_ps(_mm256_cvtepi32_ps(gi), inv255);
  b                   = _mm256_mul_ps(_mm256_cvtepi32_ps(bi), inv255);
}

// Either gathers from tex (if it has real pixel data) or broadcasts its fallback color
void SampleTextureOrFallback(const TextureView& tex, __m256 u, __m256 v, __m256& r, __m256& g, __m256& b) {
  if (tex.Pixels != nullptr) {
    GatherTexture(tex, u, v, r, g, b);
  }
  else {
    r = _mm256_set1_ps(tex.FallbackColor.x);
    g = _mm256_set1_ps(tex.FallbackColor.y);
    b = _mm256_set1_ps(tex.FallbackColor.z);
  }
}

// x[i] valid for i < remaining, else masked off remaining is (maxX-x+1)
__m256 MakeXValidMask(int remaining) {
  if (remaining >= 8)
    return _mm256_castsi256_ps(_mm256_set1_epi32(-1));

  alignas(32) int validMask[8];
  for (int i = 0; i < 8; i++)
    validMask[i] = i < remaining ? -1 : 0;
  return _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(validMask)));
}

// E_ab(p) = (p.x - a.x)*(b.y - a.y) - (p.y - a.y)*(b.x - a.x) = A*p.x + B*p.y + C
void EdgeCoeffs(const VSOutput& a, const VSOutput& b, float& oa, float& ob, float& oc) {
  oa = b.sy - a.sy;
  ob = -(b.sx - a.sx);
  oc = -(oa * a.sx + ob * a.sy);
};

__m256 Interp(__m256 w0, __m256 w1, __m256 w2, __m256 a0, __m256 a1, __m256 a2, __m256 wRecip) {
  __m256 s = _mm256_add_ps(_mm256_mul_ps(w0, a0), _mm256_add_ps(_mm256_mul_ps(w1, a1), _mm256_mul_ps(w2, a2)));
  return _mm256_mul_ps(s, wRecip);
};

void Rasterizer::DrawTriangle(Framebuffer& fb, const VSOutput& v0, const VSOutput& v1, const VSOutput& v2) {
  // Bounding box clipped to framebuffer
  float minXf = std::min({v0.sx, v1.sx, v2.sx});
  float maxXf = std::max({v0.sx, v1.sx, v2.sx});
  float minYf = std::min({v0.sy, v1.sy, v2.sy});
  float maxYf = std::max({v0.sy, v1.sy, v2.sy});

  int minX = std::max(0, static_cast<int>(std::floor(minXf)));
  int maxX = std::min(fb.Width - 1, static_cast<int>(std::ceil(maxXf)));
  int minY = std::max(0, static_cast<int>(std::floor(minYf)));
  int maxY = std::min(fb.Height - 1, static_cast<int>(std::ceil(maxYf)));
  if (minX > maxX || minY > maxY)
    return; // offscreen

  float A0, B0, C0;
  EdgeCoeffs(v1, v2, A0, B0, C0); // opposite v0, weight for v0
  float A1, B1, C1;
  EdgeCoeffs(v2, v0, A1, B1, C1); // opposite v1, weight for v1
  float A2, B2, C2;
  EdgeCoeffs(v0, v1, A2, B2, C2); // opposite v2, weight for v2

  float area = A2 * v2.sx + B2 * v2.sy + C2; // = E01(v2), twice the signed triangle area
  if (std::fabs(area) < 1e-8f)
    return; // degenerate

  // Backface cull
  if (g_BackfaceCullingEnabled && area < 0.0f)
    return;

  if (area < 0.0f) {
    A0   = -A0;
    B0   = -B0;
    C0   = -C0;
    A1   = -A1;
    B1   = -B1;
    C1   = -C1;
    A2   = -A2;
    B2   = -B2;
    C2   = -C2;
    area = -area;
  }
  float invArea = 1.0f / area;

  // Shared per-triangle setup (used by all three paths below)
  const __m256 lane     = _mm256_set_ps(7, 6, 5, 4, 3, 2, 1, 0);
  const __m256 vA0      = _mm256_set1_ps(A0);
  const __m256 vA1      = _mm256_set1_ps(A1);
  const __m256 vA2      = _mm256_set1_ps(A2);
  const __m256 vInvArea = _mm256_set1_ps(invArea);
  const __m256 zeroF    = _mm256_setzero_ps();
  const __m256 vz0      = _mm256_set1_ps(v0.zNDC);
  const __m256 vz1      = _mm256_set1_ps(v1.zNDC);
  const __m256 vz2      = _mm256_set1_ps(v2.zNDC);
  const __m256 vw0      = _mm256_set1_ps(v0.InvW);
  const __m256 vw1      = _mm256_set1_ps(v1.InvW);
  const __m256 vw2      = _mm256_set1_ps(v2.InvW);

  if (g_NormalMapBound) {
    // per-pixel Blinn-Phong with tangent-space normal mapping
    const __m256 px0  = _mm256_set1_ps(v0.WorldPosOverW.x);
    const __m256 px1  = _mm256_set1_ps(v1.WorldPosOverW.x);
    const __m256 px2  = _mm256_set1_ps(v2.WorldPosOverW.x);
    const __m256 py0v = _mm256_set1_ps(v0.WorldPosOverW.y);
    const __m256 py1v = _mm256_set1_ps(v1.WorldPosOverW.y);
    const __m256 py2v = _mm256_set1_ps(v2.WorldPosOverW.y);
    const __m256 pz0  = _mm256_set1_ps(v0.WorldPosOverW.z);
    const __m256 pz1  = _mm256_set1_ps(v1.WorldPosOverW.z);
    const __m256 pz2  = _mm256_set1_ps(v2.WorldPosOverW.z);

    const __m256 nx0 = _mm256_set1_ps(v0.WorldNormalOverW.x);
    const __m256 nx1 = _mm256_set1_ps(v1.WorldNormalOverW.x);
    const __m256 nx2 = _mm256_set1_ps(v2.WorldNormalOverW.x);
    const __m256 ny0 = _mm256_set1_ps(v0.WorldNormalOverW.y);
    const __m256 ny1 = _mm256_set1_ps(v1.WorldNormalOverW.y);
    const __m256 ny2 = _mm256_set1_ps(v2.WorldNormalOverW.y);
    const __m256 nz0 = _mm256_set1_ps(v0.WorldNormalOverW.z);
    const __m256 nz1 = _mm256_set1_ps(v1.WorldNormalOverW.z);
    const __m256 nz2 = _mm256_set1_ps(v2.WorldNormalOverW.z);

    const __m256 tx0 = _mm256_set1_ps(v0.WorldTangentOverW.x);
    const __m256 tx1 = _mm256_set1_ps(v1.WorldTangentOverW.x);
    const __m256 tx2 = _mm256_set1_ps(v2.WorldTangentOverW.x);
    const __m256 ty0 = _mm256_set1_ps(v0.WorldTangentOverW.y);
    const __m256 ty1 = _mm256_set1_ps(v1.WorldTangentOverW.y);
    const __m256 ty2 = _mm256_set1_ps(v2.WorldTangentOverW.y);
    const __m256 tz0 = _mm256_set1_ps(v0.WorldTangentOverW.z);
    const __m256 tz1 = _mm256_set1_ps(v1.WorldTangentOverW.z);
    const __m256 tz2 = _mm256_set1_ps(v2.WorldTangentOverW.z);

    const __m256 u0v = _mm256_set1_ps(v0.uvOverW.x);
    const __m256 u1v = _mm256_set1_ps(v1.uvOverW.x);
    const __m256 u2v = _mm256_set1_ps(v2.uvOverW.x);
    const __m256 v0v = _mm256_set1_ps(v0.uvOverW.y);
    const __m256 v1v = _mm256_set1_ps(v1.uvOverW.y);
    const __m256 v2v = _mm256_set1_ps(v2.uvOverW.y);

    const __m256 ar0 = _mm256_set1_ps(v0.AlbedoTintOverW.x);
    const __m256 ar1 = _mm256_set1_ps(v1.AlbedoTintOverW.x);
    const __m256 ar2 = _mm256_set1_ps(v2.AlbedoTintOverW.x);
    const __m256 ag0 = _mm256_set1_ps(v0.AlbedoTintOverW.y);
    const __m256 ag1 = _mm256_set1_ps(v1.AlbedoTintOverW.y);
    const __m256 ag2 = _mm256_set1_ps(v2.AlbedoTintOverW.y);
    const __m256 ab0 = _mm256_set1_ps(v0.AlbedoTintOverW.z);
    const __m256 ab1 = _mm256_set1_ps(v1.AlbedoTintOverW.z);
    const __m256 ab2 = _mm256_set1_ps(v2.AlbedoTintOverW.z);

    const __m256 camX     = _mm256_set1_ps(g_CameraPos.x);
    const __m256 camY     = _mm256_set1_ps(g_CameraPos.y);
    const __m256 camZ     = _mm256_set1_ps(g_CameraPos.z);
    const __m256 toLightX = _mm256_set1_ps(-g_LightDir.x);
    const __m256 toLightY = _mm256_set1_ps(-g_LightDir.y);
    const __m256 toLightZ = _mm256_set1_ps(-g_LightDir.z);

    const __m256 vAmbient          = _mm256_set1_ps(g_Ambient);
    const __m256 vDiffuseStrength  = _mm256_set1_ps(g_DiffuseStrength);
    const __m256 vSpecularStrength = _mm256_set1_ps(g_SpecularStrength);
    const __m256 vSpecColorR       = _mm256_set1_ps(g_SpecularColor.x);
    const __m256 vSpecColorG       = _mm256_set1_ps(g_SpecularColor.y);
    const __m256 vSpecColorB       = _mm256_set1_ps(g_SpecularColor.z);
    const bool hasDiffuseTex       = g_DiffuseBound;
    const bool hasSpecularTex      = g_SpecularBound;

    for (int y = minY; y <= maxY; y++) {
      float py      = static_cast<float>(y) + 0.5f;
      float rowE0   = A0 * (static_cast<float>(minX) + 0.5f) + B0 * py + C0;
      float rowE1   = A1 * (static_cast<float>(minX) + 0.5f) + B1 * py + C1;
      float rowE2   = A2 * (static_cast<float>(minX) + 0.5f) + B2 * py + C2;
      int rowOffset = y * fb.Width;

      for (int x = minX; x <= maxX; x += 8) {
        __m256 e0 = _mm256_add_ps(_mm256_set1_ps(rowE0), _mm256_mul_ps(lane, vA0));
        __m256 e1 = _mm256_add_ps(_mm256_set1_ps(rowE1), _mm256_mul_ps(lane, vA1));
        __m256 e2 = _mm256_add_ps(_mm256_set1_ps(rowE2), _mm256_mul_ps(lane, vA2));

        __m256 inside = _mm256_and_ps(_mm256_cmp_ps(e0, zeroF, _CMP_GE_OQ),
                                      _mm256_and_ps(_mm256_cmp_ps(e1, zeroF, _CMP_GE_OQ),
                                                    _mm256_cmp_ps(e2, zeroF, _CMP_GE_OQ)));
        inside = _mm256_and_ps(inside, MakeXValidMask(maxX - x + 1));

        if (_mm256_movemask_ps(inside) == 0) {
          rowE0 += A0 * 8;
          rowE1 += A1 * 8;
          rowE2 += A2 * 8;
          continue;
        }

        __m256 w0 = _mm256_mul_ps(e0, vInvArea);
        __m256 w1 = _mm256_mul_ps(e1, vInvArea);
        __m256 w2 = _mm256_mul_ps(e2, vInvArea);

        __m256 zndc = _mm256_add_ps(_mm256_mul_ps(w0, vz0), _mm256_add_ps(_mm256_mul_ps(w1, vz1), _mm256_mul_ps(w2, vz2)));

        float* depthPtr      = &fb.DepthBuffer[rowOffset + x];
        __m256 existingDepth = _mm256_maskload_ps(depthPtr, _mm256_castps_si256(inside));
        __m256 finalMask     = _mm256_and_ps(inside, _mm256_cmp_ps(zndc, existingDepth, _CMP_LT_OQ));

        if (_mm256_movemask_ps(finalMask) == 0) {
          rowE0 += A0 * 8;
          rowE1 += A1 * 8;
          rowE2 += A2 * 8;
          continue;
        }

        __m256 invw   = _mm256_add_ps(_mm256_mul_ps(w0, vw0), _mm256_add_ps(_mm256_mul_ps(w1, vw1), _mm256_mul_ps(w2, vw2)));
        __m256 wRecip = _mm256_div_ps(_mm256_set1_ps(1.0f), invw);

        __m256 wpX = Interp(w0, w1, w2, px0, px1, px2, wRecip);
        __m256 wpY = Interp(w0, w1, w2, py0v, py1v, py2v, wRecip);
        __m256 wpZ = Interp(w0, w1, w2, pz0, pz1, pz2, wRecip);
        __m256 nX  = Interp(w0, w1, w2, nx0, nx1, nx2, wRecip);
        __m256 nY  = Interp(w0, w1, w2, ny0, ny1, ny2, wRecip);
        __m256 nZ  = Interp(w0, w1, w2, nz0, nz1, nz2, wRecip);
        __m256 tX  = Interp(w0, w1, w2, tx0, tx1, tx2, wRecip);
        __m256 tY  = Interp(w0, w1, w2, ty0, ty1, ty2, wRecip);
        __m256 tZ  = Interp(w0, w1, w2, tz0, tz1, tz2, wRecip);
        __m256 uu  = Interp(w0, w1, w2, u0v, u1v, u2v, wRecip);
        __m256 vv  = Interp(w0, w1, w2, v0v, v1v, v2v, wRecip);
        __m256 aR  = Interp(w0, w1, w2, ar0, ar1, ar2, wRecip);
        __m256 aG  = Interp(w0, w1, w2, ag0, ag1, ag2, wRecip);
        __m256 aB  = Interp(w0, w1, w2, ab0, ab1, ab2, wRecip);

        Normalize3(nX, nY, nZ);

        // Re-orthogonalize tangent against the (renormalized) normal, then normalize it too
        __m256 tDotN = Dot3(tX, tY, tZ, nX, nY, nZ);
        tX           = _mm256_sub_ps(tX, _mm256_mul_ps(nX, tDotN));
        tY           = _mm256_sub_ps(tY, _mm256_mul_ps(nY, tDotN));
        tZ           = _mm256_sub_ps(tZ, _mm256_mul_ps(nZ, tDotN));
        Normalize3(tX, tY, tZ);

        __m256 biX, biY, biZ;
        Cross3(nX, nY, nZ, tX, tY, tZ, biX, biY, biZ);

        // Decode tangent-space normal from the bump map: [0,1] -> [-1,1]
        __m256 nmR, nmG, nmB;
        SampleTextureOrFallback(g_NormalMapView, uu, vv, nmR, nmG, nmB);
        __m256 ntsX = _mm256_sub_ps(_mm256_mul_ps(nmR, _mm256_set1_ps(2.0f)), _mm256_set1_ps(1.0f));
        __m256 ntsY = _mm256_sub_ps(_mm256_mul_ps(nmG, _mm256_set1_ps(2.0f)), _mm256_set1_ps(1.0f));
        __m256 ntsZ = _mm256_sub_ps(_mm256_mul_ps(nmB, _mm256_set1_ps(2.0f)), _mm256_set1_ps(1.0f));
        Normalize3(ntsX, ntsY, ntsZ);

        // Tangent-space -> world-space via the TBN basis
        __m256 worldNX = _mm256_add_ps(_mm256_mul_ps(tX, ntsX), _mm256_add_ps(_mm256_mul_ps(biX, ntsY), _mm256_mul_ps(nX, ntsZ)));
        __m256 worldNY = _mm256_add_ps(_mm256_mul_ps(tY, ntsX), _mm256_add_ps(_mm256_mul_ps(biY, ntsY), _mm256_mul_ps(nY, ntsZ)));
        __m256 worldNZ = _mm256_add_ps(_mm256_mul_ps(tZ, ntsX), _mm256_add_ps(_mm256_mul_ps(biZ, ntsY), _mm256_mul_ps(nZ, ntsZ)));
        Normalize3(worldNX, worldNY, worldNZ);

        __m256 albR = aR;
        __m256 albG = aG;
        __m256 albB = aB;

        if (hasDiffuseTex) {
          __m256 dR, dG, dB;
          SampleTextureOrFallback(g_DiffuseView, uu, vv, dR, dG, dB);
          albR = _mm256_mul_ps(albR, dR);
          albG = _mm256_mul_ps(albG, dG);
          albB = _mm256_mul_ps(albB, dB);
        }

        __m256 ndotl = _mm256_max_ps(zeroF, Dot3(worldNX, worldNY, worldNZ, toLightX, toLightY, toLightZ));

        __m256 viewX = _mm256_sub_ps(camX, wpX);
        __m256 viewY = _mm256_sub_ps(camY, wpY);
        __m256 viewZ = _mm256_sub_ps(camZ, wpZ);
        Normalize3(viewX, viewY, viewZ);

        __m256 halfX = _mm256_add_ps(toLightX, viewX);
        __m256 halfY = _mm256_add_ps(toLightY, viewY);
        __m256 halfZ = _mm256_add_ps(toLightZ, viewZ);
        Normalize3(halfX, halfY, halfZ);

        __m256 specAngle = _mm256_max_ps(zeroF, Dot3(worldNX, worldNY, worldNZ, halfX, halfY, halfZ));
        __m256 spec      = FastPow(specAngle, g_Shininess);

        // Specular color: material constant optionally modulated by per-pixel specular map
        __m256 specR = vSpecColorR;
        __m256 specG = vSpecColorG;
        __m256 specB = vSpecColorB;
        if (hasSpecularTex) {
          __m256 smR, smG, smB;
          SampleTextureOrFallback(g_SpecularView, uu, vv, smR, smG, smB);
          specR = _mm256_mul_ps(specR, smR);
          specG = _mm256_mul_ps(specG, smG);
          specB = _mm256_mul_ps(specB, smB);
        }

        // Blinn-Phong diffuse color and specular color are independent terms
        __m256 lightTerm  = _mm256_add_ps(vAmbient, _mm256_mul_ps(vDiffuseStrength, ndotl));
        __m256 specFactor = _mm256_mul_ps(vSpecularStrength, spec);

        __m256 outR = _mm256_add_ps(_mm256_mul_ps(albR, lightTerm), _mm256_mul_ps(specR, specFactor));
        __m256 outG = _mm256_add_ps(_mm256_mul_ps(albG, lightTerm), _mm256_mul_ps(specG, specFactor));
        __m256 outB = _mm256_add_ps(_mm256_mul_ps(albB, lightTerm), _mm256_mul_ps(specB, specFactor));

        __m256i packed = PackColor8(outR, outG, outB);
        __m256i maski  = _mm256_castps_si256(finalMask);
        _mm256_maskstore_ps(depthPtr, maski, zndc);
        _mm256_maskstore_epi32(reinterpret_cast<int*>(&fb.ColorBuffer[rowOffset + x]), maski, packed);

        rowE0 += A0 * 8;
        rowE1 += A1 * 8;
        rowE2 += A2 * 8;
      }
    }
    return;
  }

  // Gouraud fill (optionally gather-textured)
  const __m256 vr0 = _mm256_set1_ps(v0.ColorOverW.x);
  const __m256 vr1 = _mm256_set1_ps(v1.ColorOverW.x);
  const __m256 vr2 = _mm256_set1_ps(v2.ColorOverW.x);

  const __m256 vg0 = _mm256_set1_ps(v0.ColorOverW.y);
  const __m256 vg1 = _mm256_set1_ps(v1.ColorOverW.y);
  const __m256 vg2 = _mm256_set1_ps(v2.ColorOverW.y);

  const __m256 vb0 = _mm256_set1_ps(v0.ColorOverW.z);
  const __m256 vb1 = _mm256_set1_ps(v1.ColorOverW.z);
  const __m256 vb2 = _mm256_set1_ps(v2.ColorOverW.z);

  const __m256 u0v = _mm256_set1_ps(v0.uvOverW.x);
  const __m256 u1v = _mm256_set1_ps(v1.uvOverW.x);
  const __m256 u2v = _mm256_set1_ps(v2.uvOverW.x);

  const __m256 vv0 = _mm256_set1_ps(v0.uvOverW.y);
  const __m256 vv1 = _mm256_set1_ps(v1.uvOverW.y);
  const __m256 vv2 = _mm256_set1_ps(v2.uvOverW.y);

  const bool hasTexture = g_DiffuseBound;

  for (int y = minY; y <= maxY; y++) {
    float py      = static_cast<float>(y) + 0.5f;
    float rowE0   = A0 * (static_cast<float>(minX) + 0.5f) + B0 * py + C0;
    float rowE1   = A1 * (static_cast<float>(minX) + 0.5f) + B1 * py + C1;
    float rowE2   = A2 * (static_cast<float>(minX) + 0.5f) + B2 * py + C2;
    int rowOffset = y * fb.Width;

    for (int x = minX; x <= maxX; x += 8) {
      __m256 e0 = _mm256_add_ps(_mm256_set1_ps(rowE0), _mm256_mul_ps(lane, vA0));
      __m256 e1 = _mm256_add_ps(_mm256_set1_ps(rowE1), _mm256_mul_ps(lane, vA1));
      __m256 e2 = _mm256_add_ps(_mm256_set1_ps(rowE2), _mm256_mul_ps(lane, vA2));

      __m256 inside = _mm256_and_ps(_mm256_cmp_ps(e0, zeroF, _CMP_GE_OQ),
                                    _mm256_and_ps(_mm256_cmp_ps(e1, zeroF, _CMP_GE_OQ),
                                                  _mm256_cmp_ps(e2, zeroF, _CMP_GE_OQ)));
      inside = _mm256_and_ps(inside, MakeXValidMask(maxX - x + 1));

      if (_mm256_movemask_ps(inside) == 0) {
        rowE0 += A0 * 8;
        rowE1 += A1 * 8;
        rowE2 += A2 * 8;
        continue;
      }

      __m256 w0 = _mm256_mul_ps(e0, vInvArea);
      __m256 w1 = _mm256_mul_ps(e1, vInvArea);
      __m256 w2 = _mm256_mul_ps(e2, vInvArea);

      __m256 zndc = _mm256_add_ps(_mm256_mul_ps(w0, vz0), _mm256_add_ps(_mm256_mul_ps(w1, vz1), _mm256_mul_ps(w2, vz2)));

      float* depthPtr      = &fb.DepthBuffer[rowOffset + x];
      __m256 existingDepth = _mm256_maskload_ps(depthPtr, _mm256_castps_si256(inside));
      __m256 finalMask     = _mm256_and_ps(inside, _mm256_cmp_ps(zndc, existingDepth, _CMP_LT_OQ));

      if (_mm256_movemask_ps(finalMask) == 0) {
        rowE0 += A0 * 8;
        rowE1 += A1 * 8;
        rowE2 += A2 * 8;
        continue;
      }

      __m256 invw   = _mm256_add_ps(_mm256_mul_ps(w0, vw0), _mm256_add_ps(_mm256_mul_ps(w1, vw1), _mm256_mul_ps(w2, vw2)));
      __m256 wRecip = _mm256_div_ps(_mm256_set1_ps(1.0f), invw);

      __m256 rOverW = _mm256_add_ps(_mm256_mul_ps(w0, vr0), _mm256_add_ps(_mm256_mul_ps(w1, vr1), _mm256_mul_ps(w2, vr2)));
      __m256 gOverW = _mm256_add_ps(_mm256_mul_ps(w0, vg0), _mm256_add_ps(_mm256_mul_ps(w1, vg1), _mm256_mul_ps(w2, vg2)));
      __m256 bOverW = _mm256_add_ps(_mm256_mul_ps(w0, vb0), _mm256_add_ps(_mm256_mul_ps(w1, vb1), _mm256_mul_ps(w2, vb2)));

      __m256 r = _mm256_mul_ps(rOverW, wRecip);
      __m256 g = _mm256_mul_ps(gOverW, wRecip);
      __m256 b = _mm256_mul_ps(bOverW, wRecip);

      if (hasTexture) {
        __m256 uOverW = _mm256_add_ps(_mm256_mul_ps(w0, u0v), _mm256_add_ps(_mm256_mul_ps(w1, u1v), _mm256_mul_ps(w2, u2v)));
        __m256 vOverW = _mm256_add_ps(_mm256_mul_ps(w0, vv0), _mm256_add_ps(_mm256_mul_ps(w1, vv1), _mm256_mul_ps(w2, vv2)));
        __m256 uu     = _mm256_mul_ps(uOverW, wRecip);
        __m256 vv     = _mm256_mul_ps(vOverW, wRecip);

        __m256 tR, tG, tB;
        SampleTextureOrFallback(g_DiffuseView, uu, vv, tR, tG, tB);
        r = _mm256_mul_ps(r, tR);
        g = _mm256_mul_ps(g, tG);
        b = _mm256_mul_ps(b, tB);
      }

      __m256i packed = PackColor8(r, g, b);
      __m256i maski  = _mm256_castps_si256(finalMask);
      _mm256_maskstore_ps(depthPtr, maski, zndc);
      _mm256_maskstore_epi32(reinterpret_cast<int*>(&fb.ColorBuffer[rowOffset + x]), maski, packed);

      rowE0 += A0 * 8;
      rowE1 += A1 * 8;
      rowE2 += A2 * 8;
    }
  }
}
