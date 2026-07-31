// SPDX-License-Identifier: MIT
// Copyright (c) github.com/vblendpd

// Minimal dependency-free math library used by the rasterizer
// Matrices are stored row-major in a flat float[16] (m[row*4+col])
// Left-handed coordinate system NDC z in [0,1] (near=0, far=1)
#pragma once
#include <cmath>
#include <immintrin.h>

const float PI = 3.14159265358979323846f;

struct Vec2 {
  float x = 0.0f;
  float y = 0.0f;

  Vec2() = default;

  Vec2(float a, float b): x(a), y(b) {}

  Vec2 operator+(const Vec2& o) const {
    return {x + o.x, y + o.y};
  }

  Vec2 operator-(const Vec2& o) const {
    return {x - o.x, y - o.y};
  }

  Vec2 operator*(float s) const {
    return {x * s, y * s};
  }
};

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;

  Vec3() = default;

  Vec3(float a, float b, float c): x(a), y(b), z(c) {}

  Vec3 operator+(const Vec3& o) const {
    return {x + o.x, y + o.y, z + o.z};
  }

  Vec3 operator-(const Vec3& o) const {
    return {x - o.x, y - o.y, z - o.z};
  }

  Vec3 operator-() const {
    return {-x, -y, -z};
  }

  Vec3 operator*(float s) const {
    return {x * s, y * s, z * s};
  }

  Vec3 operator*(const Vec3& o) const {
    return {x * o.x, y * o.y, z * o.z};
  }

  static float Dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
  }

  static Vec3 Cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
  }

  float GetLength() const {
    return std::sqrt(x * x + y * y + z * z);
  }

  Vec3 Normalized() const {
    const float len = GetLength();
    if (len < 1e-8f)
      return {0, 0, 0};
    const float il = 1.0f / len;
    return {x * il, y * il, z * il};
  }
};

inline Vec3 Clamp(const Vec3& v) {
  Vec3 r;
  r.x = v.x < 0.0f ? 0.0f : (v.x > 1.0f ? 1.0f : v.x);
  r.y = v.y < 0.0f ? 0.0f : (v.y > 1.0f ? 1.0f : v.y);
  r.z = v.z < 0.0f ? 0.0f : (v.z > 1.0f ? 1.0f : v.z);
  return r;
}

struct Vec4 {
  float x = 0;
  float y = 0;
  float z = 0;
  float w = 0;

  Vec4() = default;

  Vec4(float a, float b, float c, float d): x(a), y(b), z(c), w(d) {}

  Vec4(const Vec3& v, float w): x(v.x), y(v.y), z(v.z), w(w) {}

  Vec3 XYZ() const {
    return {x, y, z};
  }
};

struct Mat4 {
  float m[16] = {
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1
  };

  static Mat4 Identity() {
    return Mat4();
  }

  static Mat4 Translation(const Vec3& t) {
    Mat4 r;
    r.m[3]  = t.x;
    r.m[7]  = t.y;
    r.m[11] = t.z;
    return r;
  }

  static Mat4 Scale(float s) {
    Mat4 r;
    r.m[0]  = s;
    r.m[5]  = s;
    r.m[10] = s;
    return r;
  }

  static Mat4 RotationX(float a) {
    Mat4 r;
    const float c = std::cos(a);
    const float s = std::sin(a);
    r.m[5]        =  c;
    r.m[6]        = -s;
    r.m[9]        =  s;
    r.m[10]       =  c;
    return r;
  }

  static Mat4 RotationY(float a) {
    Mat4 r;
    const float c = std::cos(a);
    const float s = std::sin(a);
    r.m[0]  =  c;
    r.m[2]  =  s;
    r.m[8]  = -s;
    r.m[10] =  c;
    return r;
  }

  static Mat4 RotationZ(float a) {
    Mat4 r;
    const float c = std::cos(a);
    const float s = std::sin(a);
    r.m[0]        =  c;
    r.m[1]        = -s;
    r.m[4]        =  s;
    r.m[5]        =  c;
    return r;
  }

  // Left-handed look-at
  static Mat4 LookAt(const Vec3& eye, const Vec3& target, const Vec3& up) {
    const Vec3 z = (target - eye).Normalized();     //forward
    const Vec3 x = Vec3::Cross(up, z).Normalized(); //right
    const Vec3 y = Vec3::Cross(z, x);               //up

    Mat4 r;
    r.m[0]  = x.x;
    r.m[1]  = x.y;
    r.m[2]  = x.z;
    r.m[3]  = -Vec3::Dot(x, eye);
    r.m[4]  = y.x;
    r.m[5]  = y.y;
    r.m[6]  = y.z;
    r.m[7]  = -Vec3::Dot(y, eye);
    r.m[8]  = z.x;
    r.m[9]  = z.y;
    r.m[10] = z.z;
    r.m[11] = -Vec3::Dot(z, eye);
    r.m[12] = 0;
    r.m[13] = 0;
    r.m[14] = 0;
    r.m[15] = 1;
    return r;
  }

  // Left-handed perspective projection NDC z in [0,1]
  static Mat4 Perspective(float fovYRadians, float aspect, float zNear, float zFar) {
    Mat4 r{};
    for (int i = 0; i < 16; i++)
      r.m[i] = 0.0f;
    const float yScale = 1.0f / std::tan(fovYRadians * 0.5f);
    const float xScale = yScale / aspect;
    r.m[0]             = xScale;
    r.m[5]             = yScale;
    r.m[10]            = zFar / (zFar - zNear);
    r.m[11]            = -zNear * zFar / (zFar - zNear);
    r.m[14]            = 1.0f;
    r.m[15]            = 0.0f;
    return r;
  }

  static Mat4 Multiply(const Mat4& a, const Mat4& b) {
    Mat4 r;

    // b rows each replicated into both 128-bit lanes of a ymm register
    __m128 b0 = _mm_loadu_ps(&b.m[0]);
    __m128 b1 = _mm_loadu_ps(&b.m[4]);
    __m128 b2 = _mm_loadu_ps(&b.m[8]);
    __m128 b3 = _mm_loadu_ps(&b.m[12]);

    __m256 B0 = _mm256_set_m128(b0, b0);
    __m256 B1 = _mm256_set_m128(b1, b1);
    __m256 B2 = _mm256_set_m128(b2, b2);
    __m256 B3 = _mm256_set_m128(b3, b3);

    // a rows 0-1 and 2-3 two rows per ymm register
    __m256 A01 = _mm256_loadu_ps(&a.m[0]); // [row0 | row1]
    __m256 A23 = _mm256_loadu_ps(&a.m[8]); // [row2 | row3]

    // _mm256_permute_ps broadcasts column k within each 128-bit lane independently
    // giving a[row0][k] in the low lane and a[row1][k] in the high lane simultaneously
    __m256 R01 = _mm256_mul_ps(_mm256_permute_ps(A01, _MM_SHUFFLE(0, 0, 0, 0)), B0);
    R01        = _mm256_fmadd_ps(_mm256_permute_ps(A01, _MM_SHUFFLE(1, 1, 1, 1)), B1, R01);
    R01        = _mm256_fmadd_ps(_mm256_permute_ps(A01, _MM_SHUFFLE(2, 2, 2, 2)), B2, R01);
    R01        = _mm256_fmadd_ps(_mm256_permute_ps(A01, _MM_SHUFFLE(3, 3, 3, 3)), B3, R01);

    __m256 R23 = _mm256_mul_ps(_mm256_permute_ps(A23, _MM_SHUFFLE(0, 0, 0, 0)), B0);
    R23        = _mm256_fmadd_ps(_mm256_permute_ps(A23, _MM_SHUFFLE(1, 1, 1, 1)), B1, R23);
    R23        = _mm256_fmadd_ps(_mm256_permute_ps(A23, _MM_SHUFFLE(2, 2, 2, 2)), B2, R23);
    R23        = _mm256_fmadd_ps(_mm256_permute_ps(A23, _MM_SHUFFLE(3, 3, 3, 3)), B3, R23);

    _mm256_storeu_ps(&r.m[0], R01);
    _mm256_storeu_ps(&r.m[8], R23);

    return r;
  }

  Mat4 operator*(const Mat4& o) const {
    return Multiply(*this, o);
  }

  Vec4 MulVec4(const Vec4& v) const {
    __m256 A01 = _mm256_loadu_ps(&m[0]); // [row0 | row1]
    __m256 A23 = _mm256_loadu_ps(&m[8]); // [row2 | row3]

    __m128 v128 = _mm_loadu_ps(&v.x); // {x, y, z, w}
    __m256 V    = _mm256_set_m128(v128, v128);

    // imm 0xF1: multiply all 4 elements per lane, write sum to slot 0
    __m256 D01 = _mm256_dp_ps(A01, V, 0xF1);
    __m256 D23 = _mm256_dp_ps(A23, V, 0xF1);

    Vec4 r;
    r.x = _mm256_cvtss_f32(D01);                        // dot(row0, v)
    r.y = _mm_cvtss_f32(_mm256_extractf128_ps(D01, 1)); // dot(row1, v)
    r.z = _mm256_cvtss_f32(D23);                        // dot(row2, v)
    r.w = _mm_cvtss_f32(_mm256_extractf128_ps(D23, 1)); // dot(row3, v)
    return r;
  }

  Vec3 MulDir(const Vec3& v) const {
    __m256 A01  = _mm256_loadu_ps(&m[0]); // [row0 | row1]
    __m128 row2 = _mm_loadu_ps(&m[8]);

    __m128 v128 = _mm_setr_ps(v.x, v.y, v.z, 0.0f);
    __m256 V    = _mm256_set_m128(v128, v128);

    // imm 0x71: multiply only elements 0,1,2 per lane (skip col 3), write sum to slot 0
    __m256 D01 = _mm256_dp_ps(A01, V, 0x71);
    __m128 D2  = _mm_dp_ps(row2, v128, 0x71);

    Vec3 r;
    r.x = _mm256_cvtss_f32(D01);                        // dot(row0.xyz, v)
    r.y = _mm_cvtss_f32(_mm256_extractf128_ps(D01, 1)); // dot(row1.xyz, v)
    r.z = _mm_cvtss_f32(D2);                            // dot(row2.xyz, v)
    return r;
  }
};
