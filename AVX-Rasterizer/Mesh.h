// SPDX-License-Identifier: MIT
// Copyright (c) github.com/vblendpd

#pragma once
#include <vector>
#include <cstdint>
#include "Math.h"

struct Vertex {
  Vec3 Pos;     // object-space position
  Vec3 Normal;  // object-space normal (unit length)
  Vec3 Tangent; // object-space tangent (unit length, roughly aligned with +U)
  Vec3 Color;   // base albedo color RGB in [0,1]
  Vec2 UV;      // texture coordinates
};

struct Mesh {
  std::vector<Vertex> Vertices;
  std::vector<uint32_t> Indices; // triangle list
};

// Generates a cube centered at the origin
inline Mesh GenerateCube(float halfSize, const Vec3& baseColor) {
  Mesh mesh;

  struct Face {
    Vec3 normal, tangentCol, tangentRow;
  };
  // For each face: Vec3::Cross(tangentCol, tangentRow) == normal
  const Face faces[6] = {
    {Vec3( 1,  0,  0), Vec3(0, 1, 0), Vec3(0, 0, 1)},  // +X
    {Vec3(-1,  0,  0), Vec3(0, 0, 1), Vec3(0, 1, 0)}, // -X
    {Vec3( 0,  1,  0), Vec3(0, 0, 1), Vec3(1, 0, 0)},  // +Y
    {Vec3( 0, -1,  0), Vec3(1, 0, 0), Vec3(0, 0, 1)}, // -Y
    {Vec3( 0,  0,  1), Vec3(1, 0, 0), Vec3(0, 1, 0)},  // +Z
    {Vec3( 0,  0, -1), Vec3(0, 1, 0), Vec3(1, 0, 0)}, // -Z
  };

  for (const Face& f: faces) {
    const uint32_t base = static_cast<uint32_t>(mesh.Vertices.size());
    Vec3 center         = f.normal * halfSize;

    // 2x2 grid of corners: row/col in {0,1}, mirroring GenerateSpheres (i = row/stacks, j = col/slices)
    for (int row = 0; row <= 1; row++) {
      for (int col = 0; col <= 1; col++) {
        const float sCol = static_cast<float>(col) * 2.0f - 1.0f; // -1 or +1
        const float sRow = static_cast<float>(row) * 2.0f - 1.0f; // -1 or +1
        Vertex v;
        v.Pos     = center + f.tangentCol * (sCol * halfSize) + f.tangentRow * (sRow * halfSize);
        v.Normal  = f.normal;
        v.Tangent = f.tangentCol; // already unit length, aligned with +U (increasing col/u)
        v.Color   = baseColor;
        v.UV      = Vec2(static_cast<float>(col), static_cast<float>(row));
        mesh.Vertices.push_back(v);
      }
    }

    const int rowStride = 2;                    // 2 columns per row on this face's 2x2 grid
    uint32_t a          = base + 0;             // (row0,col0)
    uint32_t b          = base + rowStride;     // (row1,col0)
    uint32_t c          = base + 1;             // (row0,col1)
    uint32_t d          = base + rowStride + 1; // (row1,col1)

    mesh.Indices.push_back(a);
    mesh.Indices.push_back(b);
    mesh.Indices.push_back(c);

    mesh.Indices.push_back(c);
    mesh.Indices.push_back(b);
    mesh.Indices.push_back(d);
  }
  return mesh;
}

// Generates a UV-sphere (latitude/longitude) centered at the origin
// stacks = number of latitude divisions (>=2)
// slices = number of longitude divisions (>=3)
inline Mesh GenerateSphere(int stacks, int slices, float radius, const Vec3& baseColor) {
  Mesh mesh;
  mesh.Vertices.reserve((stacks + 1) * (slices + 1));

  for (int i = 0; i <= stacks; i++) {
    const float v      = static_cast<float>(i) / static_cast<float>(stacks); // [0,1] top to bottom
    const float phi    = v * PI;                                             // [0,PI]
    const float sinPhi = std::sin(phi);
    const float cosPhi = std::cos(phi);

    for (int j = 0; j <= slices; j++) {
      const float u        = static_cast<float>(j) / static_cast<float>(slices); // [0,1] around
      const float theta    = u * 2.0f * PI;
      const float sinTheta = std::sin(theta);
      const float cosTheta = std::cos(theta);

      Vec3 n(sinPhi * cosTheta, cosPhi, sinPhi * sinTheta);
      // Tangent = d(position)/d(theta) normalized
      // This is the direction of increasing U across the surface independent of phi
      const Vec3 tangent(-sinTheta, 0.0f, cosTheta);
      Vertex vert;
      vert.Normal  = n;
      vert.Tangent = tangent;
      vert.Pos     = n * radius;
      vert.Color   = baseColor;
      vert.UV      = Vec2(u, v);
      mesh.Vertices.push_back(vert);
    }
  }

  const int rowStride = slices + 1;
  for (int i = 0; i < stacks; i++) {
    for (int j = 0; j < slices; j++) {
      uint32_t a = i * rowStride + j;
      uint32_t b = a + rowStride;
      uint32_t c = a + 1;
      uint32_t d = b + 1;

      // Two triangles per quad so the outward-facing side matches GenerateCube convention
      mesh.Indices.push_back(a);
      mesh.Indices.push_back(b);
      mesh.Indices.push_back(c);

      mesh.Indices.push_back(c);
      mesh.Indices.push_back(b);
      mesh.Indices.push_back(d);
    }
  }
  return mesh;
}
