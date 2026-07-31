AVX triangle rasterizer with perspective-correct Gouraud shading, texture mapping, and tangent-space normal mapping, running inside a Win32 software-rendering loop.
Pixels are written directly into a GDI DIB section backbuffer.

- **`ShadeVertex`** is the "vertex shader": it transforms to clip space, computes world position/normal/tangent, does a coarse per-vertex ambient+diffuse lighting pass,
  and pre-divides every varying (color, UV, world pos, normal, tangent) by `w` so the rasterizer can interpolate them perspective-correctly with a single reciprocal per pixel-batch.
- **`DrawTriangle`** is edge-function based: it computes a screen bounding box, three edge coefficients, does backface culling on signed area,
  and then walks the box 8 pixels at a time for the edge tests, depth test, barycentric weights, and attribute interpolation.

The code branches once, on whether a normal map is bound (`g_NormalMapBound`):
- **Normal-mapped path** (normal map bound): Re-orthogonalizes the interpolated tangent against the interpolated normal,
  builds a TBN basis, decodes the tangent-space normal from the bump map via `GatherTexture`, transforms it to world space, then computes lighting terms.
- **Gouraud path** (no normal map bound): Interpolates the pre-lit per-vertex color and optionally multiplies in a gather-sampled diffuse texture.

Uses [stb_image](https://github.com/nothings/stb) forced to 4 channels, drops alpha, and repacks into the same `0x00RRGGBB` layout the SIMD gather path expects.
`SampleNearest` is a scalar nearest-neighbor sampler with wrap addressing, used as the non-batched counterpart to `GatherTexture`.
Failed loads leave `Valid = false` and fall back to a solid `FallbackColor`.

A resizable top-down 32bpp DIB section is the backbuffer, blitted via `BitBlt` each frame. `RenderFrame` draws a rotating sphere and cube with separate light/material
params via `Rasterizer::SetLighting`, using a shared `VSOutput` buffer to avoid per-frame allocation.
Diffuse and bump textures are hardcoded `texture.jpg` / `normal.jpg`.<br><br>
<img src="screenshot1.jpg"/><br>
<img src="screenshot2.jpg"/>
