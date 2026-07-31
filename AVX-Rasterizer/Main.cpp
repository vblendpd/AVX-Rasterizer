// SPDX-License-Identifier: MIT
// Copyright (c) github.com/vblendpd

#include "Math.h"
#include "Mesh.h"
#include "Rasterizer.h"
#include "Texture.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>
#include <windows.h>

const int WIDTH  = 1024;
const int HEIGHT = 768;

int g_ClientWidth  = WIDTH;
int g_ClientHeight = HEIGHT;

HBITMAP   g_DIB     = nullptr;
HDC       g_hdcBack = nullptr;
uint32_t* g_Bits    = nullptr;
bool      g_Running = true;

Framebuffer g_Framebuffer;
Mesh        g_Sphere;
Mesh        g_Cube;
Texture     g_Texture;
Texture     g_BumpTexture;

void RecreateBackbuffer(HWND hWnd, int width, int height) {
  width  = width < 1 ? 1 : width;
  height = height < 1 ? 1 : height;

  if (g_hdcBack) {
    DeleteDC(g_hdcBack);
    g_hdcBack = nullptr;
  }
  if (g_DIB) {
    DeleteObject(g_DIB);
    g_DIB = nullptr;
  }

  BITMAPINFO bmi              = {};
  bmi.bmiHeader.biSize        = sizeof(BITMAPINFOHEADER);
  bmi.bmiHeader.biWidth       = width;
  bmi.bmiHeader.biHeight      = -height; // negative = top-down DIB
  bmi.bmiHeader.biPlanes      = 1;
  bmi.bmiHeader.biBitCount    = 32; // 0x00RRGGBB per pixel matches PackColor8 in rasterizer.cpp
  bmi.bmiHeader.biCompression = BI_RGB;

  HDC hdcWindow = GetDC(hWnd);
  g_hdcBack     = CreateCompatibleDC(hdcWindow);
  g_DIB         = CreateDIBSection(hdcWindow, &bmi, DIB_RGB_COLORS, (void**)&g_Bits, nullptr, 0);
  ReleaseDC(hWnd, hdcWindow);

  if (g_DIB)
    SelectObject(g_hdcBack, g_DIB);

  g_Framebuffer.Init(width, height, g_Bits);
  g_ClientWidth  = width;
  g_ClientHeight = height;
}

void RenderFrame(float timeSeconds) {
  g_Framebuffer.ClearColor(0xFF222222);
  g_Framebuffer.ClearDepth(1.0f);

  Mat4 view = Mat4::LookAt(Vec3(0.0f, 0.0f, -6.0f), Vec3(0.0f, 0.0f, -5.0f), Vec3(0.0f, 1.0f, 0.0f));

  float aspect = static_cast<float>(g_ClientWidth) / static_cast<float>(g_ClientHeight);
  Mat4 proj    = Mat4::Perspective(PI / 3.0f, aspect, 0.1f, 100.0f);

  Vec3 lightDir = Vec3(0.4f, -0.7f, 0.5f).Normalized(); // direction light travels

  static std::vector<VSOutput> shaded; // reused scratch buffer across objects

  // Sphere
  Rasterizer::SetLighting(lightDir, Vec3(0.0f, 0.0f, -6.0f), Vec3(1.0f, 1.0f, 1.0f), 0.15f, 0.85f, 0.5f, 48.0f);

  Mat4 rotation = Mat4::RotationY(timeSeconds * 0.8f) * Mat4::RotationX(0.35f);
  Mat4 model    = Mat4::Translation(Vec3(-2.0f, 0.0f, 0.0f)) * rotation;
  Mat4 mvp      = proj * view * model;

  shaded.resize(g_Sphere.Vertices.size());
  for (size_t i = 0; i < g_Sphere.Vertices.size(); i++) {
    // rotation-only matrix for normals: translation doesn't affect them
    shaded[i] = ShadeVertex(g_Sphere.Vertices[i], model, mvp, rotation, lightDir, g_ClientWidth, g_ClientHeight);
  }

  std::vector<uint32_t>& idx = g_Sphere.Indices;
  for (size_t i = 0; i + 2 < idx.size(); i += 3) {
    Rasterizer::DrawTriangle(g_Framebuffer, shaded[idx[i]], shaded[idx[i + 1]], shaded[idx[i + 2]]);
  }

  // Cube
  Rasterizer::SetLighting(lightDir, Vec3(0.0f, 0.0f, -6.0f), Vec3(1.0f, 0.85f, 0.5f), 0.15f, 0.85f, 0.6f, 48.0f);

  rotation = Mat4::RotationY(timeSeconds * 0.8f) * Mat4::RotationX(0.35f);
  model    = Mat4::Translation(Vec3(2.0f, 0.0f, 0.0f)) * rotation;
  mvp      = proj * view * model;

  shaded.resize(g_Cube.Vertices.size());
  for (size_t i = 0; i < g_Cube.Vertices.size(); i++) {
    shaded[i] = ShadeVertex(g_Cube.Vertices[i], model, mvp, rotation, lightDir, g_ClientWidth, g_ClientHeight);
  }

  std::vector<uint32_t>& idx2 = g_Cube.Indices;
  for (size_t i = 0; i + 2 < idx2.size(); i += 3) {
    Rasterizer::DrawTriangle(g_Framebuffer, shaded[idx2[i]], shaded[idx2[i + 1]], shaded[idx2[i + 2]]);
  }
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
  switch (msg) {
    case WM_SIZE:
    {
      int w = LOWORD(lParam);
      int h = HIWORD(lParam);
      if (w > 0 && h > 0)
        RecreateBackbuffer(hwnd, w, h);
      return 0;
    }
    case WM_PAINT:
    {
      PAINTSTRUCT ps;
      HDC hdc = BeginPaint(hwnd, &ps);
      BitBlt(hdc, 0, 0, g_ClientWidth, g_ClientHeight, g_hdcBack, 0, 0, SRCCOPY);
      EndPaint(hwnd, &ps);
      return 0;
    }
    case WM_KEYDOWN:
      if (wParam == VK_ESCAPE) {
        DestroyWindow(hwnd);
      }

      return 0;
    case WM_DESTROY:
      g_Running = false;
      PostQuitMessage(0);
      return 0;
    default:
      return DefWindowProc(hwnd, msg, wParam, lParam);
  }
}

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE, PWSTR, int) {
  WNDCLASSEX wc    = {};
  wc.cbSize        = sizeof(WNDCLASSEX);
  wc.style         = CS_HREDRAW | CS_VREDRAW;
  wc.lpfnWndProc   = WndProc;
  wc.hInstance     = hInstance;
  wc.hCursor       = LoadCursor(nullptr, IDC_ARROW);
  wc.hbrBackground = nullptr;
  wc.lpszClassName = L"AVXRasterClass";
  RegisterClassEx(&wc);

  RECT rect = {0, 0, WIDTH, HEIGHT};
  AdjustWindowRect(&rect, WS_OVERLAPPEDWINDOW, FALSE);

  HWND hWnd = CreateWindowEx(0, wc.lpszClassName, L"AVX Rasterizer", WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                             CW_USEDEFAULT, CW_USEDEFAULT, rect.right - rect.left, rect.bottom - rect.top,
                             nullptr, nullptr, hInstance, nullptr);

  if (!hWnd)
    return 0;

  HDC hDC = GetDC(hWnd);

  RecreateBackbuffer(hWnd, WIDTH, HEIGHT);

  const Vec3 sphereDiffuseTint(0.9f, 0.9f, 0.9f); // cool blue tint
  const Vec3 cubeDiffuseTint(0.5f, 0.75f, 0.9f);  // warm amber tint
  g_Sphere = GenerateSphere(16, 32, 1.2f, sphereDiffuseTint);
  g_Cube   = GenerateCube(1.0f, cubeDiffuseTint);

  if (!g_Texture.LoadFromFile("texture.jpg")) {
    MessageBox(nullptr, L"Could not load texture.jpg - rendering with Gouraud shading", L"Error", MB_OK | MB_ICONWARNING);
  }
  Rasterizer::SetTexture(g_Texture.ToView());

  g_BumpTexture.SetFallbackColor(Vec3(0.5f, 0.5f, 1.0f));
  if (!g_BumpTexture.LoadFromFile("normal.jpg")) {
    MessageBox(nullptr, L"Could not load normal.jpg - rendering without normalmap", L"Error", MB_OK | MB_ICONWARNING);
  }
  Rasterizer::SetNormalMap(g_BumpTexture.ToView());
  Rasterizer::SetBackfaceCulling(true);

  std::chrono::time_point startTime     = std::chrono::steady_clock::now();
  std::chrono::time_point lastFrameTime = startTime;

  MSG msg = {};
  while (g_Running) {
    while (PeekMessage(&msg, nullptr, 0, 0, PM_REMOVE)) {
      if (msg.message == WM_QUIT) {
        g_Running = false;
        break;
      }
      TranslateMessage(&msg);
      DispatchMessage(&msg);
    }
    if (!g_Running)
      break;

    std::chrono::time_point now = std::chrono::steady_clock::now();
    float t                     = std::chrono::duration<float>(now - startTime).count();
    float dt                    = std::chrono::duration<float>(now - lastFrameTime).count();
    lastFrameTime               = now;
    dt                          = std::min(dt, 0.1f);

    RenderFrame(t);
    BitBlt(hDC, 0, 0, g_ClientWidth, g_ClientHeight, g_hdcBack, 0, 0, SRCCOPY);
  }

  if (g_hdcBack)
    DeleteDC(g_hdcBack);
  if (g_DIB)
    DeleteObject(g_DIB);
  return 0;
}
