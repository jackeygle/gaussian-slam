// One Gauss-Newton level of frame-to-model alignment on the GPU. Same maths as align() in gslam/align.py.
#include <cuda_runtime.h>

struct Level { int n, w, h; float fx, fy, cx, cy, sigma_i, sigma_z, max_gap; };
constexpr int THREADS = 256, SUMS = 30;          // 21 (upper 6x6) + 6 (right side) + good + seen + good with lent depth

// model: 10 planes (vertex 3, normal 3, brightness, its gradient 2, valid); points: x, y, z, brightness; z = 0 if unusable, negative if lent by the map (brightness only)
struct Hit { float X, Y, Z, q, Vx, Vy, Vz, a, b, c, im, gx, gy, I, far; bool seen, good, lit, lent; };

static __device__ __forceinline__ Hit look(const float* m, const float* p, int i, const Level& L, const float* T) {
  Hit o; o.seen = o.good = o.lit = false;
  float x = p[i], y = p[L.n + i], z = p[2 * L.n + i];
  o.lent = z < 0; z = fabsf(z);
  if (z == 0) return o;
  o.X = T[0] * x + T[1] * y + T[2] * z + T[3]; o.Y = T[4] * x + T[5] * y + T[6] * z + T[7]; o.Z = T[8] * x + T[9] * y + T[10] * z + T[11];
  o.q = fmaxf(o.Z, .05f); o.far = fmaxf(z, 1.f);
  float u = L.fx * o.X / o.q + L.cx, v = L.fy * o.Y / o.q + L.cy;
  if (!(u > .5f && v > .5f && u < L.w - 1.5f && v < L.h - 1.5f)) return o;
  int N = L.w * L.h, k = (int)rintf(v) * L.w + (int)rintf(u);
  if (m[9 * N + k] < .5f) return o;
  o.seen = true; o.Vx = m[k]; o.Vy = m[N + k]; o.Vz = m[2 * N + k]; o.a = m[3 * N + k]; o.b = m[4 * N + k]; o.c = m[5 * N + k];
  o.good = fabsf(o.Z - o.Vz) < L.max_gap * o.far; o.I = p[3 * L.n + i]; o.lit = o.good && o.I < .97f;
  int u0 = (int)floorf(u), v0 = (int)floorf(v); float s = u - u0, t = v - v0; k = v0 * L.w + u0;
  auto lerp = [&](int c) { const float* f = m + c * N + k; return (1 - t) * ((1 - s) * f[0] + s * f[1]) + t * ((1 - s) * f[L.w] + s * f[L.w + 1]); };
  o.im = lerp(6); o.gx = lerp(7); o.gy = lerp(8);
  return o;
}

template <int M> static __device__ void collect(float* acc, double* out) {     // sum over the block, then one atomic per value
  __shared__ float s[THREADS];
  for (int j = 0; j < M; ++j) {
    s[threadIdx.x] = acc[j]; __syncthreads();
    for (int d = THREADS / 2; d; d >>= 1) { if (threadIdx.x < d) s[threadIdx.x] += s[threadIdx.x + d]; __syncthreads(); }
    if (threadIdx.x == 0) atomicAdd(out + j, (double)s[0]);
    __syncthreads();
  }
}

__global__ void gain_sums(const float* m, const float* p, Level L, const float* T, double* out) {
  float acc[2] = {0, 0};
  for (int i = blockIdx.x * THREADS + threadIdx.x; i < L.n; i += gridDim.x * THREADS) {
    Hit o = look(m, p, i, L, T); if (o.lit) { acc[0] += o.I * o.im; acc[1] += o.I * o.I; }
  }
  collect<2>(acc, out);
}

__global__ void normal_sums(const float* m, const float* p, Level L, const float* T, const double* g, double* out) {
  float acc[SUMS] = {}, gain = (float)(g[0] / fmax(g[1], 1e-6));
  for (int i = blockIdx.x * THREADS + threadIdx.x; i < L.n; i += gridDim.x * THREADS) {
    Hit o = look(m, p, i, L, T); if (!o.seen) continue;
    if (!o.lent) acc[28] += 1; if (!o.good) continue; acc[o.lent ? 29 : 27] += 1;
    auto add = [&](float a, float b, float c, float r, float scale) {
      r *= scale; float w = 1 / (1 + r * r), J[6] = {a * scale, b * scale, c * scale, (o.Y * c - o.Z * b) * scale, (o.Z * a - o.X * c) * scale, (o.X * b - o.Y * a) * scale};
      int n = 0; for (int e = 0; e < 6; ++e) { for (int f = e; f < 6; ++f) acc[n++] += w * J[e] * J[f]; acc[21 + e] += w * J[e] * r; }
    };
    if (!o.lent) add(o.a, o.b, o.c, (o.X - o.Vx) * o.a + (o.Y - o.Vy) * o.b + (o.Z - o.Vz) * o.c, 1 / (L.sigma_z * o.far * o.far));
    if (o.lit) {
      float A = o.gx * L.fx / o.q, B = o.gy * L.fy / o.q;
      add(A, B, -(A * o.X + B * o.Y) / o.q, o.im - gain * o.I, 1 / L.sigma_i);
    }
  }
  collect<SUMS>(acc, out);
}

// Everything runs on the stream PyTorch is using, or it could read an image that is still being drawn.
// Fills out[SUMS]; `work` is device memory of at least 48 doubles.
void normal_equations(const float* m, const float* p, const Level& L, const float* T, double* work, double* out, cudaStream_t st) {
  float* t = (float*)(work + 40); cudaMemsetAsync(work, 0, 40 * sizeof(double), st); cudaMemcpyAsync(t, T, 12 * sizeof(float), cudaMemcpyHostToDevice, st);
  int blocks = min((L.n + THREADS - 1) / THREADS, 256);
  gain_sums<<<blocks, THREADS, 0, st>>>(m, p, L, t, work); normal_sums<<<blocks, THREADS, 0, st>>>(m, p, L, t, work, work + 2);
  cudaMemcpyAsync(out, work + 2, SUMS * sizeof(double), cudaMemcpyDeviceToHost, st); cudaStreamSynchronize(st);
}

// ---- Inputs of the levels, built in two passes instead of dozens of small tensor operations ----
struct View { int W, H, s; float fx, fy, cx, cy; };          // full image size, stride, intrinsics of this level

static __device__ __forceinline__ float gray_block(const float* rgb, const View& c, int x, int y) {
  float g = 0;
  for (int j = 0; j < c.s; ++j) for (int i = 0; i < c.s; ++i) {
    const float* p = rgb + 3 * ((y * c.s + j) * c.W + x * c.s + i); g += .299f * p[0] + .587f * p[1] + .114f * p[2];
  }
  return g / (c.s * c.s);
}

__global__ void drawn_points(const float* rgb, const float* depth, const float* alpha, View c, float* m) {
  int w = c.W / c.s, N = w * (c.H / c.s);
  for (int k = blockIdx.x * THREADS + threadIdx.x; k < N; k += gridDim.x * THREADS) {
    int x = k % w, y = k / w, at = (y * c.s + c.s / 2) * c.W + x * c.s + c.s / 2; float z = depth[at] / fmaxf(alpha[at], 1e-6f);
    m[k] = (x - c.cx) / c.fx * z; m[N + k] = (y - c.cy) / c.fy * z; m[2 * N + k] = z; m[6 * N + k] = gray_block(rgb, c, x, y); m[9 * N + k] = alpha[at] > .95f;
  }
}

__global__ void drawn_slopes(View c, float* m) {
  int w = c.W / c.s, h = c.H / c.s, N = w * h;
  for (int k = blockIdx.x * THREADS + threadIdx.x; k < N; k += gridDim.x * THREADS) {
    int x = k % w, y = k / w; bool ix = x > 0 && x < w - 1, iy = y > 0 && y < h - 1; float a[3] = {0, 0, 0}, b[3] = {0, 0, 0};
    for (int j = 0; j < 3; ++j) { const float* v = m + j * N + k; if (ix) a[j] = v[1] - v[-1]; if (iy) b[j] = v[w] - v[-w]; }
    float n[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}, size = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    for (int j = 0; j < 3; ++j) m[(3 + j) * N + k] = n[j] / fmaxf(size, 1e-12f);
    const float* g = m + 6 * N + k; m[7 * N + k] = ix ? (g[1] - g[-1]) / 2 : 0; m[8 * N + k] = iy ? (g[w] - g[-w]) / 2 : 0;
    if (!(ix && iy && size > 0 && fmaxf(fabsf(a[2]), fabsf(b[2])) <= .1f * m[2 * N + k])) m[9 * N + k] = 0;
  }
}

__global__ void camera_points(const float* rgb, const float* depth, const bool* use, View c, float* p) {
  int w = c.W / c.s, N = w * (c.H / c.s);
  for (int k = blockIdx.x * THREADS + threadIdx.x; k < N; k += gridDim.x * THREADS) {
    int x = k % w, y = k / w, at = (y * c.s + c.s / 2) * c.W + x * c.s + c.s / 2; float d = depth[at], z = fabsf(d);
    p[k] = (x - c.cx) / c.fx * z; p[N + k] = (y - c.cy) / c.fy * z; p[2 * N + k] = z > .1f && z < 6 && use[at] ? d : 0; p[3 * N + k] = gray_block(rgb, c, x, y);
  }
}

static int blocks_for(const View& c) { return min((c.W / c.s * (c.H / c.s) + THREADS - 1) / THREADS, 1024); }
void prepare_model(const float* rgb, const float* depth, const float* alpha, const View& c, float* m, cudaStream_t st) {
  drawn_points<<<blocks_for(c), THREADS, 0, st>>>(rgb, depth, alpha, c, m); drawn_slopes<<<blocks_for(c), THREADS, 0, st>>>(c, m);
}
void prepare_camera(const float* rgb, const float* depth, const bool* use, const View& c, float* p, cudaStream_t st) { camera_points<<<blocks_for(c), THREADS, 0, st>>>(rgb, depth, use, c, p); }
