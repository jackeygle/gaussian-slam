// Gauss-Newton loop on the CPU, sums on the GPU. Python lock is released, so threads can run beside it.
#include <torch/extension.h>
#include <Eigen/Dense>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

struct Level { int n, w, h; float fx, fy, cx, cy, sigma_i, sigma_z, max_gap; };
struct View { int W, H, s; float fx, fy, cx, cy; };
void prepare_model(const float*, const float*, const float*, const View&, float*, cudaStream_t);
void prepare_camera(const float*, const float*, const bool*, const View&, float*, cudaStream_t);
void normal_equations(const float*, const float*, const Level&, const float*, double*, double*, cudaStream_t);

using Mat4 = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>; using Mat6 = Eigen::Matrix<double, 6, 6>; using Vec6 = Eigen::Matrix<double, 6, 1>;

// Returns (pose, inlier share, ok). prior: inverse variances of the start pose (6 values), all zero for none.
std::tuple<std::vector<double>, double, bool> level(torch::Tensor model, torch::Tensor points, std::vector<double> pose, std::vector<double> K, int iters,
                                                    double sigma_i, double sigma_z, double max_gap, std::vector<double> prior, double n_eff) {
  TORCH_CHECK(model.is_cuda() && points.is_cuda() && model.is_contiguous() && points.is_contiguous() && model.dtype() == torch::kFloat && points.dtype() == torch::kFloat);
  TORCH_CHECK(model.dim() == 3 && model.size(0) == 10 && points.dim() == 2 && points.size(0) == 4 && pose.size() == 16 && K.size() == 4 && prior.size() == 6);
  Level L{(int)points.size(1), (int)model.size(2), (int)model.size(1), (float)K[0], (float)K[1], (float)K[2], (float)K[3], (float)sigma_i, (float)sigma_z, (float)max_gap};
  auto work = torch::empty({48}, torch::TensorOptions().dtype(torch::kDouble).device(model.device()));
  Mat4 T = Eigen::Map<Mat4>(pose.data()); Vec6 p = Eigen::Map<Vec6>(prior.data()); double share = 0, s[30]; bool ok = true, fuse = p.any();
  for (int it = 0; it < iters; ++it) {
    float t[12]; for (int i = 0; i < 12; ++i) t[i] = (float)T.data()[i];
    normal_equations(model.data_ptr<float>(), points.data_ptr<float>(), L, t, work.data_ptr<double>(), s, c10::cuda::getCurrentCUDAStream());
    double good = s[27], seen = s[28]; share = good / std::max(seen, 1.); good += s[29]; seen += s[29];
    if (seen < .02 * L.w * L.h || good < 100) { ok = false; break; }
    Mat6 H; Vec6 g; int n = 0;
    for (int a = 0; a < 6; ++a) { for (int b = a; b < 6; ++b) H(a, b) = H(b, a) = s[n++]; g(a) = s[21 + a]; }
    if (!H.allFinite() || !g.allFinite()) { ok = false; break; }
    H.diagonal() += 1e-4 * Vec6(H.diagonal()) + Vec6::Constant(1e-3);
    if (fuse) {
      Eigen::AngleAxisd r(Eigen::Matrix3d(T.topLeftCorner<3, 3>())); Vec6 x; x << T.topRightCorner<3, 1>(), r.angle() * r.axis();
      H *= n_eff / good; g *= n_eff / good; H.diagonal() += p; g += p.cwiseProduct(x);
    }
    Vec6 d = -H.ldlt().solve(g); Eigen::Vector3d w = d.tail<3>(); Mat4 D = Mat4::Identity();
    if (w.norm() > 0) D.topLeftCorner<3, 3>() = Eigen::AngleAxisd(w.norm(), w.normalized()).toRotationMatrix();
    D.topRightCorner<3, 1>() = d.head<3>(); T = D * T;
    if (d.cwiseAbs().maxCoeff() < 2e-5) break;
  }
  return {std::vector<double>(T.data(), T.data() + 16), share, ok};
}

static View view(const torch::Tensor& rgb, const std::vector<double>& K, int s) {      // pixel centres of averaged blocks
  return {(int)rgb.size(1), (int)rgb.size(0), s, float(K[0] / s), float(K[1] / s), float(K[2] / s - .5 * (1 - 1. / s)), float(K[3] / s - .5 * (1 - 1. / s))};
}
static void check(const torch::Tensor& rgb, const torch::Tensor& a, const torch::Tensor& b, int s) {
  TORCH_CHECK(rgb.is_cuda() && a.is_cuda() && b.is_cuda() && rgb.is_contiguous() && a.is_contiguous() && b.is_contiguous() && rgb.dtype() == torch::kFloat && a.dtype() == torch::kFloat);
  TORCH_CHECK(rgb.dim() == 3 && rgb.size(2) == 3 && a.sizes() == rgb.sizes().slice(0, 2) && b.sizes() == a.sizes() && rgb.size(0) % s == 0 && rgb.size(1) % s == 0);
}
// A drawn view at one stride: vertices, normals, brightness, its gradient, valid (10 planes).
torch::Tensor drawn(torch::Tensor rgb, torch::Tensor depth, torch::Tensor alpha, std::vector<double> K, int s) {
  check(rgb, depth, alpha, s); TORCH_CHECK(alpha.dtype() == torch::kFloat); auto m = torch::empty({10, rgb.size(0) / s, rgb.size(1) / s}, rgb.options().requires_grad(false));
  prepare_model(rgb.data_ptr<float>(), depth.data_ptr<float>(), alpha.data_ptr<float>(), view(rgb, K, s), m.data_ptr<float>(), c10::cuda::getCurrentCUDAStream()); return m;
}
// Camera pixels at one stride: x, y, z (0 unusable, negative lent by the map), brightness.
torch::Tensor seen(torch::Tensor rgb, torch::Tensor depth, torch::Tensor use, std::vector<double> K, int s) {
  check(rgb, depth, use, s); TORCH_CHECK(use.dtype() == torch::kBool); auto p = torch::empty({4, rgb.size(0) / s * (rgb.size(1) / s)}, rgb.options().requires_grad(false));
  prepare_camera(rgb.data_ptr<float>(), depth.data_ptr<float>(), use.data_ptr<bool>(), view(rgb, K, s), p.data_ptr<float>(), c10::cuda::getCurrentCUDAStream()); return p;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using release = py::call_guard<py::gil_scoped_release>;
  m.def("level", &level, release()); m.def("drawn", &drawn, release()); m.def("seen", &seen, release());
}
