#pragma once
#include "constraints.hpp"
namespace rbs {
constexpr std::array<std::pair<int, int>, 10> symmetric = {
    {{0, 0}, {0, 1}, {0, 2}, {0, 3}, {1, 1}, {1, 2}, {1, 3}, {2, 2}, {2, 3}, {3, 3}}};
constexpr std::array<const char*, 30> names = {
    {"g_rr",     "g_rtheta", "g_rphi",       "g_rz",       "g_thetatheta", "g_thetaphi",
     "g_thetaz", "g_phiphi", "g_phiz",       "g_zz",       "K_rr",         "K_rtheta",
     "K_rphi",   "K_rz",     "K_thetatheta", "K_thetaphi", "K_thetaz",     "K_phiphi",
     "K_phiz",   "K_zz",     "lapse",        "shift_r",    "shift_theta",  "shift_phi",
     "shift_z",  "Psi",      "W_r",          "W_theta",    "W_phi",        "W_z"}};
using Fields = std::array<std::vector<double>, 30>;
inline Fields fields(const Grid& g, const Solver& s) {
  Fields f;
  for (auto& v : f)
    v.resize(g.n);
  for (int i = 0; i < g.p.nr; ++i)
    for (int j = 0; j < g.p.nt; ++j)
      for (int k = 0; k < g.p.nz; ++k) {
        const auto node = g.id(i, j, k);
        const auto b = s.physical(i, j, k, g.p.epsilon);
        const auto& bg = s.bg(i, j);
        for (size_t a = 0; a < symmetric.size(); ++a) {
          const auto ij = symmetric[a];
          f[a][node] = b.metric[ij.first][ij.second];
          f[a + 10][node] = b.curvature[ij.first][ij.second];
        }
        f[20][node] = bg.alpha;
        f[21][node] = bg.beta;
        f[25][node] = b.psi;
        for (int a = 0; a < D; ++a)
          f[26 + a][node] = b.correction[a];
      }
  return f;
}
struct Norms {
  double H = 0, M = 0, H2 = 0, M2 = 0;
  size_t count = 0;
  void add(double h, double m) {
    H = std::max(H, std::abs(h));
    M = std::max(M, m);
    H2 += h * h;
    M2 += m * m;
    ++count;
  }
  double Hrms() const {
    return std::sqrt(H2 / std::max<size_t>(1, count));
  }
  double Mrms() const {
    return std::sqrt(M2 / std::max<size_t>(1, count));
  }
};
struct Diagnostics {
  // H, covariant momentum r/theta/phi/z, physical momentum norm; unscaled.
  std::array<std::vector<double>, 6> residual;
  Norms all_angular, bulk, axis_caps, full;
  std::vector<double> angular_momentum;
  double min_psi = std::numeric_limits<double>::infinity(), max_correction = 0;
};
inline Diagnostics independent_constraints(const Grid& g, const Fields& f) {
  Differentiator derivative(g, 4);
  // Differentiate smooth azimuthal coefficients after removing sin^2(theta).
  // This is a coordinate factor, independent of the Kerr background or PDE.
  Fields regular = f;
  for (size_t c = 0; c < symmetric.size(); ++c)
    if (symmetric[c].first == 2 || symmetric[c].second == 2)
      for (size_t node = 0; node < g.n; ++node) {
        const double st = std::sin(g.theta[g.index(node)[1]]);
        regular[c][node] /= st * st;
        regular[c + 10][node] /= st * st;
      }
  Diagnostics out;
  for (auto& v : out.residual)
    v.resize(g.n);
  for (size_t node = 0; node < g.n; ++node) {
    Mat<Jet> gj{}, kj{};
    const auto index = g.index(node);
    const int i = index[0], j = index[1];
    for (size_t c = 0; c < symmetric.size(); ++c) {
      const auto ij = symmetric[c];
      const bool odd = (ij.first == 1) != (ij.second == 1);
      Jet metric(regular[c][node]), curvature(regular[c + 10][node]);
      for (int d : active) {
        metric.d[d] = derivative.apply(regular[c], node, first_tag(d), odd);
        curvature.d[d] = derivative.apply(regular[c + 10], node, first_tag(d), odd);
        for (int e : active)
          metric.h[d][e] = derivative.apply(regular[c], node, second_tag(d, e), odd);
      }
      if (ij.first == 2 || ij.second == 2) {
        const Jet st = sin(Jet::coordinate(g.theta[j], 1));
        metric = metric * st * st;
        curvature = curvature * st * st;
      }
      gj[ij.first][ij.second] = gj[ij.second][ij.first] = metric;
      kj[ij.first][ij.second] = kj[ij.second][ij.first] = curvature;
    }
    const auto inv = inverse_metric(gj);
    const auto connection = christoffel(gj, inv);
    Mat<double> gi{};
    for (int a = 0; a < D; ++a)
      for (int b = 0; b < D; ++b)
        gi[a][b] = inv[a][b].v;
    const double R = scalar_curvature(gi, connection);
    Jet trace(0);
    Mat<Jet> mixed{};
    for (int a = 0; a < D; ++a)
      for (int b = 0; b < D; ++b) {
        trace = trace + inv[a][b] * kj[a][b];
        for (int c = 0; c < D; ++c)
          mixed[a][b] = mixed[a][b] + inv[a][c] * kj[c][b];
      }
    double K2 = 0;
    for (int a = 0; a < D; ++a)
      for (int b = 0; b < D; ++b)
        K2 += mixed[a][b].v * mixed[b][a].v;
    const double H = R + trace.v * trace.v - K2;
    Vec momentum{};
    for (int a = 0; a < D; ++a) {
      momentum[a] = -trace.d[a];
      for (int b = 0; b < D; ++b) {
        momentum[a] += mixed[b][a].d[b];
        for (int c = 0; c < D; ++c)
          momentum[a] +=
              connection[b][b][c].v * mixed[c][a].v - connection[c][b][a].v * mixed[b][c].v;
      }
    }
    double norm = 0;
    for (int a = 0; a < D; ++a)
      for (int b = 0; b < D; ++b)
        norm += gi[a][b] * momentum[a] * momentum[b];
    norm = std::sqrt(std::max(0., norm));
    if (!std::isfinite(H) || !std::isfinite(norm))
      throw std::runtime_error("nonfinite physical constraint");
    out.residual[0][node] = H;
    for (int a = 0; a < D; ++a)
      out.residual[a + 1][node] = momentum[a];
    out.residual[5][node] = norm;
    const double h = H * g.p.M * g.p.M, m = norm * g.p.M * g.p.M;
    out.full.add(h, m);
    if (i >= 2 && i < g.p.nr - 2) {
      out.all_angular.add(h, m);
      if (j >= 2 && j < g.p.nt - 2)
        out.bulk.add(h, m);
      if (j == 0 || j == g.p.nt - 1)
        out.axis_caps.add(h, m);
    }
    out.min_psi = std::min(out.min_psi, f[25][node]);
    out.max_correction = std::max(out.max_correction, std::abs(f[25][node] - 1));
  }
  // G_5=1: J_phi = (8*pi)^-1 int (K_ij-K gamma_ij) s^i phi^j dS.
  // s_i is proportional to dr; include the inverse r-phi metric component.
  out.angular_momentum.resize(g.p.nr);
  for (int i = 0; i < g.p.nr; ++i)
    for (int j = 0; j < g.p.nt; ++j)
      for (int k = 0; k < g.p.nz; ++k) {
        const auto n = g.id(i, j, k);
        Mat<double> metric{}, curvature{};
        for (size_t c = 0; c < symmetric.size(); ++c) {
          const auto ij = symmetric[c];
          metric[ij.first][ij.second] = metric[ij.second][ij.first] = f[c][n];
          curvature[ij.first][ij.second] = curvature[ij.second][ij.first] = f[c + 10][n];
        }
        const auto inv = inverse_metric(metric);
        double flux = 0;
        for (int a = 0; a < D; ++a)
          flux += curvature[a][2] * inv[a][0] / std::sqrt(inv[0][0]);
        const double area = std::sqrt(metric[1][1] * metric[2][2] * metric[3][3]);
        out.angular_momentum[i] += .25 * flux * area * g.dt * g.dz;
      }
  return out;
}
} // namespace rbs
