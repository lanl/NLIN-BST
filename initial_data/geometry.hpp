#pragma once
#include "core.hpp"

namespace bsid {

// The 13 binary arrays retain the uploaded program's BSIDMPI1 ordering.
struct Fields {
  std::vector<double> grr, grz, gzz, gtheta, krr, krz, kzz, ktheta, alpha, betar, betaz;
  std::vector<double> psi, Vr, Vz;
  bool conformal = false;
  explicit Fields(size_t n)
      : grr(n, 1), grz(n, 0), gzz(n, 1), gtheta(n, 1), krr(n, 0), krz(n, 0), kzz(n, 0),
        ktheta(n, 0), alpha(n, 1), betar(n, 0), betaz(n, 0), psi(n, 1), Vr(n, 0), Vz(n, 0) {}
  std::array<const std::vector<double>*, 13> binary_arrays() const {
    return {&grr, &grz,    &gzz,    &gtheta, &gtheta, &krr,  &krz,
            &kzz, &ktheta, &ktheta, &alpha,  &betar,  &betaz};
  }
};

inline Fields choptuik_fields(const Grid& g) {
  const auto& p = g.params();
  Fields f(g.grr_vec().size());
  f.grr = g.grr_vec();
  f.krr = g.krr_vec();
  f.ktheta = g.ktheta_vec();
  for (int i = 0; i < g.Nx(); ++i)
    for (int j = 0; j < g.Nz(); ++j) {
      const auto id = g.idx(i, j);
      const double r = g.r(i);
      const auto b = gtheta_and_derivs(r, g.z(j), p);
      f.gtheta[id] = b.b;
      f.alpha[id] = Background::alpha(r, p.M);
      const double denominator = 2 * r * b.b + r * r * b.br;
      if (std::abs(denominator) < 1.e-14)
        throw std::runtime_error("singular angular-freezing shift");
      f.betar[id] = 2 * f.alpha[id] * f.alpha[id] * f.ktheta[id] / denominator;
    }
  return f;
}

inline std::vector<double> fd_weights(const std::vector<int>& offsets, int derivative) {
  const int n = static_cast<int>(offsets.size());
  std::vector<std::vector<double>> a(n, std::vector<double>(n + 1, 0));
  for (int k = 0; k < n; ++k) {
    for (int j = 0; j < n; ++j)
      a[k][j] = std::pow(static_cast<double>(offsets[j]), k);
    if (k == derivative)
      a[k][n] = (derivative == 2 ? 2.0 : 1.0);
  }
  for (int k = 0; k < n; ++k) {
    int pivot = k;
    for (int i = k + 1; i < n; ++i)
      if (std::abs(a[i][k]) > std::abs(a[pivot][k]))
        pivot = i;
    std::swap(a[k], a[pivot]);
    const double d = a[k][k];
    if (std::abs(d) < 1.e-20)
      throw std::runtime_error("FD weight construction failed");
    for (int j = k; j <= n; ++j)
      a[k][j] /= d;
    for (int i = 0; i < n; ++i)
      if (i != k) {
        const double b = a[i][k];
        for (int j = k; j <= n; ++j)
          a[i][j] -= b * a[k][j];
      }
  }
  std::vector<double> weights(n);
  for (int i = 0; i < n; ++i)
    weights[i] = a[i][n];
  return weights;
}

class Derivatives {
  const Grid& g;
  std::vector<std::vector<std::pair<int, double>>> first, second;
  std::vector<double> z1, z2;
  int radius;

public:
  explicit Derivatives(const Grid& grid, int accuracy = 4)
      : g(grid), first(g.Nx()), second(g.Nx()), radius(accuracy / 2) {
    for (int i = 0; i < g.Nx(); ++i) {
      std::map<int, double> d1, d2;
      for (int derivative = 1; derivative <= 2; ++derivative) {
        int width = accuracy + 1;
        if (derivative == 2 && (i < radius || i >= g.Nx() - radius))
          ++width;
        width = std::min(width, g.Nx());
        const int begin = std::max(0, std::min(g.Nx() - width, i - radius));
        std::vector<int> offsets;
        for (int k = begin; k < begin + width; ++k)
          offsets.push_back(k - i);
        auto weights = fd_weights(offsets, derivative);
        const double kappa = std::pow(1 - g.x(i), 2);
        for (int k = 0; k < width; ++k) {
          const double w = weights[k] / std::pow(g.dx(), derivative);
          if (derivative == 1) {
            d1[begin + k] += kappa * w;
            d2[begin + k] += -2 * std::pow(1 - g.x(i), 3) * w;
          } else
            d2[begin + k] += kappa * kappa * w;
        }
      }
      for (auto e : d1)
        first[i].push_back(e);
      for (auto e : d2)
        second[i].push_back(e);
    }
    std::vector<int> offsets;
    for (int k = -radius; k <= radius; ++k)
      offsets.push_back(k);
    z1 = fd_weights(offsets, 1);
    z2 = fd_weights(offsets, 2);
    for (auto& v : z1)
      v /= g.dz();
    for (auto& v : z2)
      v /= (g.dz() * g.dz());
  }
  double r(const std::vector<double>& u, int i, int j) const {
    double d = 0;
    for (auto e : first[i])
      d += e.second * u[g.idx(e.first, j)];
    return d;
  }
  double rr(const std::vector<double>& u, int i, int j) const {
    double d = 0;
    for (auto e : second[i])
      d += e.second * u[g.idx(e.first, j)];
    return d;
  }
  double z(const std::vector<double>& u, int i, int j) const {
    double d = 0;
    for (int k = -radius; k <= radius; ++k)
      d += z1[k + radius] * u[g.idx(i, (j + k + g.Nz()) % g.Nz())];
    return d;
  }
  double zz(const std::vector<double>& u, int i, int j) const {
    double d = 0;
    for (int k = -radius; k <= radius; ++k)
      d += z2[k + radius] * u[g.idx(i, (j + k + g.Nz()) % g.Nz())];
    return d;
  }
};

struct PhysicalDiagnostics {
  std::vector<double> H, Mr, Mz, momentum;
  double H_inf = 0, M_inf = 0, H_rms = 0, M_rms = 0, seam_H = 0, seam_M = 0, full_H = 0, full_M = 0;
};

inline PhysicalDiagnostics physical_constraints(const Grid& g, const Fields& f) {
  // Independent physical-coordinate warped-product curvature, valid for both
  // diagonal spatial metric ansatzes. No solved conformal residual is reused.
  const size_t n = f.grr.size();
  std::vector<double> A = f.grr, C = f.gzz, B(n), P(n), Q(n), S(n), U(n), V(n), trace(n);
  for (int i = 0; i < g.Nx(); ++i)
    for (int j = 0; j < g.Nz(); ++j) {
      const auto k = g.idx(i, j);
      const double r = g.r(i);
      if (!(A[k] > 0 && C[k] > 0 && f.gtheta[k] > 0) || f.grz[k] != 0)
        throw std::runtime_error("physical validator requires a positive diagonal spatial metric");
      B[k] = r * std::sqrt(f.gtheta[k]);
      P[k] = f.alpha[k] * f.krr[k] / (r * r * A[k]);
      Q[k] = f.kzz[k] / C[k];
      S[k] = f.alpha[k] * f.ktheta[k] / (B[k] * B[k]);
      U[k] = f.krz[k] / C[k];
      V[k] = f.krz[k] / A[k];
      trace[k] = P[k] + Q[k] + 2 * S[k];
    }
  Derivatives d(g, 4);
  PhysicalDiagnostics out;
  out.H.resize(n);
  out.Mr.resize(n);
  out.Mz.resize(n);
  out.momentum.resize(n);
  size_t count = 0;
  for (int i = 0; i < g.Nx(); ++i)
    for (int j = 0; j < g.Nz(); ++j) {
      const auto k = g.idx(i, j);
      const double Ar = d.r(A, i, j), Az = d.z(A, i, j), Cr = d.r(C, i, j), Cz = d.z(C, i, j);
      const double Br = d.r(B, i, j), Bz = d.z(B, i, j);
      const double Rbase =
          -(d.rr(C, i, j) + d.zz(A, i, j)) / (A[k] * C[k]) +
          (Cr * (Ar / A[k] + Cr / C[k]) + Az * (Az / A[k] + Cz / C[k])) / (2 * A[k] * C[k]);
      const double lapB = (d.rr(B, i, j) + (Cr / (2 * C[k]) - Ar / (2 * A[k])) * Br) / A[k] +
                          (d.zz(B, i, j) + (Az / (2 * A[k]) - Cz / (2 * C[k])) * Bz) / C[k];
      const double R =
          Rbase + 2 * (1 - Br * Br / A[k] - Bz * Bz / C[k]) / (B[k] * B[k]) - 4 * lapB / B[k];
      const double H =
          R + trace[k] * trace[k] - P[k] * P[k] - Q[k] * Q[k] - 2 * S[k] * S[k] - 2 * U[k] * V[k];
      const double trr = Ar / (2 * A[k]) + Cr / (2 * C[k]) + 2 * Br / B[k];
      const double trz = Az / (2 * A[k]) + Cz / (2 * C[k]) + 2 * Bz / B[k];
      const double Mr = d.r(P, i, j) + d.z(U, i, j) + trr * P[k] + trz * U[k] -
                        Ar / (2 * A[k]) * P[k] - Cr / (2 * C[k]) * Q[k] - 2 * Br / B[k] * S[k] -
                        d.r(trace, i, j);
      const double Mz = d.r(V, i, j) + d.z(Q, i, j) + trr * V[k] + trz * Q[k] -
                        Az / (2 * A[k]) * P[k] - Cz / (2 * C[k]) * Q[k] - 2 * Bz / B[k] * S[k] -
                        d.z(trace, i, j);
      const double Mn = std::sqrt(Mr * Mr / A[k] + Mz * Mz / C[k]);
      if (!std::isfinite(H) || !std::isfinite(Mn))
        throw std::runtime_error("nonfinite physical constraint");
      out.H[k] = H;
      out.Mr[k] = Mr;
      out.Mz[k] = Mz;
      out.momentum[k] = Mn;
      const double h = std::abs(H) * g.params().M * g.params().M,
                   m = Mn * g.params().M * g.params().M;
      out.full_H = std::max(out.full_H, h);
      out.full_M = std::max(out.full_M, m);
      if (i >= 2 && i < g.Nx() - 2) {
        out.H_inf = std::max(out.H_inf, h);
        out.M_inf = std::max(out.M_inf, m);
        out.H_rms += h * h;
        out.M_rms += m * m;
        ++count;
        if (j == 0 || j == g.Nz() - 1) {
          out.seam_H = std::max(out.seam_H, h);
          out.seam_M = std::max(out.seam_M, m);
        }
      }
    }
  out.H_rms = std::sqrt(out.H_rms / count);
  out.M_rms = std::sqrt(out.M_rms / count);
  return out;
}

} // namespace bsid
