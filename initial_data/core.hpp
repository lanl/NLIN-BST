#pragma once
// Initial-data generator for the five-dimensional perturbed black string
// described in Choptuik et al., Phys. Rev. D 68, 044001 (2003),
//
// The implementation follows the Appendix-A fixed-point iteration:
//   1. Hamiltonian constraint: solve for g_rr line-by-line outward in x.
//   2. r-momentum constraint: solve for k_theta_theta inward in x.
//   3. z-momentum constraint: solve for k_rr forward in z.
// The code uses compactified coordinate x = r/(1+r), periodic z,
// angular metric variable g_theta_theta = gamma_Omega/r^2, and scaled
// extrinsic-curvature variables k_rr = r^2 K_rr/alpha and
// k_theta_theta = K_theta_theta/alpha.
//
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdlib>

#if defined(BSID_REQUIRE_MPI) && !__has_include(<mpi.h>)
#error                                                                                             \
    "MPI build requested but mpi.h is unavailable; install MPI development headers or build with BSID_SERIAL"
#endif

#if !defined(BSID_SERIAL) && __has_include(<mpi.h>)
#include <mpi.h>
#define BSID_HAVE_MPI 1
#else
#define BSID_HAVE_MPI 0
using MPI_Comm = int;
static constexpr MPI_Comm MPI_COMM_WORLD = 0;
static constexpr int MPI_DOUBLE = 0;
static constexpr int MPI_INT = 1;
static constexpr int MPI_SUM = 2;
static constexpr int MPI_MAX = 3;
inline int MPI_Init(int*, char***) {
  return 0;
}
inline int MPI_Finalize() {
  return 0;
}
inline int MPI_Comm_rank(MPI_Comm, int* rank) {
  *rank = 0;
  return 0;
}
inline int MPI_Comm_size(MPI_Comm, int* size) {
  *size = 1;
  return 0;
}
inline int MPI_Barrier(MPI_Comm) {
  return 0;
}
inline double MPI_Wtime() {
  return 0.0;
}
inline int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, int datatype, int op,
                         MPI_Comm) {
  if (datatype == MPI_DOUBLE) {
    std::memcpy(recvbuf, sendbuf, static_cast<size_t>(count) * sizeof(double));
  } else if (datatype == MPI_INT) {
    std::memcpy(recvbuf, sendbuf, static_cast<size_t>(count) * sizeof(int));
  }
  (void)op;
  return 0;
}
#endif

#include <functional>
#include <numeric>
#include <utility>
namespace bsid {

constexpr double pi = 3.141592653589793238462643383279502884;

struct Mode {
  int q;
  double coefficient;
  double phase;
};

struct Params {
  std::string formulation = "choptuik";
  double seed_amplitude = 0.02;
  std::vector<Mode> modes;
  int continuation = 4;
  double linear_tol = 1.e-9;
  int linear_max = 600;
  int gmres_restart = 60;
  double physical_tol = -1.0;

  int Nx = 161;
  int Nz = 64;
  double M = 1.0;
  // The paper uses L_c ~= 14.3 M and a representative nonlinear run L=1.4 L_c.
  double L = 1.4 * 14.3;
  double A = 0.1;
  int q = 1;
  double r0 = 2.5;
  double sigma = 0.5;
  double rmin = 1.0;
  double xmax = 0.995;
  int max_iter = 50;
  double tol = 1.0e-5;
  int newton_max = 20;
  double newton_tol = 1.0e-11;
  bool quiet = false;
};

struct Range {
  int begin = 0;
  int end = 0;
};

inline Range split_range(int n, int rank, int size) {
  const int base = n / size;
  const int rem = n % size;
  const int begin = rank * base + std::min(rank, rem);
  const int count = base + (rank < rem ? 1 : 0);
  return {begin, begin + count};
}

inline void mpi_allreduce_sum(std::vector<double>& v) {
  std::vector<double> recv(v.size(), 0.0);
  MPI_Allreduce(v.data(), recv.data(), static_cast<int>(v.size()), MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  v.swap(recv);
}

inline double mpi_allreduce_max(double x) {
  double y = 0.0;
  MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return y;
}

inline double mpi_allreduce_sum_scalar(double x) {
  double y = 0.0;
  MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return y;
}

inline void collective_error(const std::string& local) {
  int failed = local.empty() ? 0 : 1, any = 0;
  MPI_Allreduce(&failed, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (any)
    throw std::runtime_error(local.empty() ? "another MPI rank failed in a local momentum sweep"
                                           : local);
}

struct Background {
  static double alpha(double r, double M) {
    return std::sqrt(r / (r + 2.0 * M));
  }
  static double dlog_alpha_dr(double r, double M) {
    return M / (r * (r + 2.0 * M));
  }
  static double grr(double r, double M) {
    return 1.0 + 2.0 * M / r;
  }
  static double ktheta(double M) {
    return 2.0 * M;
  }
  static double krr(double r, double M) {
    // k_rr = r^2 K_rr/alpha for the ingoing Eddington-Finkelstein black string.
    return -2.0 * M * (r + M) / r;
  }
  static double beta_r_background(double r, double M) {
    return 2.0 * M / (r + 2.0 * M);
  }
};

struct Perturbation {
  double b = 1.0; // g_theta_theta = gamma_Omega/r^2
  double br = 0.0;
  double brr = 0.0;
  double bz = 0.0;
  double bzz = 0.0;
};

inline Perturbation gtheta_and_derivs(double r, double z, const Params& p) {
  const double y = r - p.r0, sig2 = p.sigma * p.sigma;
  const double envelope = p.A * std::exp(-y * y / sig2);
  double wave = 0, wavez = 0, wavezz = 0;
  auto add = [&](int q, double coefficient, double phase) {
    const double k = 2 * pi * q / p.L, angle = k * z + phase;
    wave += coefficient * std::cos(angle);
    wavez -= coefficient * k * std::sin(angle);
    wavezz -= coefficient * k * k * std::cos(angle);
  };
  if (p.modes.empty()) {
    const double k = 2 * pi * p.q / p.L;
    wave = std::sin(k * z);
    wavez = k * std::cos(k * z);
    wavezz = -k * k * wave;
  } else
    for (auto mode : p.modes)
      add(mode.q, mode.coefficient, mode.phase);
  Perturbation out;
  out.b = 1 + envelope * wave;
  out.br = envelope * wave * (-2 * y / sig2);
  out.brr = envelope * wave * (4 * y * y / (sig2 * sig2) - 2 / sig2);
  out.bz = envelope * wavez;
  out.bzz = envelope * wavezz;
  if (!(out.b > 0) || !std::isfinite(out.b))
    throw std::runtime_error("non-positive angular metric; reduce --A");
  return out;
}

struct PhiDerivs {
  double phi = 0.0;
  double phir = 0.0;
  double phirr = 0.0;
  double phiz = 0.0;
  double phizz = 0.0;
};

inline PhiDerivs phi_derivs(double r, const Perturbation& b) {
  const double u = std::sqrt(b.b);
  const double u3 = u * u * u;
  const double ur = b.br / (2.0 * u);
  const double urr = b.brr / (2.0 * u) - (b.br * b.br) / (4.0 * u3);
  const double uz = b.bz / (2.0 * u);
  const double uzz = b.bzz / (2.0 * u) - (b.bz * b.bz) / (4.0 * u3);

  PhiDerivs pd;
  pd.phi = r * u;
  pd.phir = u + r * ur;
  pd.phirr = 2.0 * ur + r * urr;
  pd.phiz = r * uz;
  pd.phizz = r * uzz;
  return pd;
}

struct ResidualNorms {
  double H_inf = 0.0;
  double Mr_inf = 0.0;
  double Mz_inf = 0.0;
  double H_l2 = 0.0;
  double Mr_l2 = 0.0;
  double Mz_l2 = 0.0;
  double max_all() const {
    return std::max(H_inf, std::max(Mr_inf, Mz_inf));
  }
};

class Grid {
public:
  explicit Grid(Params p) : p_(std::move(p)) {
    if (p_.Nx < 5)
      throw std::runtime_error("Nx must be at least 5.");
    if (p_.Nz < 4)
      throw std::runtime_error("Nz must be at least 4.");
    if (!(p_.rmin > 0.0))
      throw std::runtime_error("rmin must be positive.");
    if (!(p_.xmax > 0.0 && p_.xmax < 1.0))
      throw std::runtime_error("xmax must satisfy 0 < xmax < 1.");
    if (!(p_.M > 0.0) || !std::isfinite(p_.M))
      throw std::runtime_error("M must be finite and positive.");
    if (!(p_.L > 0.0))
      throw std::runtime_error("L must be positive.");
    if (!(p_.sigma > 0.0))
      throw std::runtime_error("sigma must be positive.");
    xmin_ = p_.rmin / (1.0 + p_.rmin);
    if (!(p_.xmax > xmin_))
      throw std::runtime_error("xmax must be larger than x(rmin).");
    dx_ = (p_.xmax - xmin_) / static_cast<double>(p_.Nx - 1);
    dz_ = p_.L / static_cast<double>(p_.Nz);
    x_.resize(p_.Nx);
    r_.resize(p_.Nx);
    z_.resize(p_.Nz);
    for (int i = 0; i < p_.Nx; ++i) {
      x_[i] = xmin_ + static_cast<double>(i) * dx_;
      r_[i] = x_[i] / (1.0 - x_[i]);
    }
    for (int j = 0; j < p_.Nz; ++j)
      z_[j] = static_cast<double>(j) * dz_;

    const size_t n = static_cast<size_t>(p_.Nx) * static_cast<size_t>(p_.Nz);
    grr_.assign(n, 1.0);
    ktheta_.assign(n, Background::ktheta(p_.M));
    krr_.assign(n, 0.0);
    initialize_background();
  }

  const Params& params() const {
    return p_;
  }
  int Nx() const {
    return p_.Nx;
  }
  int Nz() const {
    return p_.Nz;
  }
  double dx() const {
    return dx_;
  }
  double dz() const {
    return dz_;
  }
  double x(int i) const {
    return x_[i];
  }
  double r(int i) const {
    return r_[i];
  }
  double z(int j) const {
    return z_[j];
  }
  size_t idx(int i, int j) const {
    return static_cast<size_t>(i) * static_cast<size_t>(p_.Nz) + static_cast<size_t>(j);
  }

  double& grr(int i, int j) {
    return grr_[idx(i, j)];
  }
  double grr(int i, int j) const {
    return grr_[idx(i, j)];
  }
  double& ktheta(int i, int j) {
    return ktheta_[idx(i, j)];
  }
  double ktheta(int i, int j) const {
    return ktheta_[idx(i, j)];
  }
  double& krr(int i, int j) {
    return krr_[idx(i, j)];
  }
  double krr(int i, int j) const {
    return krr_[idx(i, j)];
  }

  const std::vector<double>& grr_vec() const {
    return grr_;
  }
  const std::vector<double>& ktheta_vec() const {
    return ktheta_;
  }
  const std::vector<double>& krr_vec() const {
    return krr_;
  }
  std::vector<double>& grr_vec() {
    return grr_;
  }
  std::vector<double>& ktheta_vec() {
    return ktheta_;
  }
  std::vector<double>& krr_vec() {
    return krr_;
  }
  const std::vector<double>& x_vec() const {
    return x_;
  }
  const std::vector<double>& r_vec() const {
    return r_;
  }
  const std::vector<double>& z_vec() const {
    return z_;
  }

  void initialize_background() {
    for (int i = 0; i < p_.Nx; ++i) {
      const double rr = r_[i];
      for (int j = 0; j < p_.Nz; ++j) {
        grr(i, j) = Background::grr(rr, p_.M);
        ktheta(i, j) = Background::ktheta(p_.M);
        krr(i, j) = Background::krr(rr, p_.M);
      }
    }
  }

private:
  Params p_;
  double xmin_ = 0.0;
  double dx_ = 0.0;
  double dz_ = 0.0;
  std::vector<double> x_, r_, z_;
  std::vector<double> grr_, ktheta_, krr_;
};

} // namespace bsid
