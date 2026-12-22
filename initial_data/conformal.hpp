#pragma once
#include "core.hpp"
#include "geometry.hpp"
#include "linear.hpp"

namespace bsid {

struct Seed {
  double f = 0, fr = 0, fz = 0;
};
inline Seed conformal_seed(double r, double z, double amplitude, const Params& p) {
  double wave = 0, wavez = 0;
  const auto add = [&](int q, double coefficient, double phase) {
    const double k = 2 * pi * q / p.L;
    wave += coefficient * std::cos(k * z + phase);
    wavez -= coefficient * k * std::sin(k * z + phase);
  };
  if (p.modes.empty())
    add(p.q, 1, 0);
  else
    for (auto mode : p.modes)
      add(mode.q, mode.coefficient, mode.phase);
  const double radial = amplitude / p.M * std::exp(-std::pow((r - p.r0) / p.sigma, 2));
  return {radial * wave, radial * wave * (-2 * (r - p.r0) / (p.sigma * p.sigma)), radial * wavez};
}

struct Coefficients {
  double r, a, c, cp, b, d, K, Kp, R, alpha, beta;
  std::array<double, 4> A0;
  Coefficients(double radius, double M) : r(radius) {
    a = 1 + 2 * M / r;
    c = -M / (r * (r + 2 * M));
    cp = 2 * M * (r + M) / (r * r * std::pow(r + 2 * M, 2));
    alpha = 1 / std::sqrt(a);
    beta = 2 * M / (r + 2 * M);
    b = std::sqrt(a) / 2;
    d = b / a;
    K = 2 * M * (r + 3 * M) / (std::pow(r, 3) * std::pow(a, 1.5));
    Kp = K * (1 / (r + 3 * M) - 3 / r - 3 * c);
    R = 8 * M * M / (r * r * std::pow(r + 2 * M, 2));
    const double Krr = -2 * M * (r + M) / (std::pow(r, 3) * std::sqrt(a));
    const double Ktt = 2 * M / std::sqrt(a);
    A0 = {Krr / (a * a) - K / (4 * a), 0, -K / 4, Ktt / (r * r) - K / 4};
  }
};

template <class T> struct Jets {
  std::array<T, 3> value{}, dr{}, drr{}, dz{}, dzz{}, drdz{};
};

template <class T>
std::array<T, 4> conformal_A(const Jets<T>& j, const Coefficients& c, const Seed& seed) {
  const T v = j.value[1];
  const T Arr =
      c.A0[0] + c.d * (1.5 * j.dr[1] + (1.5 * c.c - 1 / c.r) * v - 0.5 * j.dz[2]) + seed.f;
  const T Arz = c.b * j.dz[1] + c.d * j.dr[2];
  const T Azz =
      c.A0[2] + c.b * (-0.5 * j.dr[1] - (0.5 * c.c + 1 / c.r) * v + 1.5 * j.dz[2]) - c.a * seed.f;
  const T Tt = c.A0[3] + c.b * (-0.5 * j.dr[1] + (1 / c.r - 0.5 * c.c) * v - 0.5 * j.dz[2]);
  return {Arr, Arz, Azz, Tt}; // last component is r^2 Ahat^{theta theta}
}

template <class T>
std::array<T, 3> conformal_equations(const Jets<T>& j, const Coefficients& c, const Seed& seed) {
  const T u = j.value[0], psi = 1 + u, v = j.value[1];
  const auto A = conformal_A(j, c, seed);
  const T A2 = c.a * c.a * A[0] * A[0] + 2 * c.a * A[1] * A[1] + A[2] * A[2] + 2 * A[3] * A[3];
  const double A02 = c.a * c.a * c.A0[0] * c.A0[0] + c.A0[2] * c.A0[2] + 2 * c.A0[3] * c.A0[3];
  const T lap = j.drr[0] / c.a + (2 / c.r - c.c) / c.a * j.dr[0] + j.dzz[0];
  const T H =
      lap - c.R * u / 6 + (A2 / power<5>(psi) - A02) / 6 - c.K * c.K * (power<3>(psi) - 1) / 8;
  const T Mr = c.d * (1.5 * j.drr[1] + c.a * j.dzz[1] + 3 * (c.c + 1 / c.r) * j.dr[1] +
                      (1.5 * c.cp + 1.5 * c.c * c.c + 3 * c.c / c.r - 3 / (c.r * c.r)) * v +
                      0.5 * j.drdz[2] - 0.5 * c.c * j.dz[2]) +
               seed.fr + (2 * c.c + 2 / c.r) * seed.f - 0.75 * (power<4>(psi) - 1) * c.Kp / c.a;
  const T Mz = c.d * (j.drr[2] + 2 / c.r * j.dr[2]) + 1.5 * c.b * j.dzz[2] + 0.5 * c.b * j.drdz[1] +
               c.b * (1.5 * c.c + 1 / c.r) * j.dz[1] - c.a * seed.fz;
  return {H, Mr, Mz};
}

inline double finite_inf(const std::vector<double>& a) {
  double result = 0;
  for (double v : a) {
    if (!std::isfinite(v))
      throw std::runtime_error("nonfinite conformal residual");
    result = std::max(result, std::abs(v));
  }
  return result;
}

class ConformalSolver {
  const Grid& g;
  std::vector<double> state_;
  int rank, size;
  std::array<size_t, 9> neighbors(int i, int j) const {
    const int jm = (j + g.Nz() - 1) % g.Nz(), jp = (j + 1) % g.Nz();
    return {g.idx(i, j),      g.idx(i - 1, j),  g.idx(i + 1, j),  g.idx(i, jm),    g.idx(i, jp),
            g.idx(i - 1, jm), g.idx(i - 1, jp), g.idx(i + 1, jm), g.idx(i + 1, jp)};
  }
  template <class T> Jets<T> local_jets(int i, const std::array<std::array<T, 3>, 9>& q) const {
    Jets<T> j;
    const double dx = g.dx(), dz = g.dz(), k = std::pow(1 - g.x(i), 2);
    for (int m = 0; m < 3; ++m) {
      j.value[m] = q[0][m];
      const T qx = (q[2][m] - q[1][m]) / (2 * dx);
      j.dr[m] = k * qx;
      j.drr[m] =
          k * k * (q[2][m] - 2 * q[0][m] + q[1][m]) / (dx * dx) - 2 * std::pow(1 - g.x(i), 3) * qx;
      j.dz[m] = (q[4][m] - q[3][m]) / (2 * dz);
      j.dzz[m] = (q[4][m] - 2 * q[0][m] + q[3][m]) / (dz * dz);
      j.drdz[m] = k * (q[8][m] - q[7][m] - q[6][m] + q[5][m]) / (4 * dx * dz);
    }
    return j;
  }

public:
  int total_linear_iterations = 0, total_newton_steps = 0;
  std::vector<std::array<double, 3>> history;
  explicit ConformalSolver(const Grid& grid, int rank_ = 0, int size_ = 1)
      : g(grid), state_(3 * grid.grr_vec().size(), 0), rank(rank_), size(size_) {}
  const std::vector<double>& state() const {
    return state_;
  }
  std::vector<double>
  system(const std::vector<double>& state, double amplitude,
         std::vector<std::vector<std::pair<int, double>>>* rows = nullptr) const {
    const auto& p = g.params();
    const size_t n = state.size();
    std::vector<double> F(n, 0);
    if (rows)
      rows->assign(n, {});
    for (int i = 0; i < g.Nx(); ++i)
      for (int j = 0; j < g.Nz(); ++j) {
        const size_t id = g.idx(i, j);
        if (i == 0 || i == g.Nx() - 1) {
          for (int m = 0; m < 3; ++m) {
            F[3 * id + m] = state[3 * id + m];
            if (rows)
              for (int q = 0; q < 3; ++q)
                (*rows)[3 * id + m].push_back({static_cast<int>(3 * id + q), m == q ? 1.0 : 0.0});
          }
          continue;
        }
        const auto node = neighbors(i, j);
        const Coefficients c(g.r(i), p.M);
        const auto seed = conformal_seed(g.r(i), g.z(j), amplitude, p);
        if (rows) {
          std::array<std::array<Dual, 3>, 9> q;
          for (int k = 0; k < 9; ++k)
            for (int m = 0; m < 3; ++m)
              q[k][m] = Dual::variable(state[3 * node[k] + m], 3 * k + m);
          const auto eq = conformal_equations(local_jets(i, q), c, seed);
          for (int m = 0; m < 3; ++m) {
            F[3 * id + m] = eq[m].value * p.M * p.M;
            for (int k = 0; k < 9; ++k)
              for (int l = 0; l < 3; ++l)
                (*rows)[3 * id + m].push_back(
                    {static_cast<int>(3 * node[k] + l), eq[m].derivative[3 * k + l] * p.M * p.M});
          }
        } else {
          std::array<std::array<double, 3>, 9> q;
          for (int k = 0; k < 9; ++k)
            for (int m = 0; m < 3; ++m)
              q[k][m] = state[3 * node[k] + m];
          const auto eq = conformal_equations(local_jets(i, q), c, seed);
          for (int m = 0; m < 3; ++m)
            F[3 * id + m] = eq[m] * p.M * p.M;
        }
      }
    return F;
  }
  void newton(double amplitude) {
    const auto& p = g.params();
    for (int it = 0; it <= p.newton_max; ++it) {
      std::vector<std::vector<std::pair<int, double>>> rows;
      auto F = system(state_, amplitude, &rows);
      const double n = finite_inf(F);
      history.push_back({amplitude, static_cast<double>(it), n});
      if (rank == 0 && !p.quiet)
        std::cout << "conformal epsilon=" << amplitude << " Newton=" << it
                  << " |F|=" << std::scientific << n << std::defaultfloat << '\n';
      if (n < p.newton_tol)
        return;
      if (it == p.newton_max)
        break;
      SparseMatrix J(rows);
      for (auto& f : F)
        f = -f;
      J.scale_rows(F);
      const auto linear = gmres(J, F, p.linear_tol, p.linear_max, p.gmres_restart, rank, size);
      total_linear_iterations += linear.iterations;
      ++total_newton_steps;
      double lambda = 1;
      bool accepted = false;
      std::vector<double> candidate(state_.size());
      for (int ls = 0; ls < 22; ++ls) {
        bool positive = true;
        for (size_t k = 0; k < state_.size(); ++k) {
          candidate[k] = state_[k] + lambda * linear.x[k];
          if (!std::isfinite(candidate[k]) || (k % 3 == 0 && 1 + candidate[k] <= 1.e-8))
            positive = false;
        }
        if (positive && finite_inf(system(candidate, amplitude)) < (1 - 1.e-4 * lambda) * n) {
          accepted = true;
          break;
        }
        lambda *= 0.5;
      }
      if (!accepted)
        throw std::runtime_error(
            "Conformal Newton line search failed; reduce seed or increase --continuation");
      state_.swap(candidate);
    }
    throw std::runtime_error("Conformal Newton iteration limit reached");
  }
  void solve() {
    for (int k = 0; k <= g.params().continuation; ++k)
      newton(g.params().seed_amplitude * k / g.params().continuation);
  }
  Fields fields() const {
    const auto& p = g.params();
    const size_t n = g.grr_vec().size();
    Fields f(n);
    f.conformal = true;
    std::array<std::vector<double>, 3> q;
    for (auto& v : q)
      v.resize(n);
    for (size_t k = 0; k < n; ++k)
      for (int m = 0; m < 3; ++m)
        q[m][k] = state_[3 * k + m];
    Derivatives derivative(g, 2);
    for (int i = 0; i < g.Nx(); ++i)
      for (int j = 0; j < g.Nz(); ++j) {
        const size_t k = g.idx(i, j);
        const double r = g.r(i);
        const Coefficients c(r, p.M);
        Jets<double> jets;
        for (int m = 0; m < 3; ++m) {
          jets.value[m] = q[m][k];
          jets.dr[m] = derivative.r(q[m], i, j);
          jets.dz[m] = derivative.z(q[m], i, j);
        }
        const auto A = conformal_A(jets, c, conformal_seed(r, g.z(j), p.seed_amplitude, p));
        const double psi = 1 + q[0][k], psi2 = psi * psi;
        f.psi[k] = psi;
        f.Vr[k] = c.beta + q[1][k];
        f.Vz[k] = q[2][k];
        f.grr[k] = psi2 * c.a;
        f.gzz[k] = f.gtheta[k] = psi2;
        f.alpha[k] = c.alpha;
        f.betar[k] = c.beta;
        const double Krr = c.a * c.a * A[0] / psi2 + psi2 * c.K * c.a / 4;
        const double Ktt = r * r * A[3] / psi2 + psi2 * c.K * r * r / 4;
        f.krr[k] = r * r * Krr / c.alpha;
        f.ktheta[k] = Ktt / c.alpha;
        f.krz[k] = c.a * A[1] / psi2;
        f.kzz[k] = A[2] / psi2 + psi2 * c.K / 4;
        const double angular_r = 2 * r * psi2 + 2 * r * r * psi * jets.dr[0];
        if (std::abs(angular_r) < 1.e-14)
          throw std::runtime_error("singular conformal angular-freezing shift");
        f.betar[k] = 2 * c.alpha * Ktt / angular_r;
      }
    return f;
  }
};

} // namespace bsid
