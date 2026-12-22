#pragma once
#include "grid.hpp"
namespace rbs {
struct PhysicalPoint {
  Mat<double> metric{}, curvature{};
  double psi = 1;
  Vec correction{};
};
class Solver {
  const Grid& g;

public:
  Differentiator derivatives;
  std::vector<Background> geometry;
  std::vector<double> state;
  std::vector<std::array<double, 3>> history;
  int linear_iterations = 0;
  explicit Solver(const Grid& grid) : g(grid), derivatives(g, 2), state(5 * g.n, 0) {
    geometry.reserve(g.p.nr * g.p.nt);
    for (double r : g.r)
      for (double t : g.theta)
        geometry.emplace_back(r, t, g.p.M, g.p.chi);
  }
  const Background& bg(int i, int j) const {
    return geometry[i * g.p.nt + j];
  }
  std::array<double, 3> seed(int i, int k, double epsilon) const {
    const auto& p = g.p;
    const double r = g.r[i], wave = 2 * bsid::pi * p.q / g.p.L;
    const double envelope = epsilon / p.M * std::exp(-std::pow((r - p.r0) / p.sigma, 2));
    const double f = envelope * std::cos(wave * g.z[k]);
    return {f, -2 * (r - p.r0) / (p.sigma * p.sigma) * f,
            -wave * envelope * std::sin(wave * g.z[k])};
  }
  Vec seed_divergence(const Background& b, const std::array<double, 3>& s) const {
    Mat<double> M{};
    M[0][0] = s[0];
    M[3][3] = -b.g[0][0] * s[0];
    Vec div{};
    div[0] = s[1];
    div[3] = -b.g[0][0] * s[2];
    for (int i = 0; i < D; ++i)
      for (int j = 0; j < D; ++j)
        for (int k = 0; k < D; ++k)
          div[i] += b.gamma[i][j][k] * M[k][j] + b.gamma[j][j][k] * M[i][k];
    return div;
  }
  using Values = std::array<std::array<double, 10>, 5>;
  Values values(const std::vector<double>& x, size_t node) const {
    Values v{};
    for (int field = 0; field < 5; ++field)
      for (int tag = 0; tag < 10; ++tag)
        for (auto e : derivatives.stencil(node, tag, field == 2))
          v[field][tag] += e.second * x[5 * e.first + field];
    return v;
  }
  Mat<double> A_tensor(const Values& v, const Background& b, const std::array<double, 3>& s) const {
    auto A = b.A0;
    A[0][0] += s[0];
    A[3][3] -= b.g[0][0] * s[0];
    for (int i = 0; i < D; ++i)
      for (int j = 0; j < D; ++j)
        for (int l = 0; l < D; ++l)
          for (int q = 0; q < 4; ++q)
            A[i][j] += b.C[l][q][i][j] * v[l + 1][q];
    return A;
  }
  std::vector<double>
  residual(const std::vector<double>& x, double epsilon,
           std::vector<std::vector<std::pair<int, double>>>* jac = nullptr) const {
    if (x.size() != 5 * g.n)
      throw std::runtime_error("invalid state size");
    std::vector<double> result(x.size());
    if (jac)
      jac->assign(x.size(), {});
    for (int i = 0; i < g.p.nr; ++i)
      for (int j = 0; j < g.p.nt; ++j)
        for (int k = 0; k < g.p.nz; ++k) {
          const auto node = g.id(i, j, k), offset = 5 * node;
          if (i == 0 || i == g.p.nr - 1) {
            for (int f = 0; f < 5; ++f) {
              result[offset + f] = x[offset + f];
              if (jac)
                (*jac)[offset + f].push_back({static_cast<int>(offset + f), 1});
            }
            continue;
          }
          const auto& b = bg(i, j);
          const auto v = values(x, node);
          const double psi = 1 + v[0][0];
          if (!(psi > 0) || !std::isfinite(psi))
            throw std::runtime_error("Psi must be finite and positive");
          const auto s = seed(i, k, epsilon);
          const auto divs = seed_divergence(b, s);
          const auto A = A_tensor(v, b, s), Alower = lower(A, b.g);
          const double A2 = contraction(A, Alower);
          std::array<double, 10> lap{};
          for (int d : active) {
            lap[first_tag(d)] += b.lap_first[d];
            for (int e : active)
              lap[second_tag(d, e)] += b.gi[d][e];
          }
          double H = -b.R * v[0][0] / 6 + (A2 / std::pow(psi, 5) - b.A02) / 6 -
                     b.K * b.K * (std::pow(psi, 3) - 1) / 8;
          for (int tag = 0; tag < 10; ++tag)
            H += lap[tag] * v[0][tag];
          const double scale = g.p.M * g.p.M;
          result[offset] = scale * H;
          for (int a = 0; a < D; ++a) {
            double F = divs[a] - .75 * (std::pow(psi, 4) - 1) * b.gradK[a];
            for (int l = 0; l < D; ++l)
              for (int tag = 0; tag < 10; ++tag)
                F += b.L[a][l][tag] * v[l + 1][tag];
            result[offset + a + 1] = scale * std::sqrt(b.g[a][a]) * F;
          }
          if (!jac)
            continue;
          auto add = [&](int equation, int field, int tag, double coefficient) {
            if (std::abs(coefficient) < 1.e-30)
              return;
            for (auto e : derivatives.stencil(node, tag, field == 2))
              (*jac)[offset + equation].push_back(
                  {static_cast<int>(5 * e.first + field), coefficient * e.second});
          };
          const double local =
              -b.R / 6 - 5 * A2 / (6 * std::pow(psi, 6)) - 3 * b.K * b.K * psi * psi / 8;
          for (int tag = 0; tag < 10; ++tag)
            add(0, 0, tag, scale * (lap[tag] + (tag == 0 ? local : 0)));
          for (int l = 0; l < D; ++l)
            for (int q = 0; q < 4; ++q)
              add(0, l + 1, q, scale * contraction(Alower, b.C[l][q]) / (3 * std::pow(psi, 5)));
          for (int a = 0; a < D; ++a) {
            const double mscale = scale * std::sqrt(b.g[a][a]);
            add(a + 1, 0, 0, -3 * mscale * std::pow(psi, 3) * b.gradK[a]);
            for (int l = 0; l < D; ++l)
              for (int tag = 0; tag < 10; ++tag)
                add(a + 1, l + 1, tag, mscale * b.L[a][l][tag]);
          }
          // Retain the complete same-node block as ILU structural fill.
          for (int eq = 0; eq < 5; ++eq)
            for (int f = 0; f < 5; ++f)
              (*jac)[offset + eq].push_back({static_cast<int>(offset + f), 0});
        }
    return result;
  }
  static double norm(const std::vector<double>& v) {
    double n = 0;
    for (double x : v) {
      if (!std::isfinite(x))
        throw std::runtime_error("nonfinite residual");
      n = std::max(n, std::abs(x));
    }
    return n;
  }
  void newton(double epsilon) {
    const auto& p = g.p;
    for (int iteration = 0; iteration <= p.newton_max; ++iteration) {
      std::vector<std::vector<std::pair<int, double>>> rows;
      auto F = residual(state, epsilon, &rows);
      const double n = norm(F);
      history.push_back({epsilon, static_cast<double>(iteration), n});
      if (!p.quiet)
        std::cout << "epsilon=" << epsilon << " Newton=" << iteration
                  << " max scaled residual=" << std::scientific << n << std::defaultfloat
                  << std::endl;
      if (n <= p.tolerance)
        return;
      if (iteration == p.newton_max)
        break;
      bsid::SparseMatrix J(rows);
      for (auto& v : F)
        v = -v;
      J.scale_rows(F);
      const auto linear = bsid::gmres(J, F, p.linear_tolerance, p.linear_max, p.restart);
      linear_iterations += linear.iterations;
      if (!p.quiet)
        std::cout << "  GMRES=" << linear.iterations << " relative=" << linear.relative_residual
                  << std::endl;
      std::vector<double> trial(state.size());
      bool accepted = false;
      double damping = 1;
      for (int ls = 0; ls < 24; ++ls) {
        bool positive = true;
        for (size_t q = 0; q < state.size(); ++q) {
          trial[q] = state[q] + damping * linear.x[q];
          if (!std::isfinite(trial[q]) || (q % 5 == 0 && 1 + trial[q] <= 1.e-8))
            positive = false;
        }
        if (positive && norm(residual(trial, epsilon)) < (1 - 1.e-4 * damping) * n) {
          accepted = true;
          break;
        }
        damping *= .5;
      }
      if (!accepted)
        throw std::runtime_error(
            "rotating Newton line search failed; reduce seed/increase continuation");
      state.swap(trial);
    }
    throw std::runtime_error("rotating Newton iteration limit reached");
  }
  void solve() {
    for (int stage = 0; stage <= g.p.steps; ++stage)
      newton(stage == g.p.steps ? g.p.epsilon : g.p.epsilon * stage / g.p.steps);
  }
  PhysicalPoint physical(int i, int j, int k, double epsilon) const {
    const auto node = g.id(i, j, k);
    const auto& b = bg(i, j);
    const auto v = values(state, node);
    const double psi = 1 + v[0][0], psi2 = psi * psi;
    const auto Alow = lower(A_tensor(v, b, seed(i, k, epsilon)), b.g);
    PhysicalPoint result;
    result.psi = psi;
    for (int l = 0; l < D; ++l)
      result.correction[l] = v[l + 1][0];
    for (int a = 0; a < D; ++a)
      for (int c = 0; c < D; ++c) {
        result.metric[a][c] = psi2 * b.g[a][c];
        result.curvature[a][c] = Alow[a][c] / psi2 + psi2 * b.K * b.g[a][c] / 4;
      }
    return result;
  }
};
} // namespace rbs
