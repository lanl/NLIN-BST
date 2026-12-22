#pragma once
#include "background.hpp"
#include <tuple>
#include "../geometry.hpp"
namespace rbs {
struct Parameters {
  std::string kind = "exact";
  int nr = 17, nt = 12, nz = 16, q = 1, steps = 3, newton_max = 15, linear_max = 1200, restart = 70;
  double M = 1, chi = .5, L = 20, rmin = 1.1, rmax = 12, epsilon = 0, r0 = 3, sigma = .8;
  double tolerance = 1.e-10, linear_tolerance = 1.e-8, physical_tolerance = -1;
  bool quiet = false;
  void validate() const {
    if (kind != "exact" && kind != "solve")
      throw std::runtime_error("case must be exact or solve");
    for (double x : {M, chi, L, rmin, rmax, epsilon, r0, sigma, tolerance, linear_tolerance,
                     physical_tolerance})
      if (!std::isfinite(x))
        throw std::runtime_error("all parameters must be finite");
    if (!(M > 0 && std::abs(chi) < 1 && L > 0 && rmin > 0 && rmax > rmin && sigma > 0))
      throw std::runtime_error("invalid Kerr/domain parameters; require |spin|<1");
    const double horizon = M * (1 + std::sqrt(1 - chi * chi));
    if (!(rmin < horizon && horizon < rmax))
      throw std::runtime_error("radial domain must straddle the background outer horizon");
    if (nr < 7 || nt < 6 || nz < 8 || q < 1 || 2LL * q >= nz)
      throw std::runtime_error("require Nr>=7,Ntheta>=6,Nz>=8 and 0<q<Nz/2");
    if (steps < 1 || newton_max < 1 || linear_max < 1 || restart < 2 ||
        !(tolerance > 0 && linear_tolerance > 0 && linear_tolerance < 1))
      throw std::runtime_error("invalid solver controls");
  }
};
struct Grid {
  Parameters p;
  std::vector<double> r, theta, z;
  double ds, dt, dz;
  size_t n;
  explicit Grid(Parameters parameters) : p(std::move(parameters)) {
    p.validate();
    ds = std::log(p.rmax / p.rmin) / (p.nr - 1);
    dt = bsid::pi / p.nt;
    dz = p.L / p.nz;
    for (int i = 0; i < p.nr; ++i)
      r.push_back(p.rmin * std::exp(i * ds));
    for (int j = 0; j < p.nt; ++j)
      theta.push_back((j + .5) * dt);
    for (int k = 0; k < p.nz; ++k)
      z.push_back(k * dz);
    n = static_cast<size_t>(p.nr) * p.nt * p.nz;
    if (n > static_cast<size_t>(std::numeric_limits<int>::max() / 5))
      throw std::runtime_error("grid exceeds sparse-index capacity");
  }
  size_t id(int i, int j, int k) const {
    return (static_cast<size_t>(i) * p.nt + j) * p.nz + k;
  }
  std::array<int, 3> index(size_t n0) const {
    const int k = static_cast<int>(n0 % p.nz);
    n0 /= p.nz;
    const int j = static_cast<int>(n0 % p.nt);
    return {static_cast<int>(n0 / p.nt), j, k};
  }
};
using Stencil = std::vector<std::pair<size_t, double>>;
using StencilSet = std::array<Stencil, 10>;
class Differentiator {
  const Grid& g;
  std::vector<std::array<StencilSet, 2>> cache;

public:
  explicit Differentiator(const Grid& grid, int accuracy) : g(grid), cache(g.n) {
    const int rad = accuracy / 2;
    std::vector<int> offsets;
    for (int j = -rad; j <= rad; ++j)
      offsets.push_back(j);
    const auto f1 = bsid::fd_weights(offsets, 1), f2 = bsid::fd_weights(offsets, 2);
    for (int i = 0; i < g.p.nr; ++i) {
      std::map<int, double> dr, drr;
      for (int order = 1; order <= 2; ++order) {
        int width = accuracy + 1;
        if (order == 2 && (i < rad || i >= g.p.nr - rad))
          ++width;
        const int start = std::max(0, std::min(g.p.nr - width, i - rad));
        std::vector<int> off;
        for (int k = 0; k < width; ++k)
          off.push_back(start + k - i);
        auto w = bsid::fd_weights(off, order);
        for (int k = 0; k < width; ++k) {
          const double v = w[k] / std::pow(g.ds, order);
          if (order == 1) {
            dr[start + k] += v / g.r[i];
            drr[start + k] -= v / (g.r[i] * g.r[i]);
          } else
            drr[start + k] += v / (g.r[i] * g.r[i]);
        }
      }
      std::array<std::vector<std::pair<int, double>>, 3> a1, a2;
      a1[0].assign(dr.begin(), dr.end());
      a2[0].assign(drr.begin(), drr.end());
      for (int d = 1; d < 3; ++d)
        for (size_t l = 0; l < offsets.size(); ++l) {
          const double step = d == 1 ? g.dt : g.dz;
          a1[d].push_back({offsets[l], f1[l] / step});
          a2[d].push_back({offsets[l], f2[l] / (step * step)});
        }
      for (int j = 0; j < g.p.nt; ++j)
        for (int k = 0; k < g.p.nz; ++k)
          for (int odd = 0; odd < 2; ++odd) {
            auto& sets = cache[g.id(i, j, k)][odd];
            auto make = [&](int tag,
                            const std::vector<std::tuple<int, int, int, double>>& entries) {
              std::map<size_t, double> sums;
              for (auto e : entries) {
                int ii, jj, kk;
                double v;
                std::tie(ii, jj, kk, v) = e;
                while (jj < 0 || jj >= g.p.nt) {
                  jj = jj < 0 ? -jj - 1 : 2 * g.p.nt - 1 - jj;
                  if (odd)
                    v = -v;
                }
                kk = (kk % g.p.nz + g.p.nz) % g.p.nz;
                sums[g.id(ii, jj, kk)] += v;
              }
              for (auto e : sums)
                if (e.second != 0)
                  sets[tag].push_back(e);
            };
            make(0, {{i, j, k, 1}});
            for (int d = 0; d < 3; ++d)
              for (int order = 1; order <= 2; ++order) {
                std::vector<std::tuple<int, int, int, double>> entries;
                for (auto v : (order == 1 ? a1[d] : a2[d])) {
                  int ii = i, jj = j, kk = k;
                  if (d == 0)
                    ii = v.first;
                  if (d == 1)
                    jj += v.first;
                  if (d == 2)
                    kk += v.first;
                  entries.push_back({ii, jj, kk, v.second});
                }
                make(order == 1 ? d + 1 : d + 4, entries);
              }
            for (int d = 0; d < 3; ++d)
              for (int e = d + 1; e < 3; ++e) {
                std::vector<std::tuple<int, int, int, double>> entries;
                for (auto v : a1[d])
                  for (auto w : a1[e]) {
                    std::array<int, 3> loc = {i, j, k};
                    loc[d] = d == 0 ? v.first : loc[d] + v.first;
                    loc[e] += w.first;
                    entries.push_back({loc[0], loc[1], loc[2], v.second * w.second});
                  }
                make(d == 0 ? (e == 1 ? 7 : 8) : 9, entries);
              }
          }
    }
  }
  const Stencil& stencil(size_t node, int tag, bool odd = false) const {
    return cache[node][odd][tag];
  }
  double apply(const std::vector<double>& v, size_t node, int tag, bool odd = false) const {
    double result = 0;
    for (auto e : stencil(node, tag, odd))
      result += e.second * v[e.first];
    return result;
  }
};
} // namespace rbs
