#pragma once
#include "../linear.hpp"
namespace rbs {
constexpr int D = 4;
using Vec = std::array<double, D>;
template <class T> using Mat = std::array<std::array<T, D>, D>;
template <class T> using Connection = std::array<Mat<T>, D>;
// Coordinate jets are used ONLY to evaluate analytic background geometry.
// Spatial index order is r,theta,phi,z. The background is phi,z independent.
struct Jet {
  double v = 0;
  Vec d{};
  Mat<double> h{};
  Jet() = default;
  Jet(double x) : v(x) {}
  static Jet coordinate(double x, int i) {
    Jet a(x);
    a.d[i] = 1;
    return a;
  }
};
inline Jet operator+(const Jet& a, const Jet& b) {
  Jet c(a.v + b.v);
  for (int i = 0; i < D; ++i) {
    c.d[i] = a.d[i] + b.d[i];
    for (int j = 0; j < D; ++j)
      c.h[i][j] = a.h[i][j] + b.h[i][j];
  }
  return c;
}
inline Jet operator-(const Jet& a, const Jet& b) {
  Jet c(a.v - b.v);
  for (int i = 0; i < D; ++i) {
    c.d[i] = a.d[i] - b.d[i];
    for (int j = 0; j < D; ++j)
      c.h[i][j] = a.h[i][j] - b.h[i][j];
  }
  return c;
}
inline Jet operator-(const Jet& a) {
  return Jet(0) - a;
}
inline Jet operator*(const Jet& a, const Jet& b) {
  Jet c(a.v * b.v);
  for (int i = 0; i < D; ++i) {
    c.d[i] = a.d[i] * b.v + a.v * b.d[i];
    for (int j = 0; j < D; ++j)
      c.h[i][j] = a.h[i][j] * b.v + a.d[i] * b.d[j] + a.d[j] * b.d[i] + a.v * b.h[i][j];
  }
  return c;
}
inline Jet chain(const Jet& a, double f, double df, double ddf) {
  Jet c(f);
  for (int i = 0; i < D; ++i) {
    c.d[i] = df * a.d[i];
    for (int j = 0; j < D; ++j)
      c.h[i][j] = df * a.h[i][j] + ddf * a.d[i] * a.d[j];
  }
  return c;
}
inline Jet inverse(const Jet& a) {
  return chain(a, 1 / a.v, -1 / (a.v * a.v), 2 / (a.v * a.v * a.v));
}
inline Jet operator/(const Jet& a, const Jet& b) {
  return a * inverse(b);
}
inline Jet sin(const Jet& a) {
  return chain(a, std::sin(a.v), std::cos(a.v), -std::sin(a.v));
}
inline Jet cos(const Jet& a) {
  return chain(a, std::cos(a.v), -std::sin(a.v), -std::cos(a.v));
}
inline Jet sqrt(const Jet& a) {
  const double s = std::sqrt(a.v);
  return chain(a, s, .5 / s, -.25 / (a.v * s));
}
inline Jet partial(const Jet& a, int i) {
  Jet b(a.d[i]);
  for (int j = 0; j < D; ++j)
    b.d[j] = a.h[i][j];
  return b;
}

template <class T> Mat<T> inverse_metric(const Mat<T>& g) {
  // Both supported metric families have only an r-phi cross component.
  Mat<T> v{};
  const T det = g[0][0] * g[2][2] - g[0][2] * g[0][2];
  v[0][0] = g[2][2] / det;
  v[2][2] = g[0][0] / det;
  v[0][2] = v[2][0] = -g[0][2] / det;
  v[1][1] = T(1) / g[1][1];
  v[3][3] = T(1) / g[3][3];
  return v;
}
inline Connection<Jet> christoffel(const Mat<Jet>& g, const Mat<Jet>& gi) {
  Connection<Jet> C{};
  for (int a = 0; a < D; ++a)
    for (int b = 0; b < D; ++b)
      for (int c = 0; c < D; ++c)
        for (int l = 0; l < D; ++l)
          C[a][b][c] =
              C[a][b][c] +
              .5 * gi[a][l] * (partial(g[l][c], b) + partial(g[l][b], c) - partial(g[b][c], l));
  return C;
}
inline double scalar_curvature(const Mat<double>& gi, const Connection<Jet>& C) {
  double R = 0;
  for (int i = 0; i < D; ++i)
    for (int j = 0; j < D; ++j) {
      double Rij = 0;
      for (int k = 0; k < D; ++k) {
        Rij += C[k][i][j].d[k] - C[k][i][k].d[j];
        for (int l = 0; l < D; ++l)
          Rij += C[k][i][j].v * C[l][k][l].v - C[l][i][k].v * C[k][j][l].v;
      }
      R += gi[i][j] * Rij;
    }
  return R;
}
inline Mat<double> lower(const Mat<double>& A, const Mat<double>& g) {
  Mat<double> B{};
  for (int i = 0; i < D; ++i)
    for (int j = 0; j < D; ++j)
      for (int a = 0; a < D; ++a)
        for (int b = 0; b < D; ++b)
          B[i][j] += g[i][a] * g[j][b] * A[a][b];
  return B;
}
inline double contraction(const Mat<double>& A, const Mat<double>& B) {
  double n = 0;
  for (int i = 0; i < D; ++i)
    for (int j = 0; j < D; ++j)
      n += A[i][j] * B[i][j];
  return n;
}
inline int first_tag(int coordinate) {
  return coordinate == 3 ? 3 : coordinate + 1;
}
inline int second_tag(int a, int b) {
  if (a > b)
    std::swap(a, b);
  if (a == b)
    return a == 0 ? 4 : (a == 1 ? 5 : 6);
  if (a == 0)
    return b == 1 ? 7 : 8;
  return 9;
}
constexpr std::array<int, 3> active = {0, 1, 3};

struct Background {
  Mat<double> g{}, gi{}, Kij{}, A0{};
  Connection<double> gamma{};
  double alpha = 0, beta = 0, K = 0, R = 0, A02 = 0, analytic_H = 0, analytic_M = 0;
  Vec gradK{}, lap_first{};
  // Ahat correction = C[l][q] derivative_q W^l; q=0,value;1,r;2,theta;3,z.
  std::array<std::array<Mat<double>, 4>, 4> C{};
  // Divergence of correction = L[i][l][tag] derivative_tag W^l.
  std::array<std::array<std::array<double, 10>, 4>, 4> L{};
  explicit Background(double rvalue, double theta, double mass, double chi) {
    const Jet r = Jet::coordinate(rvalue, 0), t = Jet::coordinate(theta, 1);
    const double a = mass * chi;
    const Jet st = sin(t), ct = cos(t), s2 = st * st;
    const Jet sigma = r * r + a * a * ct * ct, B = 2 * mass * r / sigma;
    Mat<Jet> gj{};
    gj[0][0] = 1 + B;
    gj[0][2] = gj[2][0] = -a * (1 + B) * s2;
    gj[1][1] = sigma;
    gj[2][2] = (r * r + a * a + B * a * a * s2) * s2;
    gj[3][3] = 1;
    const auto inv = inverse_metric(gj);
    const auto conn = christoffel(gj, inv);
    const Jet lapse = 1 / sqrt(1 + B), shift = B / (1 + B), weight = 1 / (2 * lapse);
    Mat<Jet> kj{};
    Jet tr(0);
    for (int i = 0; i < D; ++i)
      for (int j = 0; j < D; ++j) {
        kj[i][j] = (shift * partial(gj[i][j], 0) + gj[i][0] * partial(shift, j) +
                    gj[j][0] * partial(shift, i)) /
                   (2 * lapse);
        tr = tr + inv[i][j] * kj[i][j];
        g[i][j] = gj[i][j].v;
        gi[i][j] = inv[i][j].v;
        Kij[i][j] = kj[i][j].v;
        for (int k = 0; k < D; ++k)
          gamma[k][i][j] = conn[k][i][j].v;
      }
    K = tr.v;
    alpha = lapse.v;
    beta = shift.v;
    for (int i = 0; i < D; ++i)
      for (int j = 0; j < D; ++j)
        gradK[i] += gi[i][j] * tr.d[j];
    for (int k = 0; k < D; ++k)
      for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j)
          lap_first[k] -= gi[i][j] * gamma[k][i][j];
    Mat<Jet> aj{};
    for (int i = 0; i < D; ++i)
      for (int j = 0; j < D; ++j) {
        for (int a0 = 0; a0 < D; ++a0)
          for (int b = 0; b < D; ++b)
            aj[i][j] = aj[i][j] + inv[i][a0] * inv[j][b] * kj[a0][b];
        aj[i][j] = aj[i][j] - .25 * tr * inv[i][j];
        A0[i][j] = aj[i][j].v;
      }
    A02 = contraction(A0, lower(A0, g));
    R = scalar_curvature(gi, conn);
    analytic_H = R + .75 * K * K - A02;
    Vec momentum{};
    for (int i = 0; i < D; ++i) {
      for (int j = 0; j < D; ++j) {
        momentum[i] += aj[i][j].d[j];
        for (int k = 0; k < D; ++k)
          momentum[i] += gamma[i][j][k] * aj[k][j].v + gamma[j][j][k] * aj[i][k].v;
      }
      momentum[i] -= .75 * gradK[i];
    }
    for (int i = 0; i < D; ++i)
      for (int j = 0; j < D; ++j)
        analytic_M += g[i][j] * momentum[i] * momentum[j];
    analytic_M = std::sqrt(std::max(0., analytic_M));
    // Differentiate coefficient functions analytically, then assemble the
    // coordinate divergence, retaining all four spatial connection indices.
    for (int l = 0; l < D; ++l)
      for (int q = 0; q < 4; ++q) {
        std::array<Jet, 4> W{};
        Mat<Jet> dw{}, nabla{};
        if (q == 0)
          W[l] = 1;
        else
          dw[active[q - 1]][l] = 1;
        Jet div(0);
        for (int k = 0; k < D; ++k) {
          for (int j = 0; j < D; ++j) {
            nabla[k][j] = dw[k][j];
            for (int b = 0; b < D; ++b)
              nabla[k][j] = nabla[k][j] + conn[j][k][b] * W[b];
          }
          div = div + nabla[k][k];
        }
        Mat<Jet> ac{};
        for (int i = 0; i < D; ++i)
          for (int j = 0; j < D; ++j) {
            Jet v(0);
            for (int k = 0; k < D; ++k)
              v = v + inv[i][k] * nabla[k][j] + inv[j][k] * nabla[k][i];
            ac[i][j] = weight * (v - .5 * inv[i][j] * div);
            C[l][q][i][j] = ac[i][j].v;
          }
        for (int i = 0; i < D; ++i) {
          double divC = 0;
          for (int j = 0; j < D; ++j) {
            divC += ac[i][j].d[j];
            for (int k = 0; k < D; ++k)
              divC += gamma[i][j][k] * ac[k][j].v + gamma[j][j][k] * ac[i][k].v;
          }
          L[i][l][q] += divC;
          for (int j : active) {
            const int tag = q == 0 ? first_tag(j) : second_tag(active[q - 1], j);
            L[i][l][tag] += ac[i][j].v;
          }
        }
      }
  }
};
} // namespace rbs
