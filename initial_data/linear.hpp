#pragma once
#include "core.hpp"

namespace bsid {

// Sparse row storage, including structural zeros for 3x3 node blocks.
struct SparseMatrix {
  int n = 0;
  std::vector<int> row, column, diagonal;
  std::vector<double> value;
  explicit SparseMatrix(const std::vector<std::vector<std::pair<int, double>>>& rows)
      : n(static_cast<int>(rows.size())), row(n + 1), diagonal(n) {
    for (int i = 0; i < n; ++i) {
      auto entries = rows[i];
      std::sort(entries.begin(), entries.end());
      for (const auto& e : entries) {
        if (!std::isfinite(e.second))
          throw std::runtime_error("nonfinite Jacobian entry");
        if (column.size() > static_cast<size_t>(row[i]) && column.back() == e.first)
          value.back() += e.second;
        else {
          column.push_back(e.first);
          value.push_back(e.second);
        }
      }
      row[i + 1] = static_cast<int>(column.size());
      auto it = std::lower_bound(column.begin() + row[i], column.end(), i);
      if (it == column.end() || *it != i)
        throw std::runtime_error("Jacobian diagonal missing");
      diagonal[i] = static_cast<int>(it - column.begin());
    }
  }
  std::vector<double> multiply(const std::vector<double>& x, int rank = 0, int size = 1) const {
    std::vector<double> y(n, 0.0);
    const auto range = split_range(n, rank, size);
    for (int i = range.begin; i < range.end; ++i)
      for (int k = row[i]; k < row[i + 1]; ++k)
        y[i] += value[k] * x[column[k]];
    if (size > 1)
      mpi_allreduce_sum(y);
    return y;
  }
  void scale_rows(std::vector<double>& rhs) {
    for (int i = 0; i < n; ++i) {
      double scale = 0;
      for (int k = row[i]; k < row[i + 1]; ++k)
        scale = std::max(scale, std::abs(value[k]));
      if (!(scale > 0))
        throw std::runtime_error("zero Jacobian row");
      for (int k = row[i]; k < row[i + 1]; ++k)
        value[k] /= scale;
      rhs[i] /= scale;
    }
  }
};

class ILU0 {
  const SparseMatrix& A;
  std::vector<double> lu;

public:
  explicit ILU0(const SparseMatrix& matrix) : A(matrix), lu(matrix.value) {
    for (int i = 0; i < A.n; ++i) {
      for (int p = A.row[i]; p < A.diagonal[i]; ++p) {
        const int j = A.column[p];
        lu[p] /= lu[A.diagonal[j]];
        for (int q = A.diagonal[j] + 1; q < A.row[j + 1]; ++q) {
          auto begin = A.column.begin() + p + 1, end = A.column.begin() + A.row[i + 1];
          auto it = std::lower_bound(begin, end, A.column[q]);
          if (it != end && *it == A.column[q])
            lu[static_cast<size_t>(it - A.column.begin())] -= lu[p] * lu[q];
        }
      }
      if (!std::isfinite(lu[A.diagonal[i]]) || std::abs(lu[A.diagonal[i]]) < 1.e-14)
        throw std::runtime_error("ILU(0) pivot breakdown: use a coarser grid or change domain");
    }
  }
  std::vector<double> apply(std::vector<double> y) const {
    for (int i = 0; i < A.n; ++i)
      for (int p = A.row[i]; p < A.diagonal[i]; ++p)
        y[i] -= lu[p] * y[A.column[p]];
    for (int i = A.n - 1; i >= 0; --i) {
      for (int p = A.diagonal[i] + 1; p < A.row[i + 1]; ++p)
        y[i] -= lu[p] * y[A.column[p]];
      y[i] /= lu[A.diagonal[i]];
    }
    return y;
  }
};

inline double dot(const std::vector<double>& x, const std::vector<double>& y) {
  return std::inner_product(x.begin(), x.end(), y.begin(), 0.0);
}
inline double norm2(const std::vector<double>& x) {
  return std::sqrt(dot(x, x));
}

struct LinearResult {
  std::vector<double> x;
  int iterations = 0;
  double relative_residual = 0;
};

inline LinearResult gmres(const SparseMatrix& A, const std::vector<double>& rhs, double tolerance,
                          int max_iterations, int restart, int rank = 0, int size = 1) {
  const ILU0 ilu(A);
  LinearResult answer;
  answer.x.assign(A.n, 0.0);
  const double rhs_norm = norm2(rhs);
  if (rhs_norm == 0)
    return answer;
  restart = std::min(restart, A.n);
  auto residual = [&]() {
    auto r = A.multiply(answer.x, rank, size);
    for (int i = 0; i < A.n; ++i)
      r[i] = rhs[i] - r[i];
    return r;
  };
  while (answer.iterations < max_iterations) {
    auto r = residual();
    answer.relative_residual = norm2(r) / rhs_norm;
    if (answer.relative_residual <= tolerance)
      return answer;
    auto z = ilu.apply(r);
    const double beta = norm2(z);
    if (!(beta > 0) || !std::isfinite(beta))
      throw std::runtime_error("invalid preconditioned residual");
    std::vector<std::vector<double>> V(restart + 1, std::vector<double>(A.n, 0));
    std::vector<std::vector<double>> H(restart + 1, std::vector<double>(restart, 0));
    std::vector<double> cs(restart), sn(restart), g(restart + 1, 0);
    for (int i = 0; i < A.n; ++i)
      V[0][i] = z[i] / beta;
    g[0] = beta;
    int count = 0;
    for (int j = 0; j < restart && answer.iterations < max_iterations; ++j) {
      auto w = ilu.apply(A.multiply(V[j], rank, size));
      // Twice-modified Gram-Schmidt protects long restarts.
      for (int pass = 0; pass < 2; ++pass)
        for (int k = 0; k <= j; ++k) {
          const double h = dot(w, V[k]);
          H[k][j] += h;
          for (int i = 0; i < A.n; ++i)
            w[i] -= h * V[k][i];
        }
      H[j + 1][j] = norm2(w);
      const bool breakdown = H[j + 1][j] < 1.e-15;
      if (!breakdown)
        for (int i = 0; i < A.n; ++i)
          V[j + 1][i] = w[i] / H[j + 1][j];
      for (int k = 0; k < j; ++k) {
        const double h = cs[k] * H[k][j] + sn[k] * H[k + 1][j];
        H[k + 1][j] = -sn[k] * H[k][j] + cs[k] * H[k + 1][j];
        H[k][j] = h;
      }
      const double h = std::hypot(H[j][j], H[j + 1][j]);
      if (!(h > 0))
        throw std::runtime_error("GMRES Arnoldi breakdown");
      cs[j] = H[j][j] / h;
      sn[j] = H[j + 1][j] / h;
      H[j][j] = h;
      H[j + 1][j] = 0;
      g[j + 1] = -sn[j] * g[j];
      g[j] = cs[j] * g[j];
      count = j + 1;
      ++answer.iterations;
      if (breakdown || std::abs(g[j + 1]) < tolerance * beta)
        break;
    }
    std::vector<double> y(count);
    for (int j = count - 1; j >= 0; --j) {
      double b = g[j];
      for (int k = j + 1; k < count; ++k)
        b -= H[j][k] * y[k];
      y[j] = b / H[j][j];
    }
    for (int j = 0; j < count; ++j)
      for (int i = 0; i < A.n; ++i)
        answer.x[i] += V[j][i] * y[j];
  }
  answer.relative_residual = norm2(residual()) / rhs_norm;
  if (answer.relative_residual > tolerance) {
    std::ostringstream message;
    message << "GMRES failed after " << answer.iterations << " iterations; relative residual "
            << answer.relative_residual;
    throw std::runtime_error(message.str());
  }
  return answer;
}

// Local forward AD: nine spatial stencil nodes times three unknowns.
struct Dual {
  double value = 0;
  std::array<double, 27> derivative{};
  Dual() = default;
  Dual(double x) : value(x) {}
  static Dual variable(double x, int k) {
    Dual a(x);
    a.derivative[k] = 1;
    return a;
  }
};
inline Dual operator+(const Dual& a, const Dual& b) {
  Dual c(a.value + b.value);
  for (int k = 0; k < 27; ++k)
    c.derivative[k] = a.derivative[k] + b.derivative[k];
  return c;
}
inline Dual operator-(const Dual& a, const Dual& b) {
  Dual c(a.value - b.value);
  for (int k = 0; k < 27; ++k)
    c.derivative[k] = a.derivative[k] - b.derivative[k];
  return c;
}
inline Dual operator-(const Dual& a) {
  return Dual(0) - a;
}
inline Dual operator*(const Dual& a, const Dual& b) {
  Dual c(a.value * b.value);
  for (int k = 0; k < 27; ++k)
    c.derivative[k] = a.derivative[k] * b.value + a.value * b.derivative[k];
  return c;
}
inline Dual operator/(const Dual& a, const Dual& b) {
  Dual c(a.value / b.value);
  for (int k = 0; k < 27; ++k)
    c.derivative[k] = (a.derivative[k] - c.value * b.derivative[k]) / b.value;
  return c;
}
template <int N, class T> T power(T a) {
  T result(1);
  for (int k = 0; k < N; ++k)
    result = result * a;
  return result;
}

} // namespace bsid
