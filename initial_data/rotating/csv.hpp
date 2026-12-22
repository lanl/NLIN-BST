#pragma once
#include "validation.hpp"
namespace rbs {
inline void write_csv(const Grid& grid, const Fields& fields, const Diagnostics& d,
                      const std::string& path) {
  std::ofstream csv(path);
  csv.exceptions(std::ios::failbit | std::ios::badbit);
  csv << std::setprecision(17) << "i,j,k,r,theta,z";
  for (auto name : names)
    csv << ',' << name;
  csv << ",H,M_r,M_theta,M_phi,M_z,M_norm\n";
  for (size_t node = 0; node < grid.n; ++node) {
    auto [i, j, k] = grid.index(node);
    csv << i << ',' << j << ',' << k << ',' << grid.r[i] << ',' << grid.theta[j] << ','
        << grid.z[k];
    for (const auto& v : fields)
      csv << ',' << v[node];
    for (const auto& v : d.residual)
      csv << ',' << v[node];
    csv << '\n';
  }
  csv.close();
}
} // namespace rbs
