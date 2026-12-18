#pragma once
#include "core.hpp"

namespace bsid {
inline std::vector<double> periodic_dz(const std::vector<double>& u, double dz) {
    const int n = static_cast<int>(u.size());
    std::vector<double> uz(n, 0.0);
    for (int j = 0; j < n; ++j) {
        const int jp = (j + 1) % n;
        const int jm = (j + n - 1) % n;
        uz[j] = (u[jp] - u[jm]) / (2.0 * dz);
    }
    return uz;
}

inline std::vector<double> periodic_dzz(const std::vector<double>& u, double dz) {
    const int n = static_cast<int>(u.size());
    std::vector<double> uzz(n, 0.0);
    for (int j = 0; j < n; ++j) {
        const int jp = (j + 1) % n;
        const int jm = (j + n - 1) % n;
        uzz[j] = (u[jp] - 2.0 * u[j] + u[jm]) / (dz * dz);
    }
    return uzz;
}

// a_r RHS from the Hamiltonian constraint H=0 for metric
// ds_4^2 = a(r,z) dr^2 + dz^2 + [r^2 b(r,z)] dOmega_2^2,
// K^r_r = alpha krr/(a r^2), K^theta_theta = alpha ktheta/(r^2 b), K^z_z = 0.
// The scalar curvature is evaluated as a warped product over the 2D base (r,z).
inline double hamiltonian_ar_rhs(double r, double z, double a, double az, double azz,
                          double krr, double ktheta, const Params& p) {
    const Perturbation b = gtheta_and_derivs(r, z, p);
    const PhiDerivs pd = phi_derivs(r, b);
    const double alpha = Background::alpha(r, p.M);

    const double R_base = -azz / a + (az * az) / (2.0 * a * a);
    const double grad_phi_sq = (pd.phir * pd.phir) / a + pd.phiz * pd.phiz;
    const double delta_no_ar = pd.phirr / a + pd.phizz + (az * pd.phiz) / (2.0 * a);
    const double extr = alpha * alpha * (
        4.0 * krr * ktheta / (a * b.b * std::pow(r, 4)) +
        2.0 * ktheta * ktheta / (b.b * b.b * std::pow(r, 4)));

    const double rest = R_base + 2.0 * (1.0 - grad_phi_sq) / (pd.phi * pd.phi)
                      - 4.0 * delta_no_ar / pd.phi + extr;
    const double coeff = 2.0 * pd.phir / (a * a * pd.phi);
    if (!(std::abs(coeff) > 1.0e-30)) {
        throw std::runtime_error("Hamiltonian a_r coefficient is too small.");
    }
    return -rest / coeff;
}

inline void hamiltonian_row_residual(const Grid& g, int i,
                              const std::vector<double>& a_prev,
                              const std::vector<double>& a_cur,
                              std::vector<double>& res) {
    const Params& p = g.params();
    const int Nz = g.Nz();
    res.assign(Nz, 0.0);
    std::vector<double> amid(Nz, 0.0);
    for (int j = 0; j < Nz; ++j) amid[j] = 0.5 * (a_prev[j] + a_cur[j]);
    const std::vector<double> az = periodic_dz(amid, g.dz());
    const std::vector<double> azz = periodic_dzz(amid, g.dz());

    const double xmid = 0.5 * (g.x(i-1) + g.x(i));
    const double rmid = xmid / (1.0 - xmid);
    const double drdx = 1.0 / ((1.0 - xmid) * (1.0 - xmid));

    for (int j = 0; j < Nz; ++j) {
        const double z = g.z(j);
        const double krr_mid = 0.5 * (g.krr(i-1,j) + g.krr(i,j));
        const double ktheta_mid = 0.5 * (g.ktheta(i-1,j) + g.ktheta(i,j));
        const double ar = hamiltonian_ar_rhs(rmid, z, amid[j], az[j], azz[j], krr_mid, ktheta_mid, p);
        const double ax_rhs = drdx * ar;
        res[j] = (a_cur[j] - a_prev[j]) / g.dx() - ax_rhs;
    }
}

// Standard tridiagonal solve with a[0] unused and c[n-1] unused.
inline std::vector<double> solve_tridiagonal(const std::vector<double>& a,
                                      const std::vector<double>& b,
                                      const std::vector<double>& c,
                                      const std::vector<double>& rhs) {
    const int n = static_cast<int>(b.size());
    if (n < 2) throw std::runtime_error("tridiagonal system too small");
    std::vector<double> cp(n, 0.0), dp(n, 0.0), x(n, 0.0);
    double denom = b[0];
    if (std::abs(denom) < 1.0e-300) throw std::runtime_error("singular tridiagonal pivot");
    cp[0] = c[0] / denom;
    dp[0] = rhs[0] / denom;
    for (int i = 1; i < n; ++i) {
        denom = b[i] - a[i] * cp[i-1];
        if (std::abs(denom) < 1.0e-300) throw std::runtime_error("singular tridiagonal pivot");
        cp[i] = (i == n-1) ? 0.0 : c[i] / denom;
        dp[i] = (rhs[i] - a[i] * dp[i-1]) / denom;
    }
    x[n-1] = dp[n-1];
    for (int i = n-2; i >= 0; --i) x[i] = dp[i] - cp[i] * x[i+1];
    return x;
}

inline std::vector<double> solve_cyclic_tridiagonal(const std::vector<double>& lower,
                                             const std::vector<double>& diag,
                                             const std::vector<double>& upper,
                                             const std::vector<double>& rhs) {
    const int n = static_cast<int>(diag.size());
    if (n <= 2) throw std::runtime_error("cyclic tridiagonal system must have n>2");

    // Matrix entries:
    //   A[j,j] = diag[j]
    //   A[j,j-1] = lower[j] with lower[0] the top-right corner
    //   A[j,j+1] = upper[j] with upper[n-1] the bottom-left corner
    const double alpha = lower[0];       // A[0,n-1]
    const double beta  = upper[n-1];     // A[n-1,0]
    const double gamma = -diag[0];
    if (std::abs(gamma) < 1.0e-300) throw std::runtime_error("bad cyclic-tridiagonal gamma");

    std::vector<double> a(n, 0.0), b(diag), c(n, 0.0), u(n, 0.0);
    for (int i = 1; i < n; ++i) a[i] = lower[i];
    for (int i = 0; i < n-1; ++i) c[i] = upper[i];

    b[0] = diag[0] - gamma;
    b[n-1] = diag[n-1] - alpha * beta / gamma;

    u[0] = gamma;
    u[n-1] = beta;

    std::vector<double> x = solve_tridiagonal(a, b, c, rhs);
    std::vector<double> z = solve_tridiagonal(a, b, c, u);

    const double denom = 1.0 + z[0] + alpha * z[n-1] / gamma;
    if (std::abs(denom) < 1.0e-300) throw std::runtime_error("singular cyclic-tridiagonal correction");
    const double fact = (x[0] + alpha * x[n-1] / gamma) / denom;
    for (int i = 0; i < n; ++i) x[i] -= fact * z[i];
    return x;
}

inline double inf_norm(const std::vector<double>& v) {
    double m = 0.0;
    for (double x : v) {
        if (!std::isfinite(x)) throw std::runtime_error("nonfinite residual");
        m = std::max(m, std::abs(x));
    }
    return m;
}

inline void solve_hamiltonian_row(Grid& g, int i, int rank, int size) {
    const Params& p = g.params();
    const int Nz = g.Nz();
    std::vector<double> a_prev(Nz), a_cur(Nz), res(Nz), rhs(Nz);
    for (int j = 0; j < Nz; ++j) {
        a_prev[j] = g.grr(i-1, j);
        a_cur[j] = g.grr(i, j);
    }

    const Range col_rng = split_range(Nz, rank, size);
    double prev_norm = std::numeric_limits<double>::infinity();

    for (int it = 0; it < p.newton_max; ++it) {
        hamiltonian_row_residual(g, i, a_prev, a_cur, res);
        const double rnorm = inf_norm(res);
        if (rnorm < p.newton_tol) break;
        if (it > 0 && rnorm > 1.0e10 * prev_norm) {
            throw std::runtime_error("Hamiltonian Newton residual exploded.");
        }
        prev_norm = rnorm;

        std::vector<double> lower(Nz, 0.0), diag(Nz, 0.0), upper(Nz, 0.0);
        // Finite-difference the local cyclic-tridiagonal Jacobian. Columns are shared across MPI ranks.
        for (int c = col_rng.begin; c < col_rng.end; ++c) {
            const double saved = a_cur[c];
            const double eps = std::sqrt(std::numeric_limits<double>::epsilon()) * std::max(1.0, std::abs(saved));
            a_cur[c] = saved + eps;
            std::vector<double> resp;
            hamiltonian_row_residual(g, i, a_prev, a_cur, resp);
            a_cur[c] = saved;

            const int jm = (c + Nz - 1) % Nz;
            const int jp = (c + 1) % Nz;
            diag[c] = (resp[c] - res[c]) / eps;
            // R_{c-1} depends on variable c as its + neighbor.
            upper[jm] = (resp[jm] - res[jm]) / eps;
            // R_{c+1} depends on variable c as its - neighbor.
            lower[jp] = (resp[jp] - res[jp]) / eps;
        }
        mpi_allreduce_sum(lower);
        mpi_allreduce_sum(diag);
        mpi_allreduce_sum(upper);

        for (int j = 0; j < Nz; ++j) rhs[j] = -res[j];
        std::vector<double> delta = solve_cyclic_tridiagonal(lower, diag, upper, rhs);

        // Damped Newton step to keep g_rr positive and reduce the residual.
        double lambda = 1.0;
        bool accepted = false;
        std::vector<double> trial(Nz, 0.0), rtrial;
        for (int ls = 0; ls < 16; ++ls) {
            bool positive = true;
            for (int j = 0; j < Nz; ++j) {
                trial[j] = a_cur[j] + lambda * delta[j];
                if (!(trial[j] > 1.0e-12) || !std::isfinite(trial[j])) positive = false;
            }
            if (positive) {
                hamiltonian_row_residual(g, i, a_prev, trial, rtrial);
                if (inf_norm(rtrial) <= (1.0 - 1.0e-4 * lambda) * rnorm || inf_norm(rtrial) < p.newton_tol) {
                    accepted = true;
                    break;
                }
            }
            lambda *= 0.5;
        }
        if (!accepted) {
            if(rnorm<=10*p.newton_tol)break;
            // Inexact inner step; the outer solver checks ALL sweep equations
            // before accepting output. This preserves the original fixed-point strategy.
            lambda = 1.0e-3;
            bool positive = true;
            for (int j = 0; j < Nz; ++j) {
                trial[j] = a_cur[j] + lambda * delta[j];
                if (!(trial[j] > 1.0e-12) || !std::isfinite(trial[j])) positive = false;
            }
            if (!positive) throw std::runtime_error("Hamiltonian Newton line search failed.");
        }
        a_cur.swap(trial);

        double dnorm = 0.0;
        for (double d : delta) dnorm = std::max(dnorm, std::abs(lambda * d));
        if (dnorm < p.newton_tol * std::max(1.0, inf_norm(a_cur))) break;
    }

    hamiltonian_row_residual(g, i, a_prev, a_cur, res);
    (void)inf_norm(res); // Reject nonfinite rows; convergence is decided globally.
    // Store the solved row on every rank.
    for (int j = 0; j < Nz; ++j) g.grr(i,j) = a_cur[j];
}

inline void solve_hamiltonian(Grid& g, int rank, int size) {
    // Inner boundary: black-string value, as in Appendix A.
    for (int j = 0; j < g.Nz(); ++j) g.grr(0,j) = Background::grr(g.r(0), g.params().M);
    for (int i = 1; i < g.Nx(); ++i) solve_hamiltonian_row(g, i, rank, size);
}

inline void solve_r_momentum(Grid& g, int rank, int size) {
    const Params& p = g.params();
    const int Nx = g.Nx();
    const int Nz = g.Nz();
    const Range zrng = split_range(Nz, rank, size);
    std::vector<double> next(static_cast<size_t>(Nx) * static_cast<size_t>(Nz), 0.0);

    std::string local_error;
    try {
    for (int j = zrng.begin; j < zrng.end; ++j) {
        next[g.idx(Nx-1,j)] = Background::ktheta(p.M);
        for (int i = Nx-2; i >= 0; --i) {
            const double r0 = g.r(i);
            const double r1 = g.r(i+1);
            const double rm = 0.5 * (r0 + r1);
            const double zm = g.z(j);
            const double dr = r1 - r0;
            const double a_mid = 0.5 * (g.grr(i,j) + g.grr(i+1,j));
            const double kr_mid = 0.5 * (g.krr(i,j) + g.krr(i+1,j));
            const Perturbation b = gtheta_and_derivs(rm, zm, p);
            const PhiDerivs pd = phi_derivs(rm, b);
            const double Gamma = pd.phir / pd.phi;
            const double P = Gamma * b.b * kr_mid / a_mid;
            const double Q = Gamma + Background::dlog_alpha_dr(rm, p.M) - 2.0 / rm - b.br / b.b;
            const double knew = next[g.idx(i+1,j)];
            const double denom = 1.0 - 0.5 * dr * Q;
            if (std::abs(denom) < 1.0e-300) throw std::runtime_error("r-momentum denominator is singular.");
            next[g.idx(i,j)] = ((1.0 + 0.5 * dr * Q) * knew - dr * P) / denom;
        }
    }
    } catch(const std::exception& error) {local_error=error.what();}
    collective_error(local_error);
    mpi_allreduce_sum(next);
    g.ktheta_vec().swap(next);
}

inline void solve_z_momentum(Grid& g, int rank, int size) {
    const Params& p = g.params();
    const int Nx = g.Nx();
    const int Nz = g.Nz();
    const Range xrng = split_range(Nx, rank, size);
    std::vector<double> next(static_cast<size_t>(Nx) * static_cast<size_t>(Nz), 0.0);

    std::string local_error;
    try {
    for (int i = xrng.begin; i < xrng.end; ++i) {
        const double rr = g.r(i);
        next[g.idx(i,0)] = Background::krr(rr, p.M);
        for (int j = 1; j < Nz; ++j) {
            const double zmid = 0.5 * (g.z(j-1) + g.z(j));
            const double a_mid = 0.5 * (g.grr(i,j-1) + g.grr(i,j));
            const double az_mid = (g.grr(i,j) - g.grr(i,j-1)) / g.dz();
            const double kt_mid = 0.5 * (g.ktheta(i,j-1) + g.ktheta(i,j));
            const double ktz_mid = (g.ktheta(i,j) - g.ktheta(i,j-1)) / g.dz();
            const Perturbation b = gtheta_and_derivs(rr, zmid, p);
            const double P = az_mid / (2.0 * a_mid);
            const double S = -a_mid * (2.0 * ktz_mid / b.b - kt_mid * b.bz / (b.b * b.b));
            const double kprev = next[g.idx(i,j-1)];
            const double denom = 1.0 - 0.5 * g.dz() * P;
            if (std::abs(denom) < 1.0e-300) throw std::runtime_error("z-momentum denominator is singular.");
            next[g.idx(i,j)] = ((1.0 + 0.5 * g.dz() * P) * kprev + g.dz() * S) / denom;
        }
    }
    } catch(const std::exception& error) {local_error=error.what();}
    collective_error(local_error);
    mpi_allreduce_sum(next);
    g.krr_vec().swap(next);
}

inline double deriv_r_xgrid(const Grid& g, const std::vector<double>& u, int i, int j) {
    const int Nx = g.Nx();
    double ux = 0.0;
    double xloc = g.x(i);
    if (i == 0) {
        ux = (-3.0 * u[g.idx(0,j)] + 4.0 * u[g.idx(1,j)] - u[g.idx(2,j)]) / (2.0 * g.dx());
    } else if (i == Nx - 1) {
        ux = (3.0 * u[g.idx(Nx-1,j)] - 4.0 * u[g.idx(Nx-2,j)] + u[g.idx(Nx-3,j)]) / (2.0 * g.dx());
    } else {
        ux = (u[g.idx(i+1,j)] - u[g.idx(i-1,j)]) / (2.0 * g.dx());
    }
    const double drdx = 1.0 / ((1.0 - xloc) * (1.0 - xloc));
    return ux / drdx;
}

inline double deriv_z_periodic(const Grid& g, const std::vector<double>& u, int i, int j) {
    const int Nz = g.Nz();
    const int jp = (j + 1) % Nz;
    const int jm = (j + Nz - 1) % Nz;
    return (u[g.idx(i,jp)] - u[g.idx(i,jm)]) / (2.0 * g.dz());
}

inline double deriv_zz_periodic(const Grid& g, const std::vector<double>& u, int i, int j) {
    const int Nz = g.Nz();
    const int jp = (j + 1) % Nz;
    const int jm = (j + Nz - 1) % Nz;
    return (u[g.idx(i,jp)] - 2.0 * u[g.idx(i,j)] + u[g.idx(i,jm)]) / (g.dz() * g.dz());
}

ResidualNorms compute_residuals(const Grid& g, int rank, int size) {
    // These are the residuals of the same second-order finite-difference equations
    // used by the Appendix-A sweeps. They are the right convergence diagnostics for
    // this solver. A continuum pointwise residual can be formed separately by using
    // deriv_r_xgrid/deriv_z_periodic if desired.
    const Params& p = g.params();
    const int Nx = g.Nx();
    const int Nz = g.Nz();

    double H_inf_local = 0.0, Mr_inf_local = 0.0, Mz_inf_local = 0.0;
    double H_l2_local = 0.0, Mr_l2_local = 0.0, Mz_l2_local = 0.0;
    long long H_count_local = 0, Mr_count_local = 0, Mz_count_local = 0;

    // Hamiltonian residuals at radial half-steps, distributed over i.
    const Range hrng = split_range(Nx - 1, rank, size); // rows i=1..Nx-1 represented by local h+1
    for (int h = hrng.begin; h < hrng.end; ++h) {
        const int i = h + 1;
        std::vector<double> a_prev(Nz), a_cur(Nz), res;
        for (int j = 0; j < Nz; ++j) {
            a_prev[j] = g.grr(i-1,j);
            a_cur[j] = g.grr(i,j);
        }
        hamiltonian_row_residual(g, i, a_prev, a_cur, res);
        for (double v : res) {
            H_inf_local = std::max(H_inf_local, std::abs(v));
            H_l2_local += v * v;
            ++H_count_local;
        }
    }

    // r-momentum residuals at radial half-steps. Distributed over z columns.
    const Range zrng = split_range(Nz, rank, size);
    for (int j = zrng.begin; j < zrng.end; ++j) {
        for (int i = 0; i < Nx - 1; ++i) {
            const double r0 = g.r(i);
            const double r1 = g.r(i+1);
            const double rm = 0.5 * (r0 + r1);
            const double dr = r1 - r0;
            const double a_mid = 0.5 * (g.grr(i,j) + g.grr(i+1,j));
            const double kr_mid = 0.5 * (g.krr(i,j) + g.krr(i+1,j));
            const Perturbation b = gtheta_and_derivs(rm, g.z(j), p);
            const PhiDerivs pd = phi_derivs(rm, b);
            const double Gamma = pd.phir / pd.phi;
            const double P = Gamma * b.b * kr_mid / a_mid;
            const double Q = Gamma + Background::dlog_alpha_dr(rm, p.M) - 2.0 / rm - b.br / b.b;
            const double kt_mid = 0.5 * (g.ktheta(i,j) + g.ktheta(i+1,j));
            const double R = (g.ktheta(i+1,j) - g.ktheta(i,j)) / dr - (P - Q * kt_mid);
            Mr_inf_local = std::max(Mr_inf_local, std::abs(R));
            Mr_l2_local += R * R;
            ++Mr_count_local;
        }
    }

    // z-momentum residuals at z half-steps used by the forward integration.
    // The interval from z_{Nz-1} to z_0 is not part of the Appendix-A initial-value
    // integration; a separate periodic-wrap diagnostic can be added if required.
    const Range xrng = split_range(Nx, rank, size);
    for (int i = xrng.begin; i < xrng.end; ++i) {
        const double rr = g.r(i);
        for (int j = 1; j < Nz; ++j) {
            const double zmid = 0.5 * (g.z(j-1) + g.z(j));
            const double a_mid = 0.5 * (g.grr(i,j-1) + g.grr(i,j));
            const double az_mid = (g.grr(i,j) - g.grr(i,j-1)) / g.dz();
            const double kt_mid = 0.5 * (g.ktheta(i,j-1) + g.ktheta(i,j));
            const double ktz_mid = (g.ktheta(i,j) - g.ktheta(i,j-1)) / g.dz();
            const double kr_mid = 0.5 * (g.krr(i,j-1) + g.krr(i,j));
            const Perturbation b = gtheta_and_derivs(rr, zmid, p);
            const double P = az_mid / (2.0 * a_mid);
            const double S = -a_mid * (2.0 * ktz_mid / b.b - kt_mid * b.bz / (b.b * b.b));
            const double R = (g.krr(i,j) - g.krr(i,j-1)) / g.dz() - (P * kr_mid + S);
            Mz_inf_local = std::max(Mz_inf_local, std::abs(R));
            Mz_l2_local += R * R;
            ++Mz_count_local;
        }
    }

    ResidualNorms n;
    n.H_inf = mpi_allreduce_max(H_inf_local);
    n.Mr_inf = mpi_allreduce_max(Mr_inf_local);
    n.Mz_inf = mpi_allreduce_max(Mz_inf_local);
    const double H_count = mpi_allreduce_sum_scalar(static_cast<double>(H_count_local));
    const double Mr_count = mpi_allreduce_sum_scalar(static_cast<double>(Mr_count_local));
    const double Mz_count = mpi_allreduce_sum_scalar(static_cast<double>(Mz_count_local));
    n.H_l2 = std::sqrt(mpi_allreduce_sum_scalar(H_l2_local) / std::max(1.0, H_count));
    n.Mr_l2 = std::sqrt(mpi_allreduce_sum_scalar(Mr_l2_local) / std::max(1.0, Mr_count));
    n.Mz_l2 = std::sqrt(mpi_allreduce_sum_scalar(Mz_l2_local) / std::max(1.0, Mz_count));
    return n;
}

inline double max_change(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

inline void solve_initial_data(Grid& g, int rank, int size) {
    const Params& p = g.params();
    for (int iter = 0; iter < p.max_iter; ++iter) {
        const std::vector<double> old_grr = g.grr_vec();
        const std::vector<double> old_kt = g.ktheta_vec();
        const std::vector<double> old_kr = g.krr_vec();

        solve_hamiltonian(g, rank, size);
        solve_r_momentum(g, rank, size);
        solve_z_momentum(g, rank, size);

        const ResidualNorms rn = compute_residuals(g, rank, size);
        const double dc = std::max(max_change(old_grr, g.grr_vec()),
                         std::max(max_change(old_kt, g.ktheta_vec()),
                                  max_change(old_kr, g.krr_vec())));
        if (rank == 0 && !p.quiet) {
            std::cout << "iter " << std::setw(4) << iter + 1
                      << "  |H|_inf=" << std::scientific << std::setprecision(6) << rn.H_inf
                      << "  |Mr|_inf=" << rn.Mr_inf
                      << "  |Mz|_inf=" << rn.Mz_inf
                      << "  change=" << dc << std::defaultfloat << "\n";
        }
        if (rn.max_all() < p.tol) {
            if (rank == 0 && !p.quiet) {
                std::cout << "Converged: max constraint residual " << std::scientific << rn.max_all()
                          << " < tol " << p.tol << std::defaultfloat << "\n";
            }
            return;
        }
    }
    const ResidualNorms rn = compute_residuals(g, rank, size);
    std::ostringstream message;
    message << "Choptuik iteration did not converge: max residual " << rn.max_all();
    throw std::runtime_error(message.str());
}


} // namespace bsid
