#include "solver.hpp"
#include "nonlinearity.hpp"
#include "operators.hpp"
#include "boundary.hpp"
#include "sponge.hpp"
#include "utils.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <cstdint>

Solver::Solver(const Params& p, const Grid& grid, const Decomp& decomp)
    : p_(p),
      grid_(grid),
      decomp_(decomp),
      diagnostics_(p, grid, decomp),
      energy_balance_(p, grid, decomp),
      k1_(decomp.local_nx, p.nth, p.nz, p.nghost),
      k2_(decomp.local_nx, p.nth, p.nz, p.nghost),
      k3_(decomp.local_nx, p.nth, p.nz, p.nghost),
      k4_(decomp.local_nx, p.nth, p.nz, p.nghost),
      tmp_(decomp.local_nx, p.nth, p.nz, p.nghost) {
    if (p_.radial_bc_name == "sommerfeld4" && decomp_.local_nx < 6)
        throw std::runtime_error("sommerfeld4 requires at least six radial cells per MPI rank; reduce MPI ranks");
    need_cubic_ = (p_.mu != 0.0);
    need_derivative_source_ = (p_.lambda != 0.0 && p_.q_kind != QKind::None);
    need_phix_source_ = need_derivative_source_ &&
        (p_.q_kind == QKind::Metric || p_.q_kind == QKind::Spatial || p_.q_kind == QKind::NullX);
    need_theta_z_source_ = need_derivative_source_ &&
        (p_.q_kind == QKind::Metric || p_.q_kind == QKind::Spatial);
    precompute_local_coefficients();
}

void Solver::precompute_local_coefficients() {
    const int n = decomp_.local_nx;
    f_loc_.assign(n, 0.0);
    r_loc_.assign(n, 0.0);
    f_over_r2_loc_.assign(n, 0.0);
    sigma_loc_.assign(n, 0.0);
    lx_cm2_.assign(n, 0.0);
    lx_cm1_.assign(n, 0.0);
    lx_c0_.assign(n, 0.0);
    lx_cp1_.assign(n, 0.0);
    lx_cp2_.assign(n, 0.0);
    control_x_weight_loc_.assign(n, 0.0);

    theta_energy_weight_.assign(p_.nth, 0.0);
    for (int j = 0; j < p_.nth; ++j) {
        theta_energy_weight_[j] =
            2.0 * PI_CONST * std::sin(grid_.theta[j]) * grid_.dtheta;
        if (j == 0 || j == p_.nth - 1) theta_energy_weight_[j] *= 0.5;
    }

    inner_probe_i_ = energy_balance_.inner_probe_i();
    outer_probe_i_ = energy_balance_.outer_probe_i();

    const double inv12dx = grid_.inv_dx / 12.0;
    const double inv12dx2 = grid_.inv_dx2 / 12.0;
    for (int il = 0; il < n; ++il) {
        const int gi = decomp_.i_start + il;
        const double r = grid_.r[gi];
        const double f = grid_.f[gi];
        const double a = 2.0 * f / r;

        r_loc_[il] = r;
        f_loc_[il] = f;
        f_over_r2_loc_[il] = f / (r * r);
        sigma_loc_[il] = sponge_sigma(grid_.x[gi]);
        lx_cm2_[il] = -inv12dx2 + a * inv12dx;
        lx_cm1_[il] = 16.0 * inv12dx2 - 8.0 * a * inv12dx;
        lx_c0_[il] = -30.0 * inv12dx2;
        lx_cp1_[il] = 16.0 * inv12dx2 + 8.0 * a * inv12dx;
        lx_cp2_[il] = -inv12dx2 - a * inv12dx;

        if (gi >= inner_probe_i_ && gi <= outer_probe_i_) {
            double wx = grid_.dx;
            if (gi == inner_probe_i_ || gi == outer_probe_i_) wx *= 0.5;
            control_x_weight_loc_[il] = wx;
        }
    }
}

double Solver::sponge_sigma(double x) const {
    return sponge_sigma_value(p_, x);
}

void Solver::rhs(State& y, State& dy) {
    exchange_state_ghosts(y, decomp_);
    const int ng = y.Q.ng;

    double local_inner_flux = 0.0;
    double local_outer_flux = 0.0;
    double local_sponge_loss = 0.0;
    double local_bulk_power = 0.0;

#ifdef NLIN_WAVE_USE_OPENMP
#pragma omp parallel for collapse(2) schedule(static) \
    reduction(+:local_inner_flux,local_outer_flux,local_sponge_loss,local_bulk_power)
#endif
    for (int il = 0; il < decomp_.local_nx; ++il) {
        for (int j = 0; j < p_.nth; ++j) {
            const int ii = il + ng;
            const int gi = decomp_.i_start + il;
            const double r = r_loc_[il];
            const double f = f_loc_[il];
            const double f_over_r2 = f_over_r2_loc_[il];
            const double sig = sigma_loc_[il];
            const double cm2 = lx_cm2_[il];
            const double cm1 = lx_cm1_[il];
            const double c0 = lx_c0_[il];
            const double cp1 = lx_cp1_[il];
            const double cp2 = lx_cp2_[il];
            const bool in_control_volume = control_x_weight_loc_[il] > 0.0;
            const bool on_flux_probe =
                (gi == inner_probe_i_ || gi == outer_probe_i_);
            const double surface_weight =
                theta_energy_weight_[j] * grid_.dz;

            for (int k = 0; k < p_.nz; ++k) {
                const double phi = y.Q(ii, j, k);
                const double P = y.P(ii, j, k);

                const auto radial = boundary::radial_rhs(p_,grid_,y,ii,gi,j,k,
                    cm2,cm1,c0,cp1,cp2);
                const double Lx = radial.Lx;
                const double Ltheta = f_over_r2 * theta_laplacian_axisym(y.Q, ii, j, k, grid_);
                const double Lz = f * dz2_4(y.Q, ii, j, k, grid_.inv_dz2);

                DerivPoint dp;
                dp.phi = phi;
                dp.P = P;
                dp.r = r;
                dp.f = f;

                double phix_for_balance = 0.0;
                const bool need_phix_here =
                    need_phix_source_ || (p_.energy_balance && on_flux_probe);
                if (need_phix_here) {
                    phix_for_balance =
                        dx1_4(y.Q, ii, j, k, grid_.inv_dx);
                    dp.phix = phix_for_balance;
                }
                if (need_theta_z_source_) {
                    dp.phith =
                        dtheta1_mixed(y.Q, ii, j, k, grid_.inv_dtheta);
                    dp.phiz = dz1_4(y.Q, ii, j, k, grid_.inv_dz);
                }

                double N = 0.0;
                if (need_cubic_ || need_derivative_source_) {
                    N = nonlinear_source_N(p_, dp);
                }

                double rhs_Q = P;
                double rhs_P = radial.override_P ? radial.boundary_P_t
                    : (Lx + Ltheta + Lz - f * N - sig * P);
                if (p_.ko_eps > 0.0) {
                    const double koQ = ((gi >= 3 && gi < p_.nx-3)
                                         ? ko6_x(y.Q, ii, j, k, grid_.inv_dx) : 0.0)
                                     + ko6_z(y.Q, ii, j, k, grid_.inv_dz)
                                     + ko6_theta(y.Q, ii, j, k, grid_.inv_dtheta);
                    const double koP = ((gi >= 3 && gi < p_.nx-3)
                                         ? ko6_x(y.P, ii, j, k, grid_.inv_dx) : 0.0)
                                     + ko6_z(y.P, ii, j, k, grid_.inv_dz)
                                     + ko6_theta(y.P, ii, j, k, grid_.inv_dtheta);
                    rhs_Q += p_.ko_eps * koQ;
                    rhs_P += p_.ko_eps * koP;
                }
                dy.Q(ii, j, k) = rhs_Q;
                dy.P(ii, j, k) = rhs_P;

                if (p_.energy_balance) {
                    if (gi == inner_probe_i_) {
                        local_inner_flux +=
                            surface_weight * r * r * P * phix_for_balance;
                    }
                    if (gi == outer_probe_i_) {
                        local_outer_flux -=
                            surface_weight * r * r * P * phix_for_balance;
                    }

                    if (in_control_volume) {
                        const double volume_weight =
                            control_x_weight_loc_[il] * surface_weight;
                        local_sponge_loss +=
                            volume_weight * sig * r * r * P * P;

                        if (p_.lambda != 0.0 || p_.alpha2_phi_box != 0.0) {
                            // If a derivative source is active, all derivatives
                            // required by nonlinear_source_N were already set.
                            // For alpha2 with a cubic-only numerator, no extra
                            // spatial derivatives are needed.
                            const double cubic = p_.mu * phi * phi * phi;
                            local_bulk_power += volume_weight
                                * (-f * r * r * P * (N - cubic));
                        }
                    }
                }
            }
        }
    }

    last_energy_rates_.inner_flux_out = local_inner_flux;
    last_energy_rates_.outer_flux_out = local_outer_flux;
    last_energy_rates_.inner_flux_positive = std::max(local_inner_flux, 0.0);
    last_energy_rates_.outer_flux_positive = std::max(local_outer_flux, 0.0);
    last_energy_rates_.sponge_loss = local_sponge_loss;
    last_energy_rates_.bulk_power = local_bulk_power;
}

void Solver::rk4_step(State& y, double dt) {
    rhs(y, k1_);
    const EnergyRateLocal e1 = last_energy_rates_;

    tmp_.combine_physical(1.0, y, 0.5 * dt, k1_);
    rhs(tmp_, k2_);
    const EnergyRateLocal e2 = last_energy_rates_;

    tmp_.combine_physical(1.0, y, 0.5 * dt, k2_);
    rhs(tmp_, k3_);
    const EnergyRateLocal e3 = last_energy_rates_;

    tmp_.combine_physical(1.0, y, dt, k3_);
    rhs(tmp_, k4_);
    const EnergyRateLocal e4 = last_energy_rates_;

    fused_rk4_update_physical(y, k1_, k2_, k3_, k4_, dt);
    energy_balance_.accumulate_rk4_local(dt, e1, e2, e3, e4);
}

void Solver::run(State& state) {
    std::int64_t step = 0;
    std::int64_t diag_count = 0;
    double t = 0.0;
    double last_diag_t = 0.0;

    if (!p_.restart_from.empty()) {
        // All ranks participate in MPI-IO. Physical cells overwrite the
        // initial state; ghosts are regenerated after loading.
        const CheckpointInfo ci = read_checkpoint(p_.restart_from, p_, decomp_, state);
        step = ci.step;
        diag_count = ci.diag_count;
        t = ci.time;
        last_diag_t = ci.last_diag_time;
        if (p_.energy_balance) {
            EnergyRateLocal cumulative{};
            // The energy ledger uses an MPI_SUM reduction of local integrals.
            // To support a changed MPI rank count, restore the *global* rates
            // on rank 0 only and zero them on all remaining ranks.
            if (decomp_.rank == 0) {
                cumulative.inner_flux_out = ci.cumulative[0];
                cumulative.outer_flux_out = ci.cumulative[1];
                cumulative.inner_flux_positive = ci.cumulative[2];
                cumulative.outer_flux_positive = ci.cumulative[3];
                cumulative.sponge_loss = ci.cumulative[4];
                cumulative.bulk_power = ci.cumulative[5];
            }
            energy_balance_.restore_checkpoint_ledger(cumulative, ci.initial_control_energy);
        }
        if (decomp_.rank == 0 && p_.verbose)
            std::cout << "Restarted at step=" << step << " t=" << t
                      << " from " << p_.restart_from << std::endl;
    }

    // A fresh output directory per segment prevents overwriting older CSVs.
    exchange_state_ghosts(state, decomp_);
    diagnostics_.write(static_cast<int>(step), t, state, 0.0);
    energy_balance_.write(static_cast<int>(step), t, state);
    diagnostics_.write_fields(static_cast<int>(step), t, state);

    const std::string checkpoint_path = p_.checkpoint_file.empty() ?
        p_.outdir + "/checkpoint_latest.bin" : p_.checkpoint_file;

    const auto save_checkpoint = [&]() {
        CheckpointInfo ci{};
        ci.step = step;
        ci.diag_count = diag_count;
        ci.time = t;
        ci.last_diag_time = last_diag_t;
        ci.has_energy_ledger = p_.energy_balance;
        if (p_.energy_balance) {
            const auto r = energy_balance_.checkpoint_local_cumulative();
            const double local[6] = {r.inner_flux_out, r.outer_flux_out,
                r.inner_flux_positive, r.outer_flux_positive,
                r.sponge_loss, r.bulk_power};
            MPI_Allreduce(local, ci.cumulative, 6, MPI_DOUBLE, MPI_SUM, decomp_.comm);
            ci.initial_control_energy = energy_balance_.checkpoint_initial_energy();
            // The initial energy should be the same on all ranks, but broadcast
            // makes the checkpoint header deterministic.
            MPI_Bcast(&ci.initial_control_energy, 1, MPI_DOUBLE, 0, decomp_.comm);
        }
        write_checkpoint(checkpoint_path, p_, decomp_, state, ci);
        if (decomp_.rank == 0 && p_.verbose)
            std::cout << "Committed checkpoint: " << checkpoint_path
                      << " step=" << step << " time=" << t << std::endl;
    };

    const double tol = 64.0 * std::numeric_limits<double>::epsilon() *
                       std::max(1.0, std::abs(p_.t_final));
    bool last_step_saved = false;
    while (t < p_.t_final - tol) {
        const double dt = std::min(p_.dt, p_.t_final - t);
        if (dt <= 0.0) break;
        rk4_step(state, dt);
        t += dt;
        ++step;
        last_step_saved = false;

        const bool final_step = t >= p_.t_final - tol;
        // Slurm writes stop.request in the current segment directory. Rank 0
        // polls every 25 *completed* steps, then broadcasts the decision.
        int stop_requested = 0;
        if (step % 25 == 0 || final_step) {
            if (decomp_.rank == 0) {
                std::ifstream f(p_.outdir + "/stop.request");
                stop_requested = f.good() ? 1 : 0;
            }
        }
        MPI_Bcast(&stop_requested, 1, MPI_INT, 0, decomp_.comm);

        const bool need_output = (step % p_.output_every == 0) ||
                                  final_step || stop_requested;
        if (p_.abort_max_abs > 0.0 && (need_output || step % 25 == 0)) {
            double local_max = 0.0;
            int local_bad = 0;
            int local_location[3] = {-1,-1,-1};
            const int ng = state.Q.ng;
            for (int il = 0; il < decomp_.local_nx; ++il)
              for (int j = 0; j < p_.nth; ++j)
                for (int k = 0; k < p_.nz; ++k) {
                    const double q = state.Q(il + ng, j, k);
                    const double v = state.P(il + ng, j, k);
                    if (!std::isfinite(q) || !std::isfinite(v)) {
                        local_bad = 1;
                        local_location[0] = decomp_.i_start + il;
                        local_location[1] = j;
                        local_location[2] = k;
                    } else if (std::max(std::abs(q), std::abs(v)) > local_max) {
                        local_max = std::max(std::abs(q), std::abs(v));
                        local_location[0] = decomp_.i_start + il;
                        local_location[1] = j;
                        local_location[2] = k;
                    }
                }
            struct { double value; int rank; } mine{local_max, decomp_.rank}, maximum{};
            int global_bad = 0;
            MPI_Allreduce(&mine, &maximum, 1, MPI_DOUBLE_INT, MPI_MAXLOC, decomp_.comm);
            MPI_Allreduce(&local_bad, &global_bad, 1, MPI_INT, MPI_MAX, decomp_.comm);
            if (global_bad || maximum.value > p_.abort_max_abs) {
                int loc[3] = {-1,-1,-1};
                if (decomp_.rank == maximum.rank)
                    std::copy(local_location, local_location+3, loc);
                MPI_Bcast(loc, 3, MPI_INT, maximum.rank, decomp_.comm);
                if (decomp_.rank == 0) {
                    std::cerr << "Numerical runaway at step=" << step << " t=" << t
                              << " max(|Q|,|P|)=" << maximum.value
                              << " at (i,j,k)=(" << loc[0] << ',' << loc[1] << ',' << loc[2] << ')';
                    if (loc[0] >= 0 && loc[0] < p_.nx)
                        std::cerr << " x=" << grid_.x[loc[0]] << " r=" << grid_.r[loc[0]];
                    std::cerr << std::endl;
                }
                MPI_Abort(decomp_.comm, 11);
            }
        }

        if (need_output) {
            exchange_state_ghosts(state, decomp_);
            const double diag_dt = t - last_diag_t;
            diagnostics_.write(static_cast<int>(step), t, state, diag_dt);
            energy_balance_.write(static_cast<int>(step), t, state);
            last_diag_t = t;
            ++diag_count;
            if (decomp_.rank == 0 && p_.verbose)
                std::cout << "step " << step << " t=" << t << std::endl;
            if (p_.field_every > 0 && diag_count % p_.field_every == 0)
                diagnostics_.write_fields(static_cast<int>(step), t, state);
        }

        const bool periodic = p_.checkpoint_every > 0 &&
                              step % p_.checkpoint_every == 0;
        const bool at_end = final_step && (p_.checkpoint_at_end ||
                                         p_.checkpoint_every > 0);
        if (periodic || at_end || stop_requested) {
            save_checkpoint();
            last_step_saved = true;
        }

        if (stop_requested && !final_step) {
            // Only rank 0 writes the completion marker, AFTER the MPI-IO
            // checkpoint is committed. The batch script checks this marker.
            if (decomp_.rank == 0) {
                std::ofstream marker(p_.outdir + "/walltime_stop.completed");
                marker << step << " " << t << "\n";
                marker.flush();
                if (!marker)
                    throw std::runtime_error("failed to write walltime_stop.completed");
            }
            break;
        }
    }

    if (t >= p_.t_final - tol) {
        if (p_.checkpoint_at_end && !last_step_saved) save_checkpoint();
        if (decomp_.rank == 0) {
            std::ofstream marker(p_.outdir + "/simulation.completed");
            marker << step << " " << t << "\n";
            marker.flush();
            if (!marker)
                throw std::runtime_error("failed to write simulation.completed");
        }
    }
}
