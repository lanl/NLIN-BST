#pragma once

// Boundary condition header

#include "config.hpp"
#include "field.hpp"
#include "grid.hpp"
#include "operators.hpp"
#include <stdexcept>
#include <string>

namespace boundary {

struct RadialResult {
    double Lx = 0.0;       // radial contribution to P_t
    bool override_P = false;
    double boundary_P_t = 0.0; // imposed characteristic P_t for Sommerfeld4 at endpoints
};

inline int scheme_tag(const std::string& name) {
    if (name == "sbp_sommerfeld") return 1;
    if (name == "simple_4th") return 2;
    if (name == "sommerfeld4") return 3;
    throw std::runtime_error("invalid radial-bc: " + name);
}

// Fourth-order first derivative at x=0 using 5 interior points.
inline double d1_left5(const Field3D& u, int ii, int j, int k, double inv_dx) {
    return (-25.0*u(ii,j,k) + 48.0*u(ii+1,j,k) - 36.0*u(ii+2,j,k)
            + 16.0*u(ii+3,j,k) - 3.0*u(ii+4,j,k)) * (inv_dx/12.0);
}
inline double d1_right5(const Field3D& u, int ii, int j, int k, double inv_dx) {
    return (25.0*u(ii,j,k) - 48.0*u(ii-1,j,k) + 36.0*u(ii-2,j,k)
            - 16.0*u(ii-3,j,k) + 3.0*u(ii-4,j,k)) * (inv_dx/12.0);
}

// Fourth-order six-node one-sided second derivatives for chi=r Phi.
// Can evaluate at the endpoint or its first adjacent interior point.
inline double d2_left6_chi(const Field3D& Q, const Grid& grid,
                            int ii, int gi, int j, int k, double inv_dx2) {
    const int offset = gi; // gi = 0 or 1
    const int start = ii - offset;
    constexpr double w0[6] = {45.0/12.0,-154.0/12.0,214.0/12.0,-156.0/12.0,61.0/12.0,-10.0/12.0};
    constexpr double w1[6] = {10.0/12.0,-15.0/12.0,-4.0/12.0,14.0/12.0,-6.0/12.0,1.0/12.0};
    const double* w = (offset == 0 ? w0 : w1);
    double result = 0.0;
    for(int m=0;m<6;++m) result += w[m]*grid.r[m]*Q(start+m,j,k);
    return result*inv_dx2;
}
inline double d2_right6_chi(const Field3D& Q, const Grid& grid, int nx,
                             int ii, int gi, int j, int k, double inv_dx2) {
    const int offset = nx-1-gi; // offset=0 or 1
    const int start = ii+offset;
    constexpr double w0[6] = {45.0/12.0,-154.0/12.0,214.0/12.0,-156.0/12.0,61.0/12.0,-10.0/12.0};
    constexpr double w1[6] = {10.0/12.0,-15.0/12.0,-4.0/12.0,14.0/12.0,-6.0/12.0,1.0/12.0};
    const double* w = (offset == 0 ? w0 : w1);
    double result = 0.0;
    for(int m=0;m<6;++m) result += w[m]*grid.r[nx-1-m]*Q(start-m,j,k);
    return result*inv_dx2;
}

inline RadialResult radial_rhs(const Params& p, const Grid& grid, const State& y,
                               int ii, int gi, int j, int k,
                               double cm2, double cm1, double c0, double cp1, double cp2) {
    const double r = grid.r[gi];
    const double f = grid.f[gi];
    const double phi = y.Q(ii,j,k);
    const double P = y.P(ii,j,k);
    RadialResult out;
    const int scheme = scheme_tag(p.radial_bc_name);
    if(scheme == 2) {
        // centered fourth-order stencil with copied physical ghosts.
        out.Lx = radial_lx_4(y.Q,ii,j,k,cm2,cm1,c0,cp1,cp2);
        return out;
    }
    double chi_xx = 0.0;
    if(scheme == 1) {
        // Second-order radial SBP endpoint operator.
        const double chi = r * phi;
        if(gi==0) chi_xx = 2.0*(grid.r[1]*y.Q(ii+1,j,k)-chi)*grid.inv_dx2;
        else if(gi==p.nx-1) chi_xx = 2.0*(grid.r[gi-1]*y.Q(ii-1,j,k)-chi)*grid.inv_dx2;
        else chi_xx = (grid.r[gi-1]*y.Q(ii-1,j,k)-2.0*chi+
                           grid.r[gi+1]*y.Q(ii+1,j,k))*grid.inv_dx2;
        out.Lx = chi_xx/r - f*p.rh/(r*r*r)*phi;
        if(gi==0 || gi==p.nx-1) out.Lx -= 2.0*grid.inv_dx*P;
        return out;
    }
    // Fourth-order Sommerfeld: accurate stencils
    if(gi<=1) chi_xx=d2_left6_chi(y.Q,grid,ii,gi,j,k,grid.inv_dx2);
    else if(gi>=p.nx-2) chi_xx=d2_right6_chi(y.Q,grid,p.nx,ii,gi,j,k,grid.inv_dx2);
    else {
        out.Lx=radial_lx_4(y.Q,ii,j,k,cm2,cm1,c0,cp1,cp2);
        return out;
    }
    out.Lx=chi_xx/r-f*p.rh/(r*r*r)*phi;
    if(gi==0) {
        out.override_P=true;
        out.boundary_P_t=d1_left5(y.P,ii,j,k,grid.inv_dx)+(f/r)*P;
    } else if(gi==p.nx-1) {
        out.override_P=true;
        out.boundary_P_t=-d1_right5(y.P,ii,j,k,grid.inv_dx)-(f/r)*P;
    }
    return out;
}

} // namespace boundary
