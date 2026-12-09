#pragma once

#include "field.hpp"

// Fourth-order radial derivatives on a global endpoint-including uniform grid.
// The first two and last two physical planes use one-sided six-point closures;
// elsewhere use the existing centered fourth-order operators.
inline double radial_boundary_d1_4(const Field3D& u, int ii, int j,
                                    int k, int gi, int nx, double inv_dx) {
    if (gi == 0 || gi == 1) {
        const int begin = ii - gi;
        static constexpr double w0[6] = {
            -137.0/60.0, 5.0, -5.0, 10.0/3.0, -5.0/4.0, 1.0/5.0
        };
        static constexpr double w1[6] = {
            -1.0/5.0, -13.0/12.0, 2.0, -1.0, 1.0/3.0, -1.0/20.0
        };
        const double* w = (gi == 0) ? w0 : w1;
        double result = 0.0;
        for (int q = 0; q < 6; ++q) result += w[q]*u(begin+q,j,k);
        return result*inv_dx;
    }
    if (gi == nx-1 || gi == nx-2) {
        const int begin = ii + (nx-1-gi);
        static constexpr double w0[6] = {
            -137.0/60.0, 5.0, -5.0, 10.0/3.0, -5.0/4.0, 1.0/5.0
        };
        static constexpr double w1[6] = {
            -1.0/5.0, -13.0/12.0, 2.0, -1.0, 1.0/3.0, -1.0/20.0
        };
        const double* w = (gi == nx-1) ? w0 : w1;
        double result = 0.0;
        for (int q = 0; q < 6; ++q) result -= w[q]*u(begin-q,j,k);
        return result*inv_dx;
    }
    return (-u(ii+2,j,k)+8.0*u(ii+1,j,k)-8.0*u(ii-1,j,k)
            +u(ii-2,j,k))*(inv_dx/12.0);
}

inline double radial_boundary_lx_4(const Field3D& u, int ii, int j,
                                    int k, int gi, int nx, double inv_dx,
                                    double inv_dx2, double a,
                                    double cm2, double cm1, double c0,
                                    double cp1, double cp2) {
    if (gi == 1 || gi == nx-2) {
        // 6-point fourth-order one-sided second derivative at physical index 1.
        static constexpr double w2[6] = {
            5.0/6.0, -5.0/4.0, -1.0/3.0, 7.0/6.0, -1.0/2.0, 1.0/12.0
        };
        const bool left = gi == 1;
        const int begin = left ? ii-1 : ii+1;
        double d2 = 0.0;
        for (int q = 0; q < 6; ++q)
            d2 += w2[q]*u(left ? begin+q : begin-q,j,k);
        const double d1 = radial_boundary_d1_4(u,ii,j,k,gi,nx,inv_dx);
        return d2*inv_dx2 + a*d1;
    }
    return cm2*u(ii-2,j,k)+cm1*u(ii-1,j,k)+c0*u(ii,j,k)
         + cp1*u(ii+1,j,k)+cp2*u(ii+2,j,k);
}
