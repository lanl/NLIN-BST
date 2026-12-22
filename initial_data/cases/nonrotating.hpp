#pragma once
#include "../options.hpp"
#include "../choptuik.hpp"
#include "../conformal.hpp"
#include "../spherical_csv.hpp"

namespace app {
inline bsid::Params spherical_options(Options& args) {
    bsid::Params p;
    domain(args,p,p.Nx,p.Nz,p.physical_tol);
    seed(args,p);
    if(args.has("rmax")) {
        if(args.has("xmax")) throw std::runtime_error("choose either rmax or xmax");
        double outer=0;
        args.get("rmax",outer);
        if(outer<=p.rmin) throw std::runtime_error("rmax must exceed rmin");
        p.xmax=outer/(1+outer);
    } else args.get("xmax",p.xmax);
    args.get("newton-max",p.newton_max);
    for(auto text:args.take("mode")) {
        std::replace(text.begin(),text.end(),':',' ');
        std::istringstream in(text);
        bsid::Mode mode{};
        std::string extra;
        if(!(in>>mode.q>>mode.coefficient>>mode.phase) || in>>extra ||
           mode.q<1 || 2LL*mode.q>=p.Nz || !std::isfinite(mode.coefficient) ||
           !std::isfinite(mode.phase)) throw std::runtime_error("invalid mode q:coefficient:phase");
        p.modes.push_back(mode);
    }
    if(p.q<1 || 2LL*p.q>=p.Nz || p.newton_max<1)
        throw std::runtime_error("require 0 < q < nz/2 and newton-max > 0");
    return p;
}
inline int export_spherical(const Run& run,const bsid::Grid& grid,const bsid::Fields& fields) {
    const auto d=bsid::physical_constraints(grid,fields);
    if(run.rank==0) {
        run.prepare();
        bsid::write_csv(grid,fields,d,run.output);
    }
    return report(run,d.H_inf,d.M_inf,grid.params().physical_tol);
}
inline int nonrotating_simple(Options& args,const Run& run) {
    auto p=spherical_options(args);
    args.get("A",p.A);
    args.get("tol",p.tol);
    args.get("max-it",p.max_iter);
    args.get("newton-tol",p.newton_tol);
    args.finish();
    if(p.max_iter<1 || p.tol<=0 || p.newton_tol<=0)
        throw std::runtime_error("invalid fixed-point controls");
    bsid::Grid grid(p);
    bsid::solve_initial_data(grid,run.rank,run.size);
    return export_spherical(run,grid,bsid::choptuik_fields(grid));
}
inline int nonrotating_conformal(Options& args,const Run& run) {
    auto p=spherical_options(args);
    p.formulation="conformal";
    args.get("epsilon",p.seed_amplitude);
    args.get("steps",p.continuation);
    args.get("tol",p.newton_tol);
    args.get("linear-tol",p.linear_tol);
    args.get("linear-max",p.linear_max);
    args.get("restart",p.gmres_restart);
    args.finish();
    if(p.continuation<1 || p.newton_tol<=0 || p.linear_tol<=0 ||
       p.linear_tol>=1 || p.linear_max<1 || p.gmres_restart<2)
        throw std::runtime_error("invalid conformal controls");
    bsid::Grid grid(p);
    bsid::ConformalSolver solver(grid,run.rank,run.size);
    solver.solve();
    return export_spherical(run,grid,solver.fields());
}
} // namespace app
