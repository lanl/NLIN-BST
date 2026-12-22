#pragma once
#include "../options.hpp"
#include "../rotating/csv.hpp"

namespace app {
inline rbs::Parameters kerr_options(Options& args,const Run& run) {
    if(run.size!=1) throw std::runtime_error("rotating cases require a single process");
    rbs::Parameters p;
    domain(args,p,p.nr,p.nz,p.physical_tolerance);
    args.get("ntheta",p.nt);
    args.get("rmax",p.rmax);
    args.get("spin",p.chi);
    return p;
}
inline int export_kerr(const Run& run,const rbs::Grid& grid,const rbs::Solver& solver) {
    const auto fields=rbs::fields(grid,solver);
    const auto d=rbs::independent_constraints(grid,fields);
    run.prepare();
    rbs::write_csv(grid,fields,d,run.output);
    if(!grid.p.quiet)
        std::cout<<"min(Psi)="<<d.min_psi<<"  J_phi(outer)="<<d.angular_momentum.back()<<'\n';
    return report(run,d.all_angular.H,d.all_angular.M,grid.p.physical_tolerance);
}
inline int rotating_exact(Options& args,const Run& run) {
    auto p=kerr_options(args,run);
    args.finish();
    rbs::Grid grid(p);
    // Zero corrections and zero seed reconstruct the analytic Kerr string.
    return export_kerr(run,grid,rbs::Solver(grid));
}
inline int rotating_constraint(Options& args,const Run& run) {
    auto p=kerr_options(args,run);
    p.kind="solve";
    p.epsilon=.001;
    seed(args,p);
    args.get("epsilon",p.epsilon);
    args.get("steps",p.steps);
    args.get("tol",p.tolerance);
    args.get("newton-max",p.newton_max);
    args.get("linear-tol",p.linear_tolerance);
    args.get("linear-max",p.linear_max);
    args.get("restart",p.restart);
    args.finish();
    rbs::Grid grid(p);
    rbs::Solver solver(grid);
    solver.solve();
    return export_kerr(run,grid,solver);
}
} // namespace app
