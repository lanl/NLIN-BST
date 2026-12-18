#pragma once
#include "core.hpp"
namespace bsid {
inline void usage(std::ostream& os) {
    os << "Usage: black_string_id [options]\n"
       << "  --formulation choptuik|conformal (default choptuik; xpdes aliases conformal)\n"
       << "  --seed-amplitude e   physical conformal tensor amplitude (default 0.02)\n"
       << "  --mode q:c:phase     repeat for multiple modes, phases in radians\n"
       << "  --continuation N     conformal amplitude steps (default 4)\n"
       << "  --linear-tol e       relative true GMRES residual (default 1e-9)\n"
       << "  --linear-max N       GMRES total iterations per Newton solve (default 600)\n"
       << "  --gmres-restart N    GMRES restart size (default 60)\n"
       << "  --physical-tol e     require dimensionless independent interior H/M maxima <= e\n"
       << "Options:\n"
       << "  --Nx N              radial compactified grid points (default 161)\n"
       << "  --Nz N              periodic z grid points (default 64)\n"
       << "  --M M               black-string mass parameter (default 1)\n"
       << "  --L L               z-period length (default 1.4*14.3)\n"
       << "  --A A               perturbation amplitude in g_theta_theta (default 0.1)\n"
       << "  --q q               integer z wave number (default 1)\n"
       << "  --r0 r0             radial center of perturbation (default 2.5)\n"
       << "  --sigma s           radial Gaussian width delta_r (default 0.5)\n"
       << "  --rmin r            inner boundary radius, usually inside horizon (default 1)\n"
       << "  --xmax x            outer compactified coordinate, < 1 (default 0.995)\n"
       << "  --tol eps           target max constraint residual (default 1e-5)\n"
       << "  --max-it N          maximum outer fixed-point iterations (default 50)\n"
       << "  --newton-max N      max Newton iterations per Hamiltonian line (default 20)\n"
       << "  --newton-tol eps    Newton row tolerance (default 1e-11)\n"
       << "  --out file.bin      binary output path (default black_string_id.bin)\n"
       << "  --csv               also write file.bin.csv\n"
       << "  --quiet             suppress per-iteration log\n"
       << "  --help              show this help\n";
}

inline Params parse_args(int argc, char** argv) {
    Params p;
    bool explicit_A=false, explicit_seed=false;
    auto need_value = [&](int& i) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("missing value after ") + argv[i]);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--formulation") p.formulation = need_value(i);
        else if (arg == "--seed-amplitude") {p.seed_amplitude=std::stod(need_value(i));explicit_seed=true;}
        else if (arg == "--continuation") p.continuation=std::stoi(need_value(i));
        else if (arg == "--linear-tol") p.linear_tol=std::stod(need_value(i));
        else if (arg == "--linear-max") p.linear_max=std::stoi(need_value(i));
        else if (arg == "--gmres-restart") p.gmres_restart=std::stoi(need_value(i));
        else if (arg == "--physical-tol") {p.physical_tol=std::stod(need_value(i));if(!(p.physical_tol>0))throw std::runtime_error("physical-tol must be positive");}
        else if (arg == "--mode") {
            std::string text=need_value(i);std::replace(text.begin(),text.end(),':',' ');
            std::istringstream in(text);Mode mode{};std::string extra;
            if(!(in>>mode.q>>mode.coefficient>>mode.phase) || (in>>extra))throw std::runtime_error("mode must be q:coefficient:phase_radians");
            p.modes.push_back(mode);
        }
        else if (arg == "--help" || arg == "-h") { p.help=true; return p; }
        else if (arg == "--Nx") p.Nx = std::stoi(need_value(i));
        else if (arg == "--Nz") p.Nz = std::stoi(need_value(i));
        else if (arg == "--M") p.M = std::stod(need_value(i));
        else if (arg == "--L") p.L = std::stod(need_value(i));
        else if (arg == "--A") {p.A = std::stod(need_value(i));explicit_A=true;}
        else if (arg == "--q") p.q = std::stoi(need_value(i));
        else if (arg == "--r0") p.r0 = std::stod(need_value(i));
        else if (arg == "--sigma" || arg == "--delta-r") p.sigma = std::stod(need_value(i));
        else if (arg == "--rmin") p.rmin = std::stod(need_value(i));
        else if (arg == "--xmax") p.xmax = std::stod(need_value(i));
        else if (arg == "--tol") p.tol = std::stod(need_value(i));
        else if (arg == "--max-it") p.max_iter = std::stoi(need_value(i));
        else if (arg == "--newton-max") p.newton_max = std::stoi(need_value(i));
        else if (arg == "--newton-tol") p.newton_tol = std::stod(need_value(i));
        else if (arg == "--out") p.out = need_value(i);
        else if (arg == "--csv") p.write_csv = true;
        else if (arg == "--quiet") p.quiet = true;
        else throw std::runtime_error("unknown option: " + arg);
    }
    if(p.formulation=="xpdes")p.formulation="conformal";
    if(p.formulation!="choptuik" && p.formulation!="conformal")throw std::runtime_error("formulation must be choptuik or conformal");
    if(p.formulation=="conformal" && explicit_A)throw std::runtime_error("--A is the angular-metric perturbation; use --seed-amplitude for conformal data");
    if(p.formulation=="choptuik" && explicit_seed)throw std::runtime_error("--seed-amplitude requires --formulation conformal");
    for(double value:{p.M,p.L,p.A,p.r0,p.sigma,p.rmin,p.xmax,p.tol,p.newton_tol,p.seed_amplitude,p.linear_tol,p.physical_tol})
        if(!std::isfinite(value))throw std::runtime_error("all parameters must be finite");
    if(!(p.tol>0 && p.newton_tol>0 && p.linear_tol>0 && p.linear_tol<1))throw std::runtime_error("invalid solver tolerances");
    if(p.max_iter<1 || p.newton_max<1 || p.continuation<1 || p.linear_max<1 || p.gmres_restart<2)throw std::runtime_error("invalid iteration counts");
    if(p.q<1 || 2*p.q>=p.Nz)throw std::runtime_error("q must be positive and below Nyquist");
    for(auto mode:p.modes)if(mode.q<1 || 2*mode.q>=p.Nz || !std::isfinite(mode.coefficient) || !std::isfinite(mode.phase))
        throw std::runtime_error("invalid mode or mode at/above Nyquist");
    return p;
}


} // namespace bsid
