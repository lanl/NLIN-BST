#pragma once
#include "cases/nonrotating.hpp"
#include "cases/rotating.hpp"

namespace app {
struct Case {
  const char* name;
  int (*generate)(Options&, const Run&);
  const char* description;
};
inline constexpr Case cases[] = {
    {"nonrotating_simple", nonrotating_simple, "Choptuik fixed-point sweeps (--A 0.1)"},
    {"nonrotating_conformal", nonrotating_conformal, "spherical conformal solve (--epsilon 0.02)"},
    {"rotating_exact", rotating_exact, "uniform Kerr x S^1 (--spin 0.5)"},
    {"rotating_constraint", rotating_constraint,
     "Kerr constraint solve (--spin 0.5 --epsilon 0.001)"}};
inline void help() {
  std::cout << "bs_id --id_type NAME [options]\nbs_id input.in [overrides]\n\n";
  for (auto& c : cases)
    std::cout << "  " << std::left << std::setw(25) << c.name << c.description << '\n';
  std::cout << R"(
Common: --out FILE.csv (default NAME.csv, replaces existing file)
        --nr N --nz N --mass M --length L --rmin R --rmax R
        --quiet --physical-tol T
Nonrotating: --xmax X (instead of --rmax), repeat --mode q:coefficient:phase
Rotating: --ntheta N --spin CHI
All except rotating_exact: --r0 R --sigma S --q N --tol T --newton-max N
Simple only: --A A --max-it N --newton-tol T
Conformal and rotating_constraint: --epsilon E --steps N
        --linear-tol T --linear-max N --restart N
Input files use one key value per line, # comments and quiet 0 or 1.
)";
}
inline int dispatch(int argc, char** argv, int rank, int size) {
  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") {
      if (rank == 0)
        help();
      return 0;
    }
  Options args(argc, argv);
  Run run(args, rank, size);
  for (auto& c : cases)
    if (run.type == c.name)
      return c.generate(args, run);
  throw std::runtime_error("missing or invalid id_type '" + run.type + "'. See bs_id --help");
}
} // namespace app
