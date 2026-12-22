#ifndef BSID_REQUIRE_MPI
#define BSID_SERIAL 1
#endif
#include "registry.hpp"

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, size = 1, status = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  try {
    status = app::dispatch(argc, argv, rank, size);
  } catch (const std::exception& e) {
    if (rank == 0)
      std::cerr << "bs_id: " << e.what() << '\n';
    status = 1;
  }
  int result = 0;
  MPI_Allreduce(&status, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Finalize();
  return result;
}
