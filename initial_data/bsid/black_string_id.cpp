// Modular extension of the supplied Choptuik black-string ID constructor.
#include "bsid/core.hpp"
#include "bsid/choptuik.hpp"
#include "bsid/conformal.hpp"
#include "bsid/cli.hpp"
#include "bsid/io.hpp"

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);int rank=0,size=1,status=0;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
    try {
        const auto p=bsid::parse_args(argc,argv);
        if(p.help){if(rank==0)bsid::usage(std::cout);MPI_Finalize();return 0;}
        bsid::Grid grid(p);
        if(rank==0 && !p.quiet)std::cout<<"formulation="<<p.formulation<<" Nx="<<p.Nx<<" Nz="<<p.Nz<<" ranks="<<size<<'\n';
        bsid::Fields fields(grid.grr_vec().size());bsid::ResidualNorms rn;
        std::vector<std::array<double,3>> history;
        if(p.formulation=="choptuik") {
            bsid::solve_initial_data(grid,rank,size);
            rn=bsid::compute_residuals(grid,rank,size);fields=bsid::choptuik_fields(grid);
        } else {
            bsid::ConformalSolver solver(grid,rank,size);solver.solve();fields=solver.fields();history=solver.history;
            const auto residual=solver.system(solver.state(),p.seed_amplitude);
            for(size_t k=0;k<residual.size();k+=3) {
                rn.H_inf=std::max(rn.H_inf,std::abs(residual[k]));rn.Mr_inf=std::max(rn.Mr_inf,std::abs(residual[k+1]));rn.Mz_inf=std::max(rn.Mz_inf,std::abs(residual[k+2]));
            }
            if(rank==0 && !p.quiet)std::cout<<"Newton steps="<<solver.total_newton_steps<<" GMRES iterations="<<solver.total_linear_iterations<<'\n';
        }
        const auto physical=bsid::physical_constraints(grid,fields);
        if(rank==0 && !p.quiet)std::cout<<std::scientific<<"independent M^2 constraints: H_inf="<<physical.H_inf<<" M_inf="<<physical.M_inf
            <<" H_rms="<<physical.H_rms<<" M_rms="<<physical.M_rms<<" seam_M="<<physical.seam_M<<'\n';
        if(p.physical_tol>0 && std::max(physical.H_inf,physical.M_inf)>p.physical_tol)
            throw std::runtime_error("independent physical constraint threshold not met; no data written");
        if(rank==0) {
            bsid::write_binary(grid,fields,p.out);
            bsid::write_metadata(grid,fields,physical,rn,p.out,history);
            if(p.write_csv)bsid::write_csv(grid,fields,physical,p.out+".csv");
            if(!p.quiet)std::cout<<"Wrote "<<p.out<<'\n';
        }
    } catch(const std::exception& error) {
        std::cerr<<"Rank "<<rank<<" error: "<<error.what()<<'\n';status=1;
    }
    int global_status=0;MPI_Allreduce(&status,&global_status,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Finalize();return global_status;
}
