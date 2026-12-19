#include "checkpoint.hpp"
#include "boundary.hpp"
#include <mpi.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr MPI_Offset HEADER_BYTES = 4096;
constexpr std::uint64_t MAGIC = 0x4e4c494e43504b31ULL; // NLINCPK1
constexpr std::uint64_t VERSION = 2;
constexpr std::uint64_t BC_TAG = 0x42535442434d4f44ULL; // BSTBCMOD
struct Header {
    std::uint64_t magic, version;
    std::int64_t nx, nth, nz, step, diag_count;
    double time, last_diag_time, rh, Lz, x_min, x_max, dt;
    double mu, lambda, alpha2, sponge_inner_width, sponge_outer_width;
    double horizon_probe_x, outer_probe_x;
    double sponge_inner_strength, sponge_outer_strength, ko_eps;
    std::int64_t q_kind;
    std::int64_t energy_enabled;
    double initial_control_energy;
    double cumulative[6];
    std::uint64_t reserved[8] = {};
};
static_assert(sizeof(Header) < HEADER_BYTES, "checkpoint header too large");
void require(bool ok, const std::string& msg) {
    if(!ok) throw std::runtime_error("checkpoint: " + msg);
}
void check_mpi(int err, const char* what) {
    if(err == MPI_SUCCESS) return;
    char text[MPI_MAX_ERROR_STRING]; int n = 0;
    MPI_Error_string(err, text, &n);
    throw std::runtime_error(std::string("checkpoint MPI ") + what + ": " + std::string(text, n));
}
bool same(double a, double b) {
    return std::abs(a-b) <= 1.0e-13*std::max(1.0, std::max(std::abs(a), std::abs(b)));
}
std::size_t local_count(const Params& p, const Decomp& d) {
    return static_cast<std::size_t>(d.local_nx)*p.nth*p.nz;
}
void physical_pack(const Field3D& f, const Params& p, const Decomp& d, std::vector<double>& out) {
    const std::size_t n = local_count(p,d);
    out.resize(n);
    const std::size_t slice = static_cast<std::size_t>(p.nth)*p.nz;
    for(int il=0; il<d.local_nx; ++il)
      std::memcpy(out.data()+static_cast<std::size_t>(il)*slice,
                  f.a.data()+static_cast<std::size_t>(il+f.ng)*slice,
                  slice*sizeof(double));
}
void physical_unpack(Field3D& f, const Params& p, const Decomp& d, const std::vector<double>& in) {
    const std::size_t slice = static_cast<std::size_t>(p.nth)*p.nz;
    for(int il=0; il<d.local_nx; ++il)
      std::memcpy(f.a.data()+static_cast<std::size_t>(il+f.ng)*slice,
                  in.data()+static_cast<std::size_t>(il)*slice,
                  slice*sizeof(double));
}
MPI_Offset data_offset(const Params& p,const Decomp& d,int component) {
    const MPI_Offset plane=static_cast<MPI_Offset>(p.nth)*p.nz;
    const MPI_Offset full=static_cast<MPI_Offset>(p.nx)*plane;
    return HEADER_BYTES+(component*full+static_cast<MPI_Offset>(d.i_start)*plane)*sizeof(double);
}
int count(const Params& p,const Decomp& d) {
    const auto n=local_count(p,d);
    require(n<=static_cast<std::size_t>(std::numeric_limits<int>::max()),"too many local cells for single MPI-IO call");
    return static_cast<int>(n);
}
Header make_header(const Params& p,const CheckpointInfo& info) {
    Header h{};
    h.magic=MAGIC; h.version=VERSION;
    h.reserved[0]=BC_TAG;
    h.reserved[1]=static_cast<std::uint64_t>(boundary::scheme_tag(p.radial_bc_name));
    h.nx=p.nx; h.nth=p.nth; h.nz=p.nz;
    h.step=info.step; h.diag_count=info.diag_count;
    h.time=info.time; h.last_diag_time=info.last_diag_time; h.dt=p.dt;
    h.rh=p.rh; h.Lz=p.Lz; h.x_min=p.x_min; h.x_max=p.x_max;
    h.mu=p.mu; h.lambda=p.lambda; h.alpha2=p.alpha2_phi_box;
    h.horizon_probe_x=p.horizon_probe_x; h.outer_probe_x=p.outer_probe_x;
    h.sponge_inner_width=p.sponge_inner_width;
    h.sponge_outer_width=p.sponge_outer_width;
    h.sponge_inner_strength=p.sponge_inner_strength;
    h.sponge_outer_strength=p.sponge_outer_strength;
    h.ko_eps=p.ko_eps;
    h.q_kind=static_cast<std::int64_t>(p.q_kind);
    h.energy_enabled=info.has_energy_ledger?1:0;
    h.initial_control_energy=info.initial_control_energy;
    for(int i=0;i<6;++i) h.cumulative[i]=info.cumulative[i];
    return h;
}
void validate(const Header& h, const Params& p) {
    require(h.magic==MAGIC && h.version==VERSION, "unsupported format/magic");
    require(h.reserved[0] == BC_TAG, "checkpoint lacks radial BC identifier; start a fresh run");
    require(h.reserved[1] == static_cast<std::uint64_t>(boundary::scheme_tag(p.radial_bc_name)),
            "radial BC differs from checkpoint");
    require(h.nx==p.nx && h.nth==p.nth && h.nz==p.nz,"resolution changed; interpolation is not supported");
    require(same(h.dt,p.dt),"dt changed; exact continuation requires the same timestep");
    require(same(h.rh,p.rh)&&same(h.Lz,p.Lz)&&same(h.x_min,p.x_min)&&same(h.x_max,p.x_max),"geometry/domain mismatch");
    require(same(h.mu,p.mu)&&same(h.lambda,p.lambda)&&same(h.alpha2,p.alpha2_phi_box)&&h.q_kind==static_cast<std::int64_t>(p.q_kind),"equation/model changed");
    require(same(h.sponge_inner_width,p.sponge_inner_width)&&same(h.sponge_outer_width,p.sponge_outer_width)&&same(h.sponge_inner_strength,p.sponge_inner_strength)&&same(h.sponge_outer_strength,p.sponge_outer_strength)&&same(h.ko_eps,p.ko_eps),"sponge/KO settings changed");
    require(same(h.horizon_probe_x,p.horizon_probe_x)&&same(h.outer_probe_x,p.outer_probe_x),"energy probe locations changed");
    require(h.step>=0 && h.time>=0 && std::isfinite(h.time),"corrupted step/time");
    require(p.t_final > h.time, "t-final must exceed checkpoint time");
    if(p.energy_balance) require(h.energy_enabled!=0,"checkpoint lacks energy-ledger state; cannot restart with energy-balance enabled");
}
} // namespace

void write_checkpoint(const std::string& path,const Params& p,const Decomp& d,const State& state,const CheckpointInfo& info) {
    require(info.step>=0 && std::isfinite(info.time),"invalid time/step");
    const std::string tmp=path+".partial";
    MPI_File fh;
    check_mpi(MPI_File_open(d.comm,const_cast<char*>(tmp.c_str()),MPI_MODE_CREATE|MPI_MODE_WRONLY,MPI_INFO_NULL,&fh),"open write");
    const MPI_Offset bytes=HEADER_BYTES+2*static_cast<MPI_Offset>(p.nx)*p.nth*p.nz*sizeof(double);
    check_mpi(MPI_File_set_size(fh,bytes),"set_size");
    if(d.rank==0) {
        std::array<char,4096> page{};
        const Header h=make_header(p,info);
        std::memcpy(page.data(),&h,sizeof(h));
        check_mpi(MPI_File_write_at(fh,0,page.data(),static_cast<int>(page.size()),MPI_BYTE,MPI_STATUS_IGNORE),"write header");
    }
    check_mpi(MPI_Barrier(d.comm),"barrier");
    std::vector<double> packed;
    physical_pack(state.Q,p,d,packed);
    check_mpi(MPI_File_write_at_all(fh,data_offset(p,d,0),packed.data(),count(p,d),MPI_DOUBLE,MPI_STATUS_IGNORE),"write Q");
    physical_pack(state.P,p,d,packed);
    check_mpi(MPI_File_write_at_all(fh,data_offset(p,d,1),packed.data(),count(p,d),MPI_DOUBLE,MPI_STATUS_IGNORE),"write P");
    check_mpi(MPI_File_sync(fh),"sync");
    check_mpi(MPI_File_close(&fh),"close write");
    check_mpi(MPI_Barrier(d.comm),"barrier");
    int err=0;
    if(d.rank==0) err=std::rename(tmp.c_str(),path.c_str());
    check_mpi(MPI_Bcast(&err,1,MPI_INT,0,d.comm),"broadcast rename");
    require(err==0,"atomic rename failed: "+tmp+" -> "+path);
    check_mpi(MPI_Barrier(d.comm),"barrier");
}

CheckpointInfo read_checkpoint(const std::string& path,const Params& p,const Decomp& d,State& state) {
    MPI_File fh;
    check_mpi(MPI_File_open(d.comm,const_cast<char*>(path.c_str()),MPI_MODE_RDONLY,MPI_INFO_NULL,&fh),"open read");
    std::array<char,4096> page{};
    check_mpi(MPI_File_read_at_all(fh,0,page.data(),static_cast<int>(page.size()),MPI_BYTE,MPI_STATUS_IGNORE),"read header");
    Header h{}; std::memcpy(&h,page.data(),sizeof(h));
    validate(h,p);
    MPI_Offset actual=0;
    check_mpi(MPI_File_get_size(fh,&actual),"get_size");
    const MPI_Offset expected=HEADER_BYTES+2*static_cast<MPI_Offset>(p.nx)*p.nth*p.nz*sizeof(double);
    require(actual==expected,"checkpoint file has incorrect size (truncated?)");
    std::vector<double> packed(local_count(p,d));
    check_mpi(MPI_File_read_at_all(fh,data_offset(p,d,0),packed.data(),count(p,d),MPI_DOUBLE,MPI_STATUS_IGNORE),"read Q");
    physical_unpack(state.Q,p,d,packed);
    check_mpi(MPI_File_read_at_all(fh,data_offset(p,d,1),packed.data(),count(p,d),MPI_DOUBLE,MPI_STATUS_IGNORE),"read P");
    physical_unpack(state.P,p,d,packed);
    check_mpi(MPI_File_close(&fh),"close read");
    CheckpointInfo info;
    info.step=h.step; info.diag_count=h.diag_count;
    info.time=h.time; info.last_diag_time=h.last_diag_time;
    info.has_energy_ledger=h.energy_enabled!=0;
    info.initial_control_energy=h.initial_control_energy;
    for(int i=0;i<6;++i) info.cumulative[i]=h.cumulative[i];
    return info;
}
