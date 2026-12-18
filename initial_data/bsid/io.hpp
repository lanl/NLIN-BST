#pragma once
#include "core.hpp"
#include "geometry.hpp"

namespace bsid {

template<class T> void write_scalar(std::ofstream& out,T value) {
    out.write(reinterpret_cast<const char*>(&value),sizeof(T));
}
inline void write_vector(std::ofstream& out,const std::vector<double>& v) {
    out.write(reinterpret_cast<const char*>(v.data()),static_cast<std::streamsize>(v.size()*sizeof(double)));
}
inline void write_metadata(const Grid& g,const Fields& f,const PhysicalDiagnostics& d,
                           const ResidualNorms& residual,const std::string& base,
                           const std::vector<std::array<double,3>>& history={}) {
    const auto& p=g.params();std::ofstream out(base+".meta.txt");
    if(!out)throw std::runtime_error("could not open metadata output");
    out<<std::setprecision(17);
    out<<"BSIDMPI1; 16-byte magic, 3 int32, 7 float64, coordinate arrays, 13 field arrays\n"
       <<"native-endian representation; index=i*Nz+j; unique periodic z nodes\n"
       <<"formulation "<<p.formulation<<"\n"
       <<"fields: grr grz gzz gtheta_norm gphi_norm krr_scaled krz kzz ktheta_scaled kphi_scaled alpha beta_r_freeze beta_z\n"
       <<"gamma_rr=grr; gamma_rz=grz; gamma_zz=gzz; gamma_theta_theta=r^2*gtheta_norm\n"
       <<"gamma_phi_phi=sin(theta)^2*gamma_theta_theta\n"
       <<"K_rr=alpha*krr_scaled/r^2; K_rz=krz; K_zz=kzz; K_theta_theta=alpha*ktheta_scaled\n"
       <<"K_phi_phi=sin(theta)^2*K_theta_theta; ADM sign K_ij=-Lie_n(gamma_ij)/2\n"
       <<"gauge: background lapse, beta_z=0, beta_r_freeze=2*alpha*K_theta_theta/d_r(gamma_theta_theta)\n"
       <<"conformal V^i is an auxiliary solved vector, not the exported evolution shift\n"
       <<"radial coordinate x=r/(1+r); finite outer radius, not spatial infinity\n"
       <<"Nx "<<p.Nx<<"\nNz "<<p.Nz<<"\nM "<<p.M<<"\nL "<<p.L<<"\nA "<<p.A<<"\nseed_amplitude "<<p.seed_amplitude
       <<"\nq "<<p.q<<"\nr0 "<<p.r0<<"\nsigma "<<p.sigma<<"\nrmin "<<p.rmin<<"\nxmax "<<p.xmax<<"\nrmax "<<g.r(g.Nx()-1)<<'\n';
    for(auto mode:p.modes)out<<"mode "<<mode.q<<' '<<mode.coefficient<<' '<<mode.phase<<'\n';
    out<<"binary_header_amplitude "<<(f.conformal?p.seed_amplitude:p.A)<<"\n"
       <<"binary_header_q_is_reference_mode_only; full mode list is in this sidecar\n"
       <<"discrete_H_Mr_Mz_inf "<<residual.H_inf<<' '<<residual.Mr_inf<<' '<<residual.Mz_inf<<'\n'
       <<"physical_norms: fourth-order centered checker; radial rows 2..Nx-3; all z; mass^2 scaled\n"
       <<"physical_H_inf "<<d.H_inf<<"\nphysical_M_inf "<<d.M_inf
       <<"\nphysical_H_rms "<<d.H_rms<<"\nphysical_M_rms "<<d.M_rms
       <<"\nseam_H_inf "<<d.seam_H<<"\nseam_M_inf "<<d.seam_M
       <<"\nfull_domain_H_inf "<<d.full_H<<"\nfull_domain_M_inf "<<d.full_M<<'\n';
    if(!f.conformal)out<<"legacy z sweep uses j=0 reference data and does not enforce the closing interval; physical seam norms above include it\n";
    if(f.conformal) {
        out<<"conformal radial BC: Psi=1, Vr=beta_BS, Vz=0 at both finite radial endpoints\n";
        for(auto h:history)out<<"Newton epsilon iteration residual "<<h[0]<<' '<<h[1]<<' '<<h[2]<<'\n';
    }
    out.close();if(!out)throw std::runtime_error("metadata write failed");
}
inline void write_binary(const Grid& g,const Fields& f,const std::string& path) {
    const auto& p=g.params();std::ofstream out(path,std::ios::binary);
    if(!out)throw std::runtime_error("could not open binary output");
    const char magic[16]={'B','S','I','D','M','P','I','1',0,0,0,0,0,0,0,0};out.write(magic,16);
    write_scalar(out,static_cast<int32_t>(p.Nx));write_scalar(out,static_cast<int32_t>(p.Nz));write_scalar(out,static_cast<int32_t>(p.q));
    for(double v:{p.M,p.L,f.conformal?p.seed_amplitude:p.A,p.r0,p.sigma,p.rmin,p.xmax})write_scalar(out,v);
    write_vector(out,g.x_vec());write_vector(out,g.r_vec());write_vector(out,g.z_vec());
    for(auto v:f.binary_arrays())write_vector(out,*v);
    out.close();if(!out)throw std::runtime_error("binary output write failed");
}
inline void write_csv(const Grid& g,const Fields& f,const PhysicalDiagnostics& d,const std::string& path) {
    std::ofstream out(path);if(!out)throw std::runtime_error("could not open CSV output");out<<std::setprecision(17);
    // First 20 columns have the original names/order. Additional physical
    // curvature components and independent constraints follow them.
    out<<"i,j,x,r,z,grr,grz,gzz,gtheta_norm,gphi_norm,krr_scaled,krz,kzz,ktheta_scaled,kphi_scaled,alpha,beta_r_freeze,beta_z,Krr_phys,Ktheta_phys,Krz_phys,Kzz_phys,H_phys,Mr_phys,Mz_phys";
    if(f.conformal)out<<",Psi,Vr,Vz";
    out<<'\n';
    for(int i=0;i<g.Nx();++i)for(int j=0;j<g.Nz();++j) {
        const auto k=g.idx(i,j);const double r=g.r(i);
        out<<i<<','<<j<<','<<g.x(i)<<','<<r<<','<<g.z(j);
        for(auto v:f.binary_arrays())out<<','<<(*v)[k];
        out<<','<<f.alpha[k]*f.krr[k]/(r*r)<<','<<f.alpha[k]*f.ktheta[k]
           <<','<<f.krz[k]<<','<<f.kzz[k]<<','<<d.H[k]<<','<<d.Mr[k]<<','<<d.Mz[k];
        if(f.conformal)out<<','<<f.psi[k]<<','<<f.Vr[k]<<','<<f.Vz[k];
        out<<'\n';
    }
    out.close();if(!out)throw std::runtime_error("CSV output write failed");
}

} // namespace bsid
