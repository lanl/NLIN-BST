#pragma once
#include "core.hpp"
#include <filesystem>
#include <set>
#include <type_traits>

namespace app {
// A case consumes only its own options. Leftovers catch typos and inactive knobs.
class Options {
    std::map<std::string,std::vector<std::string>> data;
    std::set<std::string> overrides;

    void insert(std::string key, std::string value, bool cli) {
        if(key.rfind("--",0)==0) key.erase(0,2);
        if(key=="id-type") key="id_type";
        if(key.empty() || value.empty()) throw std::runtime_error("empty option or value");
        if(cli && overrides.insert(key).second) data.erase(key);
        auto& list=data[key];
        if(!list.empty() && key!="mode") throw std::runtime_error("duplicate option "+key);
        list.push_back(value);
    }
public:
    std::string input_path;
    bool has(const std::string& key) const { return data.count(key)!=0; }
    Options(int argc,char** argv) {
        int i=1;
        if(i<argc && argv[i][0]!='-' && std::string(argv[i])!="id_type") {
            input_path=argv[i++];
            std::ifstream input(input_path);
            if(!input) throw std::runtime_error("cannot open parameter file "+std::string(argv[1]));
            std::string line;
            while(std::getline(input,line)) {
                line=line.substr(0,line.find('#'));
                std::replace(line.begin(),line.end(),'=',' ');
                std::istringstream stream(line);
                std::string key,value,extra;
                if(!(stream>>key)) continue;
                if(!(stream>>value) || stream>>extra) throw std::runtime_error("expected key value in "+line);
                insert(key,value,false);
            }
        }
        while(i<argc) {
            std::string key=argv[i++];
            if(key=="--quiet") insert(key,"1",true);
            else {
                if(i==argc || std::string(argv[i]).rfind("--",0)==0)
                    throw std::runtime_error("missing value for "+key);
                insert(key,argv[i++],true);
            }
        }
    }
    std::vector<std::string> take(const std::string& name) {
        auto node=data.extract(name);
        if(node.empty()) return {};
        return std::move(node.mapped());
    }
    template<class T> void get(const std::string& name,T& target) {
        auto list=take(name);
        if(list.empty()) return;
        if(list.size()!=1) throw std::runtime_error("duplicate option "+name);
        if constexpr(std::is_same_v<T,std::string>) target=list.front();
        else {
            std::istringstream input(list.front());
            std::string extra;
            if(!(input>>target) || input>>extra || !std::isfinite(double(target)))
                throw std::runtime_error("invalid "+name+" value "+list.front());
        }
    }
    void finish() const {
        if(!data.empty()) throw std::runtime_error("unknown or inapplicable option "+data.begin()->first);
    }
};

struct Run {
    std::string type,output;
    int rank,size;
    Run(Options& args,int rank_,int size_) : rank(rank_),size(size_) {
        args.get("id_type",type);
        output=type+".csv";
        args.get("out",output);
        if(!args.input_path.empty() && std::filesystem::exists(output) &&
           std::filesystem::equivalent(args.input_path,output))
            throw std::runtime_error("output would overwrite input parameters");
    }
    void prepare() const {
        auto parent=std::filesystem::path(output).parent_path();
        if(!parent.empty()) std::filesystem::create_directories(parent);
    }
};

template<class P> void domain(Options& args,P& p,int& nr,int& nz,double& physical) {
    args.get("nr",nr);
    args.get("nz",nz);
    args.get("mass",p.M);
    args.get("length",p.L);
    args.get("rmin",p.rmin);
    args.get("quiet",p.quiet);
    args.get("physical-tol",physical);
    if(physical!=-1 && physical<=0) throw std::runtime_error("physical-tol must be positive");
}
template<class P> void seed(Options& args,P& p) {
    args.get("q",p.q);
    args.get("sigma",p.sigma);
    args.get("r0",p.r0);
}
inline int report(const Run& run,double h,double m,double limit) {
    const bool failed=limit>0 && std::max(h,m)>limit;
    if(run.rank==0) {
        std::cout<<run.type<<" -> "<<run.output<<"   M^2 max|H|="<<h
                 <<"   M^2 max|M|="<<m<<'\n';
        if(failed) std::cerr<<"Physical constraint tolerance exceeded. CSV retained.\n";
    }
    return failed ? 2 : 0;
}
} // namespace app
