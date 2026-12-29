// Picks the build of moe.cu that matches a layer's rate.
#include "bank.hpp"
namespace m5 {
vf::ExpertOp *make_moe_200(Bank&,int),*make_moe_225(Bank&,int),*make_moe_250(Bank&,int),*make_moe_275(Bank&,int),*make_moe_300(Bank&,int);
static vf::ExpertOp* build_for(Bank& b,int i,int rate100) {
    switch(rate100) { case 200: return make_moe_200(b,i); case 225: return make_moe_225(b,i); case 250: return make_moe_250(b,i); case 275: return make_moe_275(b,i); case 300: return make_moe_300(b,i); }
    return nullptr;
}
vf::ExpertOp *make_guest_200(Bank&,vf::ExpertOp&),*make_guest_225(Bank&,vf::ExpertOp&),*make_guest_250(Bank&,vf::ExpertOp&),*make_guest_275(Bank&,vf::ExpertOp&),*make_guest_300(Bank&,vf::ExpertOp&);
vf::ExpertOp* make_guest(Bank& b,vf::ExpertOp& home) {
    for(auto& e:expert_files()) if(e.layer==home.layer()) switch(e.rate100) { case 200: return make_guest_200(b,home); case 225: return make_guest_225(b,home); case 250: return make_guest_250(b,home); case 275: return make_guest_275(b,home); case 300: return make_guest_300(b,home); }
    vf::fail("layer "+std::to_string(home.layer())+": no guest for it");
}
vf::ExpertOp* make_moe(Bank& b,int i) {
    for(auto& e:expert_files()) if(e.layer==i) if(auto* x=build_for(b,i,e.rate100)) {
        if(x->record_bytes()!=e.record_bytes||x->count()!=e.records) vf::fail("layer "+std::to_string(i)+": the expert build does not match its file");   // the sizes come from the weight index
        return x;
    }
    vf::fail("layer "+std::to_string(i)+": no expert build for it");
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
