#pragma once
#include "model.hpp"
namespace vf {
// A split is regular in the packed byte stream. For example each QKVZ input
// projection has six 2048-row groups (Q K V0 V1 Z0 Z1). Split each group to
// retain h % 16 for the recurrent Q/K lookup. K-dimension splits keep whole
// GGUF blocks so that scales and outlier metadata move with their codes.
struct Slice {
    int bands=0;
    bool reduce_k=false;
    size_t span(const Weight& w)const{
        require(bands>0&&w.bytes%(2*bands)==0,"rank stride");return w.bytes/(2*bands);
    }
    void shape(Weight& w) const {
        if(!bands)return;
        (void)span(w);
        if(reduce_k){require(!(w.k&1),"K split");w.k/=2;}
        else{require(!(w.m&1),"row split");w.m/=2;}
        w.bytes/=2;
    }
    void copy(const Weight& w,int rank,Byte* data) const{
        require(rank==0||rank==1,"invalid tensor rank");
        size_t n=span(w);
        for(int i=0;i<bands;i++)
            memcpy(data+size_t(i)*n,w.host+(size_t(i)*2+rank)*n,n);
    }
};
inline Slice partition(const string& name,const Weight& w,int rank){
    if(rank<0)return {};
    if(name=="output.weight")return {1,false};
    if(name.rfind("blk.",0))return {};
    const string s=name.substr(name.find('.',4)+1);
    if(s=="attn_qkv_gate.weight")return {6,false};
    if(s=="ssm_beta_alpha.weight"||s=="ssm_conv1d.weight")return {4,false};
    if(s=="ssm_dt.bias"||s=="ssm_a")return {2,true};
    if(s=="ssm_out.weight")return {2*w.m,true};
    if(s=="attn_q.weight"||s=="attn_k.weight"||s=="attn_v.weight")return {1,false};
    if(s=="attn_output.weight")return {w.m,true};
    if(s=="ffn_gate_exps.weight"||s=="ffn_up_exps.weight")return {w.l,false};
    if(s=="ffn_down_exps.weight")return {w.m*w.l,true};
    return {};
}
} // vf
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
