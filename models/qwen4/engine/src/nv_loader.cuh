#pragma once
#if !defined(VF_TP)
#error Build the NVFP4 expert path with VF_TP
#endif
#include "model.hpp"
#include "expert/nv4/nv4.cuh"
#include <cmath>

// Optional expert replacement for the pinned RadixArk release. Other GGUF
// tensors and the CPU PLE table stay untouched for a controlled comparison.
// Scales belong to the original matrices, never recompute them per rank.
namespace vf { namespace rad {
using namespace vfexpert::nv4;
struct Meta {const char* file;size_t bytes,header;const char* hash;};
struct Range {int shard,first;size_t weight,scale,global;};
#include "nv_index.inl"
static_assert(sizeof(matrix_order)/sizeof(*matrix_order)==40*3*256);
struct Bundle {
    Matrix q[3]{};
    const uint16_t* f[3]{};
};
struct Reader {
    std::unique_ptr<File> file[6];
    explicit Reader(const string& prefix,bool draft){
        for(int i=0;i<5+draft;i++){
            auto& m=shards[i];
            file[i]=std::make_unique<File>((prefix+m.file).c_str());
            require(file[i]->n==m.bytes&&file[i]->hash(m.header)==m.hash,"RadixArk header/length mismatch");
        }
    }
    static void split(Byte* out,const Byte* src,int rank,size_t per_half,bool down){
        // Gate and up own half the rows. Down owns half of EACH row.
        const int bands=down?2048:1;
        size_t width=per_half/bands;
        require(width*bands==per_half,"radix rank stride");
        for(int r=0;r<bands;r++)
            memcpy(out+width*r,src+width*(2*r+rank),width);
    }
    void read(int rank,int layer,int op,Byte* dest){
        for(int expert=0;expert<256;expert++){
            if(layer==40){
                size_t start=op==2 ? mtp_down+expert*(bf16_bytes/128) :
                                    mtp_gu+(expert*2+op)*(bf16_bytes/128);
                const auto* src=file[5]->at(start,bf16_bytes/128);
                split(dest+expert*(bf16_bytes/256),src,rank,bf16_bytes/256,op==2);
                continue;
            }
            int id=matrix_order[(3*layer+op)*256+expert];
            auto* run=&runs[0];
            for(auto& c:runs)if(c.first<=id)run=&c;
            const File& f=*file[run->shard];
            size_t i=id-run->first;
            auto* w=f.at(run->weight+i*524288,524288);
            auto* s=f.at(run->scale+i*65536,65536);
            auto* g=f.at(run->global+i*8,4);
            split(dest+expert*(weight_bytes/256),w,rank,weight_bytes/256,op==2);
            split(dest+weight_bytes+expert*(scale_bytes/256),s,rank,scale_bytes/256,op==2);
            float a;memcpy(&a,g,4);
            require(std::isfinite(a)&&a>0.f,"radix weight_scale_2");
            memcpy(dest+weight_bytes+scale_bytes+expert*4,g,4);
        }
    }
};
struct Experts {
    const char* prefix=getenv("VF_NV4_PREFIX");
    int mode=option("VF_NV4_MODE",10);
    int mtp=option("VF_NV4_MTP",0);
    Bundle block[41]{};
    bool enabled(int layer)const{
        return prefix&&layer>=0&&(layer<40||(layer==40&&mtp));
    }
    template<class Arena,class Stream> void load(int rank,int nl,bool draft,Arena& mem,Stream& queue){
        if(!prefix)return;
        require(rank==0||rank==1,"radix rank");
        require(mtp==0||mtp==1,"radix MTP mode");
        bool bf=draft&&mtp;
        Reader files(prefix,bf);
        vector<Byte> stage(bf?bf16_bytes:matrix_bytes);
        for(int i=0;i<nl+bf;i++)for(int op=0;op<3;op++){
            size_t bytes=i==40?bf16_bytes:matrix_bytes;
            files.read(rank,i,op,stage.data());
            Byte* v=mem.take(bytes);
            check(cudaMemcpyAsync(v,stage.data(),bytes,cudaMemcpyHostToDevice,queue),"RadixArk upload");
            queue.sync();
            if(i==40)block[i].f[op]=(const uint16_t*)v;
            else block[i].q[op]={v,v+weight_bytes,(const float*)(v+weight_bytes+scale_bytes)};
        }
        fprintf(stderr,"loaded nv4 target=%d layers, BF16 draft experts=%d, mode=%d, rank=%d\n",nl,int(bf),mode,rank);
    }
    void feed(cudaStream_t s,int layer,int n,const float* x,const int* ids,float* out,void* aux){
        const auto& a=block[layer];
        Mode m=Mode(mode);
        if(mode==10||mode==11){
            m=n<=16?Mode::twofold:Mode::twofold_wide;
            if(layer==40)m=Mode::twofold_wide;
            if(mode==10&&n>=64)m=Mode::tensor;
        }
        if(layer==40)launch_bf16(s,n,x,ids,a.f[0],a.f[1],a.f[2],out,aux,m);
        else launch(s,n,x,ids,a.q[0],a.q[1],a.q[2],out,aux,m);
    }
};
} } // vf::rad
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
