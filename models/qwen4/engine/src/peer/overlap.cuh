#pragma once
#include "lossless.cuh"
#include "../mm.cuh"
namespace vflink {
// One entry per device. The original FF output remains readable while
// the shared expert runs. Receive into the otherwise idle upper half of y.
// Precondition: the preceding attention join is already enqueued locally.
static __global__ void send_raw(const uint4* src,uint4* dst){
    int i=blockIdx.x*256+threadIdx.x;dst[i]=src[i];
}
struct Overlap {
    cudaStream_t tx{};
    cudaEvent_t source{},sent{};
    int rank=-1;
    void init(int device){
        rank=device;
        vf::check(cudaStreamCreateWithFlags(&tx,cudaStreamNonBlocking),"FF transfer stream");
        vf::check(cudaEventCreateWithFlags(&source,cudaEventDisableTiming),"FF partial ready");
        vf::check(cudaEventCreateWithFlags(&sent,cudaEventDisableTiming),"FF send complete");
    }
    void release(){
        if(tx)cudaStreamDestroy(tx);
        if(source)cudaEventDestroy(source);
        if(sent)cudaEventDestroy(sent);
        tx=nullptr;source=sent=nullptr;
    }
    // Use on eager prefill only. 1 raw DMA, 2 packed DMA, 3 packed
    // direct stores, 5 raw direct stores. 4 serial DMA is a benchmark control.
    void start(cudaStream_t compute,int n,const float* partial,float* peer_inbox,int mode=1,
               U* scratch=nullptr,U base=109u<<23){
        vf::require(n>0&&rank>=0&&rank<2&&partial&&peer_inbox&&tx,"FF transfer input");
        vf::check(cudaEventRecord(source,compute),"FF record");
        vf::check(cudaStreamWaitEvent(tx,source,0),"FF transmit wait");
        if(mode==1||mode==4){
            vf::check(cudaMemcpyPeerAsync(peer_inbox,1-rank,partial,rank,std::size_t(n)*cols*sizeof(float),tx),"FF raw copy");
        }else if(mode==2){
            vf::require(scratch,"FF packed staging");
            compress<<<n,256,0,tx>>>(partial,scratch,base);
            vf::check(cudaMemcpyPeerAsync(peer_inbox,1-rank,scratch,rank,std::size_t(n)*1792*sizeof(U),tx),"FF packed copy");
        }else if(mode==3){
            compress<<<n,256,0,tx>>>(partial,reinterpret_cast<U*>(peer_inbox),base);
        }else if(mode==5){
            send_raw<<<n*2,256,0,tx>>>(reinterpret_cast<const uint4*>(partial),reinterpret_cast<uint4*>(peer_inbox));
        }else vf::require(false,"FF transfer mode");
        vf::check(cudaEventRecord(sent,tx),"FF transmission");
    }
    // Call after enqueuing the independent shared expert, before marking
    // the current FF layer ready for the remote consumer.
    void finish(cudaStream_t compute){
        vf::check(cudaStreamWaitEvent(compute,sent,0),"FF wait send");
    }
};
} // namespace vflink
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
