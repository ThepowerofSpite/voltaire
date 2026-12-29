#pragma once
// Diagnostic for one public, single-sequence 8192-token prompt. Store no text,
// token IDs or weights. Gather a small sample from the true recurrent inputs
// and pre-gating outputs at three layer depths. Compiled out of timed builds.
namespace vftape {
constexpr int ncol=514;
static __global__ void pack(int h,const float* z,const float* gb,const float* y,float* dst){
    int n=blockIdx.x,i=threadIdx.x,j=h%vf::kh;
    float* row=dst+n*ncol;
    row[i]=z[n*vf::channels+j*128+i];
    row[128+i]=z[n*vf::channels+vf::hk+j*128+i];
    row[256+i]=z[n*vf::channels+vf::hv+h*128+i];
    row[384+i]=y[n*vf::hv+h*128+i];
    if(!i){row[512]=gb[n*vf::vh*2+h];row[513]=gb[n*vf::vh*2+vf::vh+h];}
}
inline void record(cudaStream_t s,int layer,int rank,int b,int t,int position,
                   const float* z,const float* gb,const float* y,float* temp){
    if(layer!=0&&layer!=18&&layer!=38)return;
    if(t==512 && b==1){
        int h=layer==0?0:layer==18?9:15;
        vf::require(rank==0||rank==1,"two rank tape");
        pack<<<t,128,0,s>>>(h,z,gb,y,temp);
        std::vector<float> data(size_t(t)*ncol);
        vf::check(cudaMemcpyAsync(data.data(),temp,data.size()*4,cudaMemcpyDeviceToHost,s),"sample recurrent data");
        vf::check(cudaStreamSynchronize(s),"recurrent sample");
        auto name="delta"+std::to_string(layer)+"r"+std::to_string(rank)+".f32";
        FILE* f=fopen(name.c_str(),position==0?"wbx":"ab");
        vf::require(f&&fwrite(data.data(),4,data.size(),f)==data.size()&&!fclose(f),"delta tape file");
    }
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
