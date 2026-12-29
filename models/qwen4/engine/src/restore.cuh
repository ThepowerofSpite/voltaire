#pragma once
// Benchmark only. Compare draft widths on one and the same physical
// prefill. Host memory is never dumped to disk. Save/restore is outside
// the timed regions. The first row measures prefill, later rows reuse
// the original count and timestamps and must not be counted afresh.
namespace vf {
struct Prefix {
    struct DeviceCopy {
        vector<Byte> model_state,history,carry,kv;
        void transfer(Engine& e,bool restore){
            e.select();
            auto copy=[&](vector<Byte>& data,void* address,size_t n){
                if(restore){
                    require(n==data.size(),"checkpoint shape");
                    check(cudaMemcpy(address,data.data(),n,cudaMemcpyHostToDevice),"restore checkpoint");
                }else{
                    data.resize(n);
                    check(cudaMemcpy(data.data(),address,n,cudaMemcpyDeviceToHost),"save checkpoint");
                }
            };
            copy(model_state,e.states,e.rec_bytes);
            copy(history,e.ple_history,vfhc::history_floats(e.slots)*4);
            copy(carry,e.carry,size_t(e.slots)*8192*4);
            copy(kv,e.qsa_pool,e.related_cache_bytes(10+e.draft));
        }
    } data[2];
    bool saved=false;
    vector<int> pos,cur;
    vector<vfhc::History> past;
    int tokens=0;long long start=0,finish=0;
    void transfer(Runtime& e,bool restore){
        require(e.draft&&e.layers==40&&restore==saved,"checkpoint requires full draft engine");
        e.sync();
#ifdef VF_TP
        data[1].transfer(*e.partner,restore);
#endif
        data[0].transfer(e,restore);
        saved=true;
    }
};
} // namespace vf
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
