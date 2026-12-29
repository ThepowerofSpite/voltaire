#pragma once
// Build with VF_TOKEN_TRACE for the short, warm diagnostic only. Graph
// captures enqueue the snapshot kernel, they do not log static route IDs.
// NVTX ranges denote CPU dispatch, never GPU elapsed time.
#if defined(VF_TOKEN_TRACE) || defined(VF_PREFILL_TRACE)
#if !defined(VF_TP) || defined(VF_NV4)
#error "VFT1 requires the split IQ model"
#endif
#if defined(VF_TOKEN_TRACE) && defined(VF_PREFILL_TRACE)
#error "Use one capture mode per diagnostic"
#endif
#include "expert/token_trace.cuh"
#include "expert/prefill_trace.cuh"
#include <nvtx3/nvToolsExt.h>
#include <cuda_profiler_api.h>
#define VF_WORKER_EVENTS
namespace vfprobe {
inline bool tracing=false;
inline int step=-1;
struct Range {
    bool live;
    explicit Range(const char* tag,int layer=-1,int rank=-1):live(tracing){
        if(!live)return;
        char label[128];
        if(layer<0)snprintf(label,sizeof label,"VF/s%d/%s",step,tag);
        else snprintf(label,sizeof label,"VF/s%d/r%d/l%d/%s",step,rank,layer,tag);
        nvtxRangePushA(label);
    }
    Range(const Range&)=delete;
    ~Range(){if(live)nvtxRangePop();}
};
}
#define VF_LABEL2(a,b) a##b
#define VF_LABEL(a,b) VF_LABEL2(a,b)
#define VF_SCOPE(...) ::vfprobe::Range VF_LABEL(vf_trace_,__LINE__)(__VA_ARGS__)
#else
#define VF_SCOPE(...) ((void)0)
#endif
#if defined(VF_BURST) && !defined(VF_WORKER_EVENTS)
#define VF_WORKER_EVENTS
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
