#pragma once
// Benchmark-only adapter. Three active resident slots. Admit a fourth
// authenticated fresh prompt after eight decode steps. Preserve all three
// target rows needed by the next proposal. No speculative state is discarded.
#if !defined(VF_BURST) || !defined(VF_TP) || !defined(VF_PROMPT_LAB)
#error "mixed workload needs the two-rank streaming benchmark"
#endif
namespace vfmixed {
inline int mode=0;
constexpr int incoming=8192;
constexpr int lane=3;
struct Bank {
    float *saved[2]{};
    int rows=0;
    vector<int> prompts;
    void init(Runtime& e,int b,int width,int groups){
        need(b==3&&e.slots==4&&width==4&&groups==6&&e.limit==512&&e.C>=incoming+8,"mixed workload allocation");
        rows=b*width;
        for(int r=1;r>=0;r--){auto& q=*e.dev[r];q.select();saved[r]=q.mem.data<float>(size_t(rows)*8192);}
        prompts.resize(groups*incoming);
        ifstream src("../real/indexVFh1x8192.i32",ios::binary);
        need(bool(src.read((char*)prompts.data(),prompts.size()*4))&&src.peek()==EOF,"incoming stream corpus");
    }
    void keep(Runtime& e,bool restore){
        for(int r=1;r>=0;r--){
            auto& q=*e.dev[r];q.select();
            auto* src=restore?saved[r]:q.r;
            auto* dst=restore?q.r:saved[r];
            vf::check(cudaMemcpyAsync(dst,src,size_t(rows)*8192*4,cudaMemcpyDeviceToDevice,q.queue),"save live rows");
        }
    }
};
struct Trial {
    vfburst::Session arrival;
    vector<int> prompt;
    vfhc::History history{};
    int offset=0,segments=0,win=-1;
    long long arrive=0,finish=0,active=0;
    int index;
    explicit Trial(int k,const Bank& bank):index(k){
        auto it=bank.prompts.begin()+(k/5)*incoming;
        if(mode)prompt.assign(it,it+incoming);
    }
    void service(int round,Runtime& e,Bank& stash){
        if(!mode||round<8||offset==incoming)return;
        if(!offset){
            arrival.accept_all(index,1,incoming,1,prompt);
            arrive=dual::stamp();
        }
        const int budget=mode<=2?512:mode==3?256:128;
        long long start=dual::stamp();
        stash.keep(e,false);
        vf::PromptArithmetic arithmetic;
        do{
            int size=min(incoming-offset,budget);
            bool last=offset+size==incoming;
            e.hpos[0]=offset;e.hpending[0]=0;
            e.inputs(1,size,prompt.data()+offset,&history);
            e.target(1,size,lane,false,last);
            vf::feed_draft(e,1,size,lane);
            e.sync();
            offset+=size;segments++;
            if(last)win=e.hwinners[0];
        }while(mode==1 && offset<incoming);
        stash.keep(e,true);
        e.sync();
        active+=dual::stamp()-start;
        if(offset==incoming){
            need(win>=0&&win<248320,"missing incoming token");
            finish=dual::stamp();
            vector<vector<int>> next{{win}};
            arrival.publish(next);
        }
    }
    void close(){
        if(mode){
            need(finish>arrive&&offset==incoming&&segments>0,"incomplete arrival");
            arrival.complete("run"+to_string(index),"incoming.jsonl");
        }
        fprintf(stderr,"mixed batch=%d kind=%d pieces=%d arrival=%lld first=%lld active=%lld winner=%d\n",
           index,mode,segments,arrive,finish,active,win);
    }
};
} // namespace vfmixed
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
