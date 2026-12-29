#pragma once
// One immutable cached checkpoint for the voluntary offline fork experiment.
// Its namespace is one Benchmark, one engine/model/overlay, one prefix at
// absolute position zero and an explicit isolation epoch. No cross-user keys.
#ifdef VF_FORK_STORE
namespace vf {
struct ForkStore {
    int mode=0;
    struct Slice {void* original;Byte* snapshot;size_t bytes;};
    vector<Slice> part[2];
    size_t bytes[2]{};
    vector<int> key;
    Runtime* owner=nullptr;
    vfhc::History history;
    int epoch=0;
    void init(Runtime& runner,const SlotMover& src,int requested){
        require(requested==1||requested==2,"fork memory must be device or pinned host");
#ifdef VF_COLD_ALIAS
        require(!vfcold::positions(),"shared cold aliases need their own immutable owner");
#endif
        require(runner.draft&&runner.layers==40,"expected 40-layer MTP engine");
        mode=requested;owner=&runner;
        for(int r=splits-1;r>=0;--r){
            auto& e=*src.dev[r];e.select();
            require(src.count[r]>2,"missing persistent ranges");
            vector<SlotPart> desc(src.count[r]);
            check(cudaMemcpy(desc.data(),src.desc[r],desc.size()*sizeof(SlotPart),cudaMemcpyDeviceToHost),"read snapshot ranges");
            // At a prefill boundary, the first descriptor (r) is scratch.
            // feed_draft already saved the last target representation in carry.
            require(desc[0].base==reinterpret_cast<uint4*>(e.r)&&desc[1].base==reinterpret_cast<uint4*>(e.carry),
                    "unknown order in fork descriptors");
            for(size_t j=1;j<desc.size();j++)bytes[r]+=size_t(desc[j].stride)*16;
            if(mode==1){
                size_t free=0,total=0;
                check(cudaMemGetInfo(&free,&total),"fork free memory");
                require(free>bytes[r]+(128ull<<20),"insufficient fork memory. Try VF_FORK_STORE=2");
            }
            Byte* image=mode==1?e.mem.take(bytes[r]):e.host.data<Byte>(bytes[r]);
            size_t offset=0;
            for(size_t j=1;j<desc.size();j++){
                auto n=size_t(desc[j].stride)*16;
                part[r].push_back({desc[j].base,image+offset,n});offset+=n;
            }
            require(offset==bytes[r],"snapshot size");
            fprintf(stderr,"fork_memory rank=%d mode=%d bytes=%zu parts=%zu\n",r,mode,bytes[r],part[r].size());
        }
    }
    bool match(Runtime& e,const vector<int>& tokens,int n,int scope)const{
        return mode&&owner==&e&&scope==epoch&&n>0&&key.size()==size_t(n)&&tokens.size()>=key.size()&&
               std::equal(key.begin(),key.end(),tokens.begin());
    }
    void transfer(Runtime& e,SlotMover& slots,bool restore,const vector<int>& tokens,int n,int scope,vfhc::History& past){
        require(mode&&owner==&e&&n>0&&size_t(n)<=tokens.size(),"snapshot contract");
        if(restore)require(match(e,tokens,n,scope),"invalid fork key");
        if(!restore)key.clear();
        for(int r=splits-1;r>=0;--r){
            auto& device=*slots.dev[r];device.select();
            auto kind=mode==1?cudaMemcpyDeviceToDevice:restore?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost;
            for(auto& item:part[r]){
                void* a=item.original;
                void* b=item.snapshot;
                check(cudaMemcpyAsync(restore?a:b,restore?b:a,item.bytes,kind,device.queue),"transfer immutable fork");
            }
        }
        e.sync();
        if(restore)past=history;
        else{
            history=past;epoch=scope;
            key.assign(tokens.begin(),tokens.begin()+n);
        }
    }
};
} // namespace vf
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
