#pragma once
// Slot compaction is opt-in. Move only persistent state and the most recent
// verified rows (used by the next draft). All other data is scratch, or is
// uploaded from reordered host arrays before the next graph launch.
namespace vf {
struct SlotPart {
    uint4* base;
    unsigned stride;
};
static __global__ void copy_slot(const SlotPart* parts,int dst,int src){
    const auto p=parts[blockIdx.y];
    const uint4* from=p.base+src*p.stride;
    uint4* to=p.base+dst*p.stride;
    for(unsigned j=blockIdx.x*blockDim.x+threadIdx.x;j<p.stride;j+=blockDim.x*gridDim.x)
        to[j]=from[j];
}
struct SlotMover {
    SlotPart* desc[2]{};
    int count[2]{};
    Engine* dev[2]{};
    void setup(int rank,Engine& e,int width){
        dev[rank]=&e;e.select();
        require(e.slots>=2,"slot compaction needs multiple slots");
        vector<SlotPart> parts;
        auto add=[&](void* p,size_t bytes){
            require((uintptr_t(p)&15u)==0&&bytes>0&&bytes%16==0&&bytes/16<=UINT_MAX/e.slots,
                    "slot copy layout");
            parts.push_back({(uint4*)p,unsigned(bytes/16)});
        };
        if(e.draft){
            add(e.r,size_t(width)*8192*4);
            add(e.carry,size_t(8192)*4);
        }
        add(e.ple_history,vfhc::history_floats(1)*4);
        auto plan=vfqsa::detail::plan(e.slots,1,e.C,qsa_heads);
        size_t kv=size_t(qsa_heads)*plan.G*4*256*2;
        require(plan.v==plan.k+kv*e.slots&&plan.pk==plan.v+kv*e.slots,"slot K/V stride");
        for(int i=0;i<e.layers+e.draft;i++){
            auto& a=e.layer[i];
            if(a.linear){
                add(a.rec.state,vh*128*128*4);
                add(a.rec.history,conv_ring*channels*4);
                add(a.rec.tail_k,tails*hk*4);
                add(a.rec.tail_u,tails*hv*4);
                add(a.rec.tail_g,tails*vh*4);
            }else if(e.static_qsa){
                add(a.cache+plan.k,kv);add(a.cache+plan.v,kv);
            }else{
                // Read actual physical strides from the two neighboring
                // slot layouts. Handles raw, mixed-depth and hybrid rings.
                auto cfg=vflayer::select(vflayer::settings(),i);
                auto x=vflayer::layout(cfg,1,1,e.C,qsa_heads,0,e.slots);
                auto y=vflayer::layout(cfg,1,1,e.C,qsa_heads,1,e.slots);
                require(x.p.cache&&x.p.cache==y.p.cache&&x.cold==y.cold&&!x.p.tiered,"slot cache");
                for(int s=2;s<e.slots;s++){
                    auto z=vflayer::layout(cfg,1,1,e.C,qsa_heads,s,e.slots);
                    require(z.p.k-x.p.k==size_t(s)*(y.p.k-x.p.k)&&
                            z.p.v-x.p.v==size_t(s)*(y.p.v-x.p.v)&&
                            z.p.pk-x.p.pk==size_t(s)*(y.p.pk-x.p.pk)&&
                            z.p.rk-x.p.rk==size_t(s)*(y.p.rk-x.p.rk),"uniform slot cache stride");
                    if(x.cold){
                        require(z.ck-x.ck==size_t(s)*(y.ck-x.ck)&&
                                z.cv-x.cv==size_t(s)*(y.cv-x.cv)&&
                                z.ks-x.ks==size_t(s)*(y.ks-x.ks)&&
                                z.vs-x.vs==size_t(s)*(y.vs-x.vs),"uniform cold cache stride");
                    }
                }
                size_t edge=0;
                auto part=[&](size_t first,size_t second){
                    require(first>=edge&&second>first&&first+e.slots*(second-first)<=x.p.cache,"cache stride");
                    edge=first+e.slots*(second-first);
                    add(a.cache+first,second-first);
                };
                part(x.p.k,y.p.k);part(x.p.v,y.p.v);
                part(x.p.pk,y.p.pk);part(x.p.rk,y.p.rk);
                if(x.cold){
                    part(x.ck,y.ck);part(x.cv,y.cv);
                    part(x.ks,y.ks);part(x.vs,y.vs);
                }
            }
        }
        count[rank]=int(parts.size());
        desc[rank]=e.mem.data<SlotPart>(parts.size());
        e.upload(desc[rank],parts.data(),parts.size());e.sync();
    }
    void init(Runtime& e,int width){
#ifdef VF_TP
        setup(1,*e.partner,width);
#endif
        setup(0,e,width);
    }
    void move(int dst,int src){
        require(dst>=0&&src>=0&&src!=dst&&std::max(src,dst)<dev[0]->slots,"slot move");
        for(int r=splits-1;r>=0;r--){
            auto& e=*dev[r];e.select();
            copy_slot<<<dim3(32,count[r]),256,0,e.queue>>>(desc[r],dst,src);
        }
    }
};
} // namespace vf
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
