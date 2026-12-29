// Resident experts and the rest on demand: the loader's ExpertStore and Streamer (tools/loader, m5-qwen) behind vf::ExpertSource.
#include "bank.hpp"
#include "../../tools/loader/loader.cuh"
#include <array>
#include <atomic>
#include <chrono>
#include <mutex>
#include <set>
namespace m5 {
namespace { struct Tap { int chunk=0,convs=0; bool on=false; std::map<int,uint16_t*> ids; std::map<int,std::vector<std::array<int,2>>> had; } tap; }   // had: position and rows of what each place holds
void tap_open(int convs,int chunk) { tap.chunk=chunk; tap.convs=convs; tap.on=true; for(auto& f:expert_files()) { uint16_t* p; VCK(cudaHostAlloc(&p,size_t(convs)*TAP_CHUNKS*chunk*10*2,cudaHostAllocPortable)); tap.ids[f.layer]=p; tap.had[f.layer].assign(size_t(convs)*TAP_CHUNKS,{0,0}); } }
void tap_forget(int layer,int conv) { for(int k=0;k<TAP_CHUNKS;++k) tap.had.at(layer)[size_t(conv)*TAP_CHUNKS+k]={0,0}; }
uint16_t* route_tap(int layer,int conv,int,int T) { if(!tap.on||T<=TAP_ROWS) return nullptr; auto* h=&tap.had.at(layer)[size_t(conv)*TAP_CHUNKS]; int k=0,last=0; for(int i=0;i<TAP_CHUNKS;++i) { last=std::max(last,h[i][0]); if(h[i][0]<h[k][0]) k=i; } h[k]={last+1,T}; return tap.ids.at(layer)+(size_t(conv)*TAP_CHUNKS+k)*tap.chunk*10; }
size_t tap_fold(int layer,int conv,std::vector<double>& uses) { uses.assign(512,0); auto h=tap.had.at(layer); std::vector<std::array<int,3>> v; for(int k=0;k<TAP_CHUNKS;++k) { auto x=h[size_t(conv)*TAP_CHUNKS+k]; if(x[1]) v.push_back({-x[0],x[1],k}); } std::sort(v.begin(),v.end()); size_t rows=0;
    for(auto [serial,T,k]:v) { if(rows>=TAP_WANT) break; const uint16_t* p=tap.ids.at(layer)+(size_t(conv)*TAP_CHUNKS+k)*tap.chunk*10; for(int j=0;j<T*10;++j) { if(p[j]>=512) vf::fail("a recorded expert id is out of range"); uses[p[j]]+=1; } rows+=T; }
    if(rows) for(auto& u:uses) u/=rows; return rows; }
namespace {
namespace L=vf::loader;
std::vector<std::pair<int,int>> read_priority(const std::string& path) {   // text, one "layer expert" per line, most valuable first
    std::vector<std::pair<int,int>> v; FILE* f=fopen(path.c_str(),"r"); int l,e; if(!f) vf::fail("priority list "+path); while(fscanf(f,"%d %d",&l,&e)==2) v.push_back({l,e}); fclose(f); if(v.empty()) vf::fail("empty priority list "+path); return v;
}
struct Stored : ResidentExperts {
    L::ExpertStore store; L::Streamer ring; int slots; struct Held { vf::ExpertOp* op; int expert,slot; }; std::vector<Held> held;   // in use by the block being run
    // With two host threads (VF_CROSS: this card's own blocks and guests of the other card) one block at a time is between provide() and release(). There are only launches in between, none waits for the other
    // thread, so nobody can wait for ever; a full ring then waits for work that is already launched.
    std::mutex door; const bool two; std::atomic<const vf::ExpertOp*> inside{nullptr}; std::chrono::steady_clock::time_point since;
    std::vector<int> users; std::vector<cudaEvent_t> last;                 // the check, apart from the streamer's own books. Per slot: blocks that were given it and have not launched their work yet; when the last such work is done
    Stored(vf::Gpu& g,const std::string& model,const std::string& vft,const std::string& priority,int stage,int cut,size_t budget,int n,const std::vector<int>& layers,bool two_threads)
        :store(g.id,model,budget,stage,read_priority(priority),8,vft,".vft",cut,layers),ring(g.id,store,n),slots(n),two(two_threads),users(n),last(two_threads ? n : 0) {
        for(auto& e:last) VCK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
        if(!layers.empty()) for(auto [layer,expert]:read_priority(priority)) if(std::find(layers.begin(),layers.end(),layer)==layers.end()) vf::fail("the list "+priority+" names layer "+std::to_string(layer)+", whose experts are not on this card: it is not a list for VF_CROSS");
        if(!store.incomplete().empty()) vf::fail("expert files are missing"); hot=store.slab_used(); cold=store.pinned_bytes(); cold_records=store.cold().size();
        check_cold(stage,cold_per_layer(priority,stage,cut,budget,layers)); }
    std::map<int,int> most;                                                // per layer: most cold experts one step asked for
    // One step may ask for every cold expert of a layer, and they all need a slot at once. So no layer may have more of them than the ring has slots; refused here, not in the middle of a text.
    void check_cold(int stage,const std::map<int,int>& forecast) const {
        std::map<int,int> count;
        for(auto [layer,expert]:store.cold()) ++count[layer];
        if(count!=forecast) vf::fail("GPU part "+std::to_string(stage)+": the loader filled the card otherwise than cold_per_layer() says");
        std::string bad;
        for(auto [layer,n]:count) if(n>slots) bad+=" layer "+std::to_string(layer)+" has "+std::to_string(n)+",";
        if(bad.empty()) return;
        bad.back()='.';
        vf::fail("GPU part "+std::to_string(stage)+": too many experts are not resident:"+bad+" The ring holds "+std::to_string(slots)
            +". Use a list that puts the best experts of every layer first, or leave more memory for resident experts");
    }
    // Inside Stored. Cache a prefix of the loader's ordered cold list. The
    // pinned records remain authoritative. Trades update that list in place
    // and may touch only the uncached suffix, so removing a slab needs no
    // PCIe writeback. The scheduler drains both cards before changing it.
    struct Slab { char* base; size_t first; };
    std::vector<Slab> slabs;
    std::vector<std::vector<char*>> mirrors;
    size_t cached = 0;

    char* mirror(int layer, int expert) const {
        return size_t(layer) < mirrors.size() && !mirrors[layer].empty()
            ? mirrors[layer][expert] : nullptr;
    }
    char* resident(int layer, int expert) const {
        if (auto* p = mirror(layer, expert)) return p;
        return store.dev(layer, expert);
    }
    void release_slab() {
        auto slab = slabs.back();
        while (cached > slab.first) {
            auto [l,e] = store.cold()[--cached];
            if (!mirror(l,e) || !store.host(l,e)) vf::fail("expert mirror lost its backing");
            mirrors[l][e] = nullptr;
        }
        VCK(cudaFree(slab.base));
        slabs.pop_back();
    }
    bool resize_experts(size_t kv, cudaStream_t st) override {
        const auto want = expert_slabs(kv);
        const auto before = slabs.size();
        const auto& cold_list = store.cold();
        while (slabs.size() > want) release_slab();
        while (slabs.size() < want && cached < cold_list.size()) {
            size_t free, total;
            VCK(cudaMemGetInfo(&free, &total));
            if (free < slab_bytes + (size_t(192) << 20)) break;
            char* base = nullptr;
            auto status = cudaMalloc(&base, slab_bytes);
            if (status == cudaErrorMemoryAllocation) {
                cudaGetLastError(); // optional allocation, keep streaming instead
                break;
            }
            VCK(status);
            slabs.push_back({base,cached});
            size_t offset = 0;
            while (cached < cold_list.size()) {
                auto [l,e] = cold_list[cached];
                const auto stride = store.record_stride(l);
                if (stride > slab_bytes) vf::fail("expert exceeds mirror slab");
                if (offset + stride > slab_bytes) break;
                if (mirrors.size() <= size_t(l)) mirrors.resize(l+1);
                if (mirrors[l].empty()) mirrors[l].resize(store.n_records(l));
                if (resident(l,e) || !store.host(l,e)) vf::fail("bad cold expert");
                VCK(cudaMemcpyAsync(base+offset,store.host(l,e),store.record_bytes(l),
                                    cudaMemcpyHostToDevice,st));
                mirrors[l][e] = base+offset;
                offset += stride;
                ++cached;
            }
        }
        if (before == slabs.size()) return false;
        VCK(cudaStreamSynchronize(st));
        fprintf(stderr,"[experts] card=%d kv=%zu extra=%zu records=%zu\n",
                store.device(),kv,slabs.size()*slab_bytes,cached);
        return true;
    }

    ~Stored() {
        VCK(cudaSetDevice(store.device()));
        while (!slabs.empty()) release_slab();
        for(auto& e:last) cudaEventDestroy(e);
        printf("RING, most cold experts of a layer asked for at once (%d slots):",slots);
        for(auto [layer,n]:most) printf(" L%d %d",layer,n);
        printf("\n");
    }
    std::vector<std::array<int,3>> choose(const std::map<int,std::vector<double>>& uses,double margin) override {
        std::vector<std::pair<double,std::array<int,3>>> v;
        for(auto& [l,n]:uses) { std::vector<int> in,out; for(int e=0;e<store.n_records(l);++e) if (!mirror(l,e)) (store.is_hot(l,e) ? in : out).push_back(e);
            std::stable_sort(in.begin(),in.end(),[&](int a,int b) { return n[a]<n[b]; }); std::stable_sort(out.begin(),out.end(),[&](int a,int b) { return n[a]>n[b]; });
            for(size_t i=0;i<std::min(in.size(),out.size())&&n[out[i]]>n[in[i]]+margin;++i) v.push_back({n[in[i]]-n[out[i]],{l,in[i],out[i]}}); }
        std::stable_sort(v.begin(),v.end(),[](auto& a,auto& b) { return a.first<b.first; }); std::vector<std::array<int,3>> t; for(auto& x:v) t.push_back(x.second); return t; }
    void trade(const std::vector<std::array<int,3>>& v,bool check) override { g_sync(); store.trade(v,check); }
    void g_sync() { VCK(cudaStreamSynchronize(ring.copy_stream())); }     // an expert on its way for the next layer is read from the memory a trade writes
    void attach(vf::ExpertOp& e,cudaStream_t st) override { std::vector<const uint8_t*> p(e.count()); for(int i=0;i<e.count();++i) p[i]=reinterpret_cast<const uint8_t*>(resident(e.layer(),i)); e.set_all(p,st); }
    std::map<int,size_t> w1_off;
    void provide(vf::ExpertOp& e,cudaStream_t st) override {
        const std::vector<int> need=e.missing(); if(need.empty()) { e.set_waits(false,nullptr,nullptr); return; }   // waits for the routing result, outside the lock
        if(two) { const auto t=std::chrono::steady_clock::now(); door.lock(); inside=&e; since=std::chrono::steady_clock::now(); waited+=std::chrono::duration<double>(since-t).count(); ++entered; }
        most[e.layer()]=std::max(most[e.layer()],int(need.size()));
        if(int(need.size())>slots) vf::fail("layer "+std::to_string(e.layer())+" needs "+std::to_string(need.size())+" cold experts at once, the ring holds "+std::to_string(slots));
        std::vector<bool> there(need.size()); for(size_t i=0;i<need.size();++i) there[i]=ring.resident(e.layer(),need[i]);
        const size_t w1b=e.w1_bytes(); if(w1b) w1_off[e.layer()]=w1b;
        const auto sf=ring.fetch_split(e.layer(),need,w1b); const auto& got=sf.items; std::vector<bool> taken(slots); vf::ExpertOp::Pointers now;
        for(size_t i=0;i<need.size();++i) {
            if(got[i].slot<0||taken[got[i].slot]) vf::fail("the streamer gave one slot to two experts"); taken[got[i].slot]=true;    // guards against eviction inside one fetch
            now.push_back({need[i],reinterpret_cast<const uint8_t*>(got[i].ptr)}); held.push_back({&e,need[i],got[i].slot}); ++requests; if(!there[i]) { ++copies; copied+=e.record_bytes(); }
            if(!two) continue;
            const int s=got[i].slot;
            if(!there[i]) { ++refills; if(users[s]>0||cudaEventQuery(last[s])!=cudaSuccess) ++faults; }   // a new expert goes where another one is still needed. The streamer takes a slot only after the host saw its last use done, and its copy waits for nothing: a use not yet done here is always a fault
            ++users[s]; mine[&e].push_back(s);
        }
        e.set_some(now,st);
        e.set_waits(true,sf.ev_w1,sf.ev_w2);
        if(!two&&look_ahead&&int(need.size())>=AHEAD_FROM) { wanted[e.layer()]=need; ahead(e.layer()); }
    }
    std::map<int,std::vector<int>> wanted;                                 // per layer: the cold experts the last prompt chunk used
    void ahead(int layer) {
        auto next=wanted.upper_bound(layer); if(next==wanted.end()) next=wanted.begin(); if(next->first==layer) return;
        std::vector<int> v; for(int x:next->second) if(!resident(next->first,x)&&!ring.resident(next->first,x)) v.push_back(x);
        v.resize(std::min<size_t>(v.size(),ring.spare())); if(v.empty()) return;
        const size_t w1b=w1_off.count(next->first) ? w1_off[next->first] : 0; for(auto& f:ring.fetch_split(next->first,v,w1b).items) ring.record_use(f.slot,ring.copy_stream());   // free again once it has arrived; provide() claims it anew
        early+=v.size();
    }
    std::map<const vf::ExpertOp*,std::vector<int>> mine;                   // slots each block was given, for the check
    void release(vf::ExpertOp& e,cudaStream_t st) override {
        if(two&&inside!=&e) return;                                 // this block had nothing to fetch; what is held belongs to the other thread
        if(two) { for(const Held& h:held) VCK(cudaEventRecord(last[h.slot],st)); for(int s:mine[&e]) --users[s]; mine[&e].clear(); }   // before the streamer's event: when that one is done, so is this
        vf::ExpertOp::Pointers gone; for(const Held& h:held) { ring.record_use(h.slot,st); if(h.op==&e) gone.push_back({h.expert,nullptr}); } e.set_some(gone,st);
        held.clear();
        if(two) { held_for+=std::chrono::duration<double>(std::chrono::steady_clock::now()-since).count(); inside=nullptr; door.unlock(); }
    }
};
}
ResidentExperts* make_resident_experts(vf::Gpu& g,const std::string& model,const std::string& vft,const std::string& priority,int stage,int cut,size_t budget,int slots,const std::vector<int>& layers,bool two_threads) {
    g.use();
    size_t card_slot=0,card_all=0;
    for(auto& f:expert_files()) {
        const bool mine=layers.empty() ? (f.layer>cut)==(stage==1) : std::find(layers.begin(),layers.end(),f.layer)!=layers.end();
        if(!mine) continue;
        const size_t st=(f.record_bytes+255)&~size_t(255);
        card_slot=std::max(card_slot,st);
        card_all+=st*f.records;
    }
    const size_t global_slot=ring_slot_bytes();
    if(card_slot>0 && card_slot<global_slot && budget<card_all) {
        const size_t saved=size_t(slots)*(global_slot-card_slot);
        budget=std::min(card_all,budget+saved);
    }
    return new Stored(g,model,vft,priority,stage,cut,budget,slots,layers,two_threads);
}
std::map<int,int> cold_per_layer(const std::string& priority,int stage,int cut,size_t budget,const std::vector<int>& layers) {   // the fill of loader.cuh: the list first, then all others in order; what does not fit stays cold, smaller records after it may still fit
    std::map<int,int> cold; std::set<std::pair<int,int>> seen; size_t used=0;
    auto add=[&](const ExpertFile& f,int expert) { if((layers.empty() ? (f.layer>cut)!=(stage==1) : std::find(layers.begin(),layers.end(),f.layer)==layers.end())||expert<0||expert>=f.records||!seen.insert({f.layer,expert}).second) return;
        const size_t n=(f.record_bytes+255)&~size_t(255); if(used+n<=budget) used+=n; else ++cold[f.layer]; };
    for(auto [layer,expert]:read_priority(priority)) for(auto& f:expert_files()) if(f.layer==layer) add(f,expert);
    for(auto& f:expert_files()) for(int e=0;e<f.records;++e) add(f,e);
    return cold;
}
size_t ring_slot_bytes() { size_t m=0; for(auto& e:expert_files()) m=std::max(m,e.record_bytes); return (m+255)&~size_t(255); }
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
