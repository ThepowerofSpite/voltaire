// VoltaFlow native Qwen4 text benchmark. Input is little-endian i32 token
// IDs, one row per requested stream. All decoding and model math is local.
#include "draft.cuh"
#include "suffix.hpp"
#ifdef VF_TP
#include "twin.cuh"
using Runtime=vf::Twin;
constexpr int engine_split=2;
#else
using Runtime=vf::Engine;
constexpr int engine_split=0;
#endif
#include "fields.hpp"
#include "slots.cuh"
#include "restore.cuh"
#include "fork_store.hpp"
#include <random>
#include <numeric>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <deque>
#include <poll.h>
#include <climits>
using namespace std;
static void need(bool b,const char* msg){vf::require(b,msg);}
static int setting(const char* key,int d){return vf::option(key,d);}
static float setting_f(const char* key,float d){
    const char* s=getenv(key);
    if(!s||!*s)return d;
    char* p=nullptr;errno=0;float v=strtof(s,&p);
    need(!errno&&p!=s&&!*p,"invalid float option");
    return v;
}
#include "dual.hpp"
#include "activity.hpp"
#include "worker.hpp"
#ifdef VF_MIXED
#include "mixed.hpp"
#endif
using Clock=chrono::steady_clock;
static double ms(Clock::time_point a){return chrono::duration<double,milli>(Clock::now()-a).count();}
static double percentile(vector<double> x,double p){
    if(x.empty())return 0;
    sort(x.begin(),x.end());return x[min(x.size()-1,size_t(x.size()*p))];
}
static long available(){
    size_t f,t;vf::check(cudaMemGetInfo(&f,&t),"free memory");return long(f>>20);
}
// Serve-mode stdin reader. stdin is nonblocking so the decoding loop can poll
// for cancel lines while a batch is running, without a reader thread.
struct ServeInput {
    string partial;
    size_t scan_pos=0;
    deque<string> lines; // complete raw lines not yet classified
    deque<string> carry; // request/blank lines saved for the next batch
    bool eof=false;
    void extract(){
        size_t start=0,p;
        while((p=partial.find('\n',scan_pos))!=string::npos){
            string line=partial.substr(start,p-start);
            if(!line.empty()&&line.back()=='\r')line.pop_back();
            lines.push_back(move(line));
            start=p+1;scan_pos=start;
        }
        if(start>0){partial.erase(0,start);scan_pos=partial.size();}
        else scan_pos=partial.size();
    }
    void pump(int timeout_ms){
        if(eof)return;
        struct pollfd pfd{STDIN_FILENO,POLLIN,0};
        int pr=poll(&pfd,1,timeout_ms);
        if(pr<=0)return;
        char buf[65536];
        for(;;){
            ssize_t n=::read(STDIN_FILENO,buf,sizeof(buf));
            if(n>0){partial.append(buf,size_t(n));extract();continue;}
            if(n==0){
                eof=true;
                if(!partial.empty()){
                    string line=move(partial);partial.clear();
                    if(!line.empty()&&line.back()=='\r')line.pop_back();
                    lines.push_back(move(line));
                }
                break;
            }
            if(errno==EINTR)continue;
            if(errno==EAGAIN||errno==EWOULDBLOCK)break;
            eof=true;break;
        }
    }
    bool next_blocking(string& out){
        for(;;){
            if(!carry.empty()){out=move(carry.front());carry.pop_front();return true;}
            if(!lines.empty()){out=move(lines.front());lines.pop_front();return true;}
            if(eof)return false;
            pump(-1);
        }
    }
};
// "<slot> cancel" (decimal slot, literal cancel, optional surrounding blanks).
static bool parse_serve_cancel(const string& line,int& slot){
    size_t a=line.find_first_not_of(" \t");
    if(a==string::npos)return false;
    size_t b=line.find_last_not_of(" \t");
    string s=line.substr(a,b-a+1);
    size_t sp=s.find_first_of(" \t");
    if(sp==string::npos)return false;
    string first=s.substr(0,sp),rest=s.substr(sp+1);
    size_t c=rest.find_first_not_of(" \t");
    if(c==string::npos)return false;
    if(rest.substr(c)!="cancel")return false;
    char* end=nullptr;errno=0;
    long v=strtol(first.c_str(),&end,10);
    if(errno||end==first.c_str()||*end||v<INT_MIN||v>INT_MAX)return false;
    slot=int(v);return true;
}
struct MropeSpan { int start,h,w; };
struct MropeSpec { int delta=0; vector<MropeSpan> spans; bool active=false; };
// "<slot> mrope <delta> <n_spans> [<start> <h> <w> ...]"
static bool parse_serve_mrope(const string& line,int B,int& slot,MropeSpec& spec){
    istringstream in(line);
    string s_tok,kw;
    if(!(in>>s_tok>>kw)||kw!="mrope")return false;
    char* end=nullptr;errno=0;
    long v=strtol(s_tok.c_str(),&end,10);
    if(errno||end==s_tok.c_str()||*end||v<0||v>=B)return false;
    int delta=0,ns=0;
    if(!(in>>delta>>ns)||ns<0||ns>64)return false;
    MropeSpec out;out.delta=delta;out.active=true;out.spans.resize(ns);
    for(int i=0;i<ns;i++){
        if(!(in>>out.spans[i].start>>out.spans[i].h>>out.spans[i].w))return false;
        if(out.spans[i].start<0||out.spans[i].h<=0||out.spans[i].w<=0)return false;
    }
    string extra;
    if(in>>extra)return false;
    slot=int(v);spec=move(out);return true;
}
static bool validate_mrope_spans(int L,const MropeSpec& spec){
    if(!spec.active)return true;
    auto spans=spec.spans;
    sort(spans.begin(),spans.end(),[](const MropeSpan& a,const MropeSpan& b){return a.start<b.start;});
    int64_t pos=0;
    for(const auto& sp:spans){
        if(sp.start<pos||sp.start>L||sp.h<=0||sp.w<=0)return false;
        int64_t area=int64_t(sp.h)*int64_t(sp.w);
        if(area>int64_t(L)-int64_t(sp.start))return false;
        pos=int64_t(sp.start)+area;
    }
    return true;
}
static void build_mrope_3d(int L,const MropeSpec& spec,vector<int>& out3){
    need(validate_mrope_spans(L,spec),"mrope span bounds");
    out3.assign(size_t(L)*3,0);
    auto spans=spec.spans;
    sort(spans.begin(),spans.end(),[](const MropeSpan& a,const MropeSpan& b){return a.start<b.start;});
    int cursor=0,pos=0;
    for(const auto& sp:spans){
        while(pos<sp.start){
            out3[pos*3]=cursor;out3[pos*3+1]=cursor;out3[pos*3+2]=cursor;
            ++pos;++cursor;
        }
        for(int rr=0;rr<sp.h;rr++)for(int cc=0;cc<sp.w;cc++){
            out3[pos*3]=cursor;out3[pos*3+1]=cursor+rr;out3[pos*3+2]=cursor+cc;
            ++pos;
        }
        cursor+=max(sp.h,sp.w);
    }
    while(pos<L){
        out3[pos*3]=cursor;out3[pos*3+1]=cursor;out3[pos*3+2]=cursor;
        ++pos;++cursor;
    }
}
struct ServeRequest { int slot; vector<int> prompt; int max_tokens; MropeSpec mrope; float steer=0.f; };
struct SlotCheckpoint {
    bool valid=false;
    vector<int> tokens;
    int first_tok=0;
    int rope_delta=0;
    vfhc::History past{};
    float steer=0.f;   // the share it was read under: a request with another share reads the text again
    vector<unsigned char> rank_blob[2];
#ifdef VF_KV_VMM
    vector<unsigned char> parked[2];
#endif
};
struct ServeState {
    int S,W,chunk;
    vector<int> pos,cur,pending,prev,pred,limit,made,rope_delta;
    vector<float> steer;
    vector<char> live;
    vector<vfhc::History> past;
    vector<vf::Suffix> lookup;
    vector<MropeSpec> pending_mrope;
    vector<SlotCheckpoint> ckpt;
    vector<ServeRequest> building;
    deque<vector<ServeRequest>> ready;
    int live_count=0;
    ServeState(int s,int w,int c):S(s),W(w),chunk(c),
        pos(s,0),cur(s,0),pending(s,0),prev(s*w,0),pred(s*w,0),
        limit(s,0),made(s,0),rope_delta(s,0),steer(s,0.f),live(s,0),past(s),lookup(s),pending_mrope(s),ckpt(s){}
};
// ONE per-slot reset function. Every piece of host and device state for the
// slot is reset here before a slot is admitted or reused.
static void reset_serve_slot(Runtime& e,ServeState& st,int slot){
    vf::require(slot>=0&&slot<st.S,"reset slot range");
    st.pos[slot]=0;st.cur[slot]=0;st.pending[slot]=0;st.rope_delta[slot]=0;
    for(int j=0;j<st.W;j++){st.prev[slot*st.W+j]=0;st.pred[slot*st.W+j]=0;}
#ifndef VF_BREAK_NO_PLE_HOST
    st.past[slot]=vfhc::History{};
#endif
    st.lookup[slot]=vf::Suffix{};
    st.limit[slot]=0;st.made[slot]=0;
    st.live[slot]=0;
#ifdef VF_TP
    vf::Engine* ranks[2]={&e,e.partner.get()};
    int nr=2;
#else
    vf::Engine* ranks[1]={&e};
    int nr=1;
#endif
    for(int rr=0;rr<nr;rr++){
        vf::Engine& d=*ranks[rr];
        d.select();
        d.hrope_delta[slot]=0;
        vf::check(cudaMemsetAsync(d.rope_delta+slot,0,sizeof(int),d.queue),"reset rope_delta slot");
#ifndef VF_BREAK_NO_PLE
        vf::check(cudaMemsetAsync(d.ple_history+vfhc::history_floats(slot),0,
            vfhc::history_floats(1)*sizeof(float),d.queue),"reset PLE history slot");
#endif
        if(d.draft){
#ifndef VF_BREAK_NO_CARRY
            vf::check(cudaMemsetAsync(d.carry+size_t(slot)*8192,0,
                size_t(8192)*sizeof(float),d.queue),"reset draft carry slot");
            int w=d.maxout/d.slots;
            vf::check(cudaMemsetAsync(d.r+size_t(slot)*w*8192,0,
                size_t(w)*8192*sizeof(float),d.queue),"reset draft residual slot");
#endif
        }
        size_t static_kv=0,static_k=0,static_v=0;
        if(d.static_qsa){
            auto plan=vfqsa::detail::plan(d.slots,1,d.C,vf::qsa_heads);
            static_kv=size_t(vf::qsa_heads)*plan.G*4*256*2;
            vf::require(plan.v==plan.k+static_kv*d.slots&&plan.pk==plan.v+static_kv*d.slots,
                    "reset slot cache layout");
            static_k=plan.k;static_v=plan.v;
        }
        for(int i=0;i<d.layers+d.draft;i++){
            auto& a=d.layer[i];
            if(a.linear){
#ifndef VF_BREAK_NO_GDN
                vf::check(cudaMemsetAsync(a.rec.state+size_t(slot)*vf::vh*128*128,0,
                    size_t(vf::vh)*128*128*sizeof(float),d.queue),"reset GDN state slot");
                vf::check(cudaMemsetAsync(a.rec.history+size_t(slot)*vf::conv_ring*vf::channels,0,
                    size_t(vf::conv_ring)*vf::channels*sizeof(float),d.queue),"reset GDN history slot");
                vf::check(cudaMemsetAsync(a.rec.tail_k+size_t(slot)*vf::tails*vf::hk,0,
                    size_t(vf::tails)*vf::hk*sizeof(float),d.queue),"reset GDN tail_k slot");
                vf::check(cudaMemsetAsync(a.rec.tail_u+size_t(slot)*vf::tails*vf::hv,0,
                    size_t(vf::tails)*vf::hv*sizeof(float),d.queue),"reset GDN tail_u slot");
                vf::check(cudaMemsetAsync(a.rec.tail_g+size_t(slot)*vf::tails*vf::vh,0,
                    size_t(vf::tails)*vf::vh*sizeof(float),d.queue),"reset GDN tail_g slot");
#endif
            }else if(a.cache){
#ifndef VF_BREAK_NO_QSA
                if(d.static_qsa){
                    vf::check(cudaMemsetAsync(a.cache+static_k+size_t(slot)*static_kv,0,
                        static_kv,d.queue),"reset static QSA K slot");
                    vf::check(cudaMemsetAsync(a.cache+static_v+size_t(slot)*static_kv,0,
                        static_kv,d.queue),"reset static QSA V slot");
                }else{
                    auto cfg=vflayer::select(vflayer::settings(),i);
                    auto x=vflayer::layout(cfg,1,1,d.C,vf::qsa_heads,slot,d.slots);
                    vf::require(x.p.cache,"reset QSA cache layout");
                    const int H=vf::qsa_heads;
                    const size_t kv_bytes=size_t(H)*(x.cold?x.hot:x.p.G)*2048;
                    const size_t slot_g=x.p.tiered?size_t((vfqsa::detail::slot_capacity(slot,d.C)+3)/4):size_t(x.p.G);
#ifdef VF_KV_VMM
                    const size_t used=std::min(slot_g,(size_t(d.kv.size(slot))+3)/4);
                    const size_t pk_bytes=used*256;
#else
                    const size_t pk_bytes=slot_g*256;
#endif
                    const size_t rk_bytes=size_t(vfqsa::detail::ring)*256;
                    auto clr=[&](size_t off,size_t bytes){
                        if(bytes)vf::check(cudaMemsetAsync(a.cache+off,0,bytes,d.queue),"reset QSA cache slot");
                    };
                    clr(x.p.k,kv_bytes);clr(x.p.v,kv_bytes);clr(x.p.pk,pk_bytes);clr(x.p.rk,rk_bytes);
                    if(x.cold){
                        size_t sc=size_t(x.tiered?x.cold_len[0]:x.cold);
#ifdef VF_KV_VMM
                        sc=std::min(sc,used);
#endif
                        const size_t vbits=(cfg.bits==44?4:(cfg.bits==88?8:6));
                        clr(x.ck,size_t(H)*sc*size_t(x.kbits)*128);
                        clr(x.cv,size_t(H)*sc*vbits*128);
                        clr(x.ks,size_t(H)*sc*64);
                        clr(x.vs,size_t(H)*sc*64);
                    }
                }
#endif
            }
        }
        d.queue.sync();
    }
    e.select();
}
struct SlotPiece { string name; void* ptr; size_t bytes; };
// Mutable per-slot device buffers needed to checkpoint/restore a clean prefill
// state at saved_pos without touching monotonic cold QSA KV or pk arrays.
static void list_ckpt_pieces(vf::Engine& d,int slot,int saved_pos,vector<SlotPiece>& out){
    out.clear();
    out.push_back({"ple_history",d.ple_history+vfhc::history_floats(slot),
        vfhc::history_floats(1)*sizeof(float)});
    if(d.draft){
        out.push_back({"draft_carry",d.carry+size_t(slot)*8192,size_t(8192)*sizeof(float)});
        int w=d.maxout/d.slots;
        out.push_back({"draft_r",d.r+size_t(slot)*w*8192,size_t(w)*8192*sizeof(float)});
    }
    size_t static_kv=0,static_k=0,static_v=0;
    int static_G=0;
    if(d.static_qsa){
        auto plan=vfqsa::detail::plan(d.slots,1,d.C,vf::qsa_heads);
        static_G=plan.G;
        static_kv=size_t(vf::qsa_heads)*plan.G*4*256*2;
        static_k=plan.k;static_v=plan.v;
    }
    const int H=vf::qsa_heads;
    const int pg=saved_pos>>2;
    const bool has_partial=(saved_pos&3)!=0;
    for(int i=0;i<d.layers+d.draft;i++){
        auto& a=d.layer[i];
        string tag="L"+to_string(i)+".";
        if(a.linear){
            out.push_back({tag+"gdn_state",a.rec.state+size_t(slot)*vf::vh*128*128,
                size_t(vf::vh)*128*128*sizeof(float)});
            out.push_back({tag+"gdn_history",a.rec.history+size_t(slot)*vf::conv_ring*vf::channels,
                size_t(vf::conv_ring)*vf::channels*sizeof(float)});
            out.push_back({tag+"gdn_tail_k",a.rec.tail_k+size_t(slot)*vf::tails*vf::hk,
                size_t(vf::tails)*vf::hk*sizeof(float)});
            out.push_back({tag+"gdn_tail_u",a.rec.tail_u+size_t(slot)*vf::tails*vf::hv,
                size_t(vf::tails)*vf::hv*sizeof(float)});
            out.push_back({tag+"gdn_tail_g",a.rec.tail_g+size_t(slot)*vf::tails*vf::vh,
                size_t(vf::tails)*vf::vh*sizeof(float)});
        }else if(a.cache){
            if(d.static_qsa){
                const int head_g=std::min(4,static_G);
                if(head_g>0){
                    for(int h=0;h<H;h++){
                        size_t goff=(size_t(slot)*H+h)*size_t(static_G);
                        out.push_back({tag+"static_k_head",a.cache+static_k+goff*2048,size_t(head_g)*2048});
                        out.push_back({tag+"static_v_head",a.cache+static_v+goff*2048,size_t(head_g)*2048});
                    }
                }
                if(has_partial&&pg>=head_g&&pg<static_G){
                    for(int h=0;h<H;h++){
                        size_t goff=(size_t(slot)*H+h)*size_t(static_G)+size_t(pg);
                        out.push_back({tag+"static_k_part",a.cache+static_k+goff*2048,2048});
                        out.push_back({tag+"static_v_part",a.cache+static_v+goff*2048,2048});
                    }
                }
            }else{
                auto cfg=vflayer::select(vflayer::settings(),i);
                auto x=vflayer::layout(cfg,1,1,d.C,H,slot,d.slots);
                vf::require(x.p.cache,"ckpt QSA cache layout");
                const size_t kv_bytes=size_t(H)*(x.cold?x.hot:x.p.G)*2048;
                const size_t rk_bytes=size_t(vfqsa::detail::ring)*256;
                const size_t slot_g=x.p.tiered?size_t((vfqsa::detail::slot_capacity(slot,d.C)+3)/4):size_t(x.p.G);
                const size_t pk_head_bytes=(slot_g<4?slot_g:4)*256;
                out.push_back({tag+"qsa_rk",a.cache+x.p.rk,rk_bytes});
                // Idle slots in fixed-B decode graphs run at hpos=0 with W<=8, overwriting
                // pk[0..1] (and hot k/v). Save/restore pk[0..3] (1 KiB/layer) for 100% bit-exactness!
                if(pk_head_bytes)out.push_back({tag+"qsa_pk_head",a.cache+x.p.pk,pk_head_bytes});
                if(x.cold||kv_bytes<=(size_t(8)<<20)){
                    out.push_back({tag+"qsa_k",a.cache+x.p.k,kv_bytes});
                    out.push_back({tag+"qsa_v",a.cache+x.p.v,kv_bytes});
                }else{
                    const int head_g=std::min(4,x.p.G);
                    if(head_g>0){
                        for(int h=0;h<H;h++){
                            size_t goff=(size_t(h)*x.p.G)*2048;
                            out.push_back({tag+"qsa_k_head",a.cache+x.p.k+goff,size_t(head_g)*2048});
                            out.push_back({tag+"qsa_v_head",a.cache+x.p.v+goff,size_t(head_g)*2048});
                        }
                    }
                    if(has_partial&&pg>=head_g&&pg<x.p.G){
                        for(int h=0;h<H;h++){
                            size_t goff=(size_t(h)*x.p.G+size_t(pg))*2048;
                            out.push_back({tag+"qsa_k_part",a.cache+x.p.k+goff,2048});
                            out.push_back({tag+"qsa_v_part",a.cache+x.p.v+goff,2048});
                        }
                    }
                }
            }
        }
    }
}
static void save_serve_ckpt(Runtime& e,ServeState& st,int slot,const vector<int>& prompt,int first_tok,const vfhc::History* past_override=nullptr){
    auto& ck=st.ckpt[slot];
    ck.valid=false;
    ck.tokens=prompt;
    ck.first_tok=first_tok;
    ck.rope_delta=st.rope_delta[slot];
    ck.past=past_override?*past_override:st.past[slot];
    ck.steer=st.steer[slot];
    int saved_pos=int(prompt.size());
#ifdef VF_TP
    vf::Engine* ranks[2]={&e,e.partner.get()};
    int nr=2;
#else
    vf::Engine* ranks[1]={&e};
    int nr=1;
#endif
    vector<SlotPiece> pieces;
    for(int rr=0;rr<nr;rr++){
        vf::Engine& d=*ranks[rr];
        d.select();
        list_ckpt_pieces(d,slot,saved_pos,pieces);
        size_t total=0;
        for(const auto& p:pieces)total+=p.bytes;
        auto& blob=ck.rank_blob[rr];
        blob.resize(total);
        size_t off=0;
        for(const auto& p:pieces){
            if(p.bytes)vf::check(cudaMemcpyAsync(blob.data()+off,p.ptr,p.bytes,
                cudaMemcpyDeviceToHost,d.queue),"save slot ckpt");
            off+=p.bytes;
        }
    }
    for(int rr=0;rr<nr;rr++){ranks[rr]->select();ranks[rr]->queue.sync();}
    e.select();
    ck.valid=true;
}
static void restore_serve_ckpt(Runtime& e,ServeState& st,int slot){
    auto& ck=st.ckpt[slot];
    vf::require(ck.valid,"restore invalid slot ckpt");
    int saved_pos=int(ck.tokens.size());
    st.pos[slot]=saved_pos;
    st.cur[slot]=ck.first_tok;
    st.pending[slot]=0;
    st.rope_delta[slot]=ck.rope_delta;
    st.past[slot]=ck.past;
    for(int j=0;j<st.W;j++){st.prev[slot*st.W+j]=0;st.pred[slot*st.W+j]=0;}
    st.lookup[slot]=vf::Suffix{};
    st.limit[slot]=0;st.made[slot]=0;st.live[slot]=0;
#ifdef VF_TP
    vf::Engine* ranks[2]={&e,e.partner.get()};
    int nr=2;
#else
    vf::Engine* ranks[1]={&e};
    int nr=1;
#endif
    vector<SlotPiece> pieces;
    for(int rr=0;rr<nr;rr++){
        vf::Engine& d=*ranks[rr];
        d.select();
        d.hrope_delta[slot]=ck.rope_delta;
        vf::check(cudaMemcpyAsync(d.rope_delta+slot,&ck.rope_delta,sizeof(int),
            cudaMemcpyHostToDevice,d.queue),"restore rope_delta slot");
        list_ckpt_pieces(d,slot,saved_pos,pieces);
        size_t total=0;
        for(const auto& p:pieces)total+=p.bytes;
        const auto& blob=ck.rank_blob[rr];
        vf::require(blob.size()==total,"restore slot ckpt size");
        size_t off=0;
        for(const auto& p:pieces){
            if(p.bytes)vf::check(cudaMemcpyAsync(p.ptr,blob.data()+off,p.bytes,
                cudaMemcpyHostToDevice,d.queue),"restore slot ckpt");
            off+=p.bytes;
        }
    }
    for(int rr=0;rr<nr;rr++){ranks[rr]->select();ranks[rr]->queue.sync();}
    e.select();
}
static void list_slot_pieces(vf::Engine& d,int slot,vector<SlotPiece>& out){
    out.clear();
    auto add=[&](const string& n,void* p,size_t b){
        if(b) out.push_back({n,p,b});
    };
    add("ple_history_ring",d.ple_history+vfhc::history_floats(slot),
        vfhc::history_floats(1)*sizeof(float));
    if(d.draft){
        add("draft_carry",d.carry+size_t(slot)*8192,size_t(8192)*sizeof(float));
        int w=d.maxout/d.slots;
        add("draft_r",d.r+size_t(slot)*w*8192,size_t(w)*8192*sizeof(float));
    }
    size_t static_kv=0,static_k=0,static_v=0;
    if(d.static_qsa){
        auto plan=vfqsa::detail::plan(d.slots,1,d.C,vf::qsa_heads);
        static_kv=size_t(vf::qsa_heads)*plan.G*4*256*2;
        vf::require(plan.v==plan.k+static_kv*d.slots&&plan.pk==plan.v+static_kv*d.slots,
                    "reset check cache layout");
        static_k=plan.k;static_v=plan.v;
    }
    auto nm=[&](const char* kind,int i){ return string(kind)+"["+to_string(i)+"]"; };
    for(int i=0;i<d.layers+d.draft;i++){
        auto& a=d.layer[i];
        if(a.linear){
            add(nm("gdn_state",i),a.rec.state+size_t(slot)*vf::vh*128*128,
                size_t(vf::vh)*128*128*sizeof(float));
            add(nm("gdn_history",i),a.rec.history+size_t(slot)*vf::conv_ring*vf::channels,
                size_t(vf::conv_ring)*vf::channels*sizeof(float));
            add(nm("gdn_tail_k",i),a.rec.tail_k+size_t(slot)*vf::tails*vf::hk,
                size_t(vf::tails)*vf::hk*sizeof(float));
            add(nm("gdn_tail_u",i),a.rec.tail_u+size_t(slot)*vf::tails*vf::hv,
                size_t(vf::tails)*vf::hv*sizeof(float));
            add(nm("gdn_tail_g",i),a.rec.tail_g+size_t(slot)*vf::tails*vf::vh,
                size_t(vf::tails)*vf::vh*sizeof(float));
        }else if(a.cache){
            if(d.static_qsa){
                add(nm("qsa_static_k",i),a.cache+static_k+size_t(slot)*static_kv,static_kv);
                add(nm("qsa_static_v",i),a.cache+static_v+size_t(slot)*static_kv,static_kv);
            }else{
                auto cfg=vflayer::select(vflayer::settings(),i);
                auto x=vflayer::layout(cfg,1,1,d.C,vf::qsa_heads,slot,d.slots);
                vf::require(x.p.cache,"reset check QSA cache layout");
                const int H=vf::qsa_heads;
                const size_t kv_bytes=size_t(H)*(x.cold?x.hot:x.p.G)*2048;
                const size_t slot_g=x.p.tiered?size_t((vfqsa::detail::slot_capacity(slot,d.C)+3)/4):size_t(x.p.G);
                const size_t pk_bytes=slot_g*256;
                const size_t rk_bytes=size_t(vfqsa::detail::ring)*256;
                add(nm("qsa_k",i),a.cache+x.p.k,kv_bytes);
                add(nm("qsa_v",i),a.cache+x.p.v,kv_bytes);
                add(nm("qsa_pk",i),a.cache+x.p.pk,pk_bytes);
                add(nm("qsa_rk",i),a.cache+x.p.rk,rk_bytes);
                if(x.cold){
                    const size_t sc=size_t(x.tiered?x.cold_len[0]:x.cold);
                    const size_t vbits=(cfg.bits==44?4:(cfg.bits==88?8:6));
                    add(nm("qsa_ck",i),a.cache+x.ck,size_t(H)*sc*size_t(x.kbits)*128);
                    add(nm("qsa_cv",i),a.cache+x.cv,size_t(H)*sc*vbits*128);
                    add(nm("qsa_ks",i),a.cache+x.ks,size_t(H)*sc*64);
                    add(nm("qsa_vs",i),a.cache+x.vs,size_t(H)*sc*64);
                }
            }
        }
    }
}
// Test-only reset readback check (VF_RESET_CHECK=1). Poisons slot 0 pieces
// and host fields, calls reset_serve_slot(0), then compares every byte of
// slot 0 with never-used slot 1 and compares host state to its clean default.
static void serve_reset_check(Runtime& e,ServeState& st){
    const int A=0,Ref=1;
    vf::require(st.S>=2,"reset check needs B>=2");
    st.pos[A]=123;st.cur[A]=456;st.pending[A]=7;
    for(int j=0;j<st.W;j++){st.prev[A*st.W+j]=99;st.pred[A*st.W+j]=88;}
    st.past[A]=vfhc::History{12345,54321};
    st.lookup[A].append(777);
    st.limit[A]=999;st.made[A]=888;st.live[A]=1;
#ifdef VF_TP
    vf::Engine* ranks[2]={&e,e.partner.get()};int nr=2;
#else
    vf::Engine* ranks[1]={&e};int nr=1;
#endif
    vector<SlotPiece> poison;
    for(int rr=0;rr<nr;rr++){
        vf::Engine& d=*ranks[rr];d.select();
        list_slot_pieces(d,A,poison);
        for(size_t k=0;k<poison.size();k++){
            unsigned char v=static_cast<unsigned char>(1+((k*37+7)%251));
            vf::require(v!=0,"reset check poison zero");
            vf::check(cudaMemsetAsync(poison[k].ptr,int(v),poison[k].bytes,d.queue),
                      "reset check poison");
        }
        d.queue.sync();
    }
    reset_serve_slot(e,st,A);
    vfhc::History def{};
    bool host_ok=st.pos[A]==0&&st.cur[A]==0&&st.pending[A]==0&&
        st.limit[A]==0&&st.made[A]==0&&st.live[A]==0&&
        st.past[A].last==def.last&&st.past[A].older==def.older&&
        st.lookup[A].token.empty()&&st.lookup[A].previous.empty()&&st.lookup[A].head.empty();
    for(int j=0;j<st.W;j++)host_ok=host_ok&&st.prev[A*st.W+j]==0&&st.pred[A*st.W+j]==0;
    if(!host_ok)throw runtime_error("RESET CHECK FAIL host_state[slot0]");
    size_t pieces_checked=0,bytes_checked=0;
    for(int rr=0;rr<nr;rr++){
        vf::Engine& d=*ranks[rr];d.select();
        vector<SlotPiece> pa,pb;
        list_slot_pieces(d,A,pa);list_slot_pieces(d,Ref,pb);
        const bool is_tiered=vfqsa::detail::tier_caps().count>0;
        if(!is_tiered)vf::require(pa.size()==pb.size(),"reset check piece count");
        for(size_t k=0;k<pa.size();k++){
            vector<unsigned char> va(pa[k].bytes);
            vf::check(cudaMemcpy(va.data(),pa[k].ptr,pa[k].bytes,cudaMemcpyDeviceToHost),"reset check read slot0");
            if(!is_tiered){
                vf::require(pa[k].bytes==pb[k].bytes,"reset check piece size");
                vector<unsigned char> vb(pb[k].bytes);
                vf::check(cudaMemcpy(vb.data(),pb[k].ptr,pb[k].bytes,cudaMemcpyDeviceToHost),"reset check read slot1");
                for(size_t j=0;j<va.size();j++)if(va[j]!=vb[j]){
                    unsigned char pv=static_cast<unsigned char>(1+((k*37+7)%251));
                    char msg[512];
                    snprintf(msg,sizeof(msg),
                        "RESET CHECK FAIL rank=%d piece=%s byte=%zu slot0=0x%02x slot1=0x%02x poison=0x%02x",
                        rr,pa[k].name.c_str(),j,unsigned(va[j]),unsigned(vb[j]),unsigned(pv));
                    throw runtime_error(msg);
                }
            }else{
                for(size_t j=0;j<va.size();j++)if(va[j]!=0){
                    unsigned char pv=static_cast<unsigned char>(1+((k*37+7)%251));
                    char msg[512];
                    snprintf(msg,sizeof(msg),
                        "RESET CHECK FAIL rank=%d piece=%s byte=%zu slot0=0x%02x expected=0x00 poison=0x%02x",
                        rr,pa[k].name.c_str(),j,unsigned(va[j]),unsigned(pv));
                    throw runtime_error(msg);
                }
            }
            fprintf(stderr,"RESET CHECK PIECE rank=%d piece=%s bytes=%zu ok\n",
                    rr,pa[k].name.c_str(),pa[k].bytes);
            pieces_checked++;bytes_checked+=pa[k].bytes;
        }
        // Buffer coverage accounting: every byte of every per-slot device
        // buffer must be covered by listed pieces * slots, or have a named
        // reason it holds no per-slot state. Unnamed remainder fails.
        auto sum_pref=[&](const char* pref){
            size_t sum=0;
            for(auto& p:pa)if(p.name.rfind(pref,0)==0)sum+=p.bytes;
            return sum;
        };
        auto sum_qsa_layer=[&](int layer){
            string suf="["+to_string(layer)+"]";
            size_t sum=0;
            for(auto& p:pa){
                if(p.name.rfind("qsa_",0)==0&&p.name.size()>=suf.size()&&
                   p.name.compare(p.name.size()-suf.size(),suf.size(),suf)==0)sum+=p.bytes;
            }
            return sum;
        };
        size_t cov_buffers=0,cov_alloc=0,cov_covered=0,cov_named=0;
        auto cov_line=[&](const string& buf,size_t alloc,size_t cov,const string& reason){
            if(cov>alloc)throw runtime_error("RESET COVERAGE FAIL buffer="+buf+
                " covered="+to_string(cov)+" exceeds allocated="+to_string(alloc));
            size_t rem=alloc-cov;
            if(rem>0&&reason.empty())throw runtime_error(
                "RESET COVERAGE FAIL UNNAMED REMAINDER buffer="+buf+" remainder="+to_string(rem));
            fprintf(stderr,"RESET COVERAGE rank=%d buffer=%s slots=%d allocated=%zu covered=%zu remainder=%zu reason=%s\n",
                    rr,buf.c_str(),d.slots,alloc,cov,rem,rem?reason.c_str():"none");
            cov_buffers++;cov_alloc+=alloc;cov_covered+=cov;cov_named+=rem;
        };
        int slots=d.slots;
        {
            size_t alloc=vfhc::history_floats(slots)*sizeof(float);
            size_t cov=sum_pref("ple_history_ring")*size_t(slots);
            if(cov!=alloc)throw runtime_error("RESET COVERAGE FAIL buffer=ple_history covered="+
                to_string(cov)+" allocated="+to_string(alloc)+" missing_piece");
            cov_line("ple_history",alloc,cov,"");
        }
        if(d.draft){
            size_t alloc=size_t(slots)*8192*sizeof(float);
            size_t cov=sum_pref("draft_carry")*size_t(slots);
            if(cov!=alloc)throw runtime_error("RESET COVERAGE FAIL buffer=carry covered="+
                to_string(cov)+" allocated="+to_string(alloc)+" missing_piece");
            cov_line("carry",alloc,cov,"");
        }
        {
            size_t alloc=size_t(8192)*size_t(d.limit)*sizeof(float);
            int w=d.maxout/slots;
            size_t expect_per=d.draft?size_t(w)*8192*sizeof(float):0;
            size_t per=sum_pref("draft_r");
            if(per!=expect_per)throw runtime_error("RESET COVERAGE FAIL buffer=r per_slot_piece="+
                to_string(per)+" expected="+to_string(expect_per));
            size_t cov=per*size_t(slots);
            cov_line("r",alloc,cov,d.draft?
                "scratch residual rows beyond slots*W are prompt/target scratch rewritten before use":
                "residual scratch rows rewritten by target begin before use");
        }
        {
            size_t alloc=d.rec_bytes?d.rec_bytes:sizeof(float);
            size_t cov=sum_pref("gdn_")*size_t(slots);
            if(cov!=alloc)throw runtime_error("RESET COVERAGE FAIL buffer=states_gdn covered="+
                to_string(cov)+" allocated="+to_string(alloc)+" missing_piece");
            cov_line("states_gdn",alloc,cov,"");
        }
        {
            size_t alloc=size_t(slots)*sizeof(int);
            cov_line("pos_device",alloc,0,
                "per-slot pos array rewritten from host hpos by begin() before every target");
            cov_line("pending_device",alloc,0,
                "per-slot pending array rewritten from host hpending by begin() before every target");
        }
        size_t qsum_alloc=0,qsum_cov=0;int qcount=0;
        for(int i=0;i<d.layers+d.draft;i++){
            auto& a=d.layer[i];if(a.linear)continue;qcount++;
            string bname="qsa_cache["+to_string(i)+"]";
            size_t per=sum_qsa_layer(i);
            size_t alloc=0,cov=per*size_t(slots);
            if(d.static_qsa){
                alloc=vfstatic::cache_bytes(d.slots,d.C,vf::qsa_heads);
                auto plan=vfqsa::detail::plan(d.slots,1,d.C,vf::qsa_heads);
                size_t kv=size_t(vf::qsa_heads)*plan.G*4*256*2;
                size_t expect_cov=2*kv*size_t(slots);
                if(cov!=expect_cov)throw runtime_error("RESET COVERAGE FAIL buffer="+bname+
                    " covered="+to_string(cov)+" expected="+to_string(expect_cov)+" missing_piece");
                if(cov>alloc)throw runtime_error("RESET COVERAGE FAIL buffer="+bname+
                    " covered_exceeds_allocated");
                cov_line(bname,alloc,cov,
                    "256-byte alignment padding after V; static_dense cache_bytes=plan.pk so full-plan pooled pk/rk table behind V is not allocated");
            }else{
                alloc=vflayer::cache_bytes(i,d.slots,d.C,vf::qsa_heads);
                if(is_tiered){
                    cov=0;
                    for(int s=0;s<slots;s++){
                        vector<SlotPiece> ps;list_slot_pieces(d,s,ps);
                        string suf="["+to_string(i)+"]";
                        for(auto& p:ps)if(p.name.rfind("qsa_",0)==0&&p.name.size()>=suf.size()&&
                            p.name.compare(p.name.size()-suf.size(),suf.size(),suf)==0)cov+=p.bytes;
                    }
                    if(cov>alloc)throw runtime_error("RESET COVERAGE FAIL buffer="+bname+
                        " covered_exceeds_allocated");
                    cov_line(bname,alloc,cov,
                        "256-byte alignment padding between tiered per-slot regions");
                }else{
                    auto cfg=vflayer::select(vflayer::settings(),i);
                    auto x=vflayer::layout(cfg,1,1,d.C,vf::qsa_heads,0,d.slots);
                    auto y=vflayer::layout(cfg,1,1,d.C,vf::qsa_heads,1,d.slots);
                    vf::require(x.p.cache&&x.p.cache==y.p.cache&&x.cold==y.cold,
                                "reset coverage QSA layout");
                    size_t expect_per=(y.p.k-x.p.k)+(y.p.v-x.p.v)+(y.p.pk-x.p.pk)+(y.p.rk-x.p.rk);
                    if(x.cold)expect_per+=(y.ck-x.ck)+(y.cv-x.cv)+(y.ks-x.ks)+(y.vs-x.vs);
                    if(per!=expect_per)throw runtime_error("RESET COVERAGE FAIL buffer="+bname+
                        " per_slot_piece="+to_string(per)+" expected="+to_string(expect_per)+" missing_piece");
                    if(cov>alloc)throw runtime_error("RESET COVERAGE FAIL buffer="+bname+
                        " covered_exceeds_allocated");
                    cov_line(bname,alloc,cov,
                        "256-byte alignment padding between per-slot regions");
                }
            }
            qsum_alloc+=alloc;qsum_cov+=cov;
        }
        {
            size_t qpool=d.related_cache_bytes(qcount);
            if(qsum_alloc!=qpool)throw runtime_error("RESET COVERAGE FAIL buffer=qsa_pool sum_layers="+
                to_string(qsum_alloc)+" allocated="+to_string(qpool));
            cov_line("qsa_pool_total",qpool,qsum_cov,
                "256-byte alignment padding between per-slot regions and layer caches");
        }
        fprintf(stderr,"RESET COVERAGE SUMMARY rank=%d buffers=%zu allocated=%zu covered=%zu named_remainder=%zu unnamed_remainder=0\n",
                rr,cov_buffers,cov_alloc,cov_covered,cov_named);
    }
    fprintf(stderr,"RESET CHECK PASS: ranks=%d pieces=%zu bytes=%zu host=ok\n",
            nr,pieces_checked,bytes_checked);
}
struct Benchmark {
    int B,P,G,W,chunk,bare,halt,skip,graph;
    bool serve=false;
    Runtime& e;
#ifdef VF_MIXED
    vfmixed::Bank mixed;
#endif
    struct Graphs {vf::Replay step,proposal,extend; vf::Replay step_w[9],proposal_w[9];};
    Graphs plans[17];
    vf::SlotMover slots;
#ifdef VF_FORK_STORE
    vf::ForkStore fork_store;
    int fork_limit=setting("VF_FORK_LENGTH",0),scope_period=setting("VF_FORK_EPOCH",0);
#endif
    bool shrink=false,common=false;
    int source=setting("VF_DRAFT_SOURCE",0);
    float stop_margin=setting_f("VF_DRAFT_STOP_MARGIN",0.f);
    float stop_frac=setting_f("VF_DRAFT_STOP_FRAC",0.f);
    int min_draft_w=2;
    bool adaptive=false;
    ofstream save,features;
    vector<float> last_hidden;
    Benchmark(int b,int p,int g,int w,int n,Runtime& engine,bool serve_mode=false):
        B(b),P(p),G(g),W(w),chunk(n),bare(setting("VF_BARE",0)),
        halt(setting("VF_HALT",0)),skip(setting("VF_SKIP",8)),graph(setting("VF_GRAPH",1)),
        serve(serve_mode),e(engine){
        min_draft_w=max(2,min(W,setting("VF_DRAFT_MIN_W",2)));
        adaptive=stop_margin>0.f&&W>2&&source==0&&(e.screen||e.is_lamq());
        if(!serve){
            if(const char* name=getenv("VF_ANSWERS")){save.open(name);need(bool(save),"answers");}
            if(auto* path=getenv("VF_FEATURES")){
                need(W==1&&!halt&&dual::rank<0,"features require single GPU greedy fixed decode");
                features.open(path,ios::binary);need(bool(features),"feature file");
                last_hidden.resize(B*2048);
            }
        }
        need(skip>=0&&!e.trace,"settings");
        shrink=!serve&&B>1&&halt&&setting("VF_SHRINK",0);
        common=!serve&&B>1&&setting("VF_COMMON",0);
        if(common)need(!bare&&P>=chunk&&chunk%B==0,"shared prompt layout");
        if(shrink||common){
            need(e.fixed_tile,"use fixed attention reduction while compacting");
            slots.init(e,W);
        }
#ifdef VF_FORK_STORE
        if(!serve&&(setting("VF_FORK_STORE",0)||fork_limit)){
            need(common&&fork_limit>=0&&fork_limit<P&&scope_period>=0&&W>1&&source==0&&
                 !setting("VF_SWEEP",0)&&!setting("VF_PAIR_PLANS",0)&&!setting("VF_DEVICE_TIMES",0),"fork flags");
#ifdef VF_BURST
            need(false,"fork benchmark is outside the cold streaming protocol");
#endif
            if(setting("VF_FORK_STORE",0))fork_store.init(e,slots,setting("VF_FORK_STORE",0));
        }
#endif
        if(graph)for(int n=shrink?1:B;n<=B;n++){
            if(adaptive){
                plans[n].extend.build(e,[&]{vf::draft_next(e,n,1);});
                for(int aw=min_draft_w;aw<=W;aw++){
                    plans[n].proposal_w[aw].build(e,[&,aw]{vf::draft_next(e,n,aw);});
                    plans[n].step_w[aw].build(e,[&,aw]{e.target(n,aw,0,true,true);});
                }
            }else{
                if(W>1&&source!=2)plans[n].proposal.build(e,[&]{vf::draft_next(e,n,W);});
                if(W>2&&source==0)plans[n].extend.build(e,[&]{vf::draft_next(e,n,1);});
                plans[n].step.build(e,[&]{e.target(n,W,0,W>1,true);});
            }
        }
    }
    void run(int batch,const vector<int>& x,vf::Prefix* pref=nullptr,FILE* report=stdout){
#ifdef VF_MIXED
        vfmixed::Trial arrival(batch,mixed);
#endif
        vector<int> pos(B,0),cur(B),pending(B,0),done(B,0),prev(B*W,0),pred(B*W,0),buf(chunk);
        need(source>=0&&source<=2,"draft mode");
        vector<vf::Suffix> lookup(B);
        bool use_lookup=source&&W>1,mtp=source!=2&&W>1;
        vector<vfhc::History> past(B),candidate(B);
        vector<vector<int>> out(B);
        vector<int> order(B);iota(order.begin(),order.end(),0);
        int active=B;
        int tokens=0,kept=0,matched=0,roots=0,stopped=0,steady=0;
        double td=0,tt=0,tc=0;
        vector<double> times;
        if(batch)e.reset();
#if defined(VF_STATE_PROOF) && defined(VF_TP)
        if(vfproof::level())vfproof::restart();
#endif
#ifdef VF_WORKER_EVENTS
        vfworker::Recorder observer(B,W,batch,P,G,x,e);
#endif
#ifdef VF_PROMPT_LAB
        cudaEvent_t first_device{},last_device{};
        bool measure=setting("VF_DEVICE_TIMES",0)!=0;
        if(measure){
            e.select();
            vf::check(cudaEventCreate(&first_device),"first device timestamp");
            vf::check(cudaEventCreate(&last_device),"last device timestamp");
        }
        bool begun=false;
#endif
        dual::barrier(2*batch);events::mark(0);long long p0=dual::stamp();
#ifdef VF_PREFILL_TRACE
        observer.prompt_start(e,chunk);
#endif
        auto prefill=[&](int slot,int b,int start,int count,int base=0,bool prime=false){
            vf::PromptArithmetic arithmetic;
            int piece=chunk/b;
#ifdef VF_PROMPT_LAB
            const bool ahead=vfplan::active(vfplan::next);
            bool swapped=false;
            auto rotate_inputs=[&](){
                swap(e.hword,e.next_word);swap(e.hemb,e.next_emb);
                e.dev[1]->hword=e.hword;e.dev[1]->hemb=e.hemb;
                swapped=!swapped;
            };
#endif
            for(int offset=0;offset<count;offset+=piece){
                int T=min(piece,count-offset);bool end=offset+T==count;
                for(int i=0;i<b;i++){
#ifdef VF_PROMPT_LAB
                    if(!ahead || !offset)
#endif
                        copy_n(&x[(slot+i)*P+start+offset],T,&buf[i*T]);
                    e.hpos[i]=base+offset;
                }
                fill_n(e.hpending,b,0);
#ifdef VF_PREFILL_TRACE
                observer.chunk_start(e,b*T);
                VF_SCOPE("prompt_chunk");
#endif
#ifdef VF_PROMPT_LAB
                if(!ahead || !offset)
#endif
                {VF_SCOPE("embedding_gather");e.inputs(b,T,buf.data(),past.data()+slot);}
#ifdef VF_PROMPT_LAB
                if(measure&&!begun){
                    // Device 0 forks both streams. Place this after the first
                    // CPU gather, before the first fork. Include later gaps.
                    e.select();
                    vf::check(cudaEventRecord(first_device,e.queue),"prefill start");
                    begun=true;
                }
#endif
                // A prefix followed by a real suffix does not need its own sampled token.
                {VF_SCOPE("prompt_target");e.target(b,T,slot,false,end&&!prime);}
                if(mtp){VF_SCOPE("prompt_draft");vf::feed_draft(e,b,T,slot);}
#ifdef VF_PROMPT_LAB
                if(ahead&&!end){
                    VF_SCOPE("next_ple_gather");
                    int following=min(piece,count-offset-T);
                    for(int i=0;i<b;i++)
                        copy_n(&x[(slot+i)*P+start+offset+T],following,&buf[i*following]);
                    e.dev[0]->stage(b,following,buf.data(),past.data()+slot);
                }
#endif
                e.sync();
#ifdef VF_PROMPT_LAB
                // The host never modifies an active DMA source. Restore the
                // originally captured addresses before any verifier replay.
                if(ahead && (!end || swapped))rotate_inputs();
#endif
                for(int i=0;i<b;i++){
                    if(end&&!prime)cur[slot+i]=e.hwinners[i];
                    pos[slot+i]+=T;
                }
                tokens+=T*b;
            }
        };
        int reuse=0,from_store=0;
        if(common){
            reuse=P-1; // leave at least one token per request to query its own head
            for(int i=1;i<B;i++)
                reuse=int(mismatch(x.begin(),x.begin()+reuse,x.begin()+i*P).first-x.begin());
#ifdef VF_FORK_STORE
            if(fork_limit&&fork_limit<=reuse)reuse=fork_limit;
            else
#endif
                reuse=reuse/chunk*chunk;
        }
#ifdef VF_COLD_ALIAS
        need(reuse>=vfcold::positions(),"shared cold prefix mismatch");
#endif
        bool replay=pref&&pref->saved;
        if(replay){
            pref->transfer(e,true);
            pos=pref->pos;cur=pref->cur;past=pref->past;tokens=pref->tokens;
        }else if(bare){
            for(int i=0;i<B;i++){
                int first=0;while(first<P&&x[i*P+first]==-1)first++;
                need(first<P,"empty row");prefill(i,1,first,P-first);
            }
        }else if(reuse){
#ifdef VF_FORK_STORE
            int scope=scope_period?batch/scope_period:0;
            bool hit=fork_store.match(e,x,reuse,scope);
            auto prime_start=Clock::now();
            if(!hit)prefill(0,1,0,reuse,0,true);
            double prime_ms=ms(prime_start);
            auto io_start=Clock::now();
            if(fork_store.mode){
                fork_store.transfer(e,slots,hit,x,reuse,scope,past[0]);
                if(hit){pos[0]=reuse;tokens+=reuse;from_store=reuse;}
            }
            double io_ms=ms(io_start);
            auto clone_start=Clock::now();
#else
            prefill(0,1,0,reuse);
#endif
            for(int i=1;i<B;i++){
                slots.move(i,0);
                past[i]=past[0];pos[i]=pos[0];
            }
            e.sync();
#ifdef VF_FORK_STORE
            fprintf(stderr,"fork_run batch=%d prefix=%d mode=%d scope=%d hit=%d new_rows=%d prime_ms=%.6f io_ms=%.6f clone_ms=%.6f\n",
                    batch,reuse,fork_store.mode,scope,int(hit),B*(P-reuse)+(hit?0:reuse),prime_ms,io_ms,ms(clone_start));
#endif
            prefill(0,B,reuse,P-reuse,reuse);
            tokens+=reuse*(B-1); // logical input, also report physical processing below
        }else prefill(0,B,0,P);
        if(use_lookup)for(int i=0;i<B;i++)for(int t=0;t<P;t++)if(x[i*P+t]!=-1)lookup[i].append(x[i*P+t]);
        if(mtp){
#ifdef VF_TP
            vf::seed_carry(e,B,W);
#else
            vf::expand_carry<<<B*W*32,256,0,e.queue>>>(e.carry,e.r,W);
#endif
            e.sync();
        }
#ifdef VF_PROMPT_LAB
        if(measure){
            need(begun,"no fresh inputs");
            e.select();
            // The last argument is important. This event is on the same rank
            // as first_device after all required peer work and seeding.
            vf::check(cudaEventRecord(last_device,e.queue),"prefill end");
            vf::check(cudaEventSynchronize(last_device),"prefill timestamp");
        }
#endif
        long long p1=dual::stamp();events::mark(1);
#if defined(VF_STATE_PROOF) && defined(VF_TP)
        vfproof::both(e,batch,"pp");
#endif
#ifdef VF_PROMPT_LAB
        if(measure){
            float elapsed=0;
            vf::check(cudaEventElapsedTime(&elapsed,first_device,last_device),"device interval");
            vf::check(cudaEventDestroy(first_device),"free start");
            vf::check(cudaEventDestroy(last_device),"free end");
            fprintf(stderr,"prompt_device batch=%d plan=%d unique=%d ms=%.6f\n",batch,vfplan::current,tokens-reuse*(B-1),elapsed);
        }
#endif
        if(replay){p0=pref->start;p1=pref->finish;}
        else if(pref){
            pref->start=p0;pref->finish=p1;
            pref->pos=pos;pref->cur=cur;pref->past=past;pref->tokens=tokens;
            pref->transfer(e,false);
        }
        auto emit=[&](int i,int id){
            if(done[i])return 0;
            need(unsigned(id)<248320,"invalid output ID");
            if(halt&&(id==248044||id==248046)){done[i]=1;stopped++;return 0;}
            if(use_lookup)lookup[i].append(id);
            auto& answer=out[order[i]];
            answer.push_back(id);if(int(answer.size())>=G+1)done[i]=1;
            return 1;
        };
        for(int i=0;i<B;i++)emit(i,cur[i]);
        VF_RECORD(initial(p0,out));
#ifdef VF_PREFILL_TRACE
        observer.prompt_stop(e);
#endif
        dual::barrier(2*batch+1);long long d0=dual::stamp();
        int prev_w=W;
        long long sum_w=0,cnt_w=0;
        for(int round=0;round<G&&accumulate(done.begin(),done.end(),0)<B;round++){
#ifdef VF_MIXED
            arrival.service(round,e,mixed);
#endif
            if(round==skip)events::mark(2);
            VF_RECORD(begin(round));
            auto tick=Clock::now();
            if(shrink){
                bool moved=false;
                for(int i=0;i<active;i++){
                    if(!done[i])continue;
                    while(active>i&&done[active-1])--active;
                    if(i>=active)break;
                    --active;
                    slots.move(i,active);moved=true;
                    swap(order[i],order[active]);swap(done[i],done[active]);
                    swap(cur[i],cur[active]);swap(pos[i],pos[active]);swap(pending[i],pending[active]);
                    for(int j=0;j<W;j++)swap(prev[i*W+j],prev[active*W+j]);
                    swap(past[i],past[active]);if(use_lookup)swap(lookup[i],lookup[active]);
                }
                if(moved)e.sync();
            }
            auto& plan=plans[active];
            int cur_w=W;
            if(W>1){
                vector<char> conf(active,1);
                if(mtp){
                    VF_SCOPE("proposal");
                    int pw=adaptive?prev_w:W;
                    for(int i=0;i<active;i++){
                        e.hpos[i]=done[i]?0:pos[i]-pending[i];
                        e.hpending[i]=pending[i];
                        e.hrope_delta[i]=0;
                        for(int j=0;j<pw;j++)
                            e.model.embedding(j<pending[i]?prev[i*W+j]:cur[i],e.hword+(i*pw+j)*2048);
                    }
                    if(graph){
                        if(adaptive)plan.proposal_w[pw].launch(e);
                        else plan.proposal.launch(e);
                    }else vf::draft_next(e,active,pw);
                    e.sync();
                    for(int i=0;i<active;i++){
                        pred[i*W]=e.hwinners[i];
                        if(adaptive&&(done[i]||e.hmargin[i]<stop_margin))conf[i]=0;
                    }
                }
                if(adaptive)cur_w=2;
                for(int k=mtp?1:0;k<W-1;k++){
                    if(adaptive&&cur_w>=min_draft_w){
                        int lc=0,cc=0;
                        for(int i=0;i<active;i++)if(!done[i]){++lc;if(conf[i])++cc;}
                        if(cc<=int(floorf(stop_frac*lc+1e-6f)))break;
                    }
                    VF_SCOPE("extend");
                    if(use_lookup){
                        for(int i=0;i<active;i++)pred[i*W+k]=lookup[i].predict(&pred[i*W],k,k?pred[i*W+k-1]:cur[i]);
                    }else{
                        for(int i=0;i<active;i++){
                            e.hpos[i]=done[i]?0:pos[i]+k;
                            e.hrope_delta[i]=0;
                            e.model.embedding(pred[i*W+k-1],e.hword+i*2048);
                        }
                        if(graph)plan.extend.launch(e);
                        else vf::draft_next(e,active,1);
                        e.sync();
                        for(int i=0;i<active;i++){
                            pred[i*W+k]=e.hwinners[i];
                            if(adaptive&&e.hmargin[i]<stop_margin)conf[i]=0;
                        }
                    }
                    if(adaptive)cur_w=k+2;
                }
                td+=ms(tick);
            }
            sum_w+=cur_w;++cnt_w;
            auto jt=Clock::now();
            {VF_SCOPE("target");
            for(int i=0;i<active;i++){
                e.hpos[i]=done[i]?0:pos[i];
                e.hpending[i]=pending[i];
                e.hrope_delta[i]=0;
                need(e.hpos[i]+cur_w<=e.C,"context exhausted");
                buf[i*cur_w]=cur[i];
                for(int j=1;j<cur_w;j++)buf[i*cur_w+j]=pred[i*W+j-1];
            }
            candidate=past;
            {VF_SCOPE("embedding_gather");e.inputs(active,cur_w,buf.data(),candidate.data());}
            if(graph){
                if(adaptive)plan.step_w[cur_w].launch(e);
                else plan.step.launch(e);
            }else e.target(active,cur_w,0,W>1,true);
            e.sync();tt+=ms(jt);}
            VF_RECORD(target_ready(e));
#if defined(VF_TAIL_IDS) && defined(VF_TP)
            // Diagnostic-only. Valid anonymous expert IDs from the live verifier.
            // No inactive rows, prompts, scores or tensor values are serialized.
            if(setting("VF_CAPTURE_TAIL",0)){
                need(batch==0&&W>1&&active>=1&&W*active<=e.maxout,"tail capture mode");
                vector<int> other,tmp(40*e.maxout*8);
                for(int r=1;r>=0;r--){
                    auto& rank=*e.dev[r];rank.select();
                    vf::check(cudaMemcpy(tmp.data(),rank.tail_buffer,tmp.size()*sizeof(int),cudaMemcpyDeviceToHost),"tail capture");
                    if(r==1){other=tmp;continue;}
                    FILE* out=fopen("tail.bin",round==0?"wbx":"ab");
                    need(out,"tail file");
                    for(int i=0;i<40;i++){
                        int n=W*active,h[]={round,i,n,n};
                        auto row=tmp.data()+i*8*e.maxout;
                        need(equal(row,row+n*8,other.data()+i*8*e.maxout),"rank selectors differ");
                        for(int j=0;j<n;++j){
                            unsigned seen[8]={};
                            for(int a=0;a<8;++a){
                                int v=row[j*8+a];need(unsigned(v)<256,"selector range");
                                unsigned mask=1u<<(v%32);
                                need(!(seen[v/32]&mask),"duplicate selector");seen[v/32]|=mask;
                            }
                        }
                        need(fwrite(h,4,4,out)==4&&fwrite(row,4,n*8,out)==size_t(n*8),"tail write");
                    }
                    need(!fclose(out),"tail flush");
                }
                fprintf(stderr,"tail step=%d active=%d selections=%d ranks_equal=1\n",round,active,W*active*8*40);
            }
#endif
#ifdef VF_HARVEST
            if(setting("VF_SAMPLE_ROWS",0)&&round>=2&&round<10){
                need(batch==0&&active==B&&W*B==e.maxout,"fixed cohort sample");
                int stride=vfexpert::prefill::words(e.maxout);
                for(int r=1;r>=0;r--){
                    auto& rank=*e.dev[r];rank.select();vector<int> tmp(stride*40);
                    vf::check(cudaMemcpy(tmp.data(),rank.queue_sample,tmp.size()*4,cudaMemcpyDeviceToHost),"decode sample");
                    string filename="prefill-r"+to_string(r)+".bin";
                    FILE* fp=fopen(filename.c_str(),round==2?"wbx":"ab");
                    need(fp,"sample file");
                    for(int i=0;i<40;i++){
                        int h[]={round-2,i,e.maxout,stride};
                        need(fwrite(h,4,4,fp)==4&&fwrite(&tmp[i*stride],4,stride,fp)==size_t(stride),"save sample");
                    }
                    need(!fclose(fp),"sample flush");
                }
            }
#endif
            auto ct=Clock::now();
            if(features.is_open()){
                vf::check(cudaMemcpy(last_hidden.data(),e.mixed,B*2048*4,cudaMemcpyDeviceToHost),"read hidden");
                features.write((char*)last_hidden.data(),last_hidden.size()*4);need(bool(features),"save features");
            }
            int paid=0;
            {VF_SCOPE("verify_commit");
            for(int i=0;i<active;i++){
                if(done[i])continue;
                int keep=0;
                while(keep+1<cur_w&&e.hwinners[i*cur_w+keep]==pred[i*W+keep])++keep;
                ++roots;matched+=keep;
#ifdef VF_WORKER_EVENTS
                int paid_before=paid;
#endif
                for(int j=0;j<=keep;j++){
                    int id=e.hwinners[i*cur_w+j];
                    paid+=emit(i,id);
                    if(j<keep)prev[i*W+j]=id;
                }
                VF_RECORD(lane(i,pos[i],paid-paid_before,keep));
                if(keep+1==cur_w)past[i]=candidate[i];
                else for(int j=0;j<=keep;j++){
                    int id=buf[i*cur_w+j];
                    past[i]=id==vfhc::eos?vfhc::History{}:vfhc::History{id,past[i].last};
                }
                pending[i]=keep;cur[i]=e.hwinners[i*cur_w+keep];pos[i]+=1+keep;
            }
            prev_w=cur_w;
            }
            VF_RECORD(commit(out));
            tc+=ms(ct);kept+=paid;if(round>=skip)steady+=paid;
            times.push_back(ms(tick));
        }
        long long d1=dual::stamp();events::mark(3);events::report(batch);
        if(adaptive&&cnt_w)fprintf(stderr,"adaptive_draft margin=%.3f frac=%.2f min_w=%d avg_w=%.3f rounds=%lld\n",
                                   stop_margin,stop_frac,min_draft_w,double(sum_w)/cnt_w,cnt_w);
        VF_RECORD(finish(d1));
#if defined(VF_STATE_PROOF) && defined(VF_TP)
        if(G)vfproof::both(e,batch,"gen");
#endif
#ifdef VF_MIXED
        arrival.close();
#endif
        double initial=(p1-p0)/1e6,duration=(d1-d0)/1e6;
        int warm=min(skip,int(times.size()));
        double st=accumulate(times.begin()+warm,times.end(),0.);
        uint64_t hash=14695981039346656037ull;
        for(int i=0;i<B;i++){
            need(done[i],"unfinished answer");
            if(save.is_open())save<<batch<<','<<i<<','<<out[i].size();
            hash=(hash^uint64_t(out[i].size()))*1099511628211ull;
            for(int id:out[i]){
                hash=(hash^uint64_t(id))*1099511628211ull;
                if(save.is_open())save<<','<<id;
            }
            if(save.is_open())save<<'\n';
        }
        if(save.is_open()){save.flush();need(bool(save),"saving answers");}
#ifdef VF_TP
        long free_measured=e.free_mib();
#else
        long free_measured=available();
#endif
        fprintf(report,"%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%.3f,%zu,%d,%d,%d,%d,%.5f,%.4f,%.6f,%.6f,%d,%.5f,%d,%.4f,%.4f,%.4f,%.4f,%ld,%016llx,%d,%d,%lld,%lld,%lld,%lld,%d,%d,%d\n",
            batch,B,P,G,W,engine_split,1,chunk,initial,tokens*1000./initial,times.size(),roots,matched,kept,stopped,
            duration,1000.*kept/max(duration,1e-6),percentile(times,.50),percentile(times,.95),warm,st,steady,
            1000.*steady/max(st,1e-6),td,tt,tc,free_measured,(unsigned long long)hash,tokens,bare,p0,p1,d0,d1,
            tokens-reuse*(B-1)-from_store,reuse,int(replay));fflush(report);
    }
    // Long-lived serve loop: admit complete submissions between decode
    // steps, prefill joining slots while live slots wait, reset reused slots,
    // and honour cancels at any time. Fixed B-row graphs are never resized.
    void serve_loop(ServeInput& input){
        ServeState st(B,W,chunk);
        const bool use_lookup=source&&W>1,mtp=source!=2&&W>1;
        vector<int> buf(chunk);
        vector<vfhc::History> candidate(B);
        auto finish_slot=[&](int i,const char* reason){
            if(!st.live[i])return;
            st.live[i]=0;st.live_count--;
            if(reason)printf("%d end %s\n",i,reason);
            else printf("%d end\n",i);
            fflush(stdout);
        };
        auto request_reject=[&](int slot,const string& reason){
            printf("reject %d %s\n",slot,reason.c_str());fflush(stdout);
        };
        auto emit=[&](int i,int id){
            if(!st.live[i])return 0;
            need(unsigned(id)<unsigned(vfhc::vocab),"invalid output ID");
            if(halt&&(id==vfhc::eos||id==248046)){finish_slot(i,nullptr);return 0;}
            if(use_lookup)st.lookup[i].append(id);
            printf("%d %d\n",i,id);fflush(stdout);
            ++st.made[i];
            if(st.made[i]>=st.limit[i])finish_slot(i,nullptr);
            return 1;
        };
        const bool steer_loaded=e.steer_loaded();
        auto process_line=[&](const string& line){
            int cs=0;
            if(parse_serve_cancel(line,cs)){
                if(cs>=0&&cs<B){
                    if(st.live[cs]){finish_slot(cs,"cancel");}
                    else{
                        bool erased=false;
                        auto drop_from=[&](vector<ServeRequest>& v){
                            for(auto it=v.begin();it!=v.end();){
                                if(it->slot==cs){it=v.erase(it);erased=true;}else ++it;
                            }
                        };
                        drop_from(st.building);
                        for(auto& q:st.ready)drop_from(q);
                        while(!st.ready.empty()&&st.ready.front().empty())st.ready.pop_front();
                        if(erased){
                            st.pending_mrope[cs]={};
                            printf("%d end cancel\n",cs);fflush(stdout);
                        }
                    }
                }
                return;
            }
            MropeSpec ms_parsed;
            if(parse_serve_mrope(line,B,cs,ms_parsed)){
                st.pending_mrope[cs]=move(ms_parsed);
                return;
            }
            size_t a=line.find_first_not_of(" \t");
            if(a==string::npos){
                if(!st.building.empty()){
                    st.ready.push_back(move(st.building));
                    st.building.clear();
                }
                return;
            }
            if(line[a]=='#')return;
            istringstream in(line);
            string slot_tok;
            if(!(in>>slot_tok)){
                fprintf(stderr,"serve dropped bad request: unreadable slot: %s\n",line.c_str());
                fflush(stderr);return;
            }
            char* endp=nullptr;errno=0;
            long sl=strtol(slot_tok.c_str(),&endp,10);
            if(errno||endp==slot_tok.c_str()||*endp||sl<INT_MIN||sl>INT_MAX){
                fprintf(stderr,"serve dropped bad request: unreadable slot: %s\n",line.c_str());
                fflush(stderr);return;
            }
            int slot=int(sl);
            if(slot<0||slot>=B){
                request_reject(slot,"slot_range");return;
            }
            auto reject_and_clear=[&](const char* reason){
                st.pending_mrope[slot]={};
                request_reject(slot,reason);
            };
            long long nv=0;
            if(!(in>>nv)||nv<1||nv>1048576){
                reject_and_clear("prompt_length");return;
            }
            int n=int(nv);
            ServeRequest r;
            r.slot=slot;r.prompt.resize(n);
            const int vmax=e.model.vocab_limit();
            for(int j=0;j<n;j++){
                long long tv=0;
                if(!(in>>tv)){
                    reject_and_clear("prompt_ids");return;
                }
                if(tv<0||tv>=vmax){
                    reject_and_clear("token_id");return;
                }
                r.prompt[j]=int(tv);
            }
            long long mt=0;
            if(!(in>>mt)||mt<1||mt>INT_MAX){
                reject_and_clear("max_tokens");return;
            }
            r.max_tokens=int(mt);
            string extra;
            if(in>>extra){
                // "steer SHARE" at the end: that share (0 to 2) of the loaded direction is taken out of this conversation
                string share,more;
                if(extra!="steer"||!steer_loaded||!(in>>share)||(in>>more)){
                    reject_and_clear("trailing_field");return;
                }
                char* se=nullptr;errno=0;
                float sv=strtof(share.c_str(),&se);
                if(errno||se==share.c_str()||*se||!(sv>=0.f&&sv<=2.f)){
                    reject_and_clear("bad_steer");return;
                }
                r.steer=sv;
            }
            if(st.live[slot]){
                reject_and_clear("slot_live");return;
            }
            bool duplicate=false;
            for(const auto& q:st.building){
                if(q.slot==r.slot){duplicate=true;break;}
            }
            if(duplicate){
                reject_and_clear("duplicate_slot");return;
            }
            if(st.building.size()>=size_t(B)){
                reject_and_clear("too_many");return;
            }
            if(st.pending_mrope[slot].active&&!validate_mrope_spans(n,st.pending_mrope[slot])){
                reject_and_clear("mrope_bounds");return;
            }
            r.mrope=move(st.pending_mrope[slot]);
            st.pending_mrope[slot]={};
            st.building.push_back(move(r));
        };
        auto drain_lines=[&](){
            input.pump(0);
            while(!input.lines.empty()){
                string line=move(input.lines.front());input.lines.pop_front();
                process_line(line);
            }
        };
        const bool prefix_cache=setting("VF_PREFIX_CACHE",1)!=0;
        auto prefill_slot=[&](int slot,const vector<int>& prompt,const MropeSpec& mrope_spec,int start_offset=0){
            int count=int(prompt.size());
            if(start_offset>=count)return;
            vf::PromptArithmetic arithmetic;
            int piece=chunk;
            const int aligned_end=(prefix_cache&&!mrope_spec.active&&st.rope_delta[slot]==0)
                                  ? (count/piece)*piece : 0;
            int* d_mrope[2]={nullptr,nullptr};
            if(mrope_spec.active){
                vector<int> h_mrope;
                build_mrope_3d(count,mrope_spec,h_mrope);
#ifdef VF_TP
                for(int j=0;j<2;j++){
                    e.dev[j]->select();
                    vf::check(cudaMalloc(&d_mrope[j],h_mrope.size()*sizeof(int)),"alloc mrope");
                    vf::check(cudaMemcpy(d_mrope[j],h_mrope.data(),h_mrope.size()*sizeof(int),cudaMemcpyHostToDevice),"copy mrope");
                    e.dev[j]->mrope=d_mrope[j];
                }
                e.select();
#else
                vf::check(cudaMalloc(&d_mrope[0],h_mrope.size()*sizeof(int)),"alloc mrope");
                vf::check(cudaMemcpy(d_mrope[0],h_mrope.data(),h_mrope.size()*sizeof(int),cudaMemcpyHostToDevice),"copy mrope");
                e.mrope=d_mrope[0];
#endif
            }
            auto free_mrope=[&](){
                if(!mrope_spec.active)return;
#ifdef VF_TP
                for(int j=0;j<2;j++){
                    e.dev[j]->mrope=nullptr;
                    if(d_mrope[j]){e.dev[j]->select();cudaFree(d_mrope[j]);d_mrope[j]=nullptr;}
                }
                e.select();
#else
                e.mrope=nullptr;
                if(d_mrope[0]){cudaFree(d_mrope[0]);d_mrope[0]=nullptr;}
#endif
            };
#ifdef VF_PROMPT_LAB
            const bool ahead=vfplan::active(vfplan::next);
            bool swapped=false;
            auto rotate_inputs=[&](){
                swap(e.hword,e.next_word);swap(e.hemb,e.next_emb);
                e.dev[1]->hword=e.hword;e.dev[1]->hemb=e.hemb;
                swapped=!swapped;
            };
#endif
            for(int offset=start_offset;offset<count;offset+=piece){
                drain_lines();
                if(!st.live[slot]){
#ifdef VF_PROMPT_LAB
                    if(ahead&&swapped)rotate_inputs();
#endif
                    free_mrope();
                    return;
                }
                int T=min(piece,count-offset);bool end=offset+T==count;
#ifdef VF_PROMPT_LAB
                if(!ahead||offset==start_offset)
#endif
                    copy_n(prompt.data()+offset,T,&buf[0]);
                e.hpos[0]=offset;
                e.hpending[0]=0;
                e.hrope_delta[0]=st.rope_delta[slot];
#ifdef VF_PROMPT_LAB
                if(!ahead||offset==start_offset)
#endif
                {VF_SCOPE("embedding_gather");e.inputs(1,T,buf.data(),st.past.data()+slot);}
                const vfhc::History past_at_chunk=st.past[slot];
                e.steer_dump_now=end;
                {VF_SCOPE("prompt_target");e.target(1,T,slot,false,end);}
                e.steer_dump_now=false;
                if(mtp){VF_SCOPE("prompt_draft");vf::feed_draft(e,1,T,slot);}
#ifdef VF_PROMPT_LAB
                if(ahead&&!end){
                    VF_SCOPE("next_ple_gather");
                    int following=min(piece,count-offset-T);
                    copy_n(prompt.data()+offset+T,following,&buf[0]);
                    e.dev[0]->stage(1,following,buf.data(),st.past.data()+slot);
                }
#endif
                e.sync();
                drain_lines();
#ifdef VF_PROMPT_LAB
                if(!st.live[slot]){
                    if(ahead&&swapped)rotate_inputs();
                    free_mrope();
                    return;
                }
                if(ahead&&(!end||swapped))rotate_inputs();
#else
                if(!st.live[slot]){free_mrope();return;}
#endif
                if(end)st.cur[slot]=e.hwinners[0];
                st.pos[slot]+=T;
                // Save chunk-aligned checkpoint right at aligned_end so every future
                // resumed prefill executes with identical chunk boundaries (100% bit-exact!).
                if(aligned_end>start_offset&&offset+T==aligned_end){
                    vector<int> prefix_toks(prompt.begin(),prompt.begin()+aligned_end);
                    save_serve_ckpt(e,st,slot,prefix_toks,end?st.cur[slot]:-1,&past_at_chunk);
                }
            }
            free_mrope();
            if(mrope_spec.active)st.rope_delta[slot]=mrope_spec.delta;
        };
        int prev_w=W;
#ifdef VF_KV_VMM
        vfkv::Pool* pools[2]={&e.kv,&e.partner->kv};
        const int shared=setting("VF_KV_SHARED",786432);
        auto resize=[&](int slot,int target){
            const int prev0=pools[0]->size(slot);
            pools[0]->resize(slot,target);
            try{
                pools[1]->resize(slot,target);
            }catch(...){
                try{pools[0]->resize(slot,prev0);}catch(...){}
                throw;
            }
        };
        auto claim=[&](int slot,int grant){
            // Retain cached prefixes on device until room is needed by another
            // turn. Checkpoints already own the recurrent state and hot rings.
            int total=grant;
            for(int s=0;s<B;s++)if(s!=slot)total+=e.kv.size(s);
            while(total>shared){
                int victim=-1;
                for(int s=0;s<B;s++)if(s!=slot && !st.live[s] && e.kv.size(s) &&
                        (victim<0||e.kv.size(s)>e.kv.size(victim)))victim=s;
                if(victim<0)break;
                auto& old=st.ckpt[victim];
                if(old.valid)for(int d=0;d<2;d++)
                    pools[d]->transfer(victim,int(old.tokens.size()),old.parked[d],true);
                total-=e.kv.size(victim);
                resize(victim,0);
            }
            resize(slot,grant);
        };
#endif
        auto admit=[&](vector<ServeRequest>& sub){
            vector<ServeRequest> ok;
            for(auto& r:sub){
                if(r.slot<0||r.slot>=B){request_reject(r.slot,"slot_range");continue;}
                if(st.live[r.slot]){request_reject(r.slot,"slot_live");continue;}
                long long L=(long long)r.prompt.size();
                long long required=(r.max_tokens>=2)?L+r.max_tokens-2+W:L;
                long long scap=vfqsa::detail::slot_capacity(r.slot,e.C);
                if(L>scap||required>scap){request_reject(r.slot,"capacity");continue;}
                ok.push_back(move(r));
            }
            if(ok.empty())return;
            const bool had_live=(st.live_count>0);
            vector<uint8_t> was_live(B,0);
            for(int i=0;i<B;i++)was_live[i]=st.live[i];
            if(mtp&&had_live){
#ifdef VF_TP
                vf::save_live_r(e,B,prev_w);
#else
                vf::check(cudaMemcpyAsync(e.target_r,e.r,size_t(B)*prev_w*8192*sizeof(float),
                    cudaMemcpyDeviceToDevice,e.queue),"save live r");
#endif
                e.sync();
            }
            vector<int> reuse_len(ok.size(),0);
            vector<uint8_t> admitted(ok.size(),0);
            for(size_t oi=0;oi<ok.size();++oi){
                auto& r=ok[oi];
                auto& ck=st.ckpt[r.slot];
                bool hit=prefix_cache&&ck.valid&&!r.mrope.active&&ck.rope_delta==0&&
                         ck.steer==r.steer&&
                         !ck.tokens.empty()&&
                         (r.prompt.size()>ck.tokens.size()||
                          (r.prompt.size()==ck.tokens.size()&&ck.first_tok>=0))&&
                         equal(ck.tokens.begin(),ck.tokens.end(),r.prompt.begin());
#ifdef VF_KV_VMM
                const int limit=int(r.prompt.size())+(r.max_tokens>=2?r.max_tokens-2+W:0);
                try{
                    claim(r.slot,vfkv::grant(limit,e.C));
                    for(int d=0;d<2;d++)if(!ck.parked[d].empty()){
                        if(hit)pools[d]->transfer(r.slot,int(ck.tokens.size()),ck.parked[d],false);
                        else vector<unsigned char>().swap(ck.parked[d]);
                    }
                }catch(const exception& ex){
                    fprintf(stderr,"vf kv claim failed slot=%d: %s\n",r.slot,ex.what());
                    try{resize(r.slot,0);}catch(...){}
                    request_reject(r.slot,"oom");
                    continue;
                }
#endif
                admitted[oi]=1;
                if(hit){
                    int k=int(ck.tokens.size());
                    reuse_len[oi]=k;
                    restore_serve_ckpt(e,st,r.slot);
                    fprintf(stderr,"vf prefix hit slot=%d reused=%d/%zu delta=%zu\n",
                        r.slot,k,r.prompt.size(),r.prompt.size()-size_t(k));
                }else{
                    ck.valid=false;
                    reset_serve_slot(e,st,r.slot);
                }
                st.steer[r.slot]=r.steer;
                e.steer_set(r.slot,r.steer);
                st.live[r.slot]=1;st.live_count++;
                st.limit[r.slot]=r.max_tokens;st.made[r.slot]=0;
            }
            bool new_live=false;
            for(size_t oi=0;oi<ok.size();++oi){
                if(!admitted[oi])continue;
                auto& r=ok[oi];
                drain_lines();
                if(!st.live[r.slot])continue;
                int start_off=reuse_len[oi];
                if(start_off<int(r.prompt.size())){
                    prefill_slot(r.slot,r.prompt,r.mrope,start_off);
                    drain_lines();
                    if(!st.live[r.slot])continue;
                }
                if(use_lookup){for(int id:r.prompt)if(id!=-1)st.lookup[r.slot].append(id);}
                new_live=true;
                emit(r.slot,st.cur[r.slot]);
            }
            drain_lines();
            if(mtp){
                if(had_live){
#ifdef VF_TP
                    vf::restore_live_r(e,B,prev_w);
                    for(int s=0;s<B;s++)if(st.live[s]&&!was_live[s])vf::seed_carry_slot(e,s,prev_w);
#else
                    vf::check(cudaMemcpyAsync(e.r,e.target_r,size_t(B)*prev_w*8192*sizeof(float),
                        cudaMemcpyDeviceToDevice,e.queue),"restore live r");
                    for(int s=0;s<B;s++)if(st.live[s]&&!was_live[s])
                        vf::expand_carry_slot<<<prev_w*32,256,0,e.queue>>>(e.carry+size_t(s)*8192,e.r+size_t(s)*prev_w*8192);
#endif
                    e.sync();
                }else if(new_live){
#ifdef VF_TP
                    vf::seed_carry(e,B,W);
#else
                    vf::expand_carry<<<B*W*32,256,0,e.queue>>>(e.carry,e.r,W);
#endif
                    e.sync();
                    prev_w=W;
                }
            }
        };
        for(;;){
            drain_lines();
#ifdef VF_KV_VMM
            for(int i=0;i<B;i++)if(!st.live[i]&&e.kv.size(i)){
                int keep=st.ckpt[i].valid ? int(st.ckpt[i].tokens.size()) : 0;
                resize(i,vfkv::grant(keep,e.C));
            }
#endif
            while(st.live_count==0&&st.ready.empty()&&!input.eof){
                input.pump(-1);
                while(!input.lines.empty()){
                    string line=move(input.lines.front());input.lines.pop_front();
                    process_line(line);
                }
            }
            if(!st.ready.empty()){
                auto sub=move(st.ready.front());st.ready.pop_front();
                admit(sub);
                continue;
            }
            if(st.live_count==0){
                if(input.eof)break;
                continue;
            }
            drain_lines();
            if(st.live_count==0)continue;
            auto& plan=plans[B];
            int cur_w=W;
            if(W>1){
                vector<char> conf(B,1);
                if(mtp){
                    VF_SCOPE("proposal");
                    int pw=adaptive?prev_w:W;
                    for(int i=0;i<B;i++){
                        bool lv=st.live[i];
                        e.hpos[i]=lv?st.pos[i]-st.pending[i]:0;
                        e.hpending[i]=lv?st.pending[i]:0;
                        e.hrope_delta[i]=lv?st.rope_delta[i]:0;
                        for(int j=0;j<pw;j++){
                            int tok=lv?(j<st.pending[i]?st.prev[i*W+j]:st.cur[i]):0;
                            need(tok>=0&&tok<vfhc::vocab,"proposal token");
                            e.model.embedding(tok,e.hword+(i*pw+j)*2048);
                        }
                    }
                    if(graph){
                        if(adaptive)plan.proposal_w[pw].launch(e);
                        else plan.proposal.launch(e);
                    }else vf::draft_next(e,B,pw);
                    e.sync();
                    for(int i=0;i<B;i++){
                        st.pred[i*W]=st.live[i]?e.hwinners[i]:0;
                        if(adaptive&&(!st.live[i]||e.hmargin[i]<stop_margin))conf[i]=0;
                    }
                }
                if(adaptive)cur_w=2;
                for(int k=mtp?1:0;k<W-1;k++){
                    if(adaptive&&cur_w>=min_draft_w){
                        int lc=0,cc=0;
                        for(int i=0;i<B;i++)if(st.live[i]){++lc;if(conf[i])++cc;}
                        if(cc<=int(floorf(stop_frac*lc+1e-6f)))break;
                    }
                    VF_SCOPE("extend");
                    if(use_lookup){
                        for(int i=0;i<B;i++)st.pred[i*W+k]=st.live[i]?st.lookup[i].predict(
                            &st.pred[i*W],k,k?st.pred[i*W+k-1]:st.cur[i]):0;
                    }else{
                        for(int i=0;i<B;i++){
                            bool lv=st.live[i];
                            e.hpos[i]=lv?st.pos[i]+k:0;
                            e.hrope_delta[i]=lv?st.rope_delta[i]:0;
                            int tok=lv?st.pred[i*W+k-1]:0;
                            need(tok>=0&&tok<vfhc::vocab,"draft token");
                            e.model.embedding(tok,e.hword+i*2048);
                        }
                        if(graph)plan.extend.launch(e);
                        else vf::draft_next(e,B,1);
                        e.sync();
                        for(int i=0;i<B;i++){
                            st.pred[i*W+k]=st.live[i]?e.hwinners[i]:0;
                            if(adaptive&&e.hmargin[i]<stop_margin)conf[i]=0;
                        }
                    }
                    if(adaptive)cur_w=k+2;
                }
            }
            drain_lines();
            if(st.live_count==0)continue;
            {VF_SCOPE("target");
            for(int i=0;i<B;i++){
                bool lv=st.live[i];
                e.hpos[i]=lv?st.pos[i]:0;
                e.hpending[i]=lv?st.pending[i]:0;
                e.hrope_delta[i]=lv?st.rope_delta[i]:0;
                need(!lv||e.hpos[i]+cur_w<=vfqsa::detail::slot_capacity(i,e.C),"context exhausted");
                buf[i*cur_w]=lv?st.cur[i]:0;
                for(int j=1;j<cur_w;j++)buf[i*cur_w+j]=lv?st.pred[i*W+j-1]:0;
            }
            candidate=st.past;
            {VF_SCOPE("embedding_gather");e.inputs(B,cur_w,buf.data(),candidate.data());}
            if(graph){
                if(adaptive)plan.step_w[cur_w].launch(e);
                else plan.step.launch(e);
            }else e.target(B,cur_w,0,W>1,true);
            e.sync();}
            drain_lines();
            {VF_SCOPE("verify_commit");
            for(int i=0;i<B;i++){
                if(!st.live[i])continue;
                int keep=0;
                while(keep+1<cur_w&&e.hwinners[i*cur_w+keep]==st.pred[i*W+keep])++keep;
                for(int j=0;j<=keep;j++){
                    int id=e.hwinners[i*cur_w+j];
                    emit(i,id);
                    if(j<keep)st.prev[i*W+j]=id;
                }
                if(keep+1==cur_w)st.past[i]=candidate[i];
                else for(int j=0;j<=keep;j++){
                    int id=buf[i*cur_w+j];
                    st.past[i]=id==vfhc::eos?vfhc::History{}:vfhc::History{id,st.past[i].last};
                }
                st.pending[i]=keep;st.cur[i]=e.hwinners[i*cur_w+keep];st.pos[i]+=1+keep;
            }
            prev_w=cur_w;
            }
        }
        fflush(stdout);
    }
};
int main(int argc,char** argv){
    try{
#if defined(VF_STATE_PROOF) && defined(VF_TP)
        need(vfproof::level()>=0&&vfproof::level()<=3&&
             (vfproof::level()<2||(!setting("VF_GRAPH",1)&&!setting("VF_SCREEN",0))),"logit proof requires eager unscreened logits");
#endif
        if(argc>=2&&string(argv[1])=="--serve"){
            need(argc==7,"usage vfdecode --serve MODEL PLE B W CAPACITY");
            need(!setting("VF_DUAL",0),"serve is one process");
            need(!engine_split||!setting("VF_COLD_TOKENS",0),"serve cold prefix unsupported");
            int B=atoi(argv[4]),W=atoi(argv[5]),C=atoi(argv[6]);
#ifdef VF_KV_VMM
            need(C==1048576 && !setting("VF_RESET_CHECK",0) && !setting("VF_STATE_PROOF",0),
                 "VMM uses full-window serve layouts without full-buffer diagnostics");
#endif
            need(B>=1&&B<=16&&C>=1&&C<=1048576&&W>=1&&W<=vf::max_width,"serve bounds");
            const auto& tc=vfqsa::detail::tier_caps();
            need(tc.count>=0,"invalid VF_SLOT_CAPS");
            if(tc.count>0){
                need(tc.count==B,"VF_SLOT_CAPS count must match B");
                for(int i=0;i<B;i++){need(tc.cap[i]<=C,"VF_SLOT_CAPS entry exceeds CAPACITY");}
            }
            int chunk=setting("VF_BATCH",256);
            need(chunk>=B*W&&chunk<=512&&B*W<=vf::out_rows,"chunk or width");
            events::init();auto t0=Clock::now();
            vf::Model m(argv[2]);vf::Table t(argv[3]);
            if(auto* path=getenv("VF_TRUNK_OVERLAY"))m.overlay(path);
            string caps_line=m.has_pictures()?"caps cancel join reject vision":"caps cancel join reject";
            if(setting("VF_PREFIX_CACHE",1)!=0)caps_line+=" prefix";
            // VF_STEER=FILE: 2048 floats of length 1. A request line that ends in " steer SHARE" has that share of the
            // direction taken out of its rows after every join (VF_STEER_LAYERS="FIRST LAST": only after these layers;
            // 40 is the drafter's). Off unless asked for: without VF_STEER no steering kernel is launched at all.
            vector<float> steer_v;int steer_lo=0,steer_hi=40;
            if(const char* sp=getenv("VF_STEER")){
                FILE* sf=fopen(sp,"rb");steer_v.resize(2048);
                need(sf&&fread(steer_v.data(),4,2048,sf)==2048&&fgetc(sf)==EOF,"VF_STEER: a file of exactly 2048 floats");
                fclose(sf);
                double n2=0;for(float x:steer_v)n2+=double(x)*x;
                need(fabs(n2-1.0)<1e-3,"VF_STEER: the direction must have length 1");
                if(const char* sl=getenv("VF_STEER_LAYERS"))
                    need(sscanf(sl,"%d %d",&steer_lo,&steer_hi)==2&&steer_lo>=0&&steer_hi>=steer_lo&&steer_hi<=40,
                         "VF_STEER_LAYERS: \"FIRST LAST\", 0 to 40");
                caps_line+=" steer";
            }
            if(tc.count>0){
                caps_line+=" slots=";
                for(int i=0;i<B;i++){if(i)caps_line+=",";caps_line+=to_string(tc.cap[i]);}
            }
#ifdef VF_TP
#ifdef VF_COLD_ALIAS
            need(vfcold::configure(0),"serve cold registration");
#endif
            int sflags=fcntl(STDIN_FILENO,F_GETFL,0);
            need(sflags>=0&&fcntl(STDIN_FILENO,F_SETFL,sflags|O_NONBLOCK)==0,"stdin nonblocking");
            Runtime e(m,t,B,C,chunk,W>1,40,argv[2],W);
#else
            int sflags=fcntl(STDIN_FILENO,F_GETFL,0);
            need(sflags>=0&&fcntl(STDIN_FILENO,F_SETFL,sflags|O_NONBLOCK)==0,"stdin nonblocking");
            Runtime e(m,t,B,C,chunk,W>1,40,-1,W);
#endif
            if(!steer_v.empty())e.steer_setup(steer_v.data(),steer_lo,steer_hi);
            if(const char* dp=getenv("VF_STEER_DUMP")){e.steer_dump=fopen(dp,"ab");need(e.steer_dump!=nullptr,"VF_STEER_DUMP");}
            if(setting("VF_RESET_CHECK",0)){
                ServeState chk(B,W,chunk);
                serve_reset_check(e,chk);
                return 0;
            }
            Benchmark run(B,1,1,W,chunk,e,true);
            fprintf(stderr,"ready in %.2f ms free=%ld MiB\n",ms(t0),available());
            // The server commits a switch only after both ranks have loaded.
            puts(caps_line.c_str());fflush(stdout);
            ServeInput input;
            run.serve_loop(input);
            return 0;
        }
#ifdef VF_KV_VMM
        need(false,"VF_KV_VMM binary supports --serve mode only");
#endif
        need(argc==11,"usage vf MODEL PLE FILE.i32 B P G W 0 GROUPS 1");
        need(!engine_split||!setting("VF_DUAL",0),"multiple independent ranks requested for split engine");
        int status=dual::start(argv);if(status>=0)return status;
        int B=atoi(argv[4]),P=atoi(argv[5]),G=atoi(argv[6]),W=atoi(argv[7]),groups=atoi(argv[9]);
        // G excludes the first committed token. G=0 is a one-token TTFT test.
        need(B>=1&&B<=16&&P>=1&&P<=131072&&G>=0&&G<=8192&&(W>=1&&W<=vf::max_width)&&groups>0&&groups<=1024,
             "request bounds");
        need(atoi(argv[8])==engine_split&&atoi(argv[10])==1,"native split mode or GPU sampler");
        int chunk=setting("VF_BATCH",256);
        need(chunk>=B*W&&chunk<=512&&B*W<=vf::out_rows,"chunk or width");
        int C=max(setting("VF_RESERVE",0),P+G+max(3,W-1));
        bool gen=string(argv[3])=="rand";
        ifstream source;vector<int> input(B*P);
        if(!gen){source.open(argv[3],ios::binary);need(bool(source),"tokens");}
        mt19937 rng(20261216u+(dual::rank==1));
        events::init();auto t0=Clock::now();
        vf::Model m(argv[1]);vf::Table t(argv[2]);
        if(auto* path=getenv("VF_TRUNK_OVERLAY"))m.overlay(path);
#ifdef VF_TP
#ifdef VF_COLD_ALIAS
        int cold=setting("VF_COLD_TOKENS",0);
        need(vfcold::configure(cold)&&(!cold||(B>1&&setting("VF_COMMON",0)&&!gen&&cold<P&&cold%chunk==0)),
             "invalid shared cold prefix");
#endif
#ifdef VF_MIXED
        Runtime e(m,t,B+1,C,chunk,W>1,40,argv[1],W);
#else
        Runtime e(m,t,B,C,chunk,W>1,40,argv[1],W);
#endif
#else
        Runtime e(m,t,B,C,chunk,W>1,40,-1,W);
#endif
        Benchmark run(B,P,G,W,chunk,e);
#ifdef VF_MIXED
        need(W==4&&G==511&&P==211&&B==3&&groups==6,"mixed fixture");
        run.mixed.init(e,B,W,groups);
#endif
#ifdef VF_BURST
        // Paired contrasts keep one resident model. Allocate both sets of
        // graphs ahead of time, then independently prefill each burst.
        int compare=setting("VF_CHUNK_COMPARE",0);
        int other=setting("VF_OTHER_WIDTH",0);
        if(compare)need(!other&&groups==6&&chunk==512&&G==0&&W==4&&!setting("VF_SWEEP",0),"cold matrix");
        if(other)need(other>=2&&other<W&&groups==6&&!setting("VF_SWEEP",0),"paired widths");
        unique_ptr<Benchmark> alternate;
        if(other){
            const char* path=getenv("VF_ANSWERS");need(path,"paired answer log");
            string base(path);
            need(!unsetenv("VF_ANSWERS"),"paired setup");
            alternate=make_unique<Benchmark>(B,P,G,other,chunk,e);
            need(!setenv("VF_ANSWERS",base.c_str(),1),"paired answers");
            // Both paths append to one stream, retaining chronological order.
            run.save.close();run.save.open(base,ios::app);need(bool(run.save),"first paired log");
            alternate->save.open(base,ios::app);need(bool(alternate->save),"second paired log");
        }
#endif
        fprintf(stderr,"ready in %.2f ms free=%ld MiB\n",ms(t0),available());
        puts(fields);fflush(stdout);
        for(int k=0;k<groups;k++){
            if(gen){for(auto& v:input)v=32+int(rng()%240000);}
            else{
                if(dual::rank==1)source.seekg(size_t(P)*B*4,ios::cur);
                need(bool(source.read((char*)input.data(),size_t(P)*B*4)),"input rows");
                if(dual::rank==0)source.seekg(size_t(P)*B*4,ios::cur);
            }
#ifdef VF_BURST
#ifdef VF_PROMPT_LAB
#ifdef VF_MIXED
            // One warm-up for each variant then five rotated measurement sets.
            // Each request combination appears in all five order positions.
            for(int j=0;j<5;++j){
                vfmixed::mode=(j+k)%5;
                run.run(5*k+j,input);
            }
            continue;
#endif
            if(setting("VF_PAIR_PLANS",0)){
                need(!other&&!compare&&!setting("VF_SWEEP",0)&&groups>=2,"paired plans shape");
                int a=setting("VF_PROMPT_PLAN",0),b=setting("VF_OTHER_PLAN",0);
                need(a!=b,"identical prefill plans");
                bool reverse=(k+setting("VF_SWAP",0))%2;
                vfplan::current=reverse?b:a;run.run(2*k,input);
                vfplan::current=reverse?a:b;run.run(2*k+1,input);
                continue;
            }
#endif
            if(compare){
                // Six balanced orderings, one discarded warmup per budget.
                static constexpr int plan[][3]={{256,128,512},{128,256,512},{512,256,128},
                                      {256,512,128},{128,512,256},{512,128,256}};
                for(int j=0;j<3;j++){
                    run.chunk=plan[k][j];
                    run.run(3*k+j,input);
                }
                continue;
            }
            if(other){
                bool reverse=(k+setting("VF_SWAP",0))%2;
                Benchmark& a=reverse?run:*alternate;
                Benchmark& b=reverse?*alternate:run;
                a.run(2*k,input);b.run(2*k+1,input);
                continue;
            }
#endif
#if defined(VF_REPLAY_MATCH) && defined(VF_VERIFY_GDN) && defined(VF_GROUP_DECODE) && defined(VF_TP)
            int repeat=setting("VF_REPLAY_MATCH",0);
            if(repeat){
                // Keep the first real prefill, then restore the exact recurrent,
                // convolution, PLE, draft and KV state ahead of each timed decode.
                // Both graph families remain resident throughout the experiment.
                need(repeat>=2&&repeat<=20&&groups==1&&W>1&&G>0&&source&&
                    !setting("VF_DRAFT_SOURCE",0)&&!setting("VF_SWEEP",0)&&!setting("VF_DEVICE_TIMES",0)&&
                    !setting("VF_FORK_STORE",0)&&!getenv("VF_FEATURES")&&!setting("VF_PROFILE",0)&&
                    setting("VF_GRAPH",1)&&getenv("VF_ANSWERS"),"matching settings");
                auto initial=std::make_pair(e.group_mode,e.verify_mode);
                int oldmode=setting("VF_CONTROL_GROUP",0),oldverify=setting("VF_CONTROL_VERIFY",0);
                need((oldmode==0||(oldmode==2&&e.prepack==3))&&(oldverify==0||oldverify==1),"replay control");
                string savepath=getenv("VF_ANSWERS");run.save.close();
                need(!unsetenv("VF_ANSWERS"),"unsetting control answer path");
                for(auto* d:e.dev){d->group_mode=oldmode;d->verify_mode=oldverify;}
#ifdef VF_TAIL_MOE
                int newtail=e.tail_plan,oldtail=setting("VF_CONTROL_TAIL",0);
                need(!oldtail||(oldtail==1&&oldmode==2&&B==8&&W==7),"replay tail control");
                for(auto* d:e.dev)d->tail_plan=oldtail;
#endif
#ifdef VF_PROMPT_LAB
                int plain=e.dev[0]->plain_mode;
                for(auto* d:e.dev)d->plain_mode=0;
                int pm=e.dev[0]->product_mode, hm=e.dev[0]->mixer_mode;
                for(auto* d:e.dev)d->mixer_mode=0;
                for(auto* d:e.dev)d->product_mode=0;
#endif
                Benchmark baseline(B,P,G,W,chunk,e);
#ifdef VF_PROMPT_LAB
                for(auto* d:e.dev){d->plain_mode=plain;d->product_mode=pm;d->mixer_mode=hm;}
#endif
#ifdef VF_TAIL_MOE
                for(auto* d:e.dev)d->tail_plan=newtail;
                fprintf(stderr,"replay_tail base=%d test=%d\n",oldtail,newtail);
#endif
                for(auto* d:e.dev){d->group_mode=initial.first;d->verify_mode=initial.second;}
                need(!setenv("VF_ANSWERS",savepath.c_str(),1),"restoring answer path");
                run.save.open(savepath,ios::app);baseline.save.open(savepath,ios::app);
                need(bool(run.save)&&bool(baseline.save),"replay answer streams");
                vf::Prefix prefix;
                for(int j=0;j<repeat;j++)for(int order=0;order<2;order++){
                    bool variant=(j+order+setting("VF_SWAP",0))&1;
                    int index=2*j+order;
                    fprintf(stderr,"replay batch=%d pair=%d arm=%d group=%d verifier=%d\n",index,j,int(variant),
                        variant?initial.first:oldmode,variant?initial.second:oldverify);
                    (variant?run:baseline).run(index,input,&prefix);
                }
                continue;
            }
#endif
            if(!setting("VF_SWEEP",0))run.run(k,input);
            else{
                need(groups==1&&W>1&&source&&setting("VF_DRAFT_SOURCE",0)==0&&
                     !getenv("VF_FEATURES")&&!setting("VF_PROFILE",0)&&getenv("VF_ANSWERS"),"sweep settings");
                vf::Prefix prefix;
                string saved=getenv("VF_ANSWERS");
                need(saved.size()>8&&saved.substr(saved.size()-8)=="-ids.csv","answer stem");
                run.run(k,input,&prefix);
                for(int w=W-1;w>=1;--w){
                    string stem=saved.substr(0,saved.size()-8);
                    stem.insert(stem.size()-(dual::rank>=0?2:0),"w"+to_string(w));
                    need(!setenv("VF_ANSWERS",(stem+"-ids.csv").c_str(),1),"replay answers");
                    FILE* report=fopen((stem+".csv").c_str(),"wx");
                    need(report,"width replay log");
                    fprintf(report,"%s\n",fields);
                    fprintf(stderr,"reusing the original prompt state for width %d\n",w);
                    Benchmark replay(B,P,G,w,chunk,e);
                    replay.run(k,input,&prefix,report);
                    need(!fclose(report),"save replay log");
                }
            }
        }
#ifdef VF_PROMPT_LAB
        e.sync();
        fprintf(stderr,"next_ple prepared=%llu work_us=%llu checked=%llu rows=%llu duplicate=%llu\n",e.prepared,e.embedding_us,e.embedding_checks,e.next_rows.rows,e.next_rows.hits);
        for(int r=1;r>=0;r--){
            auto& device=*e.dev[r];device.select();device.plan.report(r);
            fprintf(stderr,"product rank=%d mode=%d built=%llu\n",r,device.product_mode,device.product_built);
            fprintf(stderr,"mixer rank=%d mode=%d built=%llu\n",r,device.mixer_mode,device.hc_built);
            fprintf(stderr,"plain rank=%d mode=%d built=%llu\n",r,device.plain_mode,device.plain_built);
#ifdef VF_WARM_CACHE
            device.warm.report(r);
#endif
            fprintf(stderr,"mirror rank=%d calls=%llu wire_bytes=%llu\n",r,device.mirror.calls,device.mirror.bytes);
        }
#endif
        if(!gen)need(source.peek()==EOF,"trailing input IDs");
        events::finish();return 0;
    }catch(const std::exception& x){fprintf(stderr,"native error %s\n",x.what());return 1;}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
