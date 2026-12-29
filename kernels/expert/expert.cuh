#pragma once
// One routed-expert layer on SM70: schedule, fused weight decode + HMMA, epilogues, weighted sum.
// Shapes, counts and the weight format are parameters. The Mistral 5 Nano instance is at the end of the file.
// A warp multiplies 16 weight rows by up to 8*TMAX tokens. Its four octets each integrate a quarter of K,
// so no weight is decoded twice, then the quarters are reduced. One persistent block per SM.
#include "rotate.cuh"
#include "format_rtr.cuh"
// ABLATE is for timing only: bit 0 no decode, bit 1 no activation load,
// bit 2 no HMMA, bit 3 no clamp/square, bit 4 no weight load in the shared path. Results are then wrong.
#ifndef ABLATE
#define ABLATE 0
#endif
#ifndef SYNC
#define SYNC 0       // 1: the warps of a block start every item together
#endif
#ifndef PFX
#define PFX 0      // activation prefetch distance in double steps, 0 = off
#endif
#ifndef TMAX
#define TMAX 4       // token tiles per warp. 6 and 8 decode less but ran slower (RESULTS.md)
#endif
HD constexpr int slots_max(int n,int topk,int experts) { return n*topk+7*(n*topk<experts ? n*topk : experts); }   // every expert in use rounds up to whole 8-slot tiles
constexpr int WARPS=8, THREADS=256;
#ifndef WIDE
#define WIDE 0       // off: correct but slower so far (RESULTS.md). 1: experts with more than TMAX token tiles decode once for 2, 4 or 8 warps through shared memory. 0: every warp decodes
#endif
#ifndef TW
#define TW 4         // token tiles per warp in shared jobs
#endif
#ifndef GMAX
#define GMAX 4       // most warps that share one decode. 8 reads every activation from L2 for only 32 weight rows
#endif
constexpr int JMAX=WIDE ? GMAX*TW : TMAX;                                  // most tiles in one job
// Warps that share one decode, for a job of this many tiles. 1: the warp decodes into its own registers.
HD constexpr int sharers(int tiles) { return !WIDE||tiles<=TMAX ? 1 : tiles<=2*TW ? 2 : tiles<=4*TW ? 4 : 8; }
HD constexpr int row_tiles(int g) { return g==1 ? 2 : g==2 ? 2 : 4; }      // 8-row weight tiles that one warp multiplies
HD constexpr int item_rows(int g) { return g==1 ? 16*WARPS : WARPS/g*row_tiles(g)*8; }   // weight rows one block does at a time
HD constexpr int job_units(int tiles) { return 16*WARPS/item_rows(sharers(tiles)); }     // items per 128 weight rows
struct Job { int expert,start,tiles,first; };                              // slots start .. start+8*tiles, start%8==0. first: units of all jobs before
struct Plan { int jobs,units,slots,next; int hot_jobs,hot_units,next_w1,next_w2,cold_next_w1,cold_next_w2; }; // partitioned hot/cold + zero-memset counters
extern __shared__ u32 dsm[];

// ---- schedule ----
static __global__ void sched_count(const u16* ids,int n,int* hist) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) atomicAdd(hist+ids[i],1);
}
// One block, one thread per expert. 2-barrier warp-shuffle scan; partitions hot jobs [0..hot_jobs) before cold jobs [hot_jobs..jobs).
template<int NEXP> DEV void plan_block(const int* hist,int* cursor,Job* jobs,Plan* plan,const u8* const* experts=nullptr) {
    static_assert(NEXP%32==0 && NEXP<=1024);
    constexpr int NW=NEXP/32;
    __shared__ int ws[5][NW];
    const int e=threadIdx.x, lane=e&31, wid=e>>5;
    const int c=(hist[e]+7)/8, J=(c+JMAX-1)/JMAX, lo=J ? c/J : 0, extra=J ? c%J : 0;
    const int u=J ? extra*job_units(lo+1)+(J-extra)*job_units(lo) : 0;
    const bool is_cold=(experts!=nullptr) && (c>0) && (experts[e]==nullptr);
    const int v[5]={c, is_cold ? 0 : J, is_cold ? 0 : u, is_cold ? J : 0, is_cold ? u : 0};
    int sc[5];
#pragma unroll
    for(int q=0;q<5;++q) {
        int x=v[q];
#pragma unroll
        for(int d=1;d<32;d<<=1) { int o=__shfl_up_sync(~0u,x,d); if(lane>=d) x+=o; }
        sc[q]=x;
        if(lane==31) ws[q][wid]=x;
    }
    __syncthreads();
    if(wid==0) {
#pragma unroll
        for(int q=0;q<5;++q) {
            int x=(lane<NW) ? ws[q][lane] : 0;
#pragma unroll
            for(int d=1;d<NW;d<<=1) { int o=__shfl_up_sync(~0u,x,d); if(lane>=d) x+=o; }
            if(lane<NW) ws[q][lane]=x;
        }
    }
    __syncthreads();
#pragma unroll
    for(int q=0;q<5;++q) if(wid>0) sc[q]+=ws[q][wid-1];
    const int hot_jobs=ws[1][NW-1], hot_units=ws[2][NW-1];
    int s=(sc[0]-v[0])*8;
    cursor[e]=s;
    if(J) {
        const int j=is_cold ? (hot_jobs + sc[3] - v[3]) : (sc[1] - v[1]);
        int w=is_cold ? (hot_units + sc[4] - v[4]) : (sc[2] - v[2]);
        for(int i=0;i<J;++i) { const int n=lo+(i<extra); jobs[j+i]=Job{e,s,n,w}; s+=8*n; w+=job_units(n); }
    }
    if(e==NEXP-1) *plan=Plan{hot_jobs+ws[3][NW-1], hot_units+ws[4][NW-1], ws[0][NW-1]*8, 0, hot_jobs, hot_units, 0, 0, 0, 0};
}
template<int NEXP> __global__ __launch_bounds__(NEXP) void sched_plan(const int* hist,int* cursor,Job* jobs,Plan* plan,const u8* const* experts=nullptr) { plan_block<NEXP>(hist,cursor,jobs,plan,experts); }
// order[slot] = token*topk+j, or -1 for padding. where is its inverse.
static __global__ void sched_scatter(const u16* ids,int n,int* cursor,int* order,int* where) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) { const int s=atomicAdd(cursor+ids[i],1); order[s]=i; where[i]=s; }
}

// ---- multiply ----
#ifndef PHASE
#define PHASE 0      // 1: sum the clocks of every warp's item phases: start (first weight load), loop, epilogue. Timing builds only
#endif
#if PHASE
__device__ unsigned long long g_phase[2][5];                               // per matrix: start, loop, epilogue, items, HMMAs
#endif
#ifndef MMAVOL
#define MMAVOL volatile
#endif
DEV void mma(float (&c)[8],uint2 x,uint2 w) {
    asm MMAVOL("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7])
        : "r"(x.x),"r"(x.y),"r"(w.x),"r"(w.y));
}
DEV float clamp_relu2(float y,float scale=16.0f) {                       // clamped_relu2(routed=True), the formula
#if BF16
    const float u=bf16_round(y),z=fmaxf(bf16_round(tanhf(u/scale)*scale),0.0f);
#else
    const float z=fmaxf(tanhf(y/scale)*scale,0.0f);
#endif
    return z*z;
}
// With BF16 the result depends on 16 bits only. Below scale/32 the clamp is the identity, from 8*scale on it is constant,
// and the 1024 values in between come from a table that clamp_setup fills with the formula above. scale must be a power of two.
__constant__ u32 c_clamp[513];                                             // 1024 x BF16, then the bits of scale/32
static __global__ void clamp_fill(u32* out,float scale,u32 low) { const int i=threadIdx.x; if(i<1024) reinterpret_cast<u16*>(out)[i]=bf16_bits(clamp_relu2(bf16_value(low+i),scale)); }
static void clamp_setup(float scale,cudaStream_t st) {
    Dev<u32> t(512); u32 host[513]; float lo=scale/32; memcpy(&host[512],&lo,4); host[512]>>=16;
    clamp_fill<<<1,1024,0,st>>>(t.p,scale,host[512]); CK(cudaStreamSynchronize(st)); t.get(host,512); CK(cudaMemcpyToSymbol(c_clamp,host,sizeof(host))); CK(cudaDeviceSynchronize());
}
DEV u32 clamp_lookup(const u32* sm,float y) {                              // bf16(clamp_relu2(y))
    const int b=bf16_bits(y),i=b-int(c_clamp[512]);
    if(b&0x8000) return 0;
    if(i<0) { const float u=bf16_value(b); return bf16_bits(u*u); }
    return reinterpret_cast<const u16*>(sm)[min(i,1023)];
}
// Test: how many of the 65536 inputs differ between table and formula (NaN inputs skipped).
static __global__ void clamp_check(int* bad,float scale) {
    __shared__ u32 sm[512]; const int t=threadIdx.x; for(int i=t;i<512;i+=256) sm[i]=c_clamp[i]; __syncthreads();
    const u32 b=blockIdx.x*256+t; if((b&0x7fff)<=0x7f80 && clamp_lookup(sm,bf16_value(b))!=bf16_bits(clamp_relu2(bf16_value(b),scale))) atomicAdd(bad,1);
}
DEV u32 pack_out(float a,float b) {
#if BF16
    return bf16_bits(a)|bf16_bits(b)<<16;
#else
    const __half2 h=__floats2half2_rn(a,b); return *reinterpret_cast<const u32*>(&h);
#endif
}
#ifndef CLAMP_TABLE
#define CLAMP_TABLE BF16
#endif
// An epilogue turns two scaled results into 32 stored bits. sm: its smem bytes of shared memory, filled by setup.
struct ActNone { static constexpr int smem=0; DEV static void setup(u32*) {} DEV static u32 pack(const u32*,float a,float b) { return pack_out(a,b); } };
struct ActClampRelu2 {
    static constexpr int smem=CLAMP_TABLE ? 2048 : 0;
    DEV static void setup(u32* sm) { if(CLAMP_TABLE) for(int i=threadIdx.x;i<512;i+=blockDim.x) sm[i]=c_clamp[i]; }
    DEV static u32 pack(const u32* sm,float a,float b) {
        if(ABLATE&8) return pack_out(a,b);
        if(CLAMP_TABLE) return clamp_lookup(sm,a)|clamp_lookup(sm,b)<<16;
        return pack_out(clamp_relu2(a),clamp_relu2(b));
    }
};
// c[p][z]: this octet's quarter of the sums for weight rows 8*(row8+p).. and token tile z.
// Reduce-scatter over the four quarters: quarter q ends up with output pair q of every 8x8 block.
template<class F,class ACT,int M,int RT,int T> DEV void store(const float (&c)[RT][T][8],const u8* scales,const u32* sm,int row8,int start,u16* dst,int tiles) {   // only the first `tiles` of T are stored
    const int lane=threadIdx.x&31,q=(lane>>2)&3,ox=(lane&2)+(q>>1)*4,oy=(lane&1)+4*(lane>>4)+(q&1)*2;
    u16* out=dst+size_t(start>>3)*(M*8)+size_t(row8)*64+oy*8+ox; const bool b0=q&1,b1=q&2;
#pragma unroll
    for(int p=0;p<RT;++p) {
        const u32 sb=*reinterpret_cast<const u32*>(reinterpret_cast<const u16*>(scales)+(row8+p)*8+ox);
        const float s0=__half2float(__ushort_as_half(sb&0xffff)),s1=__half2float(__ushort_as_half(sb>>16));
#pragma unroll
        for(int z=0;z<T;++z) {
            const float* v=c[p][z]; float r[2][2],o[2];
#pragma unroll
            for(int g=0;g<2;++g)
#pragma unroll
                for(int e=0;e<2;++e) r[g][e]=(b0 ? v[4*g+2+e] : v[4*g+e])+__shfl_xor_sync(~0u,b0 ? v[4*g+e] : v[4*g+2+e],4);
#pragma unroll
            for(int e=0;e<2;++e) o[e]=(b1 ? r[1][e] : r[0][e])+__shfl_xor_sync(~0u,b1 ? r[0][e] : r[1][e],8);
            const u32 bits=ACT::pack(sm+F::smem/4,o[0]*s0,o[1]*s1); if(z<tiles) *reinterpret_cast<u32*>(out+z*(M*8)+p*64)=bits;
        }
    }
}
// The 16 weight rows 16*i.. of one job against T tiles of 8 tokens. x is in_tile (K per slot), dst is out_tile (M per slot).
template<class F,class ACT,int K,int M,int T> DEV void tile(const u8* section,const u32* sm,typename F::Args t,
        int i,const u16* x,int start,u16* dst) {
    typedef typename F::template Rows<K> Rows;
    const int lane=threadIdx.x&31,q=(lane>>2)&3,oct=(lane&3)+4*(lane>>4);
    const uint4* xp=reinterpret_cast<const uint4*>(x)+size_t(start>>3)*K+q*8+oct;
    // Keep the item loop outside: with it in here ptxas spills kilobytes.
#if PHASE
    const long long p0=clock64();
#endif
    Rows r0,r1; r0.begin(section,2*i,q*8+oct); r1.begin(section,2*i+1,q*8+oct);
    {
        float c[2][T][8];
#pragma unroll
        for(int z=0;z<T;++z)
#pragma unroll
            for(int j=0;j<8;++j) c[0][z][j]=c[1][z][j]=0;
#if PHASE
        long long p1=0;
#endif
#pragma unroll 1
        for(int ch=0;ch<Rows::CH;++ch) {
            r0.advance(ch); r1.advance(ch);
#if PHASE
            if(!ch) { asm volatile(""::"r"(r0.w[0]+r1.w[0])); p1=clock64(); }
#endif
#pragma unroll
            for(int s=0;s<Rows::C/4;s+=2) {
                uint4 xv[T];
#pragma unroll
                for(int z=0;z<T;++z) {
                    const uint4* at=xp+z*K+(ch*Rows::C+4*s)*4;
                    if(ABLATE&2) xv[z]=make_uint4(r0.w[z&7],r1.w[z&7],r0.w[(z+s)&7],r1.w[(z+s)&7]); else xv[z]=*at;
                }
#if PFX
#pragma unroll
                for(int z=0;z<T;++z) asm volatile("prefetch.global.L1 [%0];"::"l"(xp+z*K+(ch*Rows::C+4*s)*4+32*PFX));
#endif
#pragma unroll
                for(int h=0;h<2;++h) {
                    const int j=2*(s+h); uint2 a,b;
                    if(ABLATE&1) { a=make_uint2(r0.w[j&7],r0.w[(j+3)&7]); b=make_uint2(r1.w[j&7],r1.w[(j+3)&7]); }
                    else { a.x=r0.pair(sm,t,j,ch==0); b.x=r1.pair(sm,t,j,ch==0); a.y=r0.pair(sm,t,j+1,false); b.y=r1.pair(sm,t,j+1,false); }
#pragma unroll
                    for(int z=0;z<T;++z) {
                        const uint2 v=h ? make_uint2(xv[z].z,xv[z].w) : make_uint2(xv[z].x,xv[z].y);
                        if(ABLATE&4) { c[0][z][0]=__uint_as_float(__float_as_uint(c[0][z][0])^v.x^v.y^a.x^a.y); c[1][z][0]=__uint_as_float(__float_as_uint(c[1][z][0])^b.x^b.y); }
                        else { mma(c[0][z],v,a); mma(c[1][z],v,b); }
                    }
                }
            }
        }
#if PHASE
        asm volatile(""::"f"(c[1][T-1][7])); const long long p2=clock64();
#endif
        store<F,ACT,M,2,T>(c,section+F::code_bytes(M,K),sm,2*i,start,dst,T);
#if PHASE
        const long long p3=clock64(); const unsigned long long v[5]={(unsigned long long)(p1-p0),(unsigned long long)(p2-p1),(unsigned long long)(p3-p2),1,2*T*K/16};
        if(!lane) for(int e=0;e<5;++e) atomicAdd(&g_phase[K>M][e],v[e]);
#endif
    }
}
template<class F,class ACT,int K,int M,int T> DEV void dispatch(int want,const u8* section,const u32* sm,typename F::Args t,
        int i,const u16* x,int start,u16* dst) {
    if constexpr(T>1) if(want<T) { dispatch<F,ACT,K,M,T-1>(want,section,sm,t,i,x,start,dst); return; }
    tile<F,ACT,K,M,T>(section,sm,t,i,x,start,dst);
}
#ifndef STAGGER
#define STAGGER 1    // 1: of the two warps on a scheduler one decodes first and one multiplies first, so table lookups and HMMA overlap
#endif
// Shared decode: G warps take the same RT row tiles and split the job's token tiles. A block does 8/G row sets at once.
// Each warp decodes one row tile of its set into shared memory, 16 weights per quarter at a time: lane l stores the operand that lane l
// of every sharing warp loads, so neither side has bank conflicts. Two buffers: decode step s+1, multiply step s, barrier.
constexpr int SHARE_BYTES=2*WARPS*1024;
template<class F,int K> struct Decoder {
    typedef typename F::template Rows<K> Rows; static constexpr int C=Rows::C,SPOTS=C/16;
    Rows r;
    // 16 weights of every quarter, starting at at*16 weights into the quarter
    template<int P> DEV void spot(const u32* sm,typename F::Args t,bool first,uint4* to) const {
#pragma unroll
        for(int h=0;h<2;++h) { const int j=8*P+4*h; if(ABLATE&1) to[h*32+(threadIdx.x&31)]=make_uint4(r.w[0],r.w[1],r.w[2],r.w[3]); else to[h*32+(threadIdx.x&31)]=make_uint4(r.pair(sm,t,j,first),r.pair(sm,t,j+1,false),r.pair(sm,t,j+2,false),r.pair(sm,t,j+3,false)); }
    }
    template<int P> DEV void pick(int p,const u32* sm,typename F::Args t,bool first,uint4* to) const { if constexpr(P<SPOTS) { if(p==P) spot<P>(sm,t,first,to); else pick<P+1>(p,sm,t,first,to); } }
};
template<class F,class ACT,int K,int M,int G,int T> DEV void shared_tile(const u8* section,u32* sm,typename F::Args t,
        int set,const u16* x,int start,int tiles,u16* dst) {
    constexpr int RT=row_tiles(G),SUBS=G/RT,RL=K/4,STEP=16*SUBS,NS=RL/STEP; typedef Decoder<F,K> Dec; static_assert(Dec::C%STEP==0 && RL%STEP==0);
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,q=(lane>>2)&3,oct=(lane&3)+4*(lane>>4),me=warp%G,group=warp-me,row8=(set+warp/G)*RT;
    const int mine=tiles/G+(me<tiles%G),skip=me*(tiles/G)+min(me,tiles%G),at0=mine ? start+8*skip : start;   // a warp without tokens still decodes
    const uint4* xp=reinterpret_cast<const uint4*>(x)+size_t(at0>>3)*K+q*8+oct; uint4* buf=reinterpret_cast<uint4*>(sm+(F::smem+ACT::smem)/4);
    const int last=max(min(T,mine)-1,0);                                   // T or T-1 tiles are ours; a missing one re-reads our last and is not stored
    Dec d; d.r.begin(section,row8+me%RT,q*8+oct);
    auto decode=[&](int s) {
        const int v=s*STEP+me/RT*16,ch=v/Dec::C; if((s*STEP)%Dec::C==0) d.r.advance(ch);
        d.template pick<0>((v%Dec::C)/16,sm,t,ch==0,buf+(s&1)*WARPS*64+warp*64);
    };
    float c[RT][T][8];
#pragma unroll
    for(int p=0;p<RT;++p)
#pragma unroll
        for(int z=0;z<T;++z)
#pragma unroll
            for(int j=0;j<8;++j) c[p][z][j]=0;
#if PHASE
    const long long p0=clock64();
#endif
    decode(0); __syncthreads(); const bool early=!STAGGER||(warp&4);       // warps w and w+4 share a scheduler
#if PHASE
    const long long p1=clock64();
#endif
#pragma unroll 1
    for(int s=0;s<NS;++s) {
        if(early && s+1<NS) decode(s+1);
        const uint4* wb=buf+(s&1)*WARPS*64+group*64+lane;
#pragma unroll 1
        for(int e=0;e<2*SUBS;++e) {                                        // 8 weights of every quarter
            uint4 xv[T],wv[RT];
#pragma unroll
            for(int z=0;z<T;++z) if(ABLATE&2) xv[z]=make_uint4(d.r.w[z&3],d.r.w[0],d.r.w[1],d.r.w[z&3]); else xv[z]=xp[(z<T-1 ? z : last)*K+(s*STEP+8*e)*4];
#pragma unroll
            for(int p=0;p<RT;++p) if(ABLATE&16) wv[p]=make_uint4(d.r.w[p&3],d.r.w[2],d.r.w[3],d.r.w[p&3]); else wv[p]=wb[((e>>1)*RT+p)*64+(e&1)*32];
#pragma unroll
            for(int h=0;h<2;++h)
#pragma unroll
                for(int z=0;z<T;++z)
#pragma unroll
                    for(int p=0;p<RT;++p) {
                        const uint2 u=h ? make_uint2(xv[z].z,xv[z].w) : make_uint2(xv[z].x,xv[z].y),v=h ? make_uint2(wv[p].z,wv[p].w) : make_uint2(wv[p].x,wv[p].y);
                        if(ABLATE&4) c[p][z][0]=__uint_as_float(__float_as_uint(c[p][z][0])^u.x^u.y^v.x^v.y); else mma(c[p][z],u,v);
                    }
        }
        if(!early && s+1<NS) decode(s+1);
        __syncthreads();
    }
#if PHASE
    const long long p2=clock64();
#endif
    store<F,ACT,M,RT,T>(c,section+F::code_bytes(M,K),sm,row8,at0,dst,mine);
#if PHASE
    const long long p3=clock64(); const unsigned long long v[5]={(unsigned long long)(p1-p0),(unsigned long long)(p2-p1),(unsigned long long)(p3-p2),1,(unsigned long long)mine*RT*K/16};
    if(!lane) for(int e=0;e<5;++e) atomicAdd(&g_phase[K>M][e],v[e]);
#endif
}
template<class F,class ACT,int K,int M,int G,int T> DEV void shared_dispatch(int want,const u8* section,u32* sm,typename F::Args t,
        int set,const u16* x,int start,int tiles,u16* dst) {
    if constexpr(T>1) if(want<T) { shared_dispatch<F,ACT,K,M,G,T-1>(want,section,sm,t,set,x,start,tiles,dst); return; }
    shared_tile<F,ACT,K,M,G,T>(section,sm,t,set,x,start,tiles,dst);
}
#ifndef BLOCKTIME
#define BLOCKTIME 0                                                        // 1: clocks each warp was busy, per matrix, block and warp
#endif
#if BLOCKTIME
__device__ int g_clock[2][80][WARPS];
#endif
// Blocks draw items in job order from one counter, so the SMs work on the same tokens and the same expert at the same time and
// share both through L2. Contiguous shares of the job list read all activations from HBM again and again (RESULTS.md).
// section_off: byte offset of this matrix (codes, then FP16 row scales) in an expert record. plan->next must be 0 at the start.
// mode: 0 = full via plan->next (legacy), 1 = hot via next_w1/w2, 2 = cold via cold_next_w1/w2, 3 = full via next_w1/w2
template<class F,class ACT,int K,int M> __global__ __launch_bounds__(THREADS,1) void multiply(const u8* const* experts,size_t section_off,
        typename F::Args t,const Job* jobs,Plan* plan,const u16* x,u16* dst,int mode=0) {
    constexpr int Q=M/(16*WARPS); static_assert(M%(16*WARPS)==0 && K%32==0);   // items per unit
    const int j_lo=(mode==2) ? plan->hot_jobs : 0;
    const int J=(mode==1) ? plan->hot_jobs : plan->jobs;
    const int start_it=((mode==2) ? plan->hot_units : 0)*Q;
    const int total=((mode==1) ? plan->hot_units : plan->units)*Q;
    if(start_it>=total || (int)blockIdx.x>=(total-start_it)) return;
    int* counter=(mode==0) ? &plan->next
               : (mode==2) ? (section_off ? &plan->cold_next_w2 : &plan->cold_next_w1)
                           : (section_off ? &plan->next_w2      : &plan->next_w1);
    __shared__ int drawn;
#if BLOCKTIME
    const long long began=clock64();
#endif
    ACT::setup(dsm+F::smem/4); F::setup(dsm,t);                            // F::setup ends with a barrier
    const int warp=threadIdx.x/32; int j=j_lo; bool first_draw=true;
#pragma unroll 1
    for(;;) {
        __syncthreads(); if(!threadIdx.x) drawn=atomicAdd(counter,1); __syncthreads();
        const int it=start_it+drawn; if(it>=total) break;
        if(first_draw) { first_draw=false; int b=J; while(b-j>1) { const int m=(j+b)/2; if(jobs[m].first*Q<=it) j=m; else b=m; } }
        else while(j+1<J && jobs[j+1].first*Q<=it) ++j;                    // items only grow
        const Job g=jobs[j]; const int G=sharers(g.tiles),i=it-g.first*Q; const u8* section=experts[g.expert]+section_off;
        if(G==1) dispatch<F,ACT,K,M,TMAX>(g.tiles,section,dsm,t,i*WARPS+warp,x,g.start,dst);
        if constexpr(WIDE) {
            const int per=(g.tiles+G-1)/G,set=i*(WARPS/G);
            if(G==2) shared_dispatch<F,ACT,K,M,2,TW>(per,section,dsm,t,set,x,g.start,g.tiles,dst);
            if constexpr(GMAX>=4) if(G==4) shared_dispatch<F,ACT,K,M,4,TW>(per,section,dsm,t,set,x,g.start,g.tiles,dst);
            if constexpr(GMAX>=8) if(G==8) shared_dispatch<F,ACT,K,M,8,TW>(per,section,dsm,t,set,x,g.start,g.tiles,dst);
        }
    }
#if BLOCKTIME
    if(!(threadIdx.x&31)) g_clock[K>M][blockIdx.x][warp]=int(clock64()-began);
#endif
}

// Single row-tile (8 rows/warp), T=1 tile for W2 decode (Q=12 items/expert, fills all 80 SMs at N=1, ~80 regs/thread).
template<class F,class ACT,int K,int M> DEV void tile_r1_t1(const u8* section,const u32* sm,typename F::Args t,
        int row8,const u16* x,int start,u16* dst) {
    typedef typename F::template Rows<K> Rows;
    const int lane=threadIdx.x&31,q=(lane>>2)&3,oct=(lane&3)+4*(lane>>4);
    const uint4* xp=reinterpret_cast<const uint4*>(x)+size_t(start>>3)*K+q*8+oct;
    Rows r0; r0.begin(section,row8,q*8+oct);
    float c[1][1][8];
#pragma unroll
    for(int j=0;j<8;++j) c[0][0][j]=0;
#pragma unroll 1
    for(int ch=0;ch<Rows::CH;++ch) {
        r0.advance(ch);
#pragma unroll
        for(int s=0;s<Rows::C/4;s+=2) {
            const uint4 xv=xp[(ch*Rows::C+4*s)*4];
#pragma unroll
            for(int h=0;h<2;++h) {
                const int j=2*(s+h);
                uint2 a;
                a.x=r0.pair(sm,t,j,ch==0);
                a.y=r0.pair(sm,t,j+1,false);
                const uint2 v=h ? make_uint2(xv.z,xv.w) : make_uint2(xv.x,xv.y);
                mma(c[0][0],v,a);
            }
        }
    }
    store<F,ACT,M,1,1>(c,section+F::code_bytes(M,K),sm,row8,start,dst,1);
}

// Dedicated T=1 decode multiply overload (n <= 8 => every job has tiles == 1, units == 1).
// Named `multiply` (6-param overload) so draft.cu's `#define multiply multiply_draft` automatically renames it in draft.o,
// preventing the weak-symbol c_clamp collision between moe200.o and draft.o.
// RT=2 (W1, Q=32) or RT=1 (W2, Q=12). MINB=2 for T_SMEM (160 blocks = 2 blocks/SM), MINB=1 for T_PAIR (80 blocks).
template<class F,class ACT,int K,int M,int RT,int MINB> __global__ __launch_bounds__(THREADS,MINB) void multiply(
        const u8* const* experts,size_t section_off,typename F::Args t,const Job* jobs,Plan* plan,const u16* x,u16* dst,int mode=0) {
    constexpr int Q=M/(8*RT*WARPS); static_assert(M%(8*RT*WARPS)==0 && K%32==0);
    const int j_lo=(mode==2) ? plan->hot_jobs : 0;
    const int J=(mode==1) ? plan->hot_jobs : plan->jobs;
    const int start_it=((mode==2) ? plan->hot_units : 0)*Q;
    const int total=((mode==1) ? plan->hot_units : plan->units)*Q;
    if(start_it>=total || (int)blockIdx.x>=(total-start_it)) return;
    int* counter=(mode==0) ? &plan->next
               : (mode==2) ? (section_off ? &plan->cold_next_w2 : &plan->cold_next_w1)
                           : (section_off ? &plan->next_w2      : &plan->next_w1);
    __shared__ int drawn;
    ACT::setup(dsm+F::smem/4); F::setup(dsm,t);
    const int warp=threadIdx.x/32; int j=j_lo; bool first_draw=true;
#pragma unroll 1
    for(;;) {
        __syncthreads(); if(!threadIdx.x) drawn=atomicAdd(counter,1); __syncthreads();
        const int it=start_it+drawn; if(it>=total) break;
        if(first_draw) { first_draw=false; int b=J; while(b-j>1) { const int m=(j+b)/2; if(jobs[m].first*Q<=it) j=m; else b=m; } }
        else while(j+1<J && jobs[j+1].first*Q<=it) ++j;
        const Job g=jobs[j]; const int i=it-g.first*Q; const u8* section=experts[g.expert]+section_off;
        if constexpr(RT==1) tile_r1_t1<F,ACT,K,M>(section,dsm,t,i*WARPS+warp,x,g.start,dst);
        else tile<F,ACT,K,M,1>(section,dsm,t,i*WARPS+warp,x,g.start,dst);
    }
}

// out[n][d] = sum over the topk experts of weight * y, for n < rows. A thread does eight d of D; the last block may have threads left over.
template<class OUT> __global__ void weighted_sum(const u16* y,const int* where,const float* weight,OUT* out,int topk,int D,int rows) {  // OUT: float, or u16 for BF16
    const int i=blockIdx.x*blockDim.x+threadIdx.x,n=i/(D/8),d=i%(D/8); if(n>=rows) return; float a[8]={};
    for(int j=0;j<topk;++j) {
        const uint4 v=*reinterpret_cast<const uint4*>(y+out_tile(where[n*topk+j],d*8,D)); const float w=weight[n*topk+j];
        const u32 b[4]={v.x,v.y,v.z,v.w};
#pragma unroll
        for(int k=0;k<8;++k) { const u32 h=k&1 ? b[k/2]>>16 : b[k/2]&0xffff; a[k]+=w*(BF16 ? bf16_value(h) : __half2float(__ushort_as_half(h))); }
    }
    if constexpr(sizeof(OUT)==2) {
        auto two=[&](int k) { return bf16_bits(a[k])|bf16_bits(a[k+1])<<16; };
        reinterpret_cast<uint4*>(out)[i]=make_uint4(two(0),two(2),two(4),two(6));
    } else {
        reinterpret_cast<float4*>(out)[2*i]=make_float4(a[0],a[1],a[2],a[3]);
        reinterpret_cast<float4*>(out)[2*i+1]=make_float4(a[4],a[5],a[6],a[7]);
    }
}

// ---- the Mistral 5 Nano layer: latent 768, hidden 4096, top 10 of 512, both matrices in one Row Trellis record ----
struct Work { u16 *xr,*xs,*hidden,*y; int *hist,*cursor,*order,*where; Job* jobs; Plan* plan; u32* sign4096; };   // xs, hidden, y, order: slots(n) rows
template<int R,int TAB> struct ExpertLayer {
    static constexpr int LAT=768, HID=4096, TOPK=10, NEXP=512, BLOCKS=80;
    typedef RtrFormat<R,TAB> F; static constexpr bool PERM=permuted<R,TAB>;
    static constexpr size_t OFF2=F::code_bytes(HID,LAT)+2*HID;
    static constexpr int slots(int n) { return slots_max(n,TOPK,NEXP); }
    static constexpr int MINB_T1=(TAB==T_SMEM ? 2 : 1), BLOCKS_T1=(TAB==T_SMEM ? 160 : 80);
    static constexpr int SM1=F::smem+ActClampRelu2::smem+(WIDE ? SHARE_BYTES : 0),SM2=F::smem+ActNone::smem+(WIDE ? SHARE_BYTES : 0);
    static void setup(cudaStream_t st,float clamp=16.0f) {                  // once per GPU
        clamp_setup(clamp,st);
        CK(cudaFuncSetAttribute(multiply<F,ActClampRelu2,LAT,HID>,cudaFuncAttributeMaxDynamicSharedMemorySize,SM1));
        CK(cudaFuncSetAttribute(multiply<F,ActNone,HID,LAT>,cudaFuncAttributeMaxDynamicSharedMemorySize,SM2));
        CK(cudaFuncSetAttribute(multiply<F,ActClampRelu2,LAT,HID,2,MINB_T1>,cudaFuncAttributeMaxDynamicSharedMemorySize,SM1));
        CK(cudaFuncSetAttribute(multiply<F,ActNone,HID,LAT,1,MINB_T1>,cudaFuncAttributeMaxDynamicSharedMemorySize,SM2));
    }
    // Every launch and memset goes to the caller's stream st. There is no default on purpose.
    void schedule(int n,const u16* ids,const Work& w,cudaStream_t st,const u8* const* experts=nullptr) const {
        CK(cudaMemsetAsync(w.hist,0,NEXP*4,st)); CK(cudaMemsetAsync(w.order,255,size_t(slots(n))*4,st));
        sched_count<<<(n*TOPK+255)/256,256,0,st>>>(ids,n*TOPK,w.hist);
        sched_plan<NEXP><<<1,NEXP,0,st>>>(w.hist,w.cursor,w.jobs,w.plan,experts);
        sched_scatter<<<(n*TOPK+255)/256,256,0,st>>>(ids,n*TOPK,w.cursor,w.order,w.where);
    }
    static void rearm(const Work& w,cudaStream_t st) { CK(cudaMemsetAsync(&w.plan->next,0,4,st)); }
    template<class IN> void rot1(int n,const IN* x,const Work& w,cudaStream_t st) const { rotate768<PERM,IN><<<n,256,0,st>>>(x,w.xr); gather<<<(slots(n)/8*LAT+255)/256,256,0,st>>>(w.xr,w.order,w.xs,LAT,TOPK); }
    void w1(const u8* const* e,Tables t,const Work& w,cudaStream_t st) const { rearm(w,st); multiply<F,ActClampRelu2,LAT,HID><<<BLOCKS,THREADS,SM1,st>>>(e,0,t,w.jobs,w.plan,w.xs,w.hidden,0); }
    void w1_hot(const u8* const* e,Tables t,const Work& w,cudaStream_t st,bool t1=false) const {
        if(t1) multiply<F,ActClampRelu2,LAT,HID,2,MINB_T1><<<BLOCKS_T1,THREADS,SM1,st>>>(e,0,t,w.jobs,w.plan,w.xs,w.hidden,1);
        else multiply<F,ActClampRelu2,LAT,HID><<<BLOCKS,THREADS,SM1,st>>>(e,0,t,w.jobs,w.plan,w.xs,w.hidden,1);
    }
    void w1_cold(const u8* const* e,Tables t,const Work& w,cudaStream_t st,bool t1=false) const {
        if(t1) multiply<F,ActClampRelu2,LAT,HID,2,MINB_T1><<<BLOCKS_T1,THREADS,SM1,st>>>(e,0,t,w.jobs,w.plan,w.xs,w.hidden,2);
        else multiply<F,ActClampRelu2,LAT,HID><<<BLOCKS,THREADS,SM1,st>>>(e,0,t,w.jobs,w.plan,w.xs,w.hidden,2);
    }
    void w1_fast(const u8* const* e,Tables t,const Work& w,cudaStream_t st,bool t1=false) const {
        if(t1) multiply<F,ActClampRelu2,LAT,HID,2,MINB_T1><<<BLOCKS_T1,THREADS,SM1,st>>>(e,0,t,w.jobs,w.plan,w.xs,w.hidden,3);
        else multiply<F,ActClampRelu2,LAT,HID><<<BLOCKS,THREADS,SM1,st>>>(e,0,t,w.jobs,w.plan,w.xs,w.hidden,3);
    }
    void rot2(int n,const Work& w,cudaStream_t st) const { rotate4096<PERM><<<slots(n)/2,512,0,st>>>(w.hidden,w.order,w.sign4096); }
    void w2(const u8* const* e,Tables t,const Work& w,cudaStream_t st) const { rearm(w,st); multiply<F,ActNone,HID,LAT><<<BLOCKS,THREADS,SM2,st>>>(e,OFF2,t,w.jobs,w.plan,w.hidden,w.y,0); }
    void w2_hot(const u8* const* e,Tables t,const Work& w,cudaStream_t st,bool t1=false) const {
        if(t1) multiply<F,ActNone,HID,LAT,1,MINB_T1><<<BLOCKS_T1,THREADS,SM2,st>>>(e,OFF2,t,w.jobs,w.plan,w.hidden,w.y,1);
        else multiply<F,ActNone,HID,LAT><<<BLOCKS,THREADS,SM2,st>>>(e,OFF2,t,w.jobs,w.plan,w.hidden,w.y,1);
    }
    void w2_cold(const u8* const* e,Tables t,const Work& w,cudaStream_t st,bool t1=false) const {
        if(t1) multiply<F,ActNone,HID,LAT,1,MINB_T1><<<BLOCKS_T1,THREADS,SM2,st>>>(e,OFF2,t,w.jobs,w.plan,w.hidden,w.y,2);
        else multiply<F,ActNone,HID,LAT><<<BLOCKS,THREADS,SM2,st>>>(e,OFF2,t,w.jobs,w.plan,w.hidden,w.y,2);
    }
    void w2_fast(const u8* const* e,Tables t,const Work& w,cudaStream_t st,bool t1=false) const {
        if(t1) multiply<F,ActNone,HID,LAT,1,MINB_T1><<<BLOCKS_T1,THREADS,SM2,st>>>(e,OFF2,t,w.jobs,w.plan,w.hidden,w.y,3);
        else multiply<F,ActNone,HID,LAT><<<BLOCKS,THREADS,SM2,st>>>(e,OFF2,t,w.jobs,w.plan,w.hidden,w.y,3);
    }
    template<class OUT> void sum(int n,const float* weight,const Work& w,OUT* out,cudaStream_t st) const { weighted_sum<OUT><<<(n*(LAT/8)+255)/256,256,0,st>>>(w.y,w.where,weight,out,TOPK,LAT,n); }
    void run(int n,const float* x,const u16* ids,const float* weight,const u8* const* e,Tables t,const Work& w,float* out,cudaStream_t st) const {
        schedule(n,ids,w,st); rot1(n,x,w,st); w1(e,t,w,st); rot2(n,w,st); w2(e,t,w,st); sum(n,weight,w,out,st);
    }
};
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
