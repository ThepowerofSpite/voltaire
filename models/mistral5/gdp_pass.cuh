// One decode pass of the delta-rule mixer over T tokens per conversation of which the last ones may be rejected later (drafts).
// The state and the conv window in memory hold only tokens that are certain. The T tokens of a pass leave their recurrence inputs behind (raw
// projections and coefficients). The next pass is told how many of them stay (keep), applies exactly those, writes state and window, and goes on
// over its own tokens in registers without writing. So a rejected token never touches the state, and there is one load and one store per pass.
// The arithmetic per token and its order are those of vf_gdp_decode_recgate_kernel (gdp_decode_fused.cuh), whose projection and output kernels are used as they are.
#pragma once
#include "../../kernels/gdp/gdp_layer.cuh"
namespace gdp_pass {
typedef uint16_t u16;
constexpr int SMALL=8,PASS_MAX=64;                                         // most tokens per conversation in one pass. Up to SMALL one kernel does conv and recurrence from shared memory, above it conv_rows() comes first
struct Args {
    const u16 *qkv,*gate,*conv,*norm;                                      // of the pass: [B*T,C], [B*T,H*V]; weights [C,CK], [H*V]
    const float *g,*beta;                                                  // of the pass: [B*T,H], [B*T,H*R]
    const int* keep;                                                       // [B]: tokens of the conversation's previous pass that stay
    u16 *window,*raw; float *state,*coef;                                  // [B,CK-1,C], [B,depth,C], [B,H,K,V], [B,depth,H*(1+R)]
    u16* out;                                                              // [B*T,H*V]
    int T,depth,H,C,Cq,Ck,round; float eps;
    float* y;                                                              // more than SMALL: [B,2*depth,C], conv output of the kept tokens and then of the new ones
    uint32_t committed_mask;                                               // bit b set: token 0 of conversation b's previous pass was already committed to state/window
};
// Conv over four neighbouring channels: x[CK-1] is the token's own row, w the channels' weights. SiLU, then BF16, as in vf_gdp_decode_recgate_kernel.
template<int CK> __device__ __forceinline__ void conv_silu(const float (&x)[CK][4],const float (&w)[4][CK],float* out) {
#pragma unroll
    for(int u=0;u<4;++u) {
        float s=w[u][CK-1]*x[CK-1][u];
#pragma unroll
        for(int j=0;j<CK-1;++j) s=fmaf(w[u][j],x[j][u],s);
        const float y=s/(1.f+expf(-s));
        out[u]=vf_bf16_to_f32(vf_bf16_rne(y));
    }
}
// For passes above SMALL: a thread owns four channels of one conversation and goes through the kept tokens and the new ones in order. It moves the window on and leaves the new rows for the next pass.
template<int CK> __global__ __launch_bounds__(256) void conv_rows(const Args a) {
    const int c=(blockIdx.x*256+threadIdx.x)*4,b=blockIdx.y;
    const int m=a.keep[b]-int((a.committed_mask>>b)&1u);
    const int commit_n=(a.T>0) ? (m+1) : m;
    if(c>=a.C) return;
    u16 *win=a.window+size_t(b)*(CK-1)*a.C+c,*old=a.raw+size_t(b)*a.depth*a.C+c;
    const u16* now=a.qkv+size_t(b)*a.T*a.C+c;
    float* y=a.y+size_t(b)*2*a.depth*a.C+c;
    uint2 h[CK];                                                           // the latest rows, the newest last
    float w[4][CK],x[CK][4];
#pragma unroll
    for(int u=0;u<4;++u)
#pragma unroll
        for(int j=0;j<CK;++j) w[u][j]=vf_bf16_to_f32(a.conv[size_t(c+u)*CK+j]);
#pragma unroll
    for(int j=0;j<CK-1;++j) h[j+1]=*reinterpret_cast<const uint2*>(win+size_t(j)*a.C);
    for(int t=0;t<m+a.T;++t) {
#pragma unroll
        for(int j=0;j<CK-1;++j) h[j]=h[j+1];
        if(t<m) h[CK-1]=*reinterpret_cast<const uint2*>(old+size_t(t)*a.C);
        else {                                                             // all kept rows have been read by now; save only draft tokens (t_new >= 1)
            h[CK-1]=*reinterpret_cast<const uint2*>(now+size_t(t-m)*a.C);
            if(t>m) *reinterpret_cast<uint2*>(old+size_t(t-m-1)*a.C)=h[CK-1];
        }
#pragma unroll
        for(int j=0;j<CK;++j) vf_u2_bf16x4(h[j],x[j]);
        float o[4];
        conv_silu<CK>(x,w,o);
        *reinterpret_cast<float4*>(y+size_t(t)*a.C)=make_float4(o[0],o[1],o[2],o[3]);
        if(t==commit_n-1) {
#pragma unroll
            for(int j=0;j<CK-1;++j) *reinterpret_cast<uint2*>(win+size_t(j)*a.C)=h[j+1];
        }
    }
}
// One block per head and conversation, 8 warps of 8 value columns. T=0 only applies the kept tokens.
// WIDE: conv_rows() has run, its output is read from a.y.
template<int K,int V,int R,int CK,bool WIDE> __global__ __launch_bounds__(256) void recurrence(const Args a) {
    constexpr int MOST=WIDE ? PASS_MAX : SMALL,COLS=8,RPL=K/32,LOCAL=WIDE ? 4 : K*(1+R)+R*V,ROWS=WIDE ? 1 : CK-1+2*SMALL;
    static_assert(V==8*COLS&&RPL==4&&R==3&&CK==4);
    __shared__ __align__(8) u16 raw[ROWS*LOCAL],cw[LOCAL*CK];                           // rows: window, kept draft tokens, new tokens
    __shared__ float cf[2*MOST*(1+R)],ys[MOST*V];
    __shared__ __align__(16) float qk_sh[WIDE ? 4 : (1+R)*K];
    __shared__ __align__(16) float v_sh[WIDE ? 4 : R*V];
    const int h=blockIdx.x,b=blockIdx.y,tid=threadIdx.x,lane=tid&31,wid=tid>>5,c0=wid*COLS,r0=lane*RPL;
    const int m=a.keep[b]-int((a.committed_mask>>b)&1u);
    const int n=m+a.T;
    const int commit_n=(a.T>0) ? (m+1) : m;                                // commit kept drafts + token 0 of this pass directly into state & window
    const int defer_n=(a.T>1) ? (a.T-1) : 0;                               // only draft tokens (t_new = 1..T-1) are deferred for the next pass
    const size_t first=size_t(b)*a.T;                                      // the conversation's first row in the arrays of the pass
    u16 *win=a.window+size_t(b)*(CK-1)*a.C,*old=a.raw+size_t(b)*a.depth*a.C;
    float* oldc=a.coef+size_t(b)*a.depth*a.H*(1+R);
    auto channel=[&](int i) {                                              // of this head's LOCAL channels: q, then k, then v of every step
        if(i<K) return h*K+i;
        if(i<K*(1+R)) return a.Cq+h*R*K+i-K;
        return a.Cq+a.Ck+h*R*V+i-K*(1+R);
    };
    if constexpr(!WIDE) {
        constexpr int LOCAL4=LOCAL/4;
        if(tid<LOCAL4) {
            const int li=tid*4,c=channel(li);
#pragma unroll
            for(int j=0;j<CK-1;++j) *reinterpret_cast<uint2*>(&raw[j*LOCAL+li])=*reinterpret_cast<const uint2*>(win+size_t(j)*a.C+c);
            for(int t=0;t<m;++t) *reinterpret_cast<uint2*>(&raw[(CK-1+t)*LOCAL+li])=*reinterpret_cast<const uint2*>(old+size_t(t)*a.C+c);
            for(int t=0;t<a.T;++t) *reinterpret_cast<uint2*>(&raw[(CK-1+m+t)*LOCAL+li])=*reinterpret_cast<const uint2*>(a.qkv+(first+t)*a.C+c);
        }
        for(int ch=tid;ch<LOCAL;ch+=256)
            *reinterpret_cast<uint2*>(&cw[ch*4])=*reinterpret_cast<const uint2*>(a.conv+size_t(channel(ch))*4);
    }
    if(tid<n) {
        const int t=tid-m;
        const float* o=oldc+size_t(tid)*a.H*(1+R);
        cf[tid*(1+R)]=t<0 ? o[h] : a.g[(first+t)*a.H+h];
        for(int j=0;j<R;++j) cf[tid*(1+R)+1+j]=t<0 ? o[a.H+h*R+j] : a.beta[(first+t)*a.H*R+h*R+j];
    }
    __syncthreads();
    if constexpr(!WIDE) {
        constexpr int LOCAL4=LOCAL/4;
        if(tid<LOCAL4) {
            const int li=tid*4,c=channel(li);
            if(commit_n>0) {
#pragma unroll
                for(int j=0;j<CK-1;++j) *reinterpret_cast<uint2*>(win+size_t(j)*a.C+c)=*reinterpret_cast<const uint2*>(&raw[(commit_n+j)*LOCAL+li]);
            }
            for(int t=0;t<defer_n;++t)
                *reinterpret_cast<uint2*>(old+size_t(t)*a.C+c)=*reinterpret_cast<const uint2*>(&raw[(CK-1+m+1+t)*LOCAL+li]);
        }
    }
    if(tid<defer_n) {
        float* o=oldc+size_t(tid)*a.H*(1+R);
        o[h]=cf[(m+1+tid)*(1+R)];
        for(int j=0;j<R;++j) o[a.H+h*R+j]=cf[(m+1+tid)*(1+R)+1+j];
    }
    auto conv4_shared=[&](int t,int c,float* out) {
        float x[CK][4],w[4][CK];
#pragma unroll
        for(int j=0;j<CK;++j) vf_u2_bf16x4(*reinterpret_cast<const uint2*>(&raw[(t+j)*LOCAL+c]),x[j]);
#pragma unroll
        for(int u=0;u<4;++u)
#pragma unroll
            for(int j=0;j<CK;++j) w[u][j]=vf_bf16_to_f32(cw[(c+u)*CK+j]);
        conv_silu<CK>(x,w,out);
    };
    float s_[RPL][COLS];
    float4* at=reinterpret_cast<float4*>(a.state+(size_t(b*a.H+h)*K+r0)*V+c0);
#pragma unroll
    for(int i=0;i<RPL;++i) {
        const float4 p=at[i*(V/4)],q=at[i*(V/4)+1];
        s_[i][0]=p.x; s_[i][1]=p.y; s_[i][2]=p.z; s_[i][3]=p.w;
        s_[i][4]=q.x; s_[i][5]=q.y; s_[i][6]=q.z; s_[i][7]=q.w;
    }
    const float scale=rsqrtf(float(K));
    for(int t=0;t<n;++t) {
        if constexpr(!WIDE) {
            // Compute q (if t>=m), k_0..2 (warps 0..3) and v_0..2 (warps 4..6) once per token in parallel.
            if(wid<1+R) {
                if(wid>0 || t>=m) {
                    float o[4];
                    conv4_shared(t,wid*K+r0,o);
                    *reinterpret_cast<float4*>(&qk_sh[wid*K+r0])=make_float4(o[0],o[1],o[2],o[3]);
                }
            } else if(wid<1+2*R && lane<(V/4)) {
                const int vj=wid-(1+R);
                float o[4];
                conv4_shared(t,K*(1+R)+vj*V+lane*4,o);
                *reinterpret_cast<float4*>(&v_sh[vj*V+lane*4])=make_float4(o[0],o[1],o[2],o[3]);
            }
            __syncthreads();
        }
        const float eg=expf(cf[t*(1+R)]);
#pragma unroll
        for(int j=0;j<R;++j) {
            float k[RPL],v[COLS],ss=0.f;
            if constexpr(WIDE) {
                const float4 ky=*reinterpret_cast<const float4*>(a.y+(size_t(b)*2*a.depth+t)*a.C+channel(K+j*K+r0));
                k[0]=ky.x; k[1]=ky.y; k[2]=ky.z; k[3]=ky.w;
                const float4 v0=*reinterpret_cast<const float4*>(a.y+(size_t(b)*2*a.depth+t)*a.C+channel(K*(1+R)+j*V+c0));
                const float4 v1=*reinterpret_cast<const float4*>(a.y+(size_t(b)*2*a.depth+t)*a.C+channel(K*(1+R)+j*V+c0+4));
                v[0]=v0.x; v[1]=v0.y; v[2]=v0.z; v[3]=v0.w; v[4]=v1.x; v[5]=v1.y; v[6]=v1.z; v[7]=v1.w;
            } else {
                const float4 ky=*reinterpret_cast<const float4*>(&qk_sh[(1+j)*K+r0]);
                k[0]=ky.x; k[1]=ky.y; k[2]=ky.z; k[3]=ky.w;
                const float4 v0=*reinterpret_cast<const float4*>(&v_sh[j*V+c0]);
                const float4 v1=*reinterpret_cast<const float4*>(&v_sh[j*V+c0+4]);
                v[0]=v0.x; v[1]=v0.y; v[2]=v0.z; v[3]=v0.w; v[4]=v1.x; v[5]=v1.y; v[6]=v1.z; v[7]=v1.w;
            }
#pragma unroll
            for(int i=0;i<RPL;++i) ss=fmaf(k[i],k[i],ss);
            ss=vf_warp_sum(ss);
            const float ik=rsqrtf(ss+1e-6f);
#pragma unroll
            for(int i=0;i<RPL;++i) k[i]=k[i]*ik;
            float d[COLS];
#pragma unroll
            for(int c=0;c<COLS;++c) d[c]=0.f;
#pragma unroll
            for(int i=0;i<RPL;++i)
#pragma unroll
                for(int c=0;c<COLS;++c) d[c]=fmaf(s_[i][c],k[i],d[c]);
            vf_warp_sum_n<COLS>(d);
            const float bj=cf[t*(1+R)+1+j],gf=j==0 ? eg : 1.f;
#pragma unroll
            for(int c=0;c<COLS;++c) {
                if(j==0) d[c]*=eg;
                d[c]=bj*(v[c]-d[c]);
            }
#pragma unroll
            for(int i=0;i<RPL;++i)
#pragma unroll
                for(int c=0;c<COLS;++c) s_[i][c]=fmaf(k[i],d[c],gf*s_[i][c]);
        }
        if(t==commit_n-1) {                                                // last certain token (kept drafts + token 0 of this pass): commit to state
#pragma unroll
            for(int i=0;i<RPL;++i) {
                at[i*(V/4)]=make_float4(s_[i][0],s_[i][1],s_[i][2],s_[i][3]);
                at[i*(V/4)+1]=make_float4(s_[i][4],s_[i][5],s_[i][6],s_[i][7]);
            }
        }
        if(t>=m) {
            float q[RPL],ss=0.f,y[COLS];
            if constexpr(WIDE) {
                const float4 qy=*reinterpret_cast<const float4*>(a.y+(size_t(b)*2*a.depth+t)*a.C+channel(r0));
                q[0]=qy.x; q[1]=qy.y; q[2]=qy.z; q[3]=qy.w;
            } else {
                const float4 qy=*reinterpret_cast<const float4*>(&qk_sh[r0]);
                q[0]=qy.x; q[1]=qy.y; q[2]=qy.z; q[3]=qy.w;
            }
#pragma unroll
            for(int i=0;i<RPL;++i) ss=fmaf(q[i],q[i],ss);
            ss=vf_warp_sum(ss);
            const float iq=rsqrtf(ss+1e-6f)*scale;
#pragma unroll
            for(int i=0;i<RPL;++i) q[i]=q[i]*iq;
#pragma unroll
            for(int c=0;c<COLS;++c) y[c]=0.f;
#pragma unroll
            for(int i=0;i<RPL;++i)
#pragma unroll
                for(int c=0;c<COLS;++c) y[c]=fmaf(s_[i][c],q[i],y[c]);
            vf_warp_sum_n<COLS>(y);
            if(lane==0) {
#pragma unroll
                for(int c=0;c<COLS;++c) ys[(t-m)*V+c0+c]=y[c];
            }
        }
        if constexpr(!WIDE) if(t+1<n) __syncthreads();
    }
    __syncthreads();
    for(int t=wid;t<a.T;t+=8) {                                            // output gate and grouped norm, one warp per token
    const size_t row=(first+t)*a.H*V+size_t(h)*V;
    float z[2],ss=0.f;
#pragma unroll
    for(int k=0;k<2;++k) {
        const int v=lane+32*k;
        const float gv=vf_bf16_to_f32(a.gate[row+v]),gs=gv/(1.f+expf(-gv)),y=ys[t*V+v];
        z[k]=(a.round ? vf_bf16_to_f32(vf_bf16_rne(y)) : y)*gs;
        ss=fmaf(z[k],z[k],ss);
    }
    ss=vf_warp_sum(ss);
    const float inv=rsqrtf(ss/float(V)+a.eps);
#pragma unroll
    for(int k=0;k<2;++k) a.out[row+lane+32*k]=vf_bf16_rne(z[k]*inv*vf_bf16_to_f32(a.norm[size_t(h)*V+lane+32*k]));
    }
}
// Bytes one conversation needs beyond state and window for passes of up to depth tokens
inline size_t raw_count(const GdpLayerArgs& a,int depth) { return size_t(depth)*a.H*(a.K+a.R*(a.K+a.V)); }
inline size_t coef_count(const GdpLayerArgs& a,int depth) { return size_t(depth)*a.H*(1+a.R); }
// a as for vf_gdp_mixer_forward, with window and state those of the first conversation of the pass; keep in device memory, raw and coef the left inputs of the same conversation.
// T=0: only bring state and window up to date. most: no keep[i] is larger.
inline bool forward(const GdpLayerArgs& a,const int* keep,int most,u16* raw,float* coef,int depth,cudaStream_t st,uint32_t committed_mask=0) {
    constexpr int GROUP=8;                                                 // rows per launch of the fused projection kernels
    GdpLayerArgs one=a; one.B=one.T=1;
    if(a.B<1||a.T<0||a.T>depth||depth>PASS_MAX||!vf_gdp_fused_supported(one)) return false;
    vf_gdp_fused_init();
    const int N=a.B*a.T,HV=a.H*a.V,D=a.D,Cq=a.H*a.K,Ck=a.H*a.R*a.K,Cv=a.H*a.R*a.V,C=Cq+Ck+Cv;
    GdpWorkspace w{};
    const bool rows_first=std::max(a.T,most)>SMALL;
    GdpLayerArgs room=a; if(rows_first) room.T=2*depth;                    // y holds kept and new tokens
    if(N||rows_first) {
        if(!a.workspace||a.workspace_bytes<vf_gdp_mixer_workspace_bytes(room)) return false;
        vf_gdp_workspace_map(a.workspace,room,&w,true);
    }
    // The launches of vf_gdp_mixer_decode_fused, on rows instead of conversations
    const int rows[4]={Cq,Ck,Cv,HV},dense=80,plain=(a.H+a.H*a.R+7)/8;
    VfFusedA p{};
    p.read_logit=a.read_logit; p.attn_norm_w=a.attn_norm_w; p.paleyB=a.rot_wq.paleyB; p.Hf=a.rot_wq.H; p.Pf=a.rot_wq.P; p.pow2=a.rot_wq.p_pow2; p.table16=a.wq.table16;
    const GdpRotSpec* rot[4]={&a.rot_wq,&a.rot_wk,&a.rot_wv,&a.rot_wo_gate}; const DenseWeight* mat[4]={&a.wq,&a.wk,&a.wv,&a.wo_gate};
    for(int i=0,from=0;i<4;++i) {
        p.signs[i]=rot[i]->signs; p.codes[i]=mat[i]->codes; p.scales[i]=mat[i]->scales;
        p.blk_start[i]=from; p.nblk[i]=std::max(1,int((long long)dense*rows[i]/(rows[0]+rows[1]+rows[2]+rows[3]))); from+=p.nblk[i];
    }
    p.w_decay_w=a.w_decay_w; p.w_beta_w=a.w_beta_w; p.a_log=a.a_log; p.dt_bias=a.dt_bias; p.D=D; p.H=a.H; p.K=a.K; p.V=a.V; p.R=a.R; p.S=a.S; p.Cq=Cq; p.Ck=Ck; p.Cv=Cv; p.C=C; p.ndense=dense; p.nplain=plain; p.eps=a.norm_eps;
    const bool split=a.T<=GROUP&&vf_gdp_split_takes(a,N);                  // gdp_split.cuh, unless switched off. More than 8 tokens of a conversation: the many-row kernels as before, whose bits a prompt of that length has too
    if(split) { ++vf_gdp_split_passes; vf_gdp_split_in(a,w,N,st); }
    const bool wide=!split&&(N>GROUP||(N&&vf_rows_large()));                                               // many rows: steps 1 to 3 and 6 of vf_gdp_mixer_forward, whose products read the weights once
    if(wide) {
        vf_residual_read(a.streams_in,a.read_logit,w.x_raw,N,a.S,D,st); vf_rms_norm(w.x_raw,a.attn_norm_w,w.x,N,D,a.norm_eps,st);
        int col=0;
        for(int i=0;i<3;++i) { vf_gdp_dense_proj(*mat[i],*rot[i],w.x,N,w.z,w.rowscale,w.qkv,C,col,false,st); col+=rows[i]; }
        vf_gdp_dense_proj(a.wo_gate,a.rot_wo_gate,w.x,N,w.z,w.rowscale,w.gate,HV,0,false,st);
        vf_bf16_linear(w.x,a.w_decay_w,w.decay_b,N,a.H,D,st); vf_bf16_linear(w.x,a.w_beta_w,w.beta_b,N,a.H*a.R,D,st);
        vf_gdp_log_decay_launch(w.decay_b,a.a_log,a.dt_bias,w.g,N,a.H,st); vf_gdp_beta_sigmoid_launch(w.beta_b,w.beta,size_t(N)*a.H*a.R,st);
    }
    for(int i=0;i<N&&!wide&&!split;i+=GROUP) {
        const int n=std::min(GROUP,N-i);
        p.B=n; p.streams_in=a.streams_in+size_t(i)*a.S*D; p.qkv=w.qkv+size_t(i)*C; p.gate=w.gate+size_t(i)*HV; p.g=w.g+size_t(i)*a.H; p.beta=w.beta+size_t(i)*a.H*a.R;
        const size_t bytes=size_t(D)*4+(n==1 ? size_t(D)*4 : size_t(n)*D*2);
        if(n==1) vf_gdp_decode_proj_kernel<1><<<dense+plain,256,bytes,st>>>(p);
        else if(n<=4) vf_gdp_decode_proj_kernel<4><<<dense+plain,256,bytes,st>>>(p);
        else vf_gdp_decode_proj_kernel<8><<<dense+plain,256,bytes,st>>>(p);
    }
    Args r{w.qkv,w.gate,a.conv_w,a.o_norm_w,w.g,w.beta,keep,a.window,raw,a.state,coef,w.z_norm,a.T,depth,a.H,C,Cq,Ck,a.y_bf16_round,a.norm_eps,w.y_q,committed_mask};   // y_q, y_k and y_v lie one after the other: room for C floats a row
    if(rows_first) {
        conv_rows<4><<<dim3((C+1023)/1024,a.B),256,0,st>>>(r);
        recurrence<128,64,3,4,true><<<dim3(a.H,a.B),256,0,st>>>(r);
    } else recurrence<128,64,3,4,false><<<dim3(a.H,a.B),256,0,st>>>(r);                 // the sizes vf_gdp_fused_supported() allows
    VfFusedC o{};
    o.signs=a.rot_wo.signs; o.paleyB=a.rot_wo.paleyB; o.Hf=a.rot_wo.H; o.Pf=a.rot_wo.P; o.pow2=a.rot_wo.p_pow2; o.codes=a.wo.codes; o.scales=a.wo.scales; o.table16=a.wo.table16; o.D=D; o.W=HV;
    if(wide) vf_gdp_dense_proj(a.wo,a.rot_wo,w.z_norm,N,w.z,w.rowscale,a.update_out,D,0,false,st);
    for(int i=0;i<N&&!wide&&!split;i+=GROUP) {
        const int n=std::min(GROUP,N-i);
        o.B=n; o.z_norm=w.z_norm+size_t(i)*HV; o.update=a.update_out+size_t(i)*D;
        const size_t bytes=size_t(HV)*4+(n==1 ? size_t(HV)*4 : size_t(n)*HV*2);
        if(n==1) vf_gdp_decode_wo_kernel<1><<<dense,256,bytes,st>>>(o);
        else if(n<=4) vf_gdp_decode_wo_kernel<4><<<dense,256,bytes,st>>>(o);
        else vf_gdp_decode_wo_kernel<8><<<dense,256,bytes,st>>>(o);
    }
    if(split) vf_gdp_split_out(a,w,N,st);
    else if(N) vf_residual_write(a.streams_in,a.update_out,a.write_logit,a.retention_logit,a.max_forget,a.streams_out,N,a.S,D,st);
    return cudaGetLastError()==cudaSuccess;
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
