#pragma once
// One authoritative host commit stream for the two-rank benchmark. All host
// timestamps use CLOCK_MONOTONIC. No prompt, output text or model data logged.
#ifdef VF_WORKER_EVENTS
#ifndef VF_TP
#error "profiling worker requires TP2"
#endif
#ifdef VF_BURST
#include "stream_bench.hpp"
#endif
namespace vfworker {
static FILE* create(const string& path){
    FILE* fp=fopen(path.c_str(),"wx");need(fp,"exclusive worker log file");return fp;
}
struct Entry {
    long long start=0,ready=0,commit=0;
    int index=0;
    struct Lane {int pos=0,paid=0,matched=0,discarded=0,occupied=0;};
    array<Lane,16> row{};
};
struct Recorder {
    int B,W,batch,prompt,outputs;
    vector<Entry> steps;
    long long admission=0,prefill=0,first=0,prior=0;
#ifdef VF_PREFILL_TRACE
    int prompt_pick=setting("VF_CAPTURE_BATCH",1);
    bool report_routes=setting("VF_CAPTURE_HIST",1);
    bool report_calls=setting("VF_CONTROL",1);
    int* snapshots[2]{};
    size_t plane=0;
    int budget=0,pieces=0,index=0;
    void prompt_start(Runtime& e,int chunk){
        if(batch!=prompt_pick)return;
        need(e.draft&&chunk==e.limit&&chunk%B==0&&(B*prompt)%chunk==0&&outputs==1,"prefill shape");
        budget=chunk;pieces=B*prompt/chunk;
        need(pieces<=128,"prefill diagnostic limit");
        plane=size_t(40)*vfexpert::prefill::words(budget);
        if(report_routes)for(int r=1;r>=0;r--){
            auto& rank=*e.dev[r];rank.select();snapshots[r]=rank.mem.data<int>(pieces*plane);
        }
        if(report_calls)vf::check(cudaProfilerStart(),"start prefill capture");
        vfprobe::tracing=true;
    }
    void chunk_start(Runtime& e,int n){
        if(batch!=prompt_pick)return;
        need(n==budget&&index<pieces,"trace chunk size");
        vfprobe::step=index;
        if(report_routes)for(int r=0;r<2;r++)e.dev[r]->prompt_records=snapshots[r]+plane*index;
        index++;
    }
    void prompt_stop(Runtime& e){
        if(batch!=prompt_pick)return;
        vfprobe::tracing=false;
        if(report_calls)vf::check(cudaProfilerStop(),"stop prefill capture");
        need(pieces==index,"prefill trace truncated");
        if(!report_routes)return;
        int stride=vfexpert::prefill::words(budget);
        for(int r=1;r>=0;r--){
            auto& rank=*e.dev[r];rank.select();rank.prompt_records=nullptr;
            vector<int> h(plane*pieces);
            vf::check(cudaMemcpy(h.data(),snapshots[r],h.size()*sizeof(int),cudaMemcpyDeviceToHost),"prefix records");
            FILE* dst=create(path+"/prefill-r"+to_string(r)+".bin");
            for(int j=0;j<pieces;j++)for(int i=0;i<40;i++){
                int head[]={j,i,budget,stride};
                need(fwrite(head,4,4,dst)==4&&fwrite(&h[j*plane+i*stride],4,stride,dst)==size_t(stride),"prefix log");
            }
            need(!fclose(dst),"prefix write");
        }
    }
#endif
    string path;
#ifdef VF_TOKEN_TRACE
    int batch_pick=setting("VF_CAPTURE_BATCH",1),lo=setting("VF_CAPTURE_START",10),count=setting("VF_CAPTURE_COUNT",8);
    bool controlled=setting("VF_CONTROL",1),active=false;
    vector<int> raw[2];
    int stride=0;
#endif
#ifdef VF_BURST
    vfburst::Session client;
#endif
    Recorder(int b,int w,int group,int p,int g,const vector<int>& x,Runtime& e)
      :B(b),W(w),batch(group),prompt(p),outputs(g+1),path("run"+to_string(group)){
        need(!setting("VF_HALT",0)&&!setting("VF_SWEEP",0)&&!setting("VF_BARE",0)&&
             !setting("VF_COMMON",0)&&!setting("VF_DUAL",0)&&!setting("VF_DRAFT_SOURCE",0),"worker shape");
        need(mkdir(path.c_str(),0700)==0,"new worker directory required");
        steps.reserve(g);
#ifdef VF_TOKEN_TRACE
        need(count>0&&count<=16&&lo>=1&&lo+count<=g,"sample window");
        stride=vfexpert::token::words(b*w);
        if(group==batch_pick)for(auto& v:raw)v.resize(size_t(40)*count*stride);
#endif
        for(int r=1;r>=0;r--){
            auto& rank=*e.dev[r];rank.select();size_t free,total;
            vf::check(cudaMemGetInfo(&free,&total),"worker memory");
            fprintf(stderr,"worker batch=%d rank=%d free=%zu total=%zu arena=%zu\n",group,r,free,total,rank.mem.used);
        }
#ifdef VF_BURST
        client.accept_all(group,b,p,g+1,x);
#endif
        admission=dual::stamp();
    }
    void initial(long long start,const vector<vector<int>>& output){
        prefill=start;
        first=prior=dual::stamp();
#ifdef VF_BURST
        client.publish(output);
#endif
    }
    void begin(int round){
        steps.emplace_back();auto& s=steps.back();s.index=round;s.start=prior;
#ifdef VF_TOKEN_TRACE
        if(batch==batch_pick&&round==lo){
            if(controlled)vf::check(cudaProfilerStart(),"profiler start");
            active=vfprobe::tracing=true;
        }
        vfprobe::step=round;
        if(active){char tag[48];snprintf(tag,sizeof tag,"VF/s%d/step",round);nvtxRangePushA(tag);}
#endif
    }
    void target_ready(Runtime& e){
        steps.back().ready=dual::stamp();
#ifdef VF_TOKEN_TRACE
        if(!active)return;
        VF_SCOPE("routes_to_host");
        size_t n=40*stride;size_t offset=size_t(vfprobe::step-lo)*n;
        for(int r=1;r>=0;r--){
            auto& rank=*e.dev[r];rank.select();
            vf::check(cudaMemcpy(raw[r].data()+offset,rank.token_records,n*sizeof(int),cudaMemcpyDeviceToHost),"queue snapshot");
        }
#endif
    }
    void lane(int slot,int pos,int paid,int keep){
        need(keep>=0&&keep<W&&paid>0&&paid<=keep+1,"bad commit");
        steps.back().row.at(slot)={pos,paid,keep,W-1-keep,1};
    }
    void commit(const vector<vector<int>>& output){
        auto& step=steps.back();
        step.commit=prior=dual::stamp();
#ifdef VF_TOKEN_TRACE
        if(active){
            nvtxRangePop();
            if(step.index+1==lo+count){
                active=vfprobe::tracing=false;
                if(controlled)vf::check(cudaProfilerStop(),"profiler stop");
            }
        }
#endif
#ifdef VF_BURST
        client.publish(output);
#endif
    }
    void finish(long long end){
#ifdef VF_BURST
        client.complete(path);
#endif
        FILE* f=create(path+"/commit.csv");
        fprintf(f,"step,slot,start_ns,target_ready_ns,commit_ns,position,committed,matched,discarded,width,occupied\n");
        vector<int> total(B,1);
        for(auto& s:steps)for(int i=0;i<B;i++){
            auto v=s.row[i];
            fprintf(f,"%d,%d,%lld,%lld,%lld,%d,%d,%d,%d,%d,%d\n",s.index,i,s.start,s.ready,s.commit,
                    v.pos,v.paid,v.matched,v.discarded,W,v.occupied);
            total[i]+=v.paid;
        }
        need(!fclose(f)&&all_of(total.begin(),total.end(),[&](int v){return v==outputs;}),"worker totals");
        FILE* stats=create(path+"/worker.csv");
        fprintf(stats,"batch,streams,prompt,outputs,width,admission_ns,prefill_ns,first_commit_ns,finish_ns\n");
        fprintf(stats,"%d,%d,%d,%d,%d,%lld,%lld,%lld,%lld\n",batch,B,prompt,outputs,W,admission,prefill,first,end);
        need(!fclose(stats),"worker clock log");
#ifdef VF_TOKEN_TRACE
        if(batch==batch_pick){
            need(!active&&steps.size()>=unsigned(lo+count),"incomplete capture");
            FILE* rows=create(path+"/rows.csv");
            fprintf(rows,"step,slot,alias,position,committed,matched,discarded,width\n");
            for(int j=lo;j<lo+count;j++)for(int i=0;i<B;i++){
                auto v=steps.at(j).row[i];need(v.occupied,"capture cohort changed");
                fprintf(rows,"%d,%d,a%d,%d,%d,%d,%d,%d\n",j,i,i,v.pos,v.paid,v.matched,v.discarded,W);
            }
            need(!fclose(rows),"row log");
            for(int r=0;r<2;r++){
                FILE* dst=create(path+"/routes-r"+to_string(r)+".bin");
                for(int j=0;j<count;j++)for(int i=0;i<40;i++){
                    int head[]={j+lo,i,B*W,stride};
                    need(fwrite(head,4,4,dst)==4&&fwrite(&raw[r][(j*40+i)*stride],4,stride,dst)==unsigned(stride),"route write");
                }
                need(!fclose(dst),"route finish");
            }
        }
#endif
    }
};
}
#define VF_RECORD(code) do {observer.code;} while(false)
#else
#define VF_RECORD(code) do {} while(false)
#endif
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
