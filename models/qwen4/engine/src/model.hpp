#pragma once
// VoltaFlow experiment. Fixed, authenticated weight layouts. Does not call
// a model framework. The mapping stays read-only for the entire process.
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <memory>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <immintrin.h>
#include "lamq/safetensors.hpp"
extern "C" unsigned char* SHA256(const unsigned char*,size_t,unsigned char*);
namespace vf {
using std::size_t;
using std::string;
using std::vector;
using Byte=unsigned char;
inline void require(bool ok,const string& why){if(!ok)throw std::runtime_error(why);}
inline size_t align256(size_t v){return (v+255)&~size_t(255);}
inline int option(const char* key,int fallback){
    const char* s=getenv(key);
    if(!s)return fallback;
    char* p=nullptr;errno=0;long value=strtol(s,&p,10);
    require(!errno&&s!=p&&!*p&&value>=-1000000000&&value<1000000000,string("invalid ")+key);
    return int(value);
}
struct Layout { const char* tag; size_t head,n; const char* digest; };
struct Location {int type;size_t start,n;};
struct Descriptor {const char* name;int k,m,l;Location loc[5];};
#include "model_index.inl"
static_assert(sizeof(descriptors)/sizeof(*descriptors)==911);
struct File{
    const Byte* p=nullptr;
    size_t n=0;
    explicit File(const char* fn){
        int fd=open(fn,O_RDONLY|O_CLOEXEC);
        require(fd>=0,string("unable to open ")+fn);
        struct stat s;
        if(fstat(fd,&s)||!S_ISREG(s.st_mode)||s.st_size<=0){close(fd);throw std::runtime_error("bad mapped input");}
        n=size_t(s.st_size);void* q=mmap(nullptr,n,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        require(q!=MAP_FAILED,"mmap");
        p=static_cast<const Byte*>(q);
    }
    File(const File&)=delete;
    ~File(){if(p)munmap(const_cast<Byte*>(p),n);}
    const Byte* at(size_t offset,size_t count)const{
        require(count&&offset<=n&&count<=n-offset,"mapping bounds");
        return p+offset;
    }
    string hash(size_t count)const{
        Byte h[32];require(SHA256(at(0,count),count,h)==h,"SHA256");
        char hex[65];for(int i=0;i<32;i++)snprintf(hex+i*2,3,"%02x",int(h[i]));
        return hex;
    }
};
struct Weight{
    const Byte* host=nullptr;
    void* dev=nullptr;
    size_t bytes=0;
    int k=0,m=0,l=0,type=0;
    const float* f32() const{
        require(type==0&&dev,"expected device F32");
        return (const float*)dev;
    }
};
inline string key(int layer,const string& name){
    return layer>=0?"blk."+std::to_string(layer)+"."+name:name;
}
inline int layer_of(const string& s){
    return s.rfind("blk.",0)==0?std::atoi(s.c_str()+4):-1;
}
struct Model{
    static constexpr int PIC_BASE=248320, PIC_ROWS=2048, PIC_DIM=2048;
    std::unique_ptr<File> file;
    std::map<string,Weight> weights;
    int id=-1;
    std::unique_ptr<File> change;
    // LAMQ `qwen4-packed-1` directory mode
    bool is_lamq=false;
    string lamq_dir;
    std::unique_ptr<lamq::Safetensors> lamq_embed;
    const uint16_t* lamq_emb_dense=nullptr;
    const int32_t* lamq_emb_loc=nullptr;
    const float* pic_map=nullptr;
    size_t pic_bytes=0;
    int pic_slots=0;
    explicit Model(const char* path){
        if(lamq::is_dir(path)){
            is_lamq=true;
            lamq_dir=path;
            require(lamq::file_exists(lamq_dir+"/manifest.json"),"LAMQ dir missing manifest.json");
            auto mf=lamq::parse_json_file(lamq_dir+"/manifest.json");
            require(mf.at("format").as_str()=="qwen4-packed-1","unsupported LAMQ manifest format");
            lamq_embed=std::make_unique<lamq::Safetensors>(lamq_dir+"/embed_packed.safetensors");
            const auto& dtv=lamq_embed->get("b0.dense");
            const auto& ltv=lamq_embed->get("row_to_local");
            require(dtv.dtype=="BF16"&&dtv.bytes==size_t(248320)*2048*2,"LAMQ embed b0.dense");
            require(ltv.dtype=="I32"&&ltv.bytes==size_t(248320)*4,"LAMQ embed row_to_local");
            lamq_emb_dense=reinterpret_cast<const uint16_t*>(dtv.ptr);
            lamq_emb_loc=reinterpret_cast<const int32_t*>(ltv.ptr);
            fprintf(stderr,"vf layout=LAMQ(qwen4-packed-1) dir=%s\n",path);
        }else{
            file=std::make_unique<File>(path);
            for(int i=0;i<int(sizeof(layouts)/sizeof(*layouts));i++)if(file->n==layouts[i].n&&file->hash(layouts[i].head)==layouts[i].digest)id=i;
            require(id>=0,"unsupported GGUF layout or header mismatch");
            vector<std::pair<size_t,size_t>> ranges;
            for(auto& desc:descriptors){
                auto r=desc.loc[id];
                Weight w{file->at(r.start,r.n),nullptr,r.n,desc.k,desc.m,desc.l,r.type};
                require(weights.emplace(desc.name,w).second,"duplicate descriptor");
                ranges.emplace_back(r.start,r.start+r.n);
            }
            std::sort(ranges.begin(),ranges.end());
            size_t pos=layouts[id].head;
            for(auto& r:ranges){
                require(r.first==pos&&r.second>pos,"layout gap/overlap");pos=r.second;
            }
            require(pos==file->n,"layout end");
            fprintf(stderr,"vf layout=%s tensors=%zu bytes=%zu\n",layouts[id].tag,weights.size(),pos);
        }
        if(const char* ppath=getenv("VF_PICTURES"); ppath && *ppath){
            int fd=open(ppath,O_RDONLY|O_CLOEXEC);
            require(fd>=0,string("unable to open VF_PICTURES ")+ppath);
            struct stat st;
            if(fstat(fd,&st)||!S_ISREG(st.st_mode)||st.st_size<=0){close(fd);throw std::runtime_error("bad VF_PICTURES file");}
            const size_t slot_bytes=size_t(PIC_ROWS)*PIC_DIM*sizeof(float);
            require(size_t(st.st_size)>=slot_bytes&&(size_t(st.st_size)%slot_bytes)==0,"VF_PICTURES size must be multiple of slot (16 MiB)");
            void* q=mmap(nullptr,size_t(st.st_size),PROT_READ,MAP_SHARED,fd,0);
            close(fd);
            require(q!=MAP_FAILED,"mmap VF_PICTURES");
            pic_map=static_cast<const float*>(q);
            pic_bytes=size_t(st.st_size);
            pic_slots=int(pic_bytes/slot_bytes);
            fprintf(stderr,"vf pictures=%s slots=%d max_id=%d\n",ppath,pic_slots,PIC_BASE+pic_slots*PIC_ROWS);
        }
    }
    ~Model(){if(pic_map)munmap(const_cast<float*>(pic_map),pic_bytes);}
    bool has_pictures()const{return pic_map!=nullptr;}
    int vocab_limit()const{return pic_map?PIC_BASE+pic_slots*PIC_ROWS:PIC_BASE;}
    void overlay(const char* filename){
        require(!change,"overlay already present");
        change=std::make_unique<File>(filename);
        auto& src=*change;
        require(src.n==970030368&&src.hash(src.n)=="03490bbb1c64ad6f7d5a60687938bb50b18988befd74edb955ef754a4e3571e2"&&id==0,"ThinkingCap overlay type or digest");
        struct Record { char name[64];uint32_t type,nd;uint64_t dims[4],n;Byte unused[16]; };
        static_assert(sizeof(Record)==128);
        require(!memcmp(src.p,"VFO00001",8),"overlay magic");
        std::set<string> seen;
        size_t pos=32;
        for(int j=0;j<250;j++){
            Record x;memcpy(&x,src.at(pos,sizeof(x)),sizeof(x));pos+=sizeof(x);
            require(!x.name[63]&&seen.insert(x.name).second&&layer_of(x.name)>=0&&layer_of(x.name)<40,"overlay name");
            auto& w=weights.at(x.name);
            require(w.type==int(x.type)&&w.bytes==x.n&&w.k==int(x.dims[0])&&w.m==int(x.dims[1]),"overlay dimensions");
            w.host=src.at(pos,x.n);pos+=x.n;
        }
        require(pos==src.n,"overlay trailing data");
        fprintf(stderr,"vf verified ThinkingCap 250\n");
    }
    Weight& get(int layer,const char* stem,int k,int m=1,int l=1,int type=-1){
        string name=key(layer,stem);auto it=weights.find(name);
        require(it!=weights.end(),"no tensor "+name);
        auto& w=it->second;
        require(w.k==k&&w.m==m&&w.l==l&&(type<0||w.type==type),"wrong tensor geometry "+name);
        return w;
    }
    void embedding(int token,float* dst)const{
        if(pic_map && token>=PIC_BASE){
            const int rel=token-PIC_BASE;
            require(rel>=0 && rel<pic_slots*PIC_ROWS,"bad picture token");
            memcpy(dst,pic_map+size_t(rel)*PIC_DIM,PIC_DIM*sizeof(float));
            return;
        }
        require(unsigned(token)<248320,"bad token");
        if(is_lamq){
            const int32_t loc=lamq_emb_loc[token];
            require(unsigned(loc)<248320,"bad LAMQ embed local row");
            const uint16_t* in=lamq_emb_dense+size_t(loc)*2048;
            for(int i=0;i<2048;i++){
                uint32_t v=uint32_t(in[i])<<16;memcpy(dst+i,&v,4);
            }
            return;
        }
        const Weight& w=weights.at("token_embd.weight");
        const Byte* start=w.host+size_t(token)*(w.bytes/248320);
        if(w.type==30) {
            auto* in=(const uint16_t*)start;
            for(int i=0;i<2048;i++){
                uint32_t v=uint32_t(in[i])<<16;memcpy(dst+i,&v,4);
            }
        }else if(w.type==20){
            static constexpr int levels[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
            for(int j=0;j<64;j++){
                const auto* q=start+j*18;
                uint16_t h;memcpy(&h,q,2);float scale=_cvtsh_ss(h);
                for(int p=0;p<16;p++){
                    dst[j*32+p]=scale*levels[q[p+2]&15];
                    dst[j*32+p+16]=scale*levels[q[p+2]>>4];
                }
            }
        }else throw std::runtime_error("unsupported token table");
    }
};
struct Table{
    std::unique_ptr<File> f;
    int type=0;
    const void* data=nullptr;
    // Sharded BF16 PLE directory (`bf16_sharded`)
    bool sharded=false;
    vector<std::unique_ptr<File>> shard_files;
    vector<const Byte*> shard_ptrs;
    uint32_t rows_per_shard=0;
    explicit Table(const char* path){
        if(lamq::is_dir(path)){
            sharded=true;
            type=30;
            string dir(path);
            auto meta=lamq::parse_json_file(dir+"/ple_ngram_meta.json");
            require(meta.at("format").as_str()=="bf16_sharded"&&meta.at("dtype").as_str()=="bfloat16"&&
                    meta.at("dim").as_i64()==128,"unsupported sharded PLE meta");
            int64_t rps64=meta.at("rows_per_shard").as_i64();
            require(rps64>0&&rps64<=int64_t(UINT32_MAX),"bad rows_per_shard");
            rows_per_shard=uint32_t(rps64);
            const auto& sh=meta.at("shards").as_arr();
            require(!sh.empty(),"empty PLE shards");
            uint64_t covered_rows=0;
            for(size_t si=0;si<sh.size();++si){
                auto sf=std::make_unique<File>((dir+"/"+sh[si].as_str()).c_str());
                require(sf->n%256==0,"unaligned PLE shard size");
                uint64_t shard_rows=sf->n/256;
                if(si+1<sh.size())require(shard_rows>=uint64_t(rows_per_shard),"truncated PLE shard");
                else require(shard_rows>0,"empty final PLE shard");
                covered_rows+=std::min<uint64_t>(shard_rows,rows_per_shard);
                madvise((void*)sf->p,sf->n,MADV_RANDOM);
                shard_ptrs.push_back(sf->p);
                shard_files.push_back(std::move(sf));
            }
            require(covered_rows>=160003086ULL,"PLE shards cover fewer rows than valid_rows");
            fprintf(stderr,"vf ple=bf16_sharded shards=%zu rows_per_shard=%u dir=%s\n",
                    shard_ptrs.size(),rows_per_shard,path);
        }else{
            f=std::make_unique<File>(path);
            if(f->n==11520258240ull&&f->hash(192)=="32f2c96b5a92756a497112459f901baf16d8f3d27729c412b6cbd9b8dfd114ad"){
                type=20;data=f->p+192;
            }else if(f->n==21760423792ull&&f->hash(4096)=="607bfbfbb27575baac82c941a13d83c3eba8bfdf583873248ad34b5dedd8c2ac"){
                type=8;data=f->p+4096;
            }else throw std::runtime_error("PLE size/header");
            madvise((void*)f->p,f->n,MADV_RANDOM);
        }
    }
};
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
