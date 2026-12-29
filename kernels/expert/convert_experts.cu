// Convert expert files to the tiled layout of format_rtr.cuh, once, on disk.
// convert_experts convert SRC_DIR DST_DIR MANIFEST [LAYER ...]   experts_layer_NN.bin -> experts_layer_NN.vft + manifest_vf.json
// convert_experts verify DST_DIR [LAYER ...]                     read only the .vft files: hash, invert, compare with the source hashes
// The weight rate comes from the file size. K, M and the expert count are the caller's: see main.
#include "format_rtr.cuh"
#include "host.h"
#include "sha256.h"
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <semaphore>
typedef std::vector<u8> Bytes;
template<int K,int M> constexpr size_t record_bytes(int R) { return 2*size_t(K)*M*R/800+2*(K+M); }
template<int K,int M> static void recode(int R,bool back,const u8* s,u8* d) {
    auto go=[&]<int Q>() { if(back) unpack_record<Q,K,M>(s,d); else pack_record<Q,K,M>(s,d); };
    if(R==200) go.template operator()<200>(); else if(R==225) go.template operator()<225>(); else if(R==250) go.template operator()<250>();
    else if(R==275) go.template operator()<275>(); else go.template operator()<300>();
}
template<int K,int M> static Bytes recode_all(int R,bool back,const Bytes& in,int experts) {
    const size_t B=record_bytes<K,M>(R); Bytes out(in.size());
    for(int e=0;e<experts;++e) recode<K,M>(R,back,&in[e*B],&out[e*B]);
    return out;
}
template<int K,int M> static int rate_of(size_t bytes,int experts) {
    for(int R:{200,225,250,275,300}) if(record_bytes<K,M>(R)*experts==bytes) return R;
    return 0;
}
static bool slurp(const std::string& path,Bytes& v,bool uncached) {
    const int fd=open(path.c_str(),O_RDONLY); if(fd<0) return false;
    struct stat st; if(fstat(fd,&st)) { close(fd); return false; }
    if(uncached) posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);                // the file was fsynced: this makes the read come from disk
    v.resize(st.st_size); size_t at=0;
    while(at<v.size()) { const ssize_t n=read(fd,&v[at],std::min<size_t>(v.size()-at,1<<26)); if(n<=0) break; at+=n; }
    close(fd); return at==v.size();
}
static bool spill(const std::string& path,const Bytes& v) {
    const int fd=open(path.c_str(),O_WRONLY|O_CREAT|O_TRUNC,0644); if(fd<0) return false; size_t at=0;
    while(at<v.size()) { const ssize_t n=write(fd,&v[at],std::min<size_t>(v.size()-at,1<<26)); if(n<=0) break; at+=n; }
    const bool ok=at==v.size() && !fsync(fd); return !close(fd) && ok;
}
// The "name": {..., "key": "value"} entry of one of our two manifests, spacing ignored; empty if absent.
static std::string field_of(const std::string& json,const std::string& name,const std::string& key) {
    auto after=[&](size_t p,const std::string& want,char open) {           // first "want" : open at or after p -> index after open
        for(const std::string q="\""+want+"\"";(p=json.find(q,p))!=std::string::npos;) {
            p+=q.size(); size_t i=json.find_first_not_of(" \t\r\n",p); if(i==std::string::npos||json[i]!=':') continue;
            i=json.find_first_not_of(" \t\r\n",i+1); if(i!=std::string::npos&&json[i]==open) return i+1;
        }
        return std::string::npos;
    };
    const size_t p=after(0,name,'{'); if(p==std::string::npos) return "";
    const size_t v=after(p,key,'"'); if(v==std::string::npos||v>json.find('}',p)) return "";
    return json.substr(v,json.find('"',v)-v);
}
static std::string text(const std::string& path) { Bytes b; if(!slurp(path,b,false)) { fprintf(stderr,"cannot read %s\n",path.c_str()); exit(1); } return std::string(b.begin(),b.end()); }
struct Done { bool ok=false; int rate=0; size_t bytes=0; std::string src,dst; };
template<int K,int M> static int run(int experts,int c,char** a) {
    const bool conv=!strcmp(a[1],"convert"); const int first=conv ? 5 : 3; if(c<first) return 2;
    const std::string src=a[2],dir=conv ? a[3] : a[2],man=text(conv ? std::string(a[4]) : dir+"/manifest_vf.json");
    std::vector<int> layers; for(int i=first;i<c;++i) layers.push_back(atoi(a[i]));
    const std::string ext=conv ? ".bin" : ".vft"; char nm[64];
    if(layers.empty()) for(int l=0;l<1000;++l) { snprintf(nm,64,"experts_layer_%02d",l); if(!field_of(man,nm+ext,"sha256").empty()) layers.push_back(l); }
    if(conv) mkdir(dir.c_str(),0755);
    std::vector<Done> done(layers.size()); std::counting_semaphore<64> room(10);       // ten files in memory at a time
    parallel(layers.size(),[&](int i) {
        char base[64]; snprintf(base,64,"experts_layer_%02d",layers[i]); const std::string b=base; Done& d=done[i]; room.acquire();
        auto fail=[&](const char* why) { printf("FAIL %s: %s\n",base,why); };
        [&] {
            Bytes in; if(!slurp((conv ? src : dir)+"/"+b+ext,in,!conv)) return fail("cannot read input");
            d.bytes=in.size(); d.rate=rate_of<K,M>(in.size(),experts); if(!d.rate) return fail("size fits no rate");
            if(conv) {
                d.src=sha256(in.data(),in.size()); if(d.src!=field_of(man,b+".bin","sha256")) return fail("source hash differs from the manifest");
                const std::string out=dir+"/"+b+".vft",tmp=out+".tmp"; Bytes t=recode_all<K,M>(d.rate,false,in,experts); d.dst=sha256(t.data(),t.size());
                if(!spill(tmp,t)) return fail("cannot write");
                Bytes back; if(!slurp(tmp,back,true)) return fail("cannot read back");
                if(sha256(back.data(),back.size())!=d.dst) return fail("read-back hash differs");
                t=recode_all<K,M>(d.rate,true,back,experts); if(t!=in) return fail("inverse differs from the source");
                if(back==in) return fail("tiling changed nothing");
                if(rename(tmp.c_str(),out.c_str())) return fail("cannot rename");
            } else {
                d.dst=sha256(in.data(),in.size()); if(d.dst!=field_of(man,b+".vft","sha256")) return fail("hash differs from manifest_vf.json");
                const Bytes t=recode_all<K,M>(d.rate,true,in,experts); d.src=sha256(t.data(),t.size());
                if(d.src!=field_of(man,b+".vft","source_sha256")) return fail("inverse does not hash to the source file");
            }
            d.ok=true; printf("ok %s rate %d.%02d %zu bytes source %.12s tiled %.12s\n",base,d.rate/100,d.rate%100,d.bytes,d.src.c_str(),d.dst.c_str());
        }();
        fflush(stdout); room.release();
    });
    size_t good=0,bytes=0; for(auto& d:done) good+=d.ok,bytes+=d.bytes;
    printf("%s: %zu of %zu files ok, %zu bytes\n",a[1],good,done.size(),bytes);
    if(good!=done.size() || done.empty()) return 1;
    if(conv && c==first) {                                                 // only a full conversion writes the manifest
        std::string j="{\n \"format\": \"voltaflow-tiled-rtr-v1\",\n \"note\": \"records and sections have the checkpoint's sizes and order; codes are permuted inside every 8 rows (kernels/expert/format_rtr.cuh)\",\n";
        j+=" \"experts\": "+std::to_string(experts)+",\n \"latent\": "+std::to_string(K)+",\n \"hidden\": "+std::to_string(M)+",\n \"record_alignment\": 16,\n \"files\": {\n";
        for(size_t i=0;i<done.size();++i) { char b[64]; snprintf(b,64,"experts_layer_%02d",layers[i]); const Done& d=done[i]; const size_t B=record_bytes<K,M>(d.rate);
            j+="  \""+std::string(b)+".vft\": {\"layer\": "+std::to_string(layers[i])+", \"rate_x100\": "+std::to_string(d.rate)+", \"bytes\": "+std::to_string(d.bytes)+", \"record_bytes\": "+std::to_string(B)+
               ", \"sha256\": \""+d.dst+"\", \"source\": \""+b+".bin\", \"source_sha256\": \""+d.src+"\"}"+(i+1<done.size()?",":"")+"\n"; }
        j+=" }\n}\n"; const std::string p=dir+"/manifest_vf.json"; if(!spill(p+".tmp",Bytes(j.begin(),j.end()))||rename((p+".tmp").c_str(),p.c_str())) return 1;
    }
    return 0;
}
int main(int c,char** a) { if(c<3) return 2; return run<768,4096>(512,c,a); }     // the Mistral 5 Nano instance
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
