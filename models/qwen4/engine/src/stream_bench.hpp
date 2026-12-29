#pragma once
// Fixed-workload, loopback-only adapter. Each client submits one complete
// tagged prompt at a barrier. The worker matches against pretokenized rows
// by exact byte equality. It streams real decoded text and authoritative
// usage, and the client independently checks the SSE transcript / hashes.
// This harness accepts no arbitrary model names, inputs or request options.
#include <thread>
#include <mutex>
#include <condition_variable>
#include <poll.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <iomanip>
namespace vfburst {
using i64=long long;
inline string digest(const string& data){
    unsigned char hash[32];char hex[65];
    need(SHA256((const unsigned char*)data.data(),data.size(),hash)!=nullptr,"client SHA256");
    for(int i=0;i<32;i++)snprintf(hex+2*i,3,"%02x",int(hash[i]));
    return hex;
}
struct Dictionary{
    vector<string> table;
    Dictionary(){
        auto* file=getenv("VF_TRANSCODE");need(file,"byte table required");
        ifstream f(file,ios::binary);
        char h[4];need(bool(f.read(h,4))&&string(h,4)=="VFBT","table header");
        table.resize(248320);
        for(auto& s:table){
            uint16_t n=0;need(bool(f.read((char*)&n,2))&&n<=4096,"table bound");
            s.resize(n);need(bool(f.read(s.data(),n)),"table data");
        }
        need(f.peek()==EOF,"table length");
    }
    const string& operator()(int id)const{
        const auto& x=table.at(id);
        need(!x.empty(),"model emitted unassigned token");return x;
    }
};
// Emit complete UTF-8 scalars. A partial byte-level token waits for more
// bytes. Invalid sequences abort this timing run instead of changing text.
inline string complete_text(string& s,bool last){
    size_t n=0;
    while(n<s.size()){
        unsigned char a=s[n];
        size_t k=a<128?1:(a>=0xc2&&a<0xe0)?2:(a>=0xe0&&a<0xf0)?3:(a>=0xf0&&a<=0xf4)?4:0;
        need(k!=0,"invalid UTF-8 lead");
        if(n+k>s.size())break;
        for(size_t j=1;j<k;j++)need((s[n+j]&0xc0)==0x80,"invalid UTF-8 continuation");
        if(k>=3){
            auto b=(unsigned char)s[n+1];
            need(!(a==0xe0&&b<0xa0)&&!(a==0xed&&b>=0xa0)&&!(a==0xf0&&b<0x90)&&!(a==0xf4&&b>=0x90),"UTF-8 scalar");
        }
        n+=k;
    }
    string r=s.substr(0,n);s.erase(0,n);need(!last||s.empty(),"incomplete final UTF-8");return r;
}
inline string escape_json(const string& x){
    string y;
    for(unsigned char c:x){
        if(c=='"'||c=='\\'){y+='\\';y+=c;}
        else if(c<32){char b[7];snprintf(b,7,"\\u%04x",int(c));y+=b;}
        else y+=c;
    }
    return y;
}
inline string unescape_json(const string& x){
    string y;
    for(size_t k=0;k<x.size();k++){
        auto c=x[k];
        if(c=='\\'){
            c=x.at(++k);
            if(c=='u'){
                need(x.compare(k,3,"u00")==0&&k+4<x.size(),"SSE escape");
                auto hex=[](char c){int i=(c>='0'&&c<='9')?c-'0':(c>='a'&&c<='f')?c-'a'+10:-1;need(i>=0,"SSE hex");return i;};
                c=char(hex(x[k+3])*16+hex(x[k+4]));k+=4;
            }else need(c=='\\'||c=='"',"SSE slash");
        }else need(c!='"'&&(unsigned char)c>=32,"SSE string");
        y+=c;
    }
    return y;
}
struct Socket{
    int fd=-1;
    explicit Socket(int f):fd(f){
        need(fd>=0,"loopback socket");
        timeval t{300,0};int yes=1;
        need(!setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&t,sizeof(t))&&
             !setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&t,sizeof(t))&&
             !setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&yes,sizeof(yes)),"socket settings");
    }
    Socket(const Socket&)=delete;
    ~Socket(){if(fd>=0)close(fd);}
    void send_all(const string& buf){
        for(size_t j=0;j<buf.size();){
            auto n=send(fd,buf.data()+j,buf.size()-j,MSG_NOSIGNAL);
            if(n<0&&errno==EINTR)continue;
            need(n>0,"stream write");j+=n;
        }
    }
    string input;
    string until(const string& delimiter){
        for(;;){
            auto end=input.find(delimiter);
            if(end!=string::npos){string result=input.substr(0,end);input.erase(0,end+delimiter.size());return result;}
            char b[16384];
            auto n=recv(fd,b,sizeof b,0);if(n<0&&errno==EINTR)continue;
            need(n>0&&input.size()<1048576,"EOF or oversized message");input.append(b,n);
        }
    }
};
static const string http="HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
static const string prefix="data: {\"choices\":[{\"text\":\"";
static const string suffix="\",\"finish_reason\":null}]}";
static const string finish="data: {\"choices\":[{\"text\":\"\",\"finish_reason\":\"length\"}]}";
static const string sentinel="data: [DONE]";
struct Record{
    i64 start=0,arrival=0,first=0,last=0,end=0;
    size_t chunks=0,paid=0;
    string request,pending,answer,dig;
    unique_ptr<Socket> peer;
    exception_ptr err;
};

struct Session{
    int B=0,P=0,L=0;
    array<Record,16> records;
    vector<thread> clients;
    mutex gate;
    condition_variable go;
    int waiting=0;
    bool released=false;
    string usage;
    sockaddr_in addr{};
    static const Dictionary& words(){static const Dictionary table;return table;}
    void call(int index){
        auto& r=records[index];
        try{
            Socket conn(socket(AF_INET,SOCK_STREAM,0));
            {
                unique_lock<mutex> lk(gate);
                ++waiting;go.notify_all();
                if(!go.wait_for(lk,chrono::seconds(20),[&]{return released;}))throw runtime_error("worker barrier");
            }
            r.start=dual::stamp();
            need(!connect(conn.fd,(sockaddr*)&addr,sizeof addr),"loopback connection");
            conn.send_all(r.request);
            need(conn.until("\r\n\r\n")+"\r\n\r\n"==http,"HTTP response");
            bool received_usage=false,closed=false;
            string answer;
            for(;;){
                string msg=conn.until("\n\n");
                if(msg==sentinel){need(received_usage&&closed&&r.first,"incomplete response");break;}
                if(msg==finish){need(!closed,"extra finish");closed=true;continue;}
                if(msg==usage){need(closed&&!received_usage,"usage ordering");received_usage=true;continue;}
                need(!closed&&msg.size()>=prefix.size()+suffix.size()&&
                     msg.compare(0,prefix.size(),prefix)==0&&
                     msg.compare(msg.size()-suffix.size(),suffix.size(),suffix)==0,"SSE protocol");
                auto v=unescape_json(msg.substr(prefix.size(),msg.size()-prefix.size()-suffix.size()));
                if(!v.empty()){
                    r.last=dual::stamp();if(!r.first)r.first=r.last;answer+=v;r.chunks++;
                }
            }
            r.end=dual::stamp();r.dig=digest(answer);
        }catch(...){r.err=current_exception();}
    }
    void accept_all(int group,int b,int p,int l,const vector<int>& rows){
        B=b;P=p;L=l;(void)group;
        const auto& tab=words();
        usage="data: {\"choices\":[],\"usage\":{\"prompt_tokens\":"+to_string(P)+",\"completion_tokens\":"+
              to_string(L)+",\"prompt_tokens_details\":{\"cached_tokens\":0}}}";
        Socket listener(socket(AF_INET,SOCK_STREAM,0));
        addr.sin_family=AF_INET;addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);addr.sin_port=0;
        socklen_t n=sizeof addr;
        need(!bind(listener.fd,(sockaddr*)&addr,n)&&!getsockname(listener.fd,(sockaddr*)&addr,&n)&&
             !listen(listener.fd,B),"loopback listen");
        set<string> expected;
        for(int i=0;i<B;i++){
            string prompt;
            for(int j=0;j<P;j++)prompt+=tab(rows[i*P+j]);
            string body="{\"model\":\"vf-iq3\",\"prompt\":\""+escape_json(prompt)+
                "\",\"temperature\":0,\"max_tokens\":"+to_string(L)+
                ",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"ignore_eos\":true}";
            records[i].request="POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:"+to_string(ntohs(addr.sin_port))+
                    "\r\nContent-Type: application/json\r\nContent-Length: "+to_string(body.size())+"\r\n\r\n"+body;
            need(expected.insert(records[i].request).second,"nonunique prompt");
        }
        for(int i=0;i<B;i++)clients.emplace_back([this,i]{call(i);});
        {
            unique_lock<mutex> lk(gate);
            need(go.wait_for(lk,chrono::seconds(10),[&]{return waiting==B;}),"client barrier");
            released=true;go.notify_all();
        }
        for(int i=0;i<B;i++){
            pollfd event{listener.fd,POLLIN,0};
            need(poll(&event,1,30000)>0,"client arrival timeout");
            auto peer=make_unique<Socket>(accept(listener.fd,nullptr,nullptr));
            string headers=peer->until("\r\n\r\n")+"\r\n\r\n";
            size_t len=0;
            for(const auto& s:expected)if(s.compare(0,headers.size(),headers)==0)len=s.size()-headers.size();
            need(len&&len<1048576&&peer->input.size()<=len,"request length");
            string request=headers+peer->input;
            if(size_t left=len-peer->input.size()){
                size_t prev=request.size();request.resize(prev+left);
                need(recv(peer->fd,request.data()+prev,left,MSG_WAITALL)==ssize_t(left),"request read");
            }
            need(expected.erase(request)==1,"request outside corpus");
            auto r=find_if(records.begin(),records.begin()+B,[&](const auto& x){return x.request==request;});
            need(r!=records.begin()+B&&!r->peer,"request mapping");
            r->arrival=dual::stamp();peer->send_all(http);r->peer=std::move(peer);
        }
    }
    void publish(const vector<vector<int>>& out){
        const auto& tab=words();
        for(int i=0;i<B;i++){
            auto& r=records[i];
            if(!r.peer)continue;
            auto& ids=out[i];need(ids.size()>=r.paid&&ids.size()<=size_t(L),"output size");
            if(ids.size()==r.paid)continue;
            for(;r.paid<ids.size();r.paid++)r.pending+=tab(ids[r.paid]);
            bool last=ids.size()==size_t(L);
            string fresh=complete_text(r.pending,last);
            if(!fresh.empty()){
                r.answer+=fresh;r.peer->send_all(prefix+escape_json(fresh)+suffix+"\n\n");
            }
            if(last){
                r.peer->send_all(finish+"\n\n"+usage+"\n\n"+sentinel+"\n\n");
                r.peer.reset();
            }
        }
    }
    void join(){
        for(auto& r:records)r.peer.reset();
        for(auto& t:clients)if(t.joinable())t.join();
    }
    ~Session(){join();}
    void complete(const string& path,const char* name="client.jsonl"){
        join();
        auto fn=path+"/"+name;
        FILE* file=fopen(fn.c_str(),"wx");need(file,"client output");
        for(int i=0;i<B;i++){
            auto& r=records[i];if(r.err)rethrow_exception(r.err);
            need(r.paid==size_t(L)&&r.dig==digest(r.answer)&&r.start<=r.arrival&&r.arrival<=r.first&&
                r.first<=r.last&&r.last<=r.end,"stream reconciliation");
            fprintf(file,"{\"alias\":\"a%d\",\"start_ns\":%lld,\"arrival_ns\":%lld,\"first_ns\":%lld,\"last_ns\":%lld,"
                         "\"end_ns\":%lld,\"input_tokens\":%d,\"output_tokens\":%d,\"cached_tokens\":0,"
                         "\"finish_reason\":\"length\",\"chunks\":%zu,\"sha256\":\"%s\"}\n",
                    i,r.start,r.arrival,r.first,r.last,r.end,P,L,r.chunks,r.dig.c_str());
        }
        need(!fclose(file),"client write");
    }
};
} // namespace vfburst
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
