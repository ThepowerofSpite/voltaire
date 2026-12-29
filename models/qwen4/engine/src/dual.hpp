#pragma once
// Two independent processes on separate GPUs, timed on the same monotonic host
// clock. Both ranks meet at prefill and decode, never per token.
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <fcntl.h>
namespace dual {
static int rank=-1, peer=-1;
static long long stamp(){
    timespec t;need(clock_gettime(CLOCK_MONOTONIC,&t)==0,"clock");
    return (long long)t.tv_sec*1000000000+t.tv_nsec;
}
static void barrier(int key){
    if(peer<0)return;
    int ack=-1;
    need(send(peer,&key,sizeof(key),MSG_NOSIGNAL)==sizeof(key)&&
         recv(peer,&ack,sizeof(ack),MSG_WAITALL)==sizeof(ack)&&key==ack,"peer agreement");
}
static int start(char** argv){
    if(!setting("VF_DUAL",0))return -1;
    if(getenv("VF_WORKER")){
        rank=setting("VF_WORKER",-1);peer=setting("VF_PEER",-1);
        need((rank==0||rank==1)&&peer>=3,"rank");
        return -1;
    }
    need(atoi(argv[8])==0&&getenv("VF_STEM")&&getenv("CUDA_VISIBLE_DEVICES"),"dual request");
    string devices=getenv("CUDA_VISIBLE_DEVICES"),base=getenv("VF_STEM");
    auto comma=devices.find(',');
    need(comma!=string::npos&&devices.find(',',comma+1)==string::npos&&
         devices.substr(0,comma)!=devices.substr(comma+1),"dual devices");
    need(base.size()>0&&base.size()<45&&base.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")==string::npos,"stem");
    int conn[2];need(!socketpair(AF_UNIX,SOCK_SEQPACKET,0,conn),"socketpair");
    pid_t pid[2];
    for(int r=0;r<2;r++){
        pid[r]=fork();need(pid[r]>=0,"fork");
        if(pid[r])continue;
        close(conn[1-r]);timeval tv={900,0};
        need(!setsockopt(conn[r],SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv)),"timeout");
        string tag=base+"r"+to_string(r);
        auto put=[&](const char* k,const string& v){need(!setenv(k,v.c_str(),1),"env");};
        put("CUDA_VISIBLE_DEVICES",r?devices.substr(comma+1):devices.substr(0,comma));
        put("VF_PEER",to_string(conn[r]));put("VF_WORKER",to_string(r));
        put("VF_ANSWERS",tag+"-ids.csv");
        for(int d=1;d<=2;d++){
            int fd=open((tag+(d==1?".csv":".log")).c_str(),O_WRONLY|O_CREAT|O_EXCL,0600);
            need(fd>=3&&dup2(fd,d)==d,"output files");close(fd);
        }
        execv(argv[0],argv);
        _exit(127);
    }
    close(conn[0]);close(conn[1]);int status=0;
    for(int r=0;r<2;r++){
        int rc=0;need(waitpid(pid[r],&rc,0)==pid[r],"wait");
        fprintf(stderr,"replica %d status %d\n",r,rc);
        if(rc)status=10;
    }
    return status;
}
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
