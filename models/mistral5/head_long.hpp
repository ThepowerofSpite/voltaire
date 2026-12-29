#pragma once
// The model's own draft layer (kernels/tail/mtp_head.cuh) for the long-session engine: one store of keys and values a lane on card 1,
// which goes to host memory and back with the conversation. Only card 1's thread calls it. What it proposes is checked by the model
// like any draft, so a store that is not quite right costs accepted drafts and never a token.
#include "bank.hpp"
namespace m5 {
class LongHead {
    struct Impl; std::unique_ptr<Impl> p;
public:
    static constexpr int WIDTH=3; size_t bytes=0,store=0;                  // most drafts at once; device memory, of this the store
    LongHead(vf::Gpu&,const std::string& weights,const std::string& experts,const std::string& embed,const u16* table,const Readout&,int lanes,int capacity,int chunk); ~LongHead();
    size_t body_bytes() const;                                             // host memory of one conversation's store
    void body(int lane,int from,int to,char* host,bool out,cudaStream_t);  // columns from..to-1; out: card to host
    void open(int lane,int start);                                         // a conversation goes on at position start; the columns before it are there
    // T final streams of a prompt from position at. next: the n tokens that follow its first n rows, n is T or, in the prompt's last chunk, T-1.
    void prompt(Readout&,const u16* streams,int lane,int at,int T,const int* next,int n,cudaStream_t);
    void first(int lane,int id);                                           // the first written token
    void took(const u16* normed,int lane,const int* ids,int n,cudaStream_t);   // n accepted tokens and the normed rows that gave them
    void propose(int lane,int W,int* ids,cudaStream_t);                    // W tokens that may follow; waits for the card
    void flush(int lane,cudaStream_t);                                     // rows that wait go into the store
};
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
