#pragma once
// Mistral 5 Nano weights by checkpoint name, and the factories of its operations. Plain types only, so each operation compiles on its own.
#include <map>
#include "../../core/core.hpp"
#include "config.hpp"
#include "expert_budget.hpp"
namespace m5 {
typedef uint16_t u16;
inline u16* bf16_streams(const vf::Step& s) { return static_cast<u16*>(s.streams); }   // [tokens, STREAMS, DIM] BF16
struct Packed { const uint8_t* codes; const u16 *scales,*table; const int8_t *signs,*paley; int H,P; bool pow2; int rows,cols,rate; };   // compressed matrix and the rotation of its input
class Bank {                                                               // all spine tensors of the chosen loader stages on one GPU
    struct Impl; std::unique_ptr<Impl> p;
public:
    vf::Gpu& gpu;
    Bank(vf::Gpu&,const std::string& model_dir,const std::string& codebook_dir,const std::vector<int>& loader_stages,int cut=40); ~Bank();   // cut: last layer of loader stage 0
    char* raw(const std::string& name) const;                              // fails when the tensor is not here
    u16* bf(const std::string& name) const { return reinterpret_cast<u16*>(raw(name)); }
    Packed packed(const std::string& name) const;                          // name without ".weight"
    const u16* table(int rate100) const; const uint32_t* pair_table(int rate100) const;   // Row Trellis codebook, and all pairs of neighbouring states
};
struct ExpertFile { int layer,rate100,records; size_t record_bytes; };
const std::vector<ExpertFile>& expert_files();
std::vector<uint8_t> read_expert_layer(const std::string& dir,int layer);  // the whole converted file (.vft)

vf::Op* make_gdp(Bank&,int layer);
bool split_mixer();                                                        // kernels/gdp/gdp_split.cuh is on; VF_GDP_SPLIT=0 turns it off
size_t split_steps(); size_t split_passes();                               // linear blocks it took in plain steps and in passes with drafts, all GPUs
int wide_blocks();                                                         // kernels/dense/dense_wide.cuh, VF_WIDE_BLOCKS: 2 unless set
size_t wide_block_launches(); size_t shared_together();                    // products of 2 to 8 rows it took; of these the shared expert's with 5 to 8 rows, all GPUs
bool whole_top(); size_t whole_tops();                                     // VF_TOP_WHOLE, on unless 0: the read-out of 1 to 8 rows finds its 64 candidates with the whole card; read-outs that did. Same bits
int wide_one(); size_t wide_one_launches();                                // the same for one row, VF_WIDE_ONE: 1 unless set; products of one row it took, all GPUs
vf::Op* make_dsa(Bank&,int layer);
constexpr int SELECT_FROM=32768;                                           // Decode steps with a conversation of at least this many keys select over the whole card. Same ids either way
int select_from();                                                         // SELECT_FROM, or VF_SELECT_FROM=N
bool projections_together();                                               // kernels/dsa/plain_together.cuh is on; VF_PLAIN_TOGETHER=0 turns it off
size_t projection_blocks();                                                // sparse blocks of 1 to 8 rows it took, all GPUs
size_t wide_selections();                                                  // sparse blocks that did so, all GPUs
vf::Op* make_dense_ffn(Bank&,int layer);                                   // layer: the feed-forward's own index
vf::ExpertOp* make_moe(Bank&,int layer);                                   // layer: the mixer's index
std::vector<vf::Block> make_blocks(Bank&,int first_layer,int last_layer);
// VF_CROSS, one conversation only: the routed half of every expert layer but the ones below runs on the other card (kernels/mad/one-conversation-design.md).
// Made for the two cuts the engine is used with, 40 at 8k and 38 at 128k. The layers that stay at home leave 14 expert layers on each card. cut -1, for tests of single blocks: none stays.
inline bool crosses_at(int cut) { return cut==40||cut==38; }
inline bool stays_home(int layer,int cut) { return cut==40 ? layer==36||layer==32 : cut==38&&layer==36; }
inline int crossed_card(int layer,int cut) { const int own=layer>cut; return stays_home(layer,cut) ? own : 1-own; }     // the card that holds the layer's experts then
vf::ExpertOp* make_guest(Bank& other_card,vf::ExpertOp& home);             // the routed half of home's layer; home keeps only the rest
// Gives every expert layer of the stage but stays_home() a guest on the other card. Before need() and prepare() of the stage. Returns the scratch the guests need there, which bind_guests() hands out after prepare().
size_t add_guests(vf::Stage&,Bank& other_card,bool late,int cut=-1);                  // late: the test of Stage::late
void bind_guests(vf::Stage&,vf::Gpu& other_card,size_t bytes);

 // The expert ids of the last TAP_CHUNKS steps of more than TAP_ROWS rows on each lane, copied to host memory by the stream that routes. Each layer belongs to one card's thread.
constexpr int TAP_CHUNKS=8,TAP_ROWS=64,TAP_WANT=4096;
void tap_open(int convs,int chunk); uint16_t* route_tap(int layer,int conv,int at,int T);
void tap_forget(int layer,int conv);
size_t tap_fold(int layer,int conv,std::vector<double>& uses);             // the newest TAP_WANT rows or so: uses of each expert a row; returns the rows. Only after the card's stream is done
inline bool look_ahead=false; inline constexpr int AHEAD_FROM=48;            // steps that miss fewer experts than this are writing steps and guess nothing
struct ResidentExperts : vf::ExpertSource {
    virtual bool resize_experts(size_t kv, cudaStream_t st)=0;
    size_t early=0;                                                        // copies started for the next layer                                // hot records on the GPU by priority until the budget is used, cold ones through a ring
    size_t hot=0,cold=0,cold_records=0,requests=0,copies=0,copied=0;       // bytes, bytes, count; since last cleared: cold experts asked for, copied, bytes copied
    size_t refills=0,faults=0,entered=0; double waited=0,held_for=0;       // slots refilled; of these still in use; with two threads: times the lock was taken, seconds waited for it and holding it
    virtual std::vector<std::array<int,3>> choose(const std::map<int,std::vector<double>>& uses,double margin)=0;   // {layer, resident, cold}: trades worth making, the best first
    virtual void trade(const std::vector<std::array<int,3>>& v,bool check)=0;   // the card must be idle; attach() every layer afterwards
    virtual void attach(vf::ExpertOp&,cudaStream_t)=0;                     // sets the hot pointers of one layer
};
ResidentExperts* make_resident_experts(vf::Gpu&,const std::string& model_dir,const std::string& vft_dir,const std::string& priority_file,int loader_stage,int cut,size_t hot_budget,int ring_slots,const std::vector<int>& layers={},bool two_threads=false);   // layers: these instead of the loader stage.
size_t ring_slot_bytes();
std::map<int,int> cold_per_layer(const std::string& priority_file,int loader_stage,int cut,size_t hot_budget,const std::vector<int>& layers={});   // how many experts of each layer make_resident_experts would leave cold; nothing is loaded

struct Embedding {                                                         // rows from the host file into every residual stream
    struct Impl; std::unique_ptr<Impl> p; int rows;
    Embedding(vf::Gpu&,const std::string& path,int max_rows); ~Embedding(); void load(const int* ids,int n,u16* streams,cudaStream_t);
    const u16* shared() const;                                             // the table in pinned host memory, which every GPU can read; null when it is mapped in another way
};
struct Readout {                                                           // final norm, output product, top 5 and log-probability of a target
    static constexpr int BATCH=128,TOP=5; Packed out; const u16 *read,*norm; char* work; size_t work_size; int* d_target; float* d_lp;
    explicit Readout(Bank&);
    void score(const u16* streams,int n,const int* target,int* top,float* value,float* logprob,cudaStream_t);   // target may be null. Host results
    void normed(const u16* streams,int n,u16* out,cudaStream_t);           // only the final norm, what the draft head reads
    const u16* scored() const { return reinterpret_cast<const u16*>(work); }   // normed rows of the last score(): it keeps them at the start of work, one batch of rows at a time, so only valid after a score() of at most BATCH rows
};
class DraftHead {                                                          // proposes tokens with the model's own MTP layer (draft.cu)
    struct Impl; std::unique_ptr<Impl> p;
public:
    static constexpr int WIDTH=3; size_t bytes=0,store=0;                  // most drafts at once; device memory, of this the key and value store
    DraftHead(vf::Gpu&,const std::string& weights,const std::string& experts,const std::string& embed,const u16* table,const Readout&,const std::vector<std::vector<int>>& ids,int slots,int capacity,int chunk); ~DraftHead();
    void prompt(Readout&,const u16* streams,int conv,int at,int T,cudaStream_t);      // T final streams of a prompt from position at
    void start(int conv,int id);                                           // the first generated token
    void took(const u16* normed,int conv,const int* ids,int n,cudaStream_t);          // n accepted tokens and the normed rows that gave them
    void launch(int conv,int W,cudaStream_t); void read(int* ids,int W,cudaStream_t);  // W proposals for the tokens that follow
    int launch(int conv,int W,float least,vf::Clock&,size_t& asked,cudaStream_t);        // up to W: a further one only while the product of the head's own probabilities of those so far is at least least. Waits for the card after each. Returns how many there are
};
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
