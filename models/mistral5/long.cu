#include "../../core/kv_vmm.hpp"
namespace m5 { extern vfkv::Pool* kv_cards; }
#define LONG_LANES 3
#define LONG_TOKENS 1048576
#define LONG_CHUNK 2048
#define LONG_SLICES 1
#define LONG_RING 320
#define LONG_CUT 40
#ifndef SHARED_CHUNK
#define SHARED_CHUNK 512
#endif
// Three long sessions share the GPU KV pool. Idle conversation snapshots live in host memory.
// The scheduler's thread runs card 0. A second thread does everything on card 1 in the order it was given, state copies included, so the cards overlap and both see the same history.
#include "bank.hpp"
#include <sys/mman.h>
namespace m5 { vfkv::Pool* kv_cards=nullptr; }
// Conversation snapshots can span many GiB. The CPU supplies physical
// memory on first write. Keep recurrent marks pinned as in the base engine.
static char* kv_host(size_t n) {
    auto p=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
    if(p==MAP_FAILED)vf::fail("KV parking reservation");
    return static_cast<char*>(p);
}
#ifdef LONG_PROFILE
#include "profile.hpp"
#endif
#include "pipe68.hpp"
#include "head_long.hpp"
#include "../../kernels/common/rows.hpp"
#include <cstdarg>
#include "../../core/draft_width.hpp"
#include "../../core/pointer_draft.hpp"
#include <algorithm>
#include <atomic>
#include <map>
#include <set>
#include <chrono>
#include <tuple>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <cmath>
#include <cstring>

namespace {
using namespace pipe68;
using namespace m5::cfg;
using Time = std::chrono::steady_clock;
#ifndef LONG_CHUNK
#define LONG_CHUNK 2048
#endif
#ifndef LONG_RING
#define LONG_RING 256
#endif
#ifndef LONG_CUT
#define LONG_CUT 38
#endif
constexpr int CUT = LONG_CUT, RING = LONG_RING;   // RING: most experts of one layer that are not resident
constexpr int CHUNK = LONG_CHUNK;       // prompt tokens the layers take at once: their scratch grows with it
#ifndef LONG_SLICES
#define LONG_SLICES 1
#endif
// While nobody is written a step reads SLICES chunks, layer by layer: a layer takes the first chunk, then the next, before the layer after it starts. Every cold expert
// is copied once a step, and the ring still holds the first chunk's experts when the next chunk asks for them, so a step of two chunks copies about half as much a token
// as two steps, with the scratch of one chunk. Each layer sees the same rows in the same order, so the tokens are the same.
constexpr int SLICES = LONG_SLICES, STEP = CHUNK*SLICES;
static_assert(SLICES >= 1 && SLICES <= vf::Stage::SLICES);
#ifndef SHARED_CHUNK
#define SHARED_CHUNK 2048
#endif
constexpr int SHARED = SHARED_CHUNK;   // prompt tokens a step while other conversations are being written
constexpr size_t ROW = size_t(STREAMS)*DIM*sizeof(uint16_t);
static_assert(VOCAB == 262144 && INDEX_TOPK <= CAPACITY && SLOTS <= 8);
static_assert(PATTERN[CUT+1] == 'M' || PATTERN[CUT+1] == '*');
constexpr int ROWS = 8;                 // most tokens in a writing step over its lanes: up to here a pass has the bits of single steps
using Tokens = std::array<int, SLOTS>;
using Rows = std::array<int, ROWS>;
using Experts = std::unique_ptr<m5::ResidentExperts>;

double elapsed(Time::time_point start) {
    return std::chrono::duration<double>(Time::now()-start).count();
}

struct Card {
    vf::Gpu gpu;
    size_t initial;
    static inline size_t hold = 0;
    // --cross: the routed half of most expert layers runs on the other card, beside the rest of the block (core.hpp, Guest). owned: the layers whose experts this card holds.
    static inline bool cross = false;
    static inline bool marks = false;                                        // --guess: card 0 keeps room for one mark (core.hpp), to take back a pass begun on a guess
    std::vector<int> owned;
    size_t guests = 0;                                                      // scratch the other card's layers need here
    m5::Bank bank;
    vf::Stage stage;
    Experts weights;
    const char* list;
    size_t hot = 0;

    Card(int id, char** argv): gpu(id), initial(gpu.free_bytes()),
        bank(gpu, argv[2], argv[4], {id}, CUT),
        stage(gpu, {SLOTS, CAPACITY, CHUNK, ROWS, id==0 && marks}), list(argv[5+id]) {
        stage.blocks = m5::make_blocks(bank, id ? CUT+1 : 0, id ? LAYERS-1 : CUT);
        // No event vector grows with process lifetime, even during prefill.
        stage.clock.on = false;
    }

    void prepare() {
        constexpr size_t reserve = size_t(256)<<20;
        auto need = stage.need();
        const size_t stream = STEP*ROW*(gpu.id ? 2 : 1);
        size_t all = 0;
        for (auto& file : m5::expert_files())
            if (cross ? m5::crossed_card(file.layer,CUT)==gpu.id : int(file.layer > CUT) == gpu.id) {
                if (cross) owned.push_back(file.layer);
                all += ((file.record_bytes + 255) & ~size_t(255)) * file.records;
            }
        // Readout consumes the last prompt row directly out of Handoff.
        // The only extra device buffers are the plain b68 Stage and streams.
        const size_t room = gpu.free_bytes();
        size_t claim = std::max<size_t>(need.state, 256) + need.mix + need.ffn
                     + stream + RING*m5::ring_slot_bytes() + reserve + (gpu.id ? hold : 0) + guests;
        claim += m5::shared_bytes;
        if (claim >= room) vf::fail("REFUSED stage budget");
        hot = std::min(all, room-claim);
        for (auto [layer,count] : m5::cold_per_layer(list, gpu.id, CUT, hot, owned))
            if (count > RING) vf::fail("REFUSED ring at layer " + std::to_string(layer));
        stage.open_side(32);
        stage.prepare();
        if (stage.state_size != need.state ||
            gpu.bytes.at("conversation state") != std::max<size_t>(need.state, 256))
            vf::fail("REFUSED state allocation");
    }

    void load(char** argv) {
        if (gpu.free_bytes() < RING*m5::ring_slot_bytes() + hot)
            vf::fail("REFUSED expert budget");
        weights.reset(m5::make_resident_experts(gpu, argv[2], argv[3], list, gpu.id, CUT, hot, RING, owned, cross));
        attach();
        gpu.use();
        gpu.sync();
        fprintf(stderr, "resident card=%d initial=%zu state=%zu hot=%zu free=%zu\n",
                gpu.id, initial, stage.state_size, weights->hot, gpu.free_bytes());
    }

    vf::Stage* neighbour = nullptr;
    void attach() {                                                         // to every operation that uses this card's experts: its own blocks and the other card's guests
        for (auto* s : {&stage, neighbour}) if (s)
            for (auto& b : s->blocks) {
                auto* e = dynamic_cast<vf::ExpertOp*>(b.ffn.get());
                if (!e) continue;
                if (!b.guest) { if (s==&stage) weights->attach(*e, gpu.st); }
                else if (&b.guest->gpu==&gpu) { weights->attach(*b.guest->op, gpu.st); b.guest->from=weights.get(); }
            }
    }
    // Residents follow the conversations that are being written. Everything here runs on the card's own thread.
    static constexpr int BATCH = 32;
    std::vector<int> layers;                                                // those with cold experts
    std::vector<std::map<int,std::vector<double>>> uses;                    // by place in memory
    std::vector<std::array<int,3>> plan;
    size_t planned = 0, traded = 0;
    double trading = 0, longest = 0;
    std::atomic<bool> pending{false};
    bool swapping = false, sure = false;
    void follow(int places,bool check) {
        swapping=true;
        sure=check;
        uses.resize(places);
        for (auto& f:m5::expert_files()) if (int(f.layer>CUT)==gpu.id) layers.push_back(f.layer);
    }
    void begin(int lane,int from,int to) {                                  // a prompt goes on from the memory of place from (-1: none), in place to
        if (!swapping) return;
        for (int l:layers) m5::tap_forget(l,lane);
        if (from<0) uses[to].clear();
        else if (from!=to) uses[to]=uses[from];
    }
    void choose(int lane,int place,std::array<int,SLOTS> live) {            // after a prompt: live holds the places being written, -1 for none
        if (!swapping) return;
        gpu.use();
        gpu.sync();
        std::vector<double> n;
        for (int l:layers) {
            const double rows=double(m5::tap_fold(l,lane,n));
            if (!rows) continue;
            auto& u=uses[place][l];
            const double w=u.empty() ? 1 : std::min(1.0,rows/m5::TAP_WANT);  // a short turn only shifts the picture
            u.resize(512);
            for (int e=0; e<512; ++e) u[e]=(1-w)*u[e]+w*n[e];
        }
        if (cross) return;                                                  // Model::choose() goes on: the experts of these layers are on both cards
        settle(gather(live));
    }
    std::map<int,std::vector<double>> gather(std::array<int,SLOTS> live) {
        std::map<int,std::vector<double>> all;
        for (int p:live) if (p>=0) for (auto& [l,u]:uses[p]) { auto& a=all[l]; a.resize(512); for (int e=0; e<512; ++e) a[e]+=u[e]; }
        return all;
    }
    void settle(const std::map<int,std::vector<double>>& all) {
        plan=weights->choose(all,0.001);
        planned=0;
        pending=!plan.empty();
    }
    void rebalance(size_t kv) {
        gpu.use();
        if (!weights->resize_experts(kv,gpu.st)) return;
        // A pending promotion could now name a mirrored record. The next
        // prompt will select fresh trades using the existing usage history.
        pending=false;
        plan.clear();
        planned=0;
        attach();
        gpu.sync();
    }
    void trade() {                                                          // the next few trades
        if (planned>=plan.size()) { pending=false; return; }
        const auto t=Time::now();
        gpu.use();
        gpu.sync();
        const size_t n=std::min<size_t>(BATCH,plan.size()-planned);
        weights->trade({plan.begin()+planned,plan.begin()+planned+n},sure);
        attach();
        gpu.sync();
        planned+=n;
        traded+=n;
        pending=planned<plan.size();
        const double took=elapsed(t);
        trading+=took;
        longest=std::max(longest,took);
    }

    uint64_t digest(int lane,int stored) {   // of everything a later step can read, for --check
        uint64_t h=1469598103934665603ull;
        gpu.use();
        for (auto& b:stage.blocks) {
            auto v=b.mixer->saved(lane,stored,-1,gpu.st);
            size_t i=0;
            for (; i+8<=v.size(); i+=8) { uint64_t w; memcpy(&w,&v[i],8); h=(h^w)*1099511628211ull; h^=h>>29; }
            for (; i<v.size(); ++i) h=(h^uint8_t(v[i]))*1099511628211ull;
        }
        std::vector<char> t(stage.tail_bytes());   // the last selections too, which saved() leaves out
        stage.tail(lane,t.data(),true);
        gpu.sync();
        for (char c:t) h=(h^uint8_t(c))*1099511628211ull;
        return h;
    }
};

struct Model {
    Card front, back;
    m5::Embedding embed;
    m5::Readout head;
    char* input;
    std::unique_ptr<vf::Handoff> hand;
    uint64_t transfers = 0;
    std::mutex m;
    std::condition_variable cv, idle, finished;
    std::deque<std::function<void()>> todo;
    // --head: the model's own draft layer on card 1 (head_long.hpp). Card 1's thread asks it for drafts right after a pass, so they come back with the pass's tokens.
    static inline const char *head_dir = nullptr, *head_experts = nullptr;
    std::unique_ptr<m5::LongHead> mtp;
    static constexpr int HEAD = m5::LongHead::WIDTH;
    struct Answer { Rows tok{}; std::array<std::array<int,HEAD>,4> draft{}; std::array<int,4> drafts{}; bool voided=false; };   // per lane of the step: what the head proposes after it
    // Card 1's thread only. tip: the token a lane's last pass gave after its last row, if every draft of that pass was right and the text goes on; else -1.
    // A pass begun on a guess (step() with expect) stands only if it began with exactly that token: otherwise card 1 never runs it.
    std::array<int,SLOTS> tip = [] { std::array<int,SLOTS> a; a.fill(-1); return a; }();
    double heading = 0; size_t asked = 0;                                    // seconds card 1's thread spent on the head while writing, proposals
    std::deque<std::pair<int,Answer>> answers;
    bool busy = false, stopping = false;
    std::thread worker;
    void work() {
        std::unique_lock<std::mutex> k(m);
        for (;;) {
            cv.wait(k,[&]{ return stopping || !todo.empty(); });
            if (todo.empty()) return;
            auto f=std::move(todo.front());
            todo.pop_front();
            busy=true;
            k.unlock();
            f();
            k.lock();
            busy=false;
            if (todo.empty()) idle.notify_all();
        }
    }
    void later(std::function<void()> f) { { std::lock_guard<std::mutex> k(m); todo.push_back(std::move(f)); } cv.notify_one(); }
    void both(std::function<void(Card&,int)> f) { f(front,0); later([this,f]{ f(back,1); }); }
    void quiet() { std::unique_lock<std::mutex> k(m); idle.wait(k,[&]{ return todo.empty() && !busy; }); }
    bool answer(int& job,Answer& t,bool wait) {   // waits a moment at most, so new requests are still seen
        std::unique_lock<std::mutex> k(m);
        if (wait) finished.wait_for(k,std::chrono::milliseconds(2),[&]{ return !answers.empty(); });
        if (answers.empty()) return false;
        std::tie(job,t)=answers.front();
        answers.pop_front();
        return true;
    }
    explicit Model(char** a): front(0, a), back(1, a),
        embed(front.gpu, std::string(a[2])+"/embed_bf16/embed.bin", STEP), head(back.bank) {
        if (Card::cross) {
            back.guests=m5::add_guests(front.stage,back.bank,false,CUT);
            front.guests=m5::add_guests(back.stage,front.bank,false,CUT);
            front.neighbour=&back.stage;
            back.neighbour=&front.stage;
        }
        if (head_dir) {                                                      // before the cards count what is left for experts
            mtp.reset(new m5::LongHead(back.gpu,head_dir,head_experts,std::string(a[2])+"/embed_bf16/embed.bin",embed.shared(),head,SLOTS,CAPACITY,STEP));
            fprintf(stderr,"draft head card=1 mib=%.0f store_mib=%.0f embedding=%s\n",mtp->bytes/1048576.0,mtp->store/1048576.0,embed.shared() ? "shared" : "its own");
        }
        if(head_dir)m5::kv_cards[1].resize(0,0);
        front.prepare();
        back.prepare();
        if (Card::cross) {
            m5::bind_guests(front.stage,back.gpu,back.guests);
            m5::bind_guests(back.stage,front.gpu,front.guests);
        }
        input = front.gpu.alloc(STEP*ROW, "streams");
        hand.reset(new vf::Handoff(front.gpu, back.gpu, STEP*ROW));
        front.load(a);
        back.load(a);
        front.rebalance(m5::kv_cards[0].physical());
        back.rebalance(m5::kv_cards[1].physical());
        worker=std::thread([this]{ work(); });
    }
    ~Model() { { std::lock_guard<std::mutex> k(m); stopping=true; } cv.notify_all(); worker.join(); }

    void resize_lane(int lane,int positions) {
        still();
        for (auto* card : {&front,&back}) {
            auto& pool=m5::kv_cards[card->gpu.id];
            if (positions > pool.size(lane)) {
                card->rebalance(pool.projected(lane,positions));
                pool.resize(lane,positions);
            } else {
                pool.resize(lane,positions);
                card->rebalance(pool.physical());
            }
        }
    }
    void still() {                                                          // everything launched is done, on every stream of both cards
        quiet();
        for (auto* c:{&front,&back}) { c->gpu.use(); VCK(cudaDeviceSynchronize()); }
    }
    void choose(int lane,int place,std::array<int,SLOTS> live) {            // after a prompt
        if (!Card::cross) { both([=](Card& c,int) { c.choose(lane,place,live); }); return; }
        if (!front.swapping) return;
        still();
        front.choose(lane,place,live);
        back.choose(lane,place,live);
        std::array<std::map<int,std::vector<double>>,2> of;
        for (auto* c:{&front,&back}) for (auto& [l,u]:c->gather(live)) of[m5::crossed_card(l,CUT)][l]=u;
        front.settle(of[0]);
        back.settle(of[1]);
    }

    // Runs card 0 now and hands card 1's half to its thread; with score, the tokens come back through answer() under the job's number.
    // A prompt chunk (pass false) is scored in its last row, a writing step in every row; keep: tokens of each lane's last step that stay.
    // One card's layers over a step: more than CHUNK rows go in slices, layer by layer.
    static void run(Card& c, char* streams, int first, int b, int t, const Tokens& at, bool pass, const Tokens& keep) {
        if (t <= CHUNK) { c.stage.run_all({first,b,t,at.data(),streams,pass ? keep.data() : nullptr}, c.weights.get()); return; }
        vf::Step v[SLICES]; int pos[SLICES], n = 0;
        for (int o=0; o<t; o+=CHUNK, ++n) { pos[n] = at[0]+o; v[n] = {first,1,std::min(CHUNK,t-o),&pos[n],streams+size_t(o)*ROW,nullptr}; }
        c.stage.run_slices(v, n, c.weights.get());
    }
    // after: for a prompt chunk with the head on, the tokens that follow its rows (none follows a prompt's last row). ask: drafts wanted from the head for each lane's next pass.
    void step(int job, int first, int b, int t, Tokens at, const int* ids, bool score, bool pass, Tokens keep, std::vector<int> after = {}, Tokens ask = {}, int expect = -1) {
        if (first < 0 || b < 1 || first+b > SLOTS || t < 1 || t > STEP || (t > CHUNK && pass) || (b > 1 && !pass) || (pass && b*t > ROWS))
            vf::fail("bad step");
        for (int i=0; i<b; i++) if (at[i] < 0 || at[i] > CAPACITY-t) vf::fail("bad position");
        if (Card::cross && (front.pending || back.pending)) {                 // both cards use both stores: nothing may run while records change places
            still();
            later([this]{ if (back.pending) back.trade(); });
            if (front.pending) front.trade();
            quiet();
        } else {
            if (front.pending) front.trade();
            if (back.pending) later([this]{ if (back.pending) back.trade(); });
        }
        auto& g0 = front.gpu;
        g0.use();
        embed.load(ids, b*t, reinterpret_cast<uint16_t*>(input), g0.st);
        run(front, input, first, b, t, at, pass, keep);
        ++transfers;
        Rows fed{};
        if (pass) std::copy(ids, ids+b*t, fed.begin());
        // The receiving thread must be on its way before send() may wait for a free buffer.
        later([=,this,after=std::move(after)] {
            char* q = hand->receive();
            if (expect >= 0 && tip[first] != expect) {                        // the guess was wrong: its streams are dropped, card 1's state stays as it is
                tip[first] = -1;
                hand->done();
                Answer none{};
                none.voided = true;
                { std::lock_guard<std::mutex> k(m); answers.push_back({job,none}); }
                finished.notify_all();
                return;
            }
            back.gpu.use();
            run(back, q, first, b, t, at, pass, keep);
            Answer reply{};
            Rows& answer = reply.tok;
            if (mtp && !pass) mtp->prompt(head, reinterpret_cast<uint16_t*>(q), first, at[0], t, after.data(), int(after.size()), back.gpu.st);
            if (score) {
                constexpr int K = m5::Readout::TOP;
                const int n = pass ? b*t : 1;
                int top[ROWS*K]{};
                float value[ROWS*K]{};
                head.score(reinterpret_cast<uint16_t*>(q + size_t(pass ? 0 : t-1)*ROW), n, nullptr,
                           top, value, nullptr, back.gpu.st);
                for (int i=0; i<n*K; ++i) {
                    if (top[i] < 0 || top[i] >= VOCAB || !std::isfinite(value[i])
                        || (i%K && value[i] > value[i-1])) vf::fail("invalid readout");
                    for (int j=i-i%K; j<i; ++j) if (top[i] == top[j]) vf::fail("duplicate readout");
                }
                for (int i=0; i<n; ++i) answer[i] = top[i*K];
            }
            for (int j=0; j<b; ++j) tip[first+j] = -1;
            if (pass && score && b == 1) {
                int n = 1;
                while (n < t && answer[n-1] != EOS && fed[n] == answer[n-1]) ++n;
                if (n == t && answer[t-1] != EOS) tip[first] = answer[t-1];
            }
            if (mtp && score) {
                const auto began = Time::now();
                auto propose = [&](int j) { mtp->propose(first+j, ask[j], reply.draft[j].data(), back.gpu.st); reply.drafts[j] = ask[j]; ++asked; };
                if (!pass) {
                    mtp->first(first, answer[0]);
                    if (ask[0] > 0 && answer[0] != EOS) propose(0);
                } else for (int j=0; j<b; ++j) {                             // the rows the scheduler will keep: a draft counts while all before it were right
                    const int *f = &fed[j*t], *g = &answer[j*t];
                    int n = 1;
                    while (n < t && g[n-1] != EOS && f[n] == g[n-1]) ++n;
                    mtp->took(head.scored()+size_t(j)*t*DIM, first+j, g, n, back.gpu.st);
                    if (ask[j] > 0 && g[n-1] != EOS) propose(j);
                }
                heading += elapsed(began);
            }
            hand->done();
            if (score) { { std::lock_guard<std::mutex> k(m); answers.push_back({job,reply}); } finished.notify_all(); }
        });
        hand->send(input, size_t(b*t)*ROW);
    }

};

// A conversation in host memory. body holds the attention history of ids[0..saved); each mark is the recurrent state after `at` tokens,
// so the conversation can go on from any mark: attention simply forgets what lies behind it.
struct Mark { int at=-1; std::array<char*,2> tail{}; uint64_t digest=0; };
struct Talk {
    std::vector<int> ids;
    int saved=0;
    bool busy=false;
    uint64_t used=0;
    std::array<char*,2> body{};
    char* head=nullptr;                                                     // the draft head's keys and values of the same tokens
    std::vector<Mark> marks;
    vf::PointerDraft copier;                                                // proposes what followed the same words before
    std::vector<int> told;                                                  // the tokens it knows
};

struct Memory {
    static constexpr int MARKS=24, EVERY=16384;
    Model& model;
    bool check;
    std::vector<Talk> talks;
    std::array<char*,2> zero{};
    uint64_t clock=0;
    size_t checked=0;
    Memory(Model& m,int places,bool c): model(m),check(c),talks(places) {
        if (places<=SLOTS) vf::fail("REFUSED: more places than lanes are needed");
        for (int g=0; g<2; ++g) {
            auto& s=card(g).stage;
            const size_t tail=s.tail_bytes(), body=s.body_bytes();
            auto pin=[&](size_t n) { char* p; VCK(cudaHostAlloc(&p,n,cudaHostAllocPortable)); return p; };
            memset(zero[g]=pin(tail),0,tail);
            for (auto& t:talks) {
                t.marks.resize(MARKS);
                t.body[g]=kv_host(body);
                char* p=pin(tail*MARKS);
                for (int i=0; i<MARKS; ++i) t.marks[i].tail[g]=p+i*tail;
            }
            fprintf(stderr,"memory card=%d places=%d body=%zu tail=%zu marks=%d\n",g,places,body,tail,MARKS);
        }
        if (heads()) {
            model.back.gpu.use();
            for (auto& t:talks) t.head=kv_host(heads()->body_bytes());
            fprintf(stderr,"memory draft head places=%d body=%zu\n",places,heads()->body_bytes());
        }
    }
    ~Memory() {
        model.quiet();
        for(int g=0;g<2;g++){ card(g).gpu.use(); card(g).gpu.sync(); }
        for(auto& t:talks){
            for(int g=0;g<2;g++)munmap(t.body[g],card(g).stage.body_bytes());
            if(t.head)munmap(t.head,heads()->body_bytes());
        }
    }
    Card& card(int g) { return g ? model.back : model.front; }
    m5::LongHead* heads() const { return model.mtp.get(); }
    cudaStream_t back() const { return model.back.gpu.st; }
    uint64_t digest(int lane,int stored) { model.quiet(); const uint64_t a=model.front.digest(lane,stored); return a*31+model.back.digest(lane,stored); }

    void mark(Talk& t,int lane,int at,int keep=-1) {
        Mark* to=nullptr;
        for (auto& m:t.marks) if (m.at==at) {
            if (keep>=0) vf::fail("a mark after a pass exists already");
            return;
        }
        for (auto& m:t.marks) if (m.at<0) { to=&m; break; }
        if (!to) {   // give up the mark whose neighbours lie closest together, never one of the newest four
            std::vector<Mark*> v;
            for (auto& m:t.marks) v.push_back(&m);
            std::sort(v.begin(),v.end(),[](Mark* a,Mark* b) { return a->at<b->at; });
            int best=CAPACITY+1;
            for (size_t i=0; i+4<v.size(); ++i) {
                const int gap=v[i+1]->at-(i ? v[i-1]->at : 0);
                if (gap<best) { best=gap; to=v[i]; }
            }
        }
        to->at=at;
        const auto tail=to->tail;
        model.both([=](Card& c,int g) { c.stage.tail(lane,tail[g],true,keep); });
        if (check) to->digest=digest(lane,at);
    }
    // The conversation's state on the lane now covers ids: keep what is new.
    void keep(Talk& t,int lane,int stay=-1) {
        const int n=int(t.ids.size());
        const auto body=t.body;
        const int saved=t.saved;
        auto* h=heads(); const auto st=back(); char* hb=t.head;             // the column before saved may have been written since it was copied
        model.both([=](Card& c,int g) { c.stage.body(lane,saved,n,body[g],true); if (g && h) { h->flush(lane,st); h->body(lane,saved-1,n,hb,true,st); } });
        t.saved=n;
        if (n) mark(t,lane,n,stay);
    }
    void teach(Talk& t,int next) {                                          // the copier knows ids and the token after them
        const size_t n=t.told.size();
        if (!n || n>t.ids.size() || !std::equal(t.told.begin(),t.told.end(),t.ids.begin())) {
            vf::PointerDraft::Config f;
            f.max_depth=f.min_depth=ROWS-1;
            t.copier=vf::PointerDraft(f);
            t.copier.reserve(t.ids.size()+4096);
            t.told.clear();
        }
        for (size_t i=t.told.size(); i<t.ids.size(); ++i) t.copier.append(t.ids[i]);
        t.copier.append(next);
        t.told=t.ids;
        t.told.push_back(next);
    }
    // The attention history so far goes to host memory while the conversation goes on, so others can begin from its marks.
    void save(Talk& t,int lane) {
        const int n=int(t.ids.size()), saved=t.saved;
        const auto body=t.body;
        auto* h=heads(); const auto st=back(); char* hb=t.head;
        if (n>saved) model.both([=](Card& c,int g) { c.stage.body(lane,saved,n,body[g],true); if (g && h) h->body(lane,saved-1,n,hb,true,st); });
        t.saved=n;
    }
    // Longest usable beginning of the prompt: its place, its tokens, its mark.
    std::tuple<int,int,const Mark*> find(const std::vector<int>& ids) const {
        int from=-1, start=0;
        const Mark* at=nullptr;
        for (int i=0; i<int(talks.size()); ++i) {
            auto& t=talks[i];
            const int most=std::min(int(ids.size())-1,t.saved);
            const int same=int(std::mismatch(t.ids.begin(),t.ids.begin()+most,ids.begin()).first-t.ids.begin());
            for (auto& m:t.marks) if (m.at>start && m.at<=same) { from=i; start=m.at; at=&m; }
        }
        return {from,start,at};
    }
    // Puts it on the lane and returns {place, tokens that need not be read}.
    std::pair<int,int> open(const std::vector<int>& ids,int lane) {
        const auto [from,start,at]=find(ids);
        // Go on in the same place if that loses little; else leave it alone and copy, so conversations may share a beginning.
        int to=-1;
        if (from>=0 && !talks[from].busy && int(talks[from].ids.size())-start<=2048) to=from;
        else for (int i=0; i<int(talks.size()); ++i)
            if (!talks[i].busy && (to<0 || (i!=from && (to==from || talks[i].used<talks[to].used)))) to=i;
        if (to<0) vf::fail("no free place");
        const auto body=at ? talks[from].body : zero, tail=at ? at->tail : zero;
        auto* h=heads(); const auto st=back(); char* hb=at ? talks[from].head : nullptr;
        model.both([=,start=start](Card& c,int g) {
            c.stage.body(lane,0,start,body[g],false);   // nothing to copy at 0 tokens
            c.stage.tail(lane,tail[g],false);
            if (g && h) { if (hb) h->body(lane,0,start,hb,false,st); h->open(lane,start); }
        });
        if (at && check) {
            if (digest(lane,start)!=at->digest) vf::fail("CHECK: a restored conversation differs");
            ++checked;
        }
        auto& t=talks[to];
        const uint64_t was=at ? at->digest : 0;
        if (to!=from) {
            t.saved=0;
            for (auto& m:t.marks) m.at=-1;
        } else {
            t.saved=start;
            for (auto& m:t.marks) if (m.at>start) m.at=-1;
        }
        t.ids.assign(ids.begin(),ids.begin()+start);
        const int source=at ? from : -1;
        model.both([=](Card& c,int) { c.begin(lane,source,to); });
        t.busy=true;
        t.used=++clock;
        if (to!=from && start) {   // the copy gets its own body and mark
            keep(t,lane);
            if (check) for (auto& m:t.marks) if (m.at==start && m.digest!=was) vf::fail("CHECK: a copied conversation differs");
        }
        return {to,start};
    }
    void close(int place,int lane,int stay=-1) { auto& t=talks[place]; keep(t,lane,stay); t.busy=false; t.used=++clock; }
};

// Measuring only: --hold MIB leaves that much of card 1 unused; --cycle writes with steps of 1, 2 and 4 rows in turn, the further rows being text from
// elsewhere in the conversation, and reports what each width takes while one conversation is alone.
struct Lane {
    int slot = -1, limit = 0, stored = 0, place = -1, made = 0, next = -1;
    int stay = -1, offered = 0;                                             // tokens of the last pass that stay (-1: none yet); drafts of the pass under way
    vf::DraftWidth width;
    std::array<int,Model::HEAD> head{};                                     // what the draft head proposed for the next pass, and how many
    int headed = 0, source = 0;                                             // source of the drafts of the pass under way: 0 none, 1 copier, 2 head
    Time::time_point since{}, first{};                                      // its prompt arrived, its first token came (for the monitor)
    int guess = -1, missed = 0, resting = 0;                                // the pass begun on a guess behind the one under way (its job, -1: none); wrong guesses in a row; passes without a guess to come
    bool live = false, away = false, dropped = false, finished = false; int owed = 0;   // away: a step of it is under way. owed: steps before the next prompt chunk
    void accept(Pipe& pipe, int token) {
        if (token != EOS) {
            pipe.token(slot, token);
            next = token;
            ++made;
        }
        finished = token == EOS || made == limit;
        if (finished) pipe.end(slot, token == EOS);
    }
};

struct Scheduler {
    static constexpr int DEPTH = 3;
    Model& model;
    Pipe& pipe;
    Memory& memory;
    std::array<Lane,SLOTS> lanes{};
    std::deque<Request> waiting;
    struct Job { int id, first, b; bool prompt; int t = 1; Rows fed{}; bool guess = false; };
    bool drafting = true, cycling = false;
    std::map<int,std::vector<double>> took;                                 // --cycle: milliseconds by rows
    Time::time_point left;
    std::array<int,2> split{};                                              // lanes 0-3, 4-7: the pairs (bits) still to be sent in this round
    size_t wide=0;                                                          // steps of four lanes
    std::array<size_t,ROWS+1> gave{};                                       // passes by the tokens they gave
    std::deque<Job> away;                                                   // steps whose tokens are not back, oldest first
    int jobs = 0, turn = 0;
    struct Read {                                                           // a prompt on its lane, until its first token is back
        Request r;
        int lane, place, pos, begun, marked;
        Time::time_point since;
        bool all = false, dropped = false;                                  // all: every chunk is given out
        std::set<int> stops;                                                // others wait for the state after so many tokens
    };
    std::deque<Read> reads;                                                 // in order of arrival
    int picks = 0;
    size_t shared = 0;
    static inline bool fours = true;                                        // --pairs: never more than two lanes in a step
    // The head goes first while the copier's source agrees with the last tokens in fewer than HEAD_BELOW places; from COPY_SURE on the head is not asked at all.
    static constexpr int HEAD_BELOW = 4, COPY_SURE = 10;
    // --guess N: while one conversation is written alone and the copier's source agrees with the last N tokens, card 0 begins the next pass on the copier's
    // further tokens while card 1 still has this one (the base engine's pass ahead, RESULTS.md candidate 15). 0: never.
    static inline int guess_from = 0;
    int marked = -1;                                                        // the lane whose state before a guess card 0 keeps: one at a time
    size_t went = 0, hit = 0;                                               // passes begun on a guess, and those that stood
    static inline int head_lanes = SLOTS;                                    // --head-lanes N: the head is asked only while at most N conversations are written
    struct Source { size_t passes=0, tokens=0; } by[3];
    static inline int turns_each = 16;                                                    // --write-turns N: steps every writer gets between two prompt chunks. More: writers are faster beside a reader and done sooner; the reader keeps at least one chunk in N steps
    static inline int with_others = std::min(STEP,2048);                                  // --short-chunks: a short prompt goes in pieces of SHARED tokens while others are written
    size_t submissions=0, accepted=0, rejected=0, cancelled=0, stale=0, emitted=0, prompts=0, chunks=0, passes=0, rows=0;
    Scheduler(Model& m,Pipe& p,Memory& k): model(m),pipe(p),memory(k) {}
    int live() const { int n=0; for (auto& x:lanes) n+=x.live; return n; }
    size_t learnt=0;                                                        // prompt tokens really read
    Time::time_point born=Time::now(), told{};
    void tell(bool now=true) {                                              // the counts for serve/tally.py: MUSE_LIVE.count, replaced at most once a second and after each turn
        static const char* f=getenv("MUSE_LIVE");
        if (!f || (!now && elapsed(told)<1)) return;
        told=Time::now();
        const std::string to=std::string(f)+".count", tmp=to+".new";
        if (FILE* o=fopen(tmp.c_str(),"w")) {
            const double t=std::chrono::duration<double>(told.time_since_epoch()).count();
            fprintf(o,"{\"t\":%.3f,\"up\":%.3f,\"read\":%zu,\"wrote\":%zu}\n",t,elapsed(born),learnt,emitted);
            if (!fclose(o)) rename(tmp.c_str(),to.c_str());
        }
    }
    // For monitor/voltamon: MUSE_LIVE itself, in the layout the Muse engine writes (models/muse/engine.cu), at most ten times a second. Only with MUSE_LIVE set.
    size_t offered_all=0, hit_all=0, turns=0; int last_rows=0;
    std::deque<std::array<long,4>> seen;                                    // the last passes: number, slot, drafts offered, drafts kept
    std::deque<std::pair<long,std::string>> events; long event=0;
    Time::time_point shown{};
    void note(const char* fmt, ...) {
        char b[200]; va_list a; va_start(a,fmt); vsnprintf(b,sizeof b,fmt,a); va_end(a);
        events.push_back({++event,b}); if (events.size()>30) events.pop_front();
    }
    void show(bool now=false) {
        static const char* f=getenv("MUSE_LIVE");
        if (!f || (!now && elapsed(shown)<0.1)) return;
        shown=Time::now();
        const std::string tmp=std::string(f)+".new";
        FILE* o=fopen(tmp.c_str(),"w"); if (!o) return;
        const double t=std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        size_t reading=0; for (auto& r:reads) reading+=r.pos-r.begun;
        fprintf(o,"{\"v\":1,\"t\":%.3f,\"up\":%.1f,\"read\":%zu,\"wrote\":%zu,\"rounds\":%zu,\"offered\":%zu,\"hit\":%zu,\"turns\":%zu,\"draft_ms\":0,\"check_ms\":0,\"rows\":%d,\"writers\":%d,\"cap\":%d,\"sess\":[",
                t,elapsed(born),learnt+reading,emitted,passes,offered_all,hit_all,turns,last_rows,live(),CAPACITY);
        for (int i=0;i<SLOTS;++i) fprintf(o,"%s%d",i?",":"",lanes[i].place>=0 ? lanes[i].stored : 0);
        fputs("],\"live\":[",o); bool one=false;
        for (auto& r:waiting) { fprintf(o,"%s{\"slot\":%d,\"sess\":-1,\"state\":\"wait\",\"prompt\":%zu,\"i\":0,\"from\":0,\"made\":0,\"max\":%d,\"rounds\":0,\"temp\":0,\"age\":0,\"wrote_s\":0}",one?",":"",r.slot,r.ids.size(),r.limit); one=true; }
        for (auto& r:reads) if (!r.all || !lanes[r.lane].live) { fprintf(o,"%s{\"slot\":%d,\"sess\":%d,\"state\":\"read\",\"prompt\":%zu,\"i\":%d,\"from\":%d,\"made\":0,\"max\":%d,\"rounds\":0,\"temp\":0,\"age\":%.2f,\"wrote_s\":0}",one?",":"",r.r.slot,r.lane,r.r.ids.size(),r.pos,r.begun,r.r.limit,elapsed(r.since)); one=true; }
        for (int i=0;i<SLOTS;++i) { auto& x=lanes[i]; if (!x.live) continue;
            fprintf(o,"%s{\"slot\":%d,\"sess\":%d,\"state\":\"write\",\"prompt\":%d,\"i\":%d,\"from\":0,\"made\":%d,\"max\":%d,\"rounds\":0,\"temp\":0,\"age\":%.2f,\"wrote_s\":%.2f}",one?",":"",x.slot,i,x.stored-x.made+1,x.stored-x.made+1,x.made,x.limit,elapsed(x.since),elapsed(x.first)); one=true; }
        fputs("],\"rd\":[",o); one=false; for (auto& r:seen) { fprintf(o,"%s[%ld,%ld,%ld,%ld]",one?",":"",r[0],r[1],r[2],r[3]); one=true; }
        fputs("],\"ev\":[",o); one=false; for (auto& e:events) { fprintf(o,"%s[%ld,\"%s\"]",one?",":"",e.first,e.second.c_str()); one=true; }
        fputs("]}\n",o);
        if (!fclose(o)) rename(tmp.c_str(),f);
    }
    bool empty() const { return waiting.empty() && reads.empty() && away.empty() && !live(); }

    void submit(std::vector<Request>& batch) {
        for (const auto& r:batch) {
            for (const auto& x:lanes) if (x.live && !x.dropped && r.slot==x.slot) vf::fail("REFUSED occupied slot");
            for (const auto& x:waiting) if (r.slot==x.slot) vf::fail("REFUSED occupied slot");
            for (const auto& x:reads) if (!x.dropped && r.slot==x.r.slot) vf::fail("REFUSED occupied slot");
        }
        ++submissions;
        for (auto& r:batch) {
            if (r.error) { pipe.reject(r.slot,r.error); ++rejected; }
            else if (model.transfers >= (uint64_t{1}<<31)) { pipe.reject(r.slot,"restart_required"); ++rejected; }
            else { waiting.push_back(std::move(r)); ++accepted; }
        }
    }

    void close(int i) { memory.close(lanes[i].place,i,lanes[i].stay); lanes[i]=Lane{}; }

    void cancel(int slot) {
        for (auto it=waiting.begin(); it!=waiting.end(); ++it) if (it->slot==slot) {
            waiting.erase(it);
            pipe.cancelled(slot);
            ++cancelled;
            return;
        }
        for (auto it=reads.begin(); it!=reads.end(); ++it) if (!it->dropped && it->r.slot==slot) {
            if (it->all) it->dropped=true;
            else { memory.close(it->place,it->lane); lanes[it->lane]=Lane{}; reads.erase(it); }
            pipe.cancelled(slot);
            ++cancelled;
            return;
        }
        for (int i=0; i<SLOTS; ++i) if (lanes[i].live && !lanes[i].dropped && lanes[i].slot==slot) {
            pipe.cancelled(slot);
            ++cancelled;
            if (lanes[i].away) lanes[i].dropped=true;
            else close(i);
            return;
        }
        ++stale; // a natural end can race a client disconnect
    }

    static int common(const std::vector<int>& a,const std::vector<int>& b) {
        return int(std::mismatch(a.begin(),a.begin()+std::min(a.size(),b.size()),b.begin()).first-a.begin());
    }
    // Every waiting prompt gets a free lane, unless a prompt under way is about to read the same beginning: then it waits and goes on from there.
    void admit() {
        for (auto it=waiting.begin(); it!=waiting.end();) {
            int lane=-1;
            for (int i=0; i<SLOTS && lane<0; ++i)
                if (!lanes[i].live && std::none_of(reads.begin(),reads.end(),[&](const Read& x) { return x.lane==i; })) lane=i;
            if (lane<0) return;
            const int most=int(it->ids.size())-1;
            bool wait=false;
            int known=std::get<1>(memory.find(it->ids));
            for (auto& x:reads) {
                if (x.all) continue;                                        // saved with its last chunk
                const int same=std::min(most,common(it->ids,x.r.ids));
                if (same<known+1024) continue;
                if (same>x.pos) { x.stops.insert(same); wait=true; }
                else { memory.save(memory.talks[x.place],x.lane); known=std::get<1>(memory.find(it->ids)); }
            }
            if (wait) { ++it; continue; }
            Read x{std::move(*it),lane,-1,0,0,0,Time::now()};
            it=waiting.erase(it);
            // Drain the card-1 work queue before touching mappings. The
            // checkpoint restore itself needs a mapped destination.
            int budget=vfkv::grant(int(x.r.ids.size())+x.r.limit,CAPACITY);
            model.resize_lane(lane,budget+Model::HEAD+1);
            std::tie(x.place,x.pos)=memory.open(x.r.ids,lane);
            x.begun=x.marked=x.pos;
            shared+=x.pos;
            lanes[lane].slot=x.r.slot;
            reads.push_back(std::move(x));
        }
    }

    // One chunk of one prompt: the one with the least left, every third time the oldest. Card 0 goes on with the next prompt while card 1 still has the last one.
    bool read_chunk() {
        if (!waiting.empty()) admit();
        for (auto& x:lanes) if (x.live && x.owed) return false;
        Read* x=nullptr;
        const bool oldest=picks%3==2;
        for (auto& y:reads) if (!y.all && (!x || (!oldest && y.r.ids.size()-y.pos<x->r.ids.size()-x->pos))) x=&y;
        if (!x) return false;
        ++picks;
        auto& talk=memory.talks[x->place];
        const int n=int(x->r.ids.size()), lane=x->lane;
        int t=std::min(n-x->pos,live() ? n-x->begun<=4096 ? with_others : std::min(STEP,2048) : STEP);
        while (!x->stops.empty() && *x->stops.begin()<=x->pos) x->stops.erase(x->stops.begin());
        if (!x->stops.empty()) t=std::min(t,*x->stops.begin()-x->pos);
        const bool last=x->pos+t==n;
        talk.ids.insert(talk.ids.end(),x->r.ids.begin()+x->pos,x->r.ids.begin()+x->pos+t);
        if (last) away.push_back({jobs,lane,1,true});
        std::vector<int> after;
        if (model.mtp) after.assign(x->r.ids.begin()+x->pos+1,x->r.ids.begin()+x->pos+t+(last ? 0 : 1));
        const int want=model.mtp && drafting && last && live()<head_lanes ? std::min({Model::HEAD,x->r.limit-2,CAPACITY-n-2}) : 0;
        model.step(jobs++,lane,1,t,Tokens{x->pos},x->r.ids.data()+x->pos,last,false,{},std::move(after),Tokens{std::max(want,0)});
        x->pos+=t;
        prompts+=t;
        ++chunks;
        const bool stop=x->stops.count(x->pos);
        if (last || stop || x->pos-x->marked>=Memory::EVERY) { memory.mark(talk,lane,x->pos); x->marked=x->pos; }
        if (last || stop) memory.save(talk,lane);
        for (auto& y:lanes) if (y.live) y.owed=turns_each;
        if (last) {
            lanes[lane]=Lane{};
            lanes[lane].slot=x->r.slot;
            lanes[lane].limit=x->r.limit;
            lanes[lane].stored=n;
            lanes[lane].place=x->place;
            x->all=true;
            std::array<int,SLOTS> now;
            for (int i=0; i<SLOTS; ++i) now[i]=lanes[i].live ? lanes[i].place : -1;
            for (auto& y:reads) if (y.all) now[y.lane]=y.place;
            model.choose(lane,x->place,now);
        }
        return true;
    }

    // Up to two live lanes take turns, one on each card. With more, neighbours (0,1), (2,3).. step together: a lane waits for its partner.
    // With more than four, lanes 0-3 and 4-7 step as fours, one on each card, unless copied text gives two pairs with long drafts more tokens.
    bool decode() {
        const bool pairs=live()>2;
        for (int k=0; k<SLOTS; ++k) {
            int i=(turn+k)%SLOTS, b=1;
            bool lone=false;                                                // four lanes and at most one draft among them: not worth four more rows
            auto ready=[&](int j) { return j<SLOTS && lanes[j].live && !lanes[j].away; };
            if (!ready(i)) continue;
            if (const int j=i^1; pairs && j<SLOTS && lanes[j].live) {
                if (!ready(j)) continue;
                i=std::min(i,j);
                b=2;
            }
            std::array<std::array<int,ROWS>,4> d{};
            if (fours && SLOTS>=4 && live()>4) {
                const int f=i&~3;
                int up=0, home=0, more=0, some=0;
                for (int j=f; j<f+4 && j<SLOTS; ++j) { up+=lanes[j].live; home+=ready(j); }
                if (up==4) {
                    if (home<4) {
                        if (!(split[f/4]>>(i-f)/2&1)) continue;            // the four leave together, or as two pairs right after each other
                    } else {
                        for (int j=0; j<4 && drafting; ++j) {
                            auto& x=lanes[f+j];
                            const int most=std::min({ROWS/2-1,CAPACITY-x.stored-1,x.limit-x.made-1});
                            const int o=most>0 ? memory.talks[x.place].copier.propose(d[j].data(),x.width.drafts(most)) : 0;
                            more+=std::max(0,o-1);
                            some+=o>0;
                        }
                        split[f/4]=more>=4 ? 3 : 0;
                        if (!split[f/4]) { i=f; b=4; lone=some<2; }
                    }
                    if (b==2) split[f/4]&=~(1<<(i-f)/2);
                }
            }
            Tokens at{},keep{},ask{};
            int w=0;
            for (int j=0; j<b; ++j) {
                auto& x=lanes[i+j];
                auto& copier=memory.talks[x.place].copier;
                const int most=!drafting ? 0 : std::min({ROWS/b-1,CAPACITY-x.stored-1,x.limit-x.made-1});
                x.offered=most>0 ? copier.propose(d[j].data(),lone ? 0 : x.width.drafts(most)) : 0;   // 0 also clears what was asked for above
                x.source=x.offered>0;
                int agree=x.offered ? copier.match() : 0;
                if (x.headed>0 && most>0 && !lone && x.width.drafts(most)>0 && agree<HEAD_BELOW) {
                    copier.propose(d[j].data(),0);
                    x.offered=std::min({x.headed,most,x.width.drafts(most)});
                    std::copy(x.head.begin(),x.head.begin()+x.offered,d[j].begin());
                    x.source=2;
                    agree=0;
                }
                x.headed=0;
                if (model.mtp && drafting && live()<=head_lanes && agree<COPY_SURE)
                    ask[j]=std::max(0,std::min({Model::HEAD,x.width.drafts(Model::HEAD),CAPACITY-x.stored-ROWS-2,x.limit-x.made-ROWS-1}));
                w=std::max(w,x.offered);
            }
            for (int j=0; j<b; ++j) w=std::min(w,CAPACITY-lanes[i+j].stored-1);
            if (cycling && b==1) w=std::min((1<<(passes%3))-1,CAPACITY-lanes[i].stored-1);
            Job job{jobs,i,b,false,1+w,{}};
            for (int j=0; j<b; ++j) {                                       // places beyond a lane's own proposal hold token 0
                auto& x=lanes[i+j];
                x.offered=std::min(x.offered,w);
                at[j]=x.stored;
                keep[j]=std::max(x.stay,0);
                job.fed[j*job.t]=x.next;
                for (int k=0; k<x.offered; ++k) job.fed[j*job.t+1+k]=d[j][k];
                x.away=true;
                if (x.owed) --x.owed;
            }
            if (cycling && b==1) {
                const auto& t=memory.talks[lanes[i].place].ids;
                for (int k=1; k<job.t; ++k) job.fed[k]=t[(passes*7919+k)%t.size()];
                left=Time::now();
            }
            turn=(i+b)%SLOTS;
            away.push_back(job);
            model.step(jobs++,i,b,job.t,at,job.fed.data(),true,true,keep,{},ask);
            ++passes;
            wide+=b==4;
            rows+=b*job.t;
            if (b==1) ahead(i,job.t);
            return true;
        }
        return false;
    }

    // Lane i has a pass of t rows under way whose drafts are the copier's pending offer. If the copier is sure, card 0 begins the pass behind it now:
    // on the token the source has after those drafts, and the source's tokens after that. Card 0's state is marked first, so a wrong guess can be taken back.
    void ahead(int i,int t) {
        auto& x=lanes[i];
        if (!guess_from || marked>=0 || live()!=1 || !reads.empty() || !waiting.empty() || x.dropped || x.source!=1 || t<2 || x.offered!=t-1 || int(away.size())>=DEPTH) return;
        auto& copier=memory.talks[x.place].copier;
        if (copier.match()<guess_from) return;
        if (x.resting>0) { --x.resting; return; }
        const int p=x.stored+t;                                             // where the guess begins if all of the pass under way stays
        int m=std::min({ROWS,CAPACITY-1-p,x.limit-x.made-t});               // the pass under way cannot reach the limit
        Job g{jobs,i,1,false,0,{},true};
        for (; m>=2; --m) if (copier.beyond(g.fed.data(),m)) break;
        if (m<2) return;
        g.t=m;
        Tokens at{},keep{};
        at[0]=p; keep[0]=t;
        model.front.stage.mark(i);
        away.push_back(g);
        x.guess=g.id; marked=i;
        model.step(jobs++,i,1,m,at,g.fed.data(),true,true,keep,{},{},g.fed[0]);
        ++passes; ++went;
        rows+=m;
    }

    void take(int id,const Model::Answer& reply) {
        const Rows& tok=reply.tok;
        if (away.empty() || away.front().id!=id) vf::fail("answers out of order");
        const Job j=away.front();
        away.pop_front();
        if (j.prompt) {
            auto& x=lanes[j.first];
            const auto r=std::find_if(reads.begin(),reads.end(),[&](const Read& y) { return y.lane==j.first; });
            if (r==reads.end() || !r->all) vf::fail("a first token without its prompt");
            fprintf(stderr,"turn slot=%d place=%d prompt=%d reused=%d read=%d first_token_s=%.4f\n",x.slot,x.place,x.stored,r->begun,x.stored-r->begun,elapsed(r->since));
            learnt+=x.stored-r->begun; ++turns;
            x.since=r->since; x.first=Time::now();
            note("slot %d: read %d of %d tokens, first token after %.1f s",x.slot,x.stored-r->begun,x.stored,elapsed(r->since));
            const bool dropped=r->dropped;
            reads.erase(r);
            if (dropped) { close(j.first); return; }
            x.accept(pipe,tok[0]);
            emitted+=x.made;
            if (x.finished) close(j.first);
            else {
                x.live=true;
                x.headed=reply.drafts[0]; x.head=reply.draft[0];
                if (drafting) memory.teach(memory.talks[x.place],x.next);
#ifdef LONG_PROFILE
                static bool begun=false;                                    // PROFILE_WRITING=N: record once N lanes are written
                if (const char* n=getenv("PROFILE_WRITING"); n && !begun && live()>=atoi(n)) { begun=true; model.still(); prof::begin(); }
#endif
            }
            return;
        }
        if (reply.voided) {                                                 // a wrong guess: card 1 never ran it, card 0 goes back to before it
            auto& x=lanes[j.first];
            if (!j.guess || x.guess!=j.id || marked!=j.first) vf::fail("a pass was dropped that was no guess");
            model.front.stage.back(j.first);
            x.guess=-1; marked=-1; x.away=false;
            if (++x.missed>=6) { x.missed=5; x.resting=2; }                 // the base engine's rule: after 6 wrong in a row, 2 passes without a guess
            if (x.finished) close(j.first);
            else if (x.dropped) { memory.talks[x.place].told.assign(1,-1); close(j.first); }
            return;
        }
        if (cycling && j.b==1 && live()==1 && reads.empty() && waiting.empty()) took[j.t].push_back(elapsed(left)*1e3);
        for (int i=0; i<j.b; ++i) {
            auto& x=lanes[j.first+i];
            const bool hold=x.guess>=0 && x.guess!=j.id;                    // a guess behind this pass is under way: the lane is not free, and not closed, before its answer
            if (x.guess==j.id) x.guess=-1;
            x.away=hold;
            const bool mute=hold && x.dropped;                              // cancelled, but card 1 decides about the guess by the tokens alone: the text goes on, unheard
            auto& talk=memory.talks[x.place];
            const int *fed=&j.fed[i*j.t], *got=&tok[i*j.t];
            int n=0;                                                        // the token after row k is right when all drafts up to row k were
            do {
                talk.ids.push_back(fed[n]);
                if (mute) { x.next=got[n]; ++x.made; }
                else if (!x.dropped) { x.accept(pipe,got[n]); emitted+=got[n]!=EOS; }
                ++n;
            } while (n<j.t && fed[n]==got[n-1] && (mute ? got[n-1]!=EOS : !x.dropped && !x.finished));
            x.stay=n; offered_all+=j.t-1; hit_all+=n-1; last_rows=j.b*j.t;
            seen.push_back({long(passes),long(x.slot),long(j.t-1),long(n-1)}); if (seen.size()>64) seen.pop_front();
            if (x.finished) note("slot %d: wrote %d tokens in %.1f s",x.slot,x.made,elapsed(x.first));
            x.stored+=n;
            ++gave[n];
            ++by[x.source].passes; by[x.source].tokens+=n;
            x.headed=reply.drafts[i]; x.head=reply.draft[i];
            if (x.dropped && !hold) { talk.told.assign(1,-1); close(j.first+i); continue; }
            if (drafting && x.source==2) talk.copier.came(got,n);            // the copier offered nothing for this pass, or was passed over
            if (drafting) {
                const int k=std::min(n-1,x.offered);
                if (x.source!=2) talk.copier.commit(k,got[k]);
                for (int m=k+1; m<n && x.source!=2; ++m) talk.copier.commit(0,got[m]);
                talk.told.insert(talk.told.end(),got,got+n);
                x.width.gave(j.t,n);
            }
            if (x.finished && !hold) close(j.first+i);
            if (!hold) continue;
            const auto g=std::find_if(away.begin(),away.end(),[&](const Job& y) { return y.id==x.guess; });
            if (g==away.end() || !g->guess) vf::fail("a guess is lost");
            if (n==j.t && got[n-1]!=EOS && got[n-1]==g->fed[0]) {           // card 1's rule (Model::tip): the guess stands and is this lane's pass under way
                if (x.finished) vf::fail("a guess behind the last pass");
                ++hit; x.missed=0; marked=-1;
                Rows d{};
                const int w=g->t-1;
                if (drafting && talk.copier.propose(d.data(),w)==w && std::equal(d.begin(),d.begin()+w,g->fed.begin()+1)) { x.offered=w; x.source=1; }
                else { if (drafting) talk.copier.propose(d.data(),0); x.offered=w; x.source=2; }   // the copier would offer something else now: its tokens come from elsewhere
                x.headed=0;
                if (!x.dropped) ahead(j.first+i,g->t);
            }
        }
    }

    void run() {
        int id;
        Model::Answer tok;
        while (pipe.receive(*this)) {
            while (model.answer(id,tok,false)) take(id,tok);
            const bool gave=int(away.size())<DEPTH && (read_chunk() || decode());
            if (!gave && !away.empty() && model.answer(id,tok,true)) take(id,tok);
            // close() enqueues a host snapshot. Do not unmap while that
            // copy or a dropped, in-flight speculative pass can still run.
            for(int i=0;i<SLOTS;i++)if(m5::kv_cards[0].size(i) && !lanes[i].live &&
                    std::none_of(reads.begin(),reads.end(),[&](const Read& x){return x.lane==i;})){
                model.resize_lane(i,0);
            }
            tell(empty()); show(empty());                                   // empty: the next receive sleeps until somebody asks
            if (model.transfers>=(uint64_t{1}<<31) && empty()) break;
        }
        model.quiet();
        for (auto* card : {&model.front,&model.back}) {
            card->gpu.use();
            card->gpu.sync();
            if (card->stage.clock.on || card->stage.clock.spans || card->weights->faults)
                vf::fail("unexpected stamps or ring fault");
        }
        if (!empty() || model.transfers!=chunks+passes) vf::fail("incomplete drain");
        tell(); show(true);
        fprintf(stderr,"serve68 closed submissions=%zu accepted=%zu rejected=%zu cancelled=%zu stale=%zu emitted=%zu prompts=%zu chunks=%zu passes=%zu fours=%zu rows=%zu reused=%zu free0=%zu free1=%zu\n",
                submissions,accepted,rejected,cancelled,stale,emitted,prompts,chunks,passes,wide,rows,shared,model.front.gpu.free_bytes(),model.back.gpu.free_bytes());
    }
};
} // namespace

int main(int argc, char** argv) {
    Pipe pipe;
    bool check=false, still=false, plain=false, cycle=false, good=argc>=8;
    for (int i=8; i<argc; ++i) {
        if (!strcmp(argv[i],"--check")) check=true;
        else if (!strcmp(argv[i],"--no-swap")) still=true;
        else if (!strcmp(argv[i],"--no-draft")) plain=true;
        else if (!strcmp(argv[i],"--ahead")) m5::look_ahead=true;
        else if (!strcmp(argv[i],"--pairs")) Scheduler::fours=false;
        else if (!strcmp(argv[i],"--short-chunks")) Scheduler::with_others=SHARED;
        else if (!strcmp(argv[i],"--write-turns") && i+1<argc && atoi(argv[i+1])>0) Scheduler::turns_each=atoi(argv[++i]);
        else if (!strcmp(argv[i],"--head") && i+2<argc) { Model::head_dir=argv[i+1]; Model::head_experts=argv[i+2]; i+=2; }   // prepared weights (head_prepare.py), the head's experts.bin
        else if (!strcmp(argv[i],"--head-lanes") && i+1<argc && atoi(argv[i+1])>0) Scheduler::head_lanes=atoi(argv[++i]);
        else if (!strcmp(argv[i],"--guess") && i+1<argc && atoi(argv[i+1])>0) { Scheduler::guess_from=atoi(argv[++i]); Card::marks=true; }
        else if (!strcmp(argv[i],"--cross")) Card::cross=true;                // needs lists of its own: hot_cross_cut38.json
        else if (!strcmp(argv[i],"--cycle")) cycle=plain=true;
        else if (!strcmp(argv[i],"--hold") && i+1<argc && atoi(argv[i+1])>0) Card::hold=size_t(atoi(argv[++i]))<<20;
        else good=false;
    }
    if (!good || strcmp(argv[1], "--serve"))
        vf::fail("usage: serve68 --serve MODEL_DIR VFT_DIR CODEBOOKS PRIORITY0 PRIORITY1 PLACES [--check] [--no-swap] [--no-draft] [--short-chunks] [--pairs] [--ahead] [--cross] [--cycle] [--hold MIB] [--head WEIGHTS EXPERTS] [--head-lanes N] [--write-turns N] [--guess N]");
    for (char** env = environ; *env; ++env)
        if (!strncmp(*env, "VF_", 3) || !strncmp(*env, "EXPERIMENT=", 11))
            vf::fail("REFUSED environment switches");
    const char* eager = getenv("CUDA_MODULE_LOADING");
    if (!eager || strcmp(eager,"EAGER") || !vf_row_groups()) vf::fail("REFUSED module settings");
    auto start = Time::now();
    vfkv::Pool cards[2];
    m5::kv_cards=cards;
    Model model(argv);
    fprintf(stderr, "serve68 ready load_s=%.6f slots=%d capacity=%d cut=%d chunk=%d ring=%d eos=%d clocks=off\n",
            elapsed(start), SLOTS, CAPACITY, CUT, CHUNK, RING, EOS);
    Memory memory(model,atoi(argv[7]),check);
    fprintf(stderr,"memory ready total_s=%.6f\n",elapsed(start));
    if (!still) {
        m5::tap_open(SLOTS,CHUNK);
        model.front.follow(atoi(argv[7]),check);
        model.back.follow(atoi(argv[7]),check);
    }
    pipe.ready();
    Scheduler run(model,pipe,memory);
    run.drafting=!plain;
    run.cycling=cycle;
#ifdef LONG_PROFILE
    const bool writing = getenv("PROFILE_WRITING");                          // set: only from the first token on
    if (!writing) prof::begin();
#endif
    run.run();
#ifdef LONG_PROFILE
    if (const char* to = getenv("PROFILE_TO")) prof::end(to);
#endif
    fprintf(stderr,"passes that gave 1, 2, ... tokens a lane:");
    for (int i=1; i<=ROWS; ++i) fprintf(stderr," %zu",run.gave[i]);
    fprintf(stderr,"\n");
    { const char* name[3]={"without drafts","with the copier's","with the head's"};
      for (int i=0; i<3; ++i) fprintf(stderr,"passes %s: %zu gave %zu tokens, %.2f a pass\n",name[i],run.by[i].passes,run.by[i].tokens,run.by[i].passes ? double(run.by[i].tokens)/run.by[i].passes : 0.0);
      if (model.mtp) fprintf(stderr,"draft head: asked %zu times, %.3f s of card 1's thread, %.2f ms each\n",model.asked,model.heading,model.asked ? model.heading*1e3/model.asked : 0.0); }
    if (Scheduler::guess_from) fprintf(stderr,"passes begun on a guess: %zu, of them used %zu, dropped %zu\n",run.went,run.hit,run.went-run.hit);
    for (auto& [t,v]:run.took) {
        std::sort(v.begin(),v.end());
        fprintf(stderr,"STEP of %d rows: %zu, median %.2f ms, quarter %.2f, three quarters %.2f\n",t,v.size(),v[v.size()/2],v[v.size()/4],v[v.size()*3/4]);
    }
    for (auto* c:{&model.front,&model.back})
        fprintf(stderr,"experts card=%d cold requests=%zu copies=%zu early=%zu copied_mib=%.0f traded=%zu trading_s=%.3f longest_s=%.3f\n",
                c->gpu.id,c->weights->requests,c->weights->copies,c->weights->early,c->weights->copied/1048576.0,c->traded,c->trading,c->longest);
    if (check) fprintf(stderr,"CHECK %zu restored conversations equal\n",memory.checked);
    return 0;
}
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
