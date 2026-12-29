#pragma once
// Bounded admission and flushed replies for serve/backend_pipe.py.
// Only a complete submission can touch either card.
#include <array>
#include <cerrno>
#include <poll.h>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>
#include <unistd.h>

namespace pipe68 {
#ifndef LONG_LANES
#define LONG_LANES 3
#endif
#ifndef LONG_TOKENS
#define LONG_TOKENS 262144
#endif
constexpr int SLOTS = LONG_LANES, CAPACITY = LONG_TOKENS, EOS = 2;
constexpr size_t MAX_LINE = 7 * CAPACITY + 64; // canonical IDs use <= 6 digits

struct Request {
    int slot = -1, limit = 0;
    std::vector<int> ids;
    const char* error = nullptr;
};

class Fields {
    std::string_view rest;
public:
    explicit Fields(std::string_view line): rest(line) {}
    bool empty() const { return rest.empty(); }
    // An extra space, sign, embedded NUL, decimal suffix or overflow is invalid.
    bool take(int& value, int maximum) {
        size_t i = rest.find(' ');
        auto word = rest.substr(0, i);
        if (word.empty() || (word.size() > 1 && word.front() == '0')) return false;
        int x = 0;
        for (char c : word) {
            if (c < '0' || c > '9') return false;
            x = x * 10 + (c - '0'); // all maxima below 1 million
            if (x > maximum) return false;
        }
        if (i != rest.npos && i + 1 == rest.size()) return false;
        rest.remove_prefix(i == rest.npos ? word.size() : i + 1);
        value = x;
        return true;
    }
};

inline Request parse(std::string_view line) {
    Request r;
    Fields f(line);
    if (!f.take(r.slot, SLOTS-1)) vf::fail("REFUSED slot identity");
    int n = 0;
    if (!f.take(n, CAPACITY) || n < 2) r.error = "prompt_length";
    else {
        r.ids.resize(n);
        for (int& id : r.ids) {
            if (f.empty()) { r.error = "prompt_ids"; break; }
            if (!f.take(id, m5::cfg::VOCAB-1)) { r.error = "token_id"; break; }
        }
        if (!r.error) {
            if (!f.take(r.limit, CAPACITY) || !r.limit) r.error = "max_tokens";
            else if (!f.empty()) r.error = "trailing_field";
            else if (n + r.limit > CAPACITY) r.error = "capacity";
        }
    }
    return r;
}

class Pipe {
    FILE* wire;
    template<class... A> void line(const char* fmt, A... args) {
        if (fprintf(wire, fmt, args...) < 0 || fflush(wire)) vf::fail("reply write failed");
    }
public:
    Pipe() {
        // Also redirect any printf in an operation or a destructor.
        int fd = dup(STDOUT_FILENO);
        if (fd < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0
            || !(wire = fdopen(fd, "w"))) vf::fail("pipe setup failed");
        setvbuf(stdout, nullptr, _IOLBF, 0);
    }
    Pipe(const Pipe&) = delete;
    ~Pipe() { fclose(wire); }
    void ready() {
        if (fputs("caps cancel join reject\n",wire)<0 || fflush(wire)) vf::fail("reply write failed");
    }
    void token(int slot, int id) { line("%d %d\n", slot, id); }
    void end(int slot, bool eos) { line("%d end %s\n", slot, eos ? "stop" : "length"); }
    void cancelled(int slot) { line("%d end cancel\n",slot); }
    void reject(int slot,const char* why) { line("reject %d %s\n",slot,why); }

private:
    bool eof = false;
    std::string row;
    std::array<bool, SLOTS> seen{};
    std::vector<Request> pending;

    template<class Scheduler> void finish_line(Scheduler& s) {
        if (row.empty()) {
            if (!pending.empty()) {
                s.submit(pending);
                pending.clear();
                seen.fill(false);
            }
            return;
        }
        if (row.size()==8 && row.compare(1,7," cancel")==0) {
            int slot = row[0]-'0';
            if (slot<0 || slot>=SLOTS || !pending.empty()) vf::fail("REFUSED cancel framing");
            s.cancel(slot);
        } else {
            auto r=parse(row);
            if (seen[r.slot]) vf::fail("REFUSED duplicate slot");
            seen[r.slot]=true;
            pending.push_back(std::move(r));
        }
        row.clear();
    }
public:
    // At most 1 MiB per scheduler turn. Never wait for the rest of a line
    // or submission when a live conversation can progress.
    template<class Scheduler> bool receive(Scheduler& s) {
        char data[16384];
        for (int reads=0; !eof && reads<64; ++reads) {
            pollfd fd{STDIN_FILENO, POLLIN, 0};
            int ok;
            do { ok = poll(&fd,1,s.empty() ? -1 : 0); } while (ok<0 && errno==EINTR);
            if (!ok) break;
            if (ok<0 || (fd.revents & (POLLERR|POLLNVAL))) vf::fail("input poll failed");
            ssize_t n;
            do { n=::read(STDIN_FILENO,data,sizeof(data)); } while (n<0 && errno==EINTR);
            if (n<0) vf::fail("input read failed");
            if (n==0) {
                if (!row.empty() || !pending.empty()) vf::fail("REFUSED incomplete batch");
                eof=true;
                break;
            }
            for (ssize_t i=0; i<n; ++i) {
                if (data[i]=='\n') finish_line(s);
                else {
                    if (row.size()>=MAX_LINE) vf::fail("REFUSED oversized line");
                    row+=data[i];
                }
            }
        }
        return !eof || !s.empty();
    }
};
} // namespace pipe68
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
