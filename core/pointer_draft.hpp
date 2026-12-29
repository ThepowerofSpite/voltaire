#pragma once
// Per-conversation pointer-keeping prompt-lookup proposer.
// Model-free, CPU-only header in the style of archive/.../native/suffix.hpp.
// State per conversation: committed ids + suffix pair chains, source pointer p,
// last source position q (for local re-find after pointer loss), adaptive depth.
//
// Measured behaviour (edit-like set, 2026-12-18, see SUFFIX_STUDY.md):
//  - Recovery after a miss searches source[p_last-2 .. p_last+window] in the
//    order +1, 0, +2, -1, +3, -2, +4..+window and resumes after the nearest hit.
//  - Fresh start uses the suffix.hpp k=match_k (default 3) vote; when that
//    fails, a local k=local_k (1 or 2) match of the newest generated tokens in
//    source[q .. q+local_ahead] may seed a run.  By default the global vote is
//    tried FIRST: doing local first preempts correct k=3 votes with frequent
//    false hits and was measured far worse (2.2-2.7 vs 6.2-17.8 tokens/pass).
//  - Adaptive depth starts at 7 and doubles (up to 63) after a pass in which all
//    `depth` drafts were accepted; any miss/no-proposal resets it to 7.
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace vf {

class PointerDraft {
 public:
  struct Config {
    int window = 8;                  // forward recovery window; backward fixed at 2
    int local_k = 2;                 // 0 off, 1, 2, or 12 = try 2 then 1
    int local_ahead = 256;           // local search source[q .. q+local_ahead]
    bool local_before_global = false;// measured: true is much worse than global-first
    bool revert_local = false;       // wrong first local draft reverts to q anchor
    int match_k = 3;                 // fresh suffix.hpp vote threshold
    bool adaptive = true;            // start min_depth, double on full acceptance
    int min_depth = 7;
    int max_depth = 63;
  };

  PointerDraft() : cfg_() {
    cfg_.window = std::min(cfg_.window, 64);
    depth_ = cfg_.adaptive ? cfg_.min_depth : cfg_.max_depth;
  }
  explicit PointerDraft(const Config& cfg) : cfg_(cfg) {
    cfg_.window = std::min(cfg_.window, 64);
    depth_ = cfg_.adaptive ? cfg_.min_depth : cfg_.max_depth;
  }

  void reserve(size_t n) {
    token_.reserve(n);
    previous_.reserve(n);
  }

  // Clear all per-conversation state (new request).
  void reset() {
    token_.clear();
    previous_.clear();
    head_.clear();
    pointer_ = -1;
    last_source_ = -1;
    generated_ = 0;
    depth_ = cfg_.adaptive ? cfg_.min_depth : cfg_.max_depth;
    pending_proposed_ = 0;
    pending_start_ = -1;
    pending_seed_local_ = false;
    pending_draft_.clear();
  }

  // Commit a token outside a verification pass (prefill, or ordinary decode).
  void append(int id) { chain_append(id); }

  // Propose up to min(depth(), max_out) drafts for the token after the
  // committed context.  Returns the number of drafts written (0 = no proposal).
  int propose(int* out, int max_out) {
    pending_proposed_ = 0;
    pending_start_ = -1;
    pending_seed_local_ = false;
    pending_draft_.clear();
    int lim = std::min(depth_, max_out);
    if (lim <= 0) return 0;
    int n = (int)token_.size();
    if (pointer_ >= 0 && pointer_ + 1 >= n) pointer_ = -1;
    bool seed_local = false;
    if (pointer_ < 0) {
      auto do_local = [&]() -> bool {
        if (cfg_.local_k == 0 || last_source_ < 0 || generated_ < 1) return false;
        int p_loc = -1;
        bool found = false;
        if (cfg_.local_k == 2 || cfg_.local_k == 12) {
          int k = 2;
          if (generated_ >= k) found = local_find(k, p_loc);
        }
        if (!found && (cfg_.local_k == 1 || cfg_.local_k == 12)) {
          int k = 1;
          if (generated_ >= k) found = local_find(k, p_loc);
        }
        if (found) { pointer_ = p_loc; seed_local = true; }
        return found;
      };
      auto do_global = [&]() -> bool {
        int fb = token_.empty() ? 0 : token_.back();
        int idx = -1;
        int best = suffix_vote(fb, idx);
        if (best >= cfg_.match_k && idx >= 1) {
          pointer_ = idx - 1;
          return true;
        }
        return false;
      };
      if (cfg_.local_before_global) {
        if (!do_local()) do_global();
      } else {
        if (!do_global()) do_local();
      }
    }
    if (pointer_ < 0) return 0;
    int p_start = pointer_;
    int n2 = (int)token_.size();
    int offered = std::min(lim, n2 - 1 - p_start);
    if (offered <= 0) { pointer_ = -1; return 0; }
    pending_start_ = p_start;
    pending_proposed_ = offered;
    pending_seed_local_ = seed_local;
    pending_draft_.resize(offered);
    for (int j = 0; j < offered; ++j) {
      int t = token_[p_start + 1 + j];
      out[j] = t;
      pending_draft_[j] = t;
    }
    return offered;
  }

  // Commit the outcome of the pass that followed propose():
  // `accepted` drafts were accepted; `target_token` is the committed token
  // after them (mismatch correction or the target's bonus token), or -1 at end
  // of stream.  Advances the source pointer, last source position and depth.
  void commit(int accepted, int target_token) {
    if (accepted < 0) accepted = 0;
    if (accepted > pending_proposed_) accepted = pending_proposed_;
    bool had = pending_proposed_ > 0;
    if (had && accepted == 0 && pending_seed_local_ && cfg_.revert_local) {
      // Wrong first local draft: drop the speculative pointer, keep q anchor.
      pointer_ = -1;
    } else if (had && pointer_ >= 0) {
      int p_last = pending_start_ + accepted;
      if (target_token >= 0) {
        int n = (int)token_.size();
        int x = target_token;
        int qhit = -1;
        int order[300], no = 0;
        order[no++] = 1;
        order[no++] = 0;
        for (int dist = 2; dist <= cfg_.window; ++dist) {
          order[no++] = dist;
          if (dist <= 3) order[no++] = -(dist - 1);
        }
        for (int oi = 0; oi < no; ++oi) {
          int cand = p_last + order[oi];
          if (cand >= 0 && cand < n && token_[cand] == x) { qhit = cand; break; }
        }
        if (qhit >= 0) { pointer_ = qhit; last_source_ = qhit; }
        else { pointer_ = -1; last_source_ = p_last; }
      } else {
        pointer_ = -1;
        last_source_ = p_last;
      }
    } else if (!had) {
      // No proposal (including max_out==0 or a skipped propose call): keep the
      // pointer and advance it if the committed token equals its next source token.
      if (pointer_ >= 0 && target_token >= 0) {
        int n = (int)token_.size();
        if (pointer_ + 1 < n && token_[pointer_ + 1] == target_token) {
          pointer_ += 1;
          last_source_ = pointer_;
        }
      }
    } else {
      pointer_ = -1;
    }
    for (int j = 0; j < accepted; ++j) chain_append(pending_draft_[j]);
    generated_ += accepted;
    if (target_token >= 0) { chain_append(target_token); generated_++; }
    if (cfg_.adaptive) {
      bool fully = had && accepted == pending_proposed_ &&
                   pending_proposed_ == depth_;
      if (fully) depth_ = std::min(cfg_.max_depth, depth_ * 2);
      else depth_ = cfg_.min_depth;
    }
    pending_proposed_ = 0;
    pending_start_ = -1;
    pending_seed_local_ = false;
    pending_draft_.clear();
  }

  // After propose() gave an offer: how many of the newest tokens agree with those up to the source position, 48 at most.
  int match() const {
    const int n = (int)token_.size();
    int m = 0;
    while (m < 48 && pending_start_ - m >= 0 && token_[pending_start_ - m] == token_[n - 1 - m]) ++m;
    return m;
  }
  // After propose() gave an offer: the n tokens of the source behind it. 0 if the source is not that long.
  int beyond(int* out, int n) const {
    const int from = pending_start_ + 1 + pending_proposed_;
    if (pending_proposed_ <= 0 || from + n > (int)token_.size()) return 0;
    for (int j = 0; j < n; ++j) out[j] = token_[from + j];
    return n;
  }
  // Tokens that came from elsewhere, not from this offer. The own offer is checked against them, so a source that went wrong is left as after a miss;
  // commit(0, x) alone would keep the pointer on it, and a set pointer stops every new search.
  void came(const int* ids, int n) {
    std::vector<int> d(std::max(n, 1));
    while (n > 0) {
      const int offered = propose(d.data(), n);
      int k = 0;
      while (k < std::min(offered, n - 1) && d[k] == ids[k]) ++k;
      commit(k, ids[k]);
      ids += k + 1;
      n -= k + 1;
    }
  }

  int depth() const { return depth_; }
  int pointer() const { return pointer_; }
  int last_source() const { return last_source_; }
  size_t committed() const { return token_.size(); }
  const Config& config() const { return cfg_; }

 private:
  static uint64_t pair_key(int a, int b) {
    return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
  }

  void chain_append(int id) {
    int n = (int)token_.size();
    if (n >= 2) {
      auto k = pair_key(token_[n - 2], token_[n - 1]);
      auto p = head_.emplace(k, n);
      previous_.push_back(p.second ? -1 : p.first->second);
      p.first->second = n;
    } else {
      previous_.push_back(-1);
    }
    token_.push_back(id);
  }

  // Same voting rule as suffix.hpp::predict for one token (no extension).
  int suffix_vote(int fallback, int& sel_idx) const {
    sel_idx = -1;
    const int n = (int)token_.size();
    if (n < 2) return 0;
    auto it = head_.find(pair_key(token_[n - 2], token_[n - 1]));
    if (it == head_.end()) return 0;
    int best = 1, count = 0, id = fallback, seen = 0;
    int words[24], votes[24], words_idx[24];
    for (int i = it->second; i >= 2 && seen++ < 24; i = previous_[i]) {
      int match = 2;
      while (match < 48 && match < i && match < n &&
             token_[n - 1 - match] == token_[i - 1 - match]) ++match;
      if (match < best) continue;
      if (match > best) { count = 0; best = match; }
      int d = 0;
      while (d < count && words[d] != token_[i]) ++d;
      if (d == count) {
        words[d] = token_[i];
        votes[d] = 0;
        words_idx[d] = i;
        count++;
      }
      votes[d]++;
    }
    int v = 0;
    for (int i = 0; i < count; ++i)
      if (votes[i] > v) { v = votes[i]; id = words[i]; sel_idx = words_idx[i]; }
    return best;
  }

  bool local_find(int k, int& p_out) const {
    int n = (int)token_.size();
    if (last_source_ < 0 || last_source_ >= n || n <= k) return false;
    int hi = std::min(n - 2, last_source_ + cfg_.local_ahead);
    int max_s = hi - k + 1;
    for (int s = std::max(0, last_source_); s <= max_s; ++s) {
      bool ok = true;
      for (int j = 0; j < k; ++j) {
        if (token_[s + j] != token_[n - k + j]) { ok = false; break; }
      }
      if (ok) { p_out = s + k - 1; return true; }
    }
    return false;
  }

  Config cfg_;
  std::vector<int> token_, previous_;
  std::unordered_map<uint64_t, int> head_;
  int pointer_ = -1;
  int last_source_ = -1;
  int generated_ = 0;
  int depth_ = 7;
  int pending_start_ = -1;
  int pending_proposed_ = 0;
  bool pending_seed_local_ = false;
  std::vector<int> pending_draft_;
};

}  // namespace vf
// Voltaire contributors. GNU AGPL-3.0-only (LICENSE) with the additional permission in CUDA-EXCEPTION.md.
