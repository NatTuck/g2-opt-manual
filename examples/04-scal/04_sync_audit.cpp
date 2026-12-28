// 04_sync_audit.cpp -- CPU-only: a minimal copy of the direct-SCAL sync-manager
// budget auditor (from GaudiRun's src/sync_audit.cpp, Apache-2.0).
//
// Run:
//   g++ -std=c++20 04_sync_audit.cpp -o /tmp/04_sync_audit
//   /tmp/04_sync_audit
//
// It checks the three things that bite a hand-built command buffer:
//   1. SOB/monitor pool bounds (254 private SOBs, 112 MME monitors, 1413 TPC monitors)
//   2. producer/consumer credit pairing (a wait must have enough prior credits)
//   3. same-fence credit-stealing: two stages on the same engine queue sharing a
//      fence_id, where the earlier wait's producers can finish after the later's.
//
// What to look for:
//   * The three demo plans: one good, one overflow, one credit-stealing race.
//   * Each prints ok/errors; the good one is `ok`.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <regex>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct SyncSigEvent {
    int sob_rel = -1;      // >= 0 private SOB, -1 host/chain completion SOB
    uint32_t credits = 0;  // static credits emitted
};

struct SyncStageDesc {
    uint32_t stage_idx = 0;
    bool is_mme = false;
    uint32_t engine_mask = 0;  // MME: 1/2/3; TPC: active TPC count 1..24
    int wait_sob = -1;
    uint32_t wait_target = 0;
    bool is_dyn_wait = false;
    bool is_dyn_mme = false;
    uint32_t fence_id = 3;
    uint32_t mon_first = 0;
    int opt_id = -1;
    std::vector<SyncSigEvent> sigs;
};

struct SyncPoolLimits {
    uint32_t sob_off = 0;
    uint32_t sob_pool_cap = 254;      // 256 SM2 SOBs minus 2 reserved (gather + chain)
    uint32_t max_sob_per_plan = 254;  // 64 when lane > 0
    uint32_t mme_mon_begin = 0;
    uint32_t mme_mon_end = 112;
    uint32_t tpc_mon_begin = 112;
    uint32_t tpc_mon_end = 1413;      // 1424 SM2 monitors minus 11 reserved chain monitors
    uint32_t next_mme_mon = 0;
    uint32_t next_tpc_mon = 112;
    uint32_t max_sob_used = 0;
    uint32_t host_credits = 0;
    uint32_t dyn_host_credits = 0;
    uint64_t opt_mask = ~uint64_t(0);
};

struct SyncAuditReport {
    bool ok = true;
    uint32_t peak_sob_rel = 0;
    uint32_t mme_mons_used = 0;
    uint32_t tpc_mons_used = 0;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
};

// The auditor below is a condensed copy of GaudiRun's audit_sync_stages()
// (NatTuck/GaudiRun @ 29d84a0, src/sync_audit.cpp, Apache-2.0), trimmed to the
// pool-bounds, credit-pairing and same-fence-race checks.
SyncAuditReport audit_sync_stages(std::span<const SyncStageDesc> stages,
                                  const SyncPoolLimits& limits) {
    SyncAuditReport rep;
    rep.mme_mons_used = (limits.next_mme_mon >= limits.mme_mon_begin)
                            ? (limits.next_mme_mon - limits.mme_mon_begin) : 0;
    rep.tpc_mons_used = (limits.next_tpc_mon >= limits.tpc_mon_begin)
                            ? (limits.next_tpc_mon - limits.tpc_mon_begin) : 0;
    auto add_err = [&](const std::string& msg) {
        rep.ok = false;
        rep.errors.push_back(msg);
    };

    if (limits.next_mme_mon > limits.mme_mon_end)
        add_err("MME monitor pool overflow: next=" + std::to_string(limits.next_mme_mon) +
                " > limit=" + std::to_string(limits.mme_mon_end));
    if (limits.next_tpc_mon > limits.tpc_mon_end)
        add_err("TPC monitor pool overflow: next=" + std::to_string(limits.next_tpc_mon) +
                " > limit=" + std::to_string(limits.tpc_mon_end));
    if (limits.sob_off + limits.max_sob_used > limits.sob_pool_cap)
        add_err("Private SOB pool overflow: sob_off(" + std::to_string(limits.sob_off) +
                ") + used(" + std::to_string(limits.max_sob_used) + ") > cap(" +
                std::to_string(limits.sob_pool_cap) + ")");
    if (limits.max_sob_used > limits.max_sob_per_plan)
        add_err("Per-plan SOB limit overflow: used=" + std::to_string(limits.max_sob_used) +
                " > limit=" + std::to_string(limits.max_sob_per_plan));

    std::vector<const SyncStageDesc*> act;
    bool has_gather_sig = false, has_dyn_mme = false;
    for (const auto& st : stages) {
        if (st.opt_id >= 0 && ((limits.opt_mask >> st.opt_id) & 1ull) == 0) continue;
        act.push_back(&st);
        if (st.is_dyn_mme) has_dyn_mme = true;
        for (const auto& ev : st.sigs) {
            if (ev.sob_rel == -2) has_gather_sig = true;
            if (ev.sob_rel >= 0)
                rep.peak_sob_rel = std::max(rep.peak_sob_rel, uint32_t(ev.sob_rel) + 1u);
        }
        if (st.wait_sob >= 0)
            rep.peak_sob_rel = std::max(rep.peak_sob_rel, uint32_t(st.wait_sob) + 1u);
    }
    if (limits.host_credits == 0 && limits.dyn_host_credits == 0 && !has_gather_sig && !has_dyn_mme)
        add_err("Unpaired completion: no stage signals a completion SOB");

    const size_t n = act.size();
    if (n == 0) return rep;

    const uint32_t max_sob_track = std::max(limits.max_sob_used, rep.peak_sob_rel);
    struct ProdRec { size_t act_idx; uint32_t cum_after; bool is_dyn; };
    std::vector<std::vector<ProdRec>> producers(max_sob_track);
    std::vector<uint32_t> total_static_credits(max_sob_track, 0);
    std::vector<bool> sob_has_dyn_prod(max_sob_track, false), sob_waited(max_sob_track, false);

    for (size_t i = 0; i < n; ++i) {
        const auto& st = *act[i];
        if (st.wait_sob >= 0) {
            const uint32_t s = uint32_t(st.wait_sob);
            if (s >= limits.max_sob_per_plan || limits.sob_off + s >= limits.sob_pool_cap)
                add_err("stage#" + std::to_string(st.stage_idx) + " waits on out-of-range SOB " +
                        std::to_string(st.wait_sob));
            else
                sob_waited[s] = true;
            if (st.fence_id != 2u && st.fence_id != 3u)
                add_err("stage#" + std::to_string(st.stage_idx) + " invalid fence_id " +
                        std::to_string(st.fence_id));
        }
        for (const auto& ev : st.sigs) {
            if (ev.sob_rel >= 0) {
                const uint32_t s = uint32_t(ev.sob_rel);
                if (s >= limits.max_sob_per_plan || limits.sob_off + s >= limits.sob_pool_cap)
                    add_err("stage#" + std::to_string(st.stage_idx) + " signals out-of-range SOB " +
                            std::to_string(ev.sob_rel));
                else {
                    total_static_credits[s] += ev.credits;
                    if (st.is_dyn_mme) sob_has_dyn_prod[s] = true;
                    producers[s].push_back({i, total_static_credits[s], st.is_dyn_mme});
                }
            }
        }
    }

    std::vector<std::vector<size_t>> wait_prods(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& st = *act[i];
        if (st.wait_sob < 0 || uint32_t(st.wait_sob) >= max_sob_track) continue;
        const uint32_t s = uint32_t(st.wait_sob);
        const auto& plist = producers[s];
        if (plist.empty()) {
            add_err("stage#" + std::to_string(st.stage_idx) + " unpaired barrier: wait_sob=" +
                    std::to_string(s) + " has 0 producers");
            continue;
        }
        uint32_t prior_sum = 0;
        bool has_dyn_prior = false, has_self_sig = false;
        for (const auto& pr : plist) {
            if (pr.act_idx == i) has_self_sig = true;
            if (pr.act_idx < i) {
                prior_sum = pr.cum_after;
                if (pr.is_dyn) has_dyn_prior = true;
            }
        }
        if (!st.is_dyn_wait) {
            if (st.wait_target == 0)
                add_err("stage#" + std::to_string(st.stage_idx) + " static wait_target == 0");
            else if (!sob_has_dyn_prod[s] && total_static_credits[s] < st.wait_target)
                add_err("stage#" + std::to_string(st.stage_idx) + " under-credited barrier: target=" +
                        std::to_string(st.wait_target) + " > produced=" +
                        std::to_string(total_static_credits[s]));
            else if (has_self_sig && !has_dyn_prior && prior_sum < st.wait_target)
                add_err("stage#" + std::to_string(st.stage_idx) + " self-deadlock on SOB " +
                        std::to_string(s));
        }
        for (const auto& pr : plist) {
            if (pr.act_idx >= i) continue;
            wait_prods[i].push_back(pr.act_idx);
            if (!st.is_dyn_wait && !has_dyn_prior && pr.cum_after >= st.wait_target) break;
        }
    }

    for (uint32_t s = 0; s < max_sob_track; ++s)
        if (!producers[s].empty() && !sob_waited[s])
            rep.warnings.push_back("Orphan private SOB " + std::to_string(s) + " signaled with 0 waiters");

    // Causal DAG: node 2*i = stage i start, 2*i+1 = stage i end.
    const size_t V = 2 * n;
    std::vector<std::vector<size_t>> adj(V);
    for (size_t i = 0; i < n; ++i) {
        adj[2 * i].push_back(2 * i + 1);
        for (size_t p : wait_prods[i]) adj[2 * p + 1].push_back(2 * i);
    }
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j) {
            if (act[i]->is_mme != act[j]->is_mme) continue;
            if (act[i]->is_mme) {
                if ((act[i]->engine_mask & act[j]->engine_mask) != 0) {
                    adj[2 * i + 1].push_back(2 * j);
                    adj[2 * i + 1].push_back(2 * j + 1);
                }
            } else {
                adj[2 * i].push_back(2 * j);
                if (act[i]->engine_mask <= act[j]->engine_mask) adj[2 * i + 1].push_back(2 * j + 1);
            }
        }
    std::vector<std::vector<uint8_t>> reach(V, std::vector<uint8_t>(V, 0));
    for (size_t src = 0; src < V; ++src) {
        std::vector<size_t> stack;
        for (size_t nxt : adj[src])
            if (!reach[src][nxt]) { reach[src][nxt] = 1; stack.push_back(nxt); }
        while (!stack.empty()) {
            size_t u = stack.back(); stack.pop_back();
            for (size_t v : adj[u])
                if (!reach[src][v]) { reach[src][v] = 1; stack.push_back(v); }
        }
        if (reach[src][src]) {
            add_err("Causal barrier cycle / deadlock involving stage#" +
                    std::to_string(act[src / 2]->stage_idx));
            break;
        }
    }

    // Fence credit-stealing: same engine group, same fence_id, a < b, both waiting.
    for (size_t a = 0; a < n; ++a) {
        if (act[a]->wait_sob < 0 || wait_prods[a].empty()) continue;
        for (size_t b = a + 1; b < n; ++b) {
            if (act[b]->is_mme != act[a]->is_mme) continue;
            if (act[b]->wait_sob < 0 || wait_prods[b].empty()) continue;
            if (act[a]->fence_id != act[b]->fence_id) continue;
            if (act[a]->wait_sob == act[b]->wait_sob && !act[a]->is_dyn_wait &&
                !act[b]->is_dyn_wait && act[b]->wait_target >= act[a]->wait_target)
                continue;
            bool a_ready_before_b = true;
            const size_t qb_last = wait_prods[b].back();
            for (size_t pa : wait_prods[a]) {
                const bool pa_le_qb = (pa == qb_last) || reach[2 * pa + 1][2 * qb_last + 1] != 0;
                const bool a_precedes_qb = reach[2 * a][2 * qb_last + 1] != 0;
                if (!pa_le_qb && !a_precedes_qb) { a_ready_before_b = false; break; }
            }
            if (!a_ready_before_b)
                add_err("Fence credit-stealing race: stage#" + std::to_string(act[a]->stage_idx) +
                        " and later stage#" + std::to_string(act[b]->stage_idx) +
                        " share engine queue + fence_id=" + std::to_string(act[a]->fence_id) +
                        " without causal ordering between producers");
        }
    }
    return rep;
}

SyncStageDesc stage(uint32_t idx, bool mme, uint32_t mask, int wait_sob, uint32_t wait_target,
                    uint32_t fence, int sig_sob, uint32_t credits) {
    SyncStageDesc s;
    s.stage_idx = idx;
    s.is_mme = mme;
    s.engine_mask = mask;
    s.wait_sob = wait_sob;
    s.wait_target = wait_target;
    s.fence_id = fence;
    if (sig_sob >= 0) s.sigs.push_back({sig_sob, credits});
    return s;
}

static int g_fail = 0;

static void check(bool cond, const char* what) {
    if (cond) std::printf("  OK   %s\n", what);
    else { std::printf("  DRIFT %s\n", what); g_fail = 1; }
}

// Pull one named pool's "size" out of the SCAL config. The config has // comments,
// so strip them first; the regex then matches "name": "<pool>" ... "size": N.
static long config_pool_size(const std::string& raw, const std::string& pool) {
    std::string t;
    t.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '/' && i + 1 < raw.size() && raw[i + 1] == '/') {
            while (i < raw.size() && raw[i] != '\n') ++i;
        } else {
            t.push_back(raw[i]);
        }
    }
    std::regex re("\"name\"\\s*:\\s*\"" + pool + "\"[^{}]*?\"size\"\\s*:\\s*([0-9]+)");
    std::smatch m;
    if (std::regex_search(t, m, re)) return std::stol(m[1]);
    return -1;
}

static void report(const char* name, const SyncAuditReport& r) {
    std::printf("[%s] %s\n", name, r.ok ? "ok" : "FAIL");
    for (const auto& e : r.errors) std::printf("   error: %s\n", e.c_str());
    for (const auto& w : r.warnings) std::printf("   warning: %s\n", w.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "headers/scal-g2m.json";

    // --- The pool budget comes from the SCAL config, not from a literal. ---
    std::printf("== pool budget, derived from %s ==\n", path);
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "cannot open %s (pass the scal-g2m.json path as argv[1])\n", path);
        return 1;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();

    const long sos = config_pool_size(text, "mme_attention_sos");
    const long mons = config_pool_size(text, "mme_attention_monitors");
    std::printf("  mme_attention_sos      = %ld\n", sos);
    std::printf("  mme_attention_monitors = %ld\n", mons);
    // 2 SOBs reserved (gather + chain); 11 chain monitors reserved.
    const uint32_t sob_cap = uint32_t(sos - 2);
    const uint32_t tpc_mon_end = uint32_t(mons - 11);
    std::printf("  -> SOB cap = %ld - 2 = %u\n", sos, sob_cap);
    std::printf("  -> TPC monitor end = %ld - 11 = %u\n", mons, tpc_mon_end);
    std::printf("  (112 is the MME monitor split the direct path picks, not a config value)\n");

    std::printf("\n== checks (chapter 4 budget) ==\n");
    check(sos == 256, "mme_attention_sos == 256 in the config");
    check(mons == 1424, "mme_attention_monitors == 1424 in the config");
    check(sob_cap == 254, "usable SOB pool == 254 (256 - 2)");
    check(tpc_mon_end == 1413, "TPC monitor end == 1413 (1424 - 11)");

    // --- The three demo plans, with the outcome each one is supposed to have. ---
    std::printf("\n== auditor demos ==\n");
    auto limits = [&]() {
        SyncPoolLimits lim;
        lim.sob_pool_cap = sob_cap;
        lim.max_sob_per_plan = sob_cap;
        lim.tpc_mon_end = tpc_mon_end;
        return lim;
    };

    // Demo 1: a two-stage plan -- TPC stage 0 signals SOB 0 with 2 credits;
    // MME stage 1 waits on SOB 0 for 2 credits and signals the host SOB.
    {
        std::vector<SyncStageDesc> st;
        st.push_back(stage(0, false, 24, -1, 0, 3, 0, 2));
        st.push_back(stage(1, true, 1, 0, 2, 3, -1, 0));
        SyncPoolLimits lim = limits();
        lim.max_sob_used = 1;
        lim.host_credits = 1;
        auto r = audit_sync_stages(st, lim);
        report("good plan", r);
        check(r.ok, "the good plan audits clean");
    }
    // Demo 2: the SOB pool overflows (255 SOBs requested, cap 254).
    {
        std::vector<SyncStageDesc> st;
        st.push_back(stage(0, false, 24, -1, 0, 3, 0, 1));
        SyncPoolLimits lim = limits();
        lim.max_sob_used = 255;
        lim.host_credits = 1;
        auto r = audit_sync_stages(st, lim);
        report("SOB pool overflow", r);
        check(!r.ok, "the overflowing plan is rejected");
    }
    // Demo 3: same-fence credit-stealing race -- stage 0 (MME) waits on SOB 0
    // and stage 1 (MME, same engine queue, same fence_id=3) waits on SOB 1, with
    // no causal edge from SOB 0's producer to stage 1's producer.
    {
        std::vector<SyncStageDesc> st;
        st.push_back(stage(0, false, 24, -1, 0, 3, 0, 1));   // TPC -> SOB 0
        st.push_back(stage(1, false, 1, -1, 0, 3, 1, 1));    // TPC (1 core) -> SOB 1
        st.push_back(stage(2, true, 1, 0, 1, 3, -1, 0));     // MME waits SOB 0
        st.push_back(stage(3, true, 1, 1, 1, 3, -1, 0));     // MME waits SOB 1 (same fence)
        SyncPoolLimits lim = limits();
        lim.max_sob_used = 2;
        lim.host_credits = 1;
        auto r = audit_sync_stages(st, lim);
        report("credit-stealing race", r);
        check(!r.ok, "the same-fence race is rejected");
    }

    std::printf("\n%s\n", g_fail ? "DRIFT -- see the DRIFT lines above"
                                 : "PASS -- the auditor and the budget match chapter 4");
    return g_fail;
}
