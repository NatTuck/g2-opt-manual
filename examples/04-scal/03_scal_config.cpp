// 03_scal_config.cpp -- CPU-only: read the SCAL resource partition (scal-g2m.json)
// and report the budgets the SCAL layer hands out: SRAM reservation flag, memory
// pools, streams, SOB/monitor pools, ISR settings.
//
// Run:
//   g++ -std=c++20 03_scal_config.cpp -o /tmp/03_scal_config
//   /tmp/03_scal_config headers/scal-g2m.json
//
// What to look for:
//   * `tpc_barrier_in_sram` is false -> SCAL reserves 0 bytes of SRAM instead of 2 KiB.
//   * Pools: global_hbm (0 = all HBM), host_shared 128, hbm_shared 256, hbm_binary 32.
//   * The `mme_attention` stream set (1 stream) is the direct-SCAL path's stream.
//   * SOB and monitor pool sizes are in the `sync` section; completion queues can
//     set `enable_isr: false` to spin instead of interrupt.
//
// The parser is deliberately minimal: the file has // comments, which JSON does
// not allow, so strip them before parsing.

#include <cctype>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

static std::string strip_comments(const std::string& s) {
    std::string out;
    bool in_str = false, esc = false;
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            out.push_back(c);
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else if (c == '"') {
            in_str = true;
            out.push_back(c);
        } else if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') ++i;
        } else {
            out.push_back(c);
        }
    }
    return out;
}

// Tiny extraction helpers -- the example is about the numbers, not a JSON parser.
static bool find_bool(const std::string& t, const std::string& key, bool* v) {
    std::regex re("\"" + key + "\"\\s*:\\s*(true|false)");
    std::smatch m;
    if (!std::regex_search(t, m, re)) return false;
    *v = (m[1] == "true");
    return true;
}

struct NamedInt { std::string name; long value; };

static std::vector<NamedInt> find_named_ints(const std::string& t, const std::string& key) {
    // Matches: "name": "...", ... "size": N   or   "name": "...", ... "size_nr": N
    std::vector<NamedInt> out;
    std::regex re("\"name\"\\s*:\\s*\"([^\"]+)\"[^{}]*?\"" + key + "\"\\s*:\\s*([0-9]+)");
    for (std::sregex_iterator it(t.begin(), t.end(), re), end; it != end; ++it)
        out.push_back({(*it)[1], std::stol((*it)[2])});
    return out;
}

static int count_occurrences(const std::string& t, const std::string& pat) {
    std::regex re(pat);
    return int(std::distance(std::sregex_iterator(t.begin(), t.end(), re),
                             std::sregex_iterator()));
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "headers/scal-g2m.json";
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    std::string text = strip_comments(ss.str());

    bool barrier = false;
    std::printf("== tpc_barrier_in_sram ==\n");
    if (find_bool(text, "tpc_barrier_in_sram", &barrier))
        std::printf("tpc_barrier_in_sram = %s  -> SCAL reserves %s of SRAM\n",
                    barrier ? "true" : "false", barrier ? "0x800 (2 KiB)" : "0 bytes");
    else
        std::printf("tpc_barrier_in_sram not found (default is true -> 2 KiB)\n");

    std::printf("\n== control_cores_memory_pools ==\n");
    auto pools = find_named_ints(text, "size");
    for (const auto& p : pools)
        std::printf("  %-24s size = %ld\n", p.name.c_str(), p.value);

    std::printf("\n== streams_sets ==\n");
    // name_prefix and streams_nr are on separate lines in either order, so match
    // the block between a "name_prefix" and the next "streams_nr".
    std::regex ss_re("\"name_prefix\"\\s*:\\s*\"([^\"]+)\"[^}]*?\"streams_nr\"\\s*:\\s*([0-9]+)");
    for (std::sregex_iterator it(text.begin(), text.end(), ss_re), end; it != end; ++it)
        std::printf("  %-40s streams_nr = %s\n", (*it)[1].str().c_str(), (*it)[2].str().c_str());

    std::printf("\n== sync pools (sos_pools / monitors_pools) ==\n");
    auto sos = find_named_ints(text, "size");
    int n_sos = count_occurrences(text, "\"sos_pools\"");
    int n_mon = count_occurrences(text, "\"monitors_pools\"");
    int n_isr_false = count_occurrences(text, "\"enable_isr\"\\s*:\\s*false");
    std::printf("  sos_pools sections = %d, monitors_pools sections = %d\n", n_sos, n_mon);
    std::printf("  completion queues with enable_isr:false = %d\n", n_isr_false);

    std::printf("\n== completion_queues (enable_isr) ==\n");
    std::regex cq_re("\"enable_isr\"\\s*:\\s*(true|false)");
    int t = 0, fl = 0;
    for (std::sregex_iterator it(text.begin(), text.end(), cq_re), end; it != end; ++it) {
        if ((*it)[1] == "true") ++t; else ++fl;
    }
    std::printf("  enable_isr true=%d false=%d\n", t, fl);
    return 0;
}
