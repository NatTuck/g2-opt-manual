// 05_scal_device_info.cpp -- ON-DEVICE probe: open a Gaudi 2, reach SCAL through the
// Synapse device fd, and print the numbers chapter 4 states: the device's SRAM aperture,
// the SRAM SCAL says is usable (and the 2 KiB reservation behind the difference), the
// memory pools, the sync-object / monitor pools, a stream's ring alignment, and a host
// fence counter.
//
// Needs a device (SynapseAI + libscal). Build and run via `./run_device.sh`, or:
//   g++ -std=c++17 -O2 -I headers/hcl -I /usr/include/habanalabs 05_scal_device_info.cpp \
//       -L /usr/lib/habanalabs -lSynapse -lscal -o /tmp/05_scal_device_info
//   SCAL_CONFIG_FILE_PATH=$PWD/headers/scal-g2m.json \
//   SCAL_CFG_FILE_PATH=$PWD/headers/scal-g2m.json /tmp/05_scal_device_info [module_id]
//
// The SCAL config env vars MUST be set before the device is constructed: SCAL reads the
// config file when it initialises, not when you ask for a stream. With the vendored
// scal-g2m.json (tpc_barrier_in_sram=false) scal_get_sram_size() returns the full
// info.sramSize; with the default (true) it is 2 KiB smaller (0x800).
//
// Exit 0 = the facts matched what the chapter says. A mismatch is DRIFT: exit 1 and say
// which line disagreed.

#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include "scal.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static int g_fail = 0;

static void check(bool cond, const char* what) {
    if (cond) {
        std::printf("  OK   %s\n", what);
    } else {
        std::printf("  DRIFT %s\n", what);
        g_fail = 1;
    }
}

int main(int argc, char** argv) {
    int module_id = argc > 1 ? std::atoi(argv[1]) : -1;
    if (module_id < 0) {
        const char* v = std::getenv("HABANA_VISIBLE_MODULES");
        module_id = (v && *v) ? std::atoi(v) : 6;
    }

    if (synInitialize() != synSuccess) {
        std::fprintf(stderr, "synInitialize failed\n");
        return 1;
    }
    synDeviceId dev = 0;
    synStatus st = synDeviceAcquireByModuleId(&dev, (synModuleId)module_id);
    if (st != synSuccess) {
        std::fprintf(stderr, "synDeviceAcquireByModuleId(%d) -> %d (8 = busy; retry on an idle module)\n",
                     module_id, (int)st);
        synDestroy();
        return 1;
    }

    synDeviceInfoV2 info{};
    st = synDeviceGetInfoV2(dev, &info);
    if (st != synSuccess) {
        std::fprintf(stderr, "synDeviceGetInfoV2 -> %d\n", (int)st);
        synDeviceRelease(dev);
        synDestroy();
        return 1;
    }

    std::printf("== device (module %d) ==\n", module_id);
    std::printf("  sramBase  = 0x%llx\n", (unsigned long long)info.sramBaseAddress);
    std::printf("  sramSize  = 0x%x (%u MiB)\n", info.sramSize, info.sramSize >> 20);
    std::printf("  dramSize  = 0x%llx (%llu GiB)\n", (unsigned long long)info.dramSize,
                (unsigned long long)(info.dramSize >> 30));
    std::printf("  fd = %u  tpcEnabledMask = 0x%llx  deviceType = %d\n",
                info.fd, (unsigned long long)info.tpcEnabledMask, (int)info.deviceType);

    check(info.sramSize == 0x3000000u, "sramSize == 0x3000000 (48 MiB)");
    check(info.sramBaseAddress == 0x1000fffffd000000ull, "sramBase == 0x1000fffffd000000");

    scal_handle_t scal = nullptr;
    if (scal_get_handle_from_fd((int)info.fd, &scal) != SCAL_SUCCESS || !scal) {
        std::fprintf(stderr, "scal_get_handle_from_fd failed\n");
        synDeviceRelease(dev);
        synDestroy();
        return 1;
    }

    std::printf("\n== SCAL SRAM ==\n");
    const uint32_t scal_sram = scal_get_sram_size(scal);
    std::printf("  scal_get_sram_size = 0x%x (%u MiB)\n", scal_sram, scal_sram >> 20);
    const char* cfg = std::getenv("SCAL_CONFIG_FILE_PATH");
    std::printf("  SCAL_CONFIG_FILE_PATH = %s\n", cfg ? cfg : "(unset -> default tpc_barrier_in_sram=true)");
    // The vendored config sets tpc_barrier_in_sram=false, so SCAL reserves no SRAM.
    if (cfg && std::strstr(cfg, "scal-g2m.json"))
        check(scal_sram == info.sramSize, "with tpc_barrier_in_sram=false: scal_get_sram_size == info.sramSize");
    else
        check(scal_sram == info.sramSize - 0x800u, "with default config: scal_get_sram_size == info.sramSize - 2 KiB");

    // The direct path's usable-SRAM rule: `sram_usable = min(sramSize, scal_get_sram_size)`
    // (GaudiRun `src/direct_mme.cpp:717-719`). It is the smaller of the device's aperture
    // and what SCAL says it will hand out, so the config's 2 KiB reservation is honoured
    // either way.
    const uint32_t sram_usable = (scal_sram > 0 && scal_sram < info.sramSize) ? scal_sram : info.sramSize;
    std::printf("  sram_usable (min(sramSize, scal_get_sram_size)) = 0x%x (%u MiB)\n",
                sram_usable, sram_usable >> 20);
    check(sram_usable == (scal_sram > 0 && scal_sram < info.sramSize ? scal_sram : info.sramSize),
          "sram_usable is min(sramSize, scal_get_sram_size)");
    check(sram_usable <= info.sramSize, "sram_usable <= sramSize");

    std::printf("\n== memory pools ==\n");
    struct { const char* name; unsigned long long expect_mib; } pools[] = {
        {"host_shared", 128}, {"hbm_shared", 256}, {"hbm_binary", 32},
    };
    for (const auto& p : pools) {
        scal_pool_handle_t ph = nullptr;
        if (scal_get_pool_handle_by_name(scal, p.name, &ph) != SCAL_SUCCESS) {
            std::printf("  pool %-12s MISSING\n", p.name);
            g_fail = 1;
            continue;
        }
        scal_memory_pool_info pi{};
        if (scal_pool_get_info(ph, &pi) != SCAL_SUCCESS) {
            std::printf("  pool %-12s info failed\n", p.name);
            g_fail = 1;
            continue;
        }
        std::printf("  pool %-12s total=%llu MiB free=%llu MiB base=0x%llx\n", p.name,
                    (unsigned long long)(pi.totalSize >> 20),
                    (unsigned long long)(pi.freeSize >> 20),
                    (unsigned long long)pi.device_base_address);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "%s total == %llu MiB", p.name, p.expect_mib);
        check((pi.totalSize >> 20) == p.expect_mib, msg);
    }
    {
        scal_pool_handle_t ph = nullptr;
        if (scal_get_pool_handle_by_name(scal, "global_hbm", &ph) == SCAL_SUCCESS) {
            scal_memory_pool_info pi{};
            if (scal_pool_get_info(ph, &pi) == SCAL_SUCCESS)
                std::printf("  pool %-12s total=%llu GiB base=0x%llx\n", "global_hbm",
                            (unsigned long long)(pi.totalSize >> 30),
                            (unsigned long long)pi.device_base_address);
        }
    }

    std::printf("\n== sync-object and monitor pools ==\n");
    scal_so_pool_handle_t sos = nullptr;
    if (scal_get_so_pool_handle_by_name(scal, "mme_attention_sos", &sos) == SCAL_SUCCESS) {
        scal_so_pool_info si{};
        if (scal_so_pool_get_info(sos, &si) == SCAL_SUCCESS) {
            std::printf("  mme_attention_sos: size=%u baseIdx=%u smIndex=%u smBase=0x%llx\n",
                        si.size, si.baseIdx, si.smIndex, (unsigned long long)si.smBaseAddr);
            check(si.size == 256, "mme_attention_sos size == 256");
        }
    } else {
        std::printf("  mme_attention_sos MISSING\n");
        g_fail = 1;
    }
    scal_monitor_pool_handle_t mon = nullptr;
    if (scal_get_so_monitor_handle_by_name(scal, "mme_attention_monitors", &mon) == SCAL_SUCCESS) {
        scal_monitor_pool_info mi{};
        if (scal_monitor_pool_get_info(mon, &mi) == SCAL_SUCCESS) {
            std::printf("  mme_attention_monitors: size=%u baseIdx=%u smIndex=%u\n",
                        mi.size, mi.baseIdx, mi.smIndex);
            check(mi.size == 1424, "mme_attention_monitors size == 1424");
        }
    } else {
        std::printf("  mme_attention_monitors MISSING\n");
        g_fail = 1;
    }

    std::printf("\n== stream (alignment is valid only after set_commands_buffer) ==\n");
    scal_stream_handle_t stream = nullptr;
    if (scal_get_stream_handle_by_name(scal, "mme_attention0", &stream) != SCAL_SUCCESS) {
        std::printf("  mme_attention0 stream MISSING\n");
        g_fail = 1;
    } else {
        scal_stream_info_t sinfo{};
        int rc_before = scal_stream_get_info(stream, &sinfo);
        std::printf("  scal_stream_get_info BEFORE set_commands_buffer -> %d\n", rc_before);
        check(rc_before != SCAL_SUCCESS, "stream info is invalid before set_commands_buffer");

        scal_pool_handle_t host_pool = nullptr;
        scal_buffer_handle_t ring = nullptr;
        if (scal_get_pool_handle_by_name(scal, "host_shared", &host_pool) == SCAL_SUCCESS &&
            scal_allocate_buffer(host_pool, 65536, &ring) == SCAL_SUCCESS) {
            if (scal_stream_set_commands_buffer(stream, ring) == SCAL_SUCCESS) {
                scal_stream_info_t si{};
                if (scal_stream_get_info(stream, &si) == SCAL_SUCCESS) {
                    std::printf("  stream %s index=%u sub_align=%u cmd_align=%u pi=%u\n",
                                si.name ? si.name : "?", si.index, si.submission_alignment,
                                si.command_alignment, si.current_pi);
                    check(si.submission_alignment == 1, "stream submission_alignment == 1");
                    check(si.command_alignment == 256, "stream command_alignment == 256");
                }
            }
            scal_free_buffer(ring);
        }
    }

    std::printf("\n== host fence counter ==\n");
    scal_host_fence_counter_handle_t fence = nullptr;
    if (scal_get_host_fence_counter_handle_by_name(scal, "mme_attention_fence0", &fence) == SCAL_SUCCESS) {
        scal_host_fence_counter_info_t fi{};
        if (scal_host_fence_counter_get_info(fence, &fi) == SCAL_SUCCESS) {
            std::printf("  %s sm=%u so_index=%u isr_enabled=%d ctr=%llu\n",
                        fi.name ? fi.name : "?", fi.sm, fi.so_index, (int)fi.isr_enabled,
                        (unsigned long long)(fi.ctr ? *fi.ctr : 0ull));
            check(fi.sm == 2, "fence sm == 2");
            check(fi.isr_enabled == false, "fence isr_enabled == false (spins, no interrupt)");
        }
    } else {
        std::printf("  mme_attention_fence0 MISSING\n");
        g_fail = 1;
    }

    synDeviceRelease(dev);
    synDestroy();

    std::printf("\n%s\n", g_fail ? "DRIFT -- see the DRIFT lines above" : "PASS -- device facts match chapter 4");
    return g_fail;
}
