// 06_ring_submit.cpp -- ON-DEVICE demo: submit a hand-built command buffer to a SCAL
// stream, signal a host fence from the device, and wait for the credit on the host.
//
// This is the smallest complete direct-SCAL round trip: no graph, no recipe, no
// synLaunch. It builds a two-instruction ARC-scheduler command buffer in a host_shared
// buffer -- a NOP and an LBW_WRITE of 0x80000001 (the "+1 credit" SOB encoding) to the
// host fence counter's sync object -- submits it with scal_stream_submit, and waits for
// the counter to go from 0 to 1 with scal_host_fence_counter_wait.
//
// Needs a device (SynapseAI + libscal). Build and run via `./run_device.sh`, or:
//   g++ -std=c++17 -O2 -I headers/hcl -I headers/hl-thunk -I /usr/include/habanalabs \
//       06_ring_submit.cpp -L /usr/lib/habanalabs -lSynapse -lscal -o /tmp/06_ring_submit
//   SCAL_CONFIG_FILE_PATH=$PWD/headers/scal-g2m.json \
//   SCAL_CFG_FILE_PATH=$PWD/headers/scal-g2m.json /tmp/06_ring_submit [module_id]
//
// The config env vars MUST be set before the device is constructed (see 05).
//
// Exit 0 = the device consumed the buffer and the fence counter advanced by 1. Exit 1 =
// the submit failed, timed out, or the counter did not move (DRIFT).

#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include "scal.h"
#include "gaudi2_arc_sched_packets.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>

static int g_fail = 0;

static void check(bool cond, const char* what) {
    if (cond) std::printf("  OK   %s\n", what);
    else { std::printf("  DRIFT %s\n", what); g_fail = 1; }
}

// The ring lives in host_shared and is submitted through the stream's command buffer.
// `submission_alignment` (the quanta size one pi increment covers) and `command_alignment`
// (the boundary a command must not cross) are valid only AFTER set_commands_buffer.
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
    if (synDeviceGetInfoV2(dev, &info) != synSuccess) {
        std::fprintf(stderr, "synDeviceGetInfoV2 failed\n");
        synDeviceRelease(dev);
        synDestroy();
        return 1;
    }

    scal_handle_t scal = nullptr;
    if (scal_get_handle_from_fd((int)info.fd, &scal) != SCAL_SUCCESS || !scal) {
        std::fprintf(stderr, "scal_get_handle_from_fd failed\n");
        synDeviceRelease(dev);
        synDestroy();
        return 1;
    }

    scal_pool_handle_t host_pool = nullptr;
    scal_stream_handle_t stream = nullptr;
    if (scal_get_pool_handle_by_name(scal, "host_shared", &host_pool) != SCAL_SUCCESS ||
        scal_get_stream_handle_by_name(scal, "mme_attention0", &stream) != SCAL_SUCCESS) {
        std::fprintf(stderr, "missing host_shared pool or mme_attention0 stream\n");
        synDeviceRelease(dev);
        synDestroy();
        return 1;
    }

    // --- A 64 KiB ring in host_shared.
    const uint32_t ring = 65536;
    scal_buffer_handle_t cmdbuf = nullptr;
    if (scal_allocate_buffer(host_pool, ring, &cmdbuf) != SCAL_SUCCESS) {
        std::fprintf(stderr, "scal_allocate_buffer failed\n");
        synDeviceRelease(dev);
        synDestroy();
        return 1;
    }
    scal_buffer_info_t mem{};
    if (scal_buffer_get_info(cmdbuf, &mem) != SCAL_SUCCESS || !mem.host_address) {
        std::fprintf(stderr, "scal_buffer_get_info failed (no host address)\n");
        synDeviceRelease(dev);
        synDestroy();
        return 1;
    }
    std::memset(mem.host_address, 0, ring);
    if (scal_stream_set_commands_buffer(stream, cmdbuf) != SCAL_SUCCESS) {
        std::fprintf(stderr, "scal_stream_set_commands_buffer failed\n");
        synDeviceRelease(dev);
        synDestroy();
        return 1;
    }
    scal_stream_info_t sinfo{};
    if (scal_stream_get_info(stream, &sinfo) != SCAL_SUCCESS) {
        std::fprintf(stderr, "scal_stream_get_info failed after set_commands_buffer\n");
        synDeviceRelease(dev);
        synDestroy();
        return 1;
    }
    const uint32_t sub_align = sinfo.submission_alignment ? sinfo.submission_alignment : 1;
    const uint32_t cmd_align = sinfo.command_alignment ? sinfo.command_alignment : 1;
    std::printf("stream %s index=%u sub_align=%u cmd_align=%u pi=%u\n",
                sinfo.name ? sinfo.name : "?", sinfo.index, sinfo.submission_alignment,
                sinfo.command_alignment, sinfo.current_pi);

    // --- The host fence counter and the address of its SOB (smBaseAddr + so_index*4).
    scal_host_fence_counter_handle_t fence = nullptr;
    if (scal_get_host_fence_counter_handle_by_name(scal, "mme_attention_fence0", &fence) != SCAL_SUCCESS) {
        std::fprintf(stderr, "no mme_attention_fence0\n");
        synDeviceRelease(dev);
        synDestroy();
        return 1;
    }
    scal_host_fence_counter_info_t finfo{};
    if (scal_host_fence_counter_get_info(fence, &finfo) != SCAL_SUCCESS) {
        std::fprintf(stderr, "fence info failed\n");
        synDeviceRelease(dev);
        synDestroy();
        return 1;
    }
    scal_so_pool_handle_t sos = nullptr;
    scal_so_pool_info soinfo{};
    if (scal_get_so_pool_handle_by_name(scal, "mme_attention_sos", &sos) != SCAL_SUCCESS ||
        scal_so_pool_get_info(sos, &soinfo) != SCAL_SUCCESS) {
        std::fprintf(stderr, "no mme_attention_sos pool\n");
        synDeviceRelease(dev);
        synDestroy();
        return 1;
    }
    const uint64_t sob_addr = soinfo.smBaseAddr + (uint64_t)finfo.so_index * 4ull;
    const uint64_t ctr_before = finfo.ctr ? *finfo.ctr : 0ull;
    std::printf("fence %s sm=%u so_index=%u ctr=%llu sob_addr=0x%llx\n",
                finfo.name ? finfo.name : "?", finfo.sm, finfo.so_index,
                (unsigned long long)ctr_before, (unsigned long long)sob_addr);

    // --- Build the command buffer.
    //   NOP (4 B):        sched_arc_cmd_nop_t, opcode = SCHED_COMPUTE_ARC_CMD_NOP
    //   LBW_WRITE (12 B): sched_arc_cmd_lbw_write_t, opcode = SCHED_COMPUTE_ARC_CMD_LBW_WRITE
    //                     dst_addr = the host fence SOB, src_data = 0x80000001
    // 0x80000001 is the SOB encoding for "+1 credit": bit 31 is the increment flag, the
    // low 15 bits are the amount (see dcore0_sync_mngr_objs_masks.h and 02_packets_layout).
    // The command must be padded to command_alignment with a trailing NOP.
    const uint32_t used = 4 + (uint32_t)sizeof(sched_arc_cmd_lbw_write_t);   // 16
    const uint32_t cbytes = used <= cmd_align ? cmd_align : ((used + cmd_align - 1) / cmd_align) * cmd_align;
    char* base = reinterpret_cast<char*>(mem.host_address);

    auto* nop = reinterpret_cast<sched_arc_cmd_nop_t*>(base);
    nop->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
    nop->padding_count = 0;

    auto* mk = reinterpret_cast<sched_arc_cmd_lbw_write_t*>(base + 4);
    mk->opcode = SCHED_COMPUTE_ARC_CMD_LBW_WRITE;
    mk->dst_addr = (uint32_t)sob_addr;
    mk->src_data = 0x80000001u;

    if (cbytes > used) {
        auto* pad = reinterpret_cast<sched_arc_cmd_nop_t*>(base + used);
        pad->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
        pad->padding_count = (cbytes - used) / 4 - 1;
    }
    __sync_synchronize();

    std::printf("submitting %u bytes (sub_align=%u)\n", cbytes, sub_align);
    int rc = scal_stream_submit(stream, cbytes, sub_align);
    std::printf("  scal_stream_submit -> %d\n", rc);
    check(rc == SCAL_SUCCESS, "scal_stream_submit returned SCAL_SUCCESS");

    if (rc == SCAL_SUCCESS) {
        rc = scal_host_fence_counter_wait(fence, 1, 1000000);
        const uint64_t ctr_after = finfo.ctr ? *finfo.ctr : 0ull;
        std::printf("  scal_host_fence_counter_wait -> %d  ctr %llu -> %llu\n", rc,
                    (unsigned long long)ctr_before, (unsigned long long)ctr_after);
        check(rc == SCAL_SUCCESS, "scal_host_fence_counter_wait returned SCAL_SUCCESS");
        check(ctr_after == ctr_before + 1, "host fence counter advanced by exactly 1");
    }

    // --- Ring-budget boundary: what actually limits a submission?
    // `pi` is a CUMULATIVE producer index that the stream masks to the ring
    // (`pi & (ring - 1)`), and a single submission's command buffer must fit in
    // the ring. The direct path keeps a `ring - 512` software margin (kOwnBudget).
    // `scal_host_fence_counter_wait(f, n, us)` is a DELTA wait: it adds n to the
    // fence's request counter and blocks until the hardware counter reaches it,
    // so each call below waits for exactly one new credit.
    // We probe three submissions, each in a FRESH ring buffer (`set_commands_buffer`
    // resets current_pi to 0 — printed below):
    //   * a block of ring - 512 bytes  -> fires (the budget)
    //   * a block of ring - 256 bytes  -> fires (the 512 is a margin)
    //   * pi = 2 * ring                -> does NOT fire (pi wraps: the stream masks
    //                                     it to the ring, so the block at offset 0
    //                                     is the only thing that would run)
    {
        // A buffer stays owned by the stream until the NEXT set_commands_buffer, so a
        // ring freed earlier is only released after its successor is installed.
        scal_buffer_handle_t stale = nullptr;
        auto run_block = [&](uint32_t block, uint32_t pi, const char* what) -> int {
            if (block < cmd_align || block > ring) return -1;
            scal_buffer_handle_t cb = nullptr;
            if (scal_allocate_buffer(host_pool, ring, &cb) != SCAL_SUCCESS) return -1;
            scal_buffer_info_t m{};
            if (scal_buffer_get_info(cb, &m) || !m.host_address) { scal_free_buffer(cb); return -1; }
            std::memset(m.host_address, 0, ring);
            if (scal_stream_set_commands_buffer(stream, cb) != SCAL_SUCCESS) {
                scal_free_buffer(cb);
                return -1;
            }
            if (stale) { scal_free_buffer(stale); stale = nullptr; }
            scal_stream_info_t sinfo2{};
            const unsigned pi_after_set =
                scal_stream_get_info(stream, &sinfo2) == SCAL_SUCCESS ? sinfo2.current_pi : 0u;
            char* b = static_cast<char*>(m.host_address);
            // A `sched_arc_cmd_nop_t` is 4 bytes: `opcode:5 | padding_count:27`, where
            // `padding_count` is the number of extra dwords the NOP skips. A zero word
            // is NOT a NOP — opcode 0 is FENCE_WAIT — so every 4-byte slot must be
            // written. Fill the block up to the final aligned slot with 4-byte NOPs,
            // then the LBW (12 B) and a NOP that pads the rest of the slot.
            const uint32_t lbw_off = block - cmd_align;
            for (uint32_t p = 0; p + 4 <= lbw_off; p += 4) {
                auto* n = reinterpret_cast<sched_arc_cmd_nop_t*>(b + p);
                n->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
                n->padding_count = 0;
            }
            auto* w = reinterpret_cast<sched_arc_cmd_lbw_write_t*>(b + lbw_off);
            w->opcode = SCHED_COMPUTE_ARC_CMD_LBW_WRITE;
            w->dst_addr = (uint32_t)sob_addr;
            w->src_data = 0x80000001u;
            {
                const uint32_t used = uint32_t(sizeof(sched_arc_cmd_lbw_write_t));
                auto* pad = reinterpret_cast<sched_arc_cmd_nop_t*>(b + lbw_off + used);
                pad->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
                pad->padding_count = (cmd_align - used) / 4 - 1;
            }
            __sync_synchronize();
            const uint64_t before = finfo.ctr ? *finfo.ctr : 0ull;
            int r = scal_stream_submit(stream, pi, sub_align);
            // Wait for ONE new credit (delta), bounded by a 2 s timeout.
            if (r == SCAL_SUCCESS) r = scal_host_fence_counter_wait(fence, 1, 2000000);
            const uint64_t after = finfo.ctr ? *finfo.ctr : 0ull;
            std::printf("  %-28s block=%u pi=%u (current_pi after set=%u): ctr %llu -> %llu, wait rc=%d\n",
                        what, block, pi, pi_after_set, (unsigned long long)before,
                        (unsigned long long)after, r);
            // Hand the buffer to `stale` so it is freed after the next
            // set_commands_buffer replaces it (on a timeout the stream may still own it).
            stale = cb;
            return r == SCAL_SUCCESS ? 0 : -1;
        };
        int rc512 = run_block(ring - 512, ring - 512, "ring - 512 (the budget)");
        check(rc512 == 0, "a submission of ring - 512 bytes advances the fence counter");
        int rc256 = run_block(ring - 256, ring - 256, "ring - 256");
        check(rc256 == 0, "a submission of ring - 256 bytes also advances it (the 512 is a software margin)");
        int rcwrap = run_block(256, 2 * ring, "pi = 2 * ring");
        check(rcwrap != 0, "pi = 2 * ring does not fire (pi is masked to the ring)");
        // Restore the original ring before freeing the last probe buffer.
        scal_stream_set_commands_buffer(stream, cmdbuf);
        if (stale) scal_free_buffer(stale);
    }

    scal_free_buffer(cmdbuf);
    synDeviceRelease(dev);
    synDestroy();

    std::printf("\n%s\n", g_fail ? "DRIFT -- see the DRIFT lines above" : "PASS -- ring submit, fence wait, and ring-budget boundary");
    return g_fail;
}
