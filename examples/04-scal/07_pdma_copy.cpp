// 07_pdma_copy.cpp -- ON-DEVICE: a hand-built PDMA (host<->device) round trip.
//
// PDMA is the host PCIe DMA engine: the `SCAL_PDMA_TX_DATA_GROUP` (H2D) and
// `SCAL_PDMA_RX_GROUP` (D2H) groups in the SCAL config. This demo builds the
// command buffer by hand -- no graph, no recipe, no synLaunch -- and checks the
// bytes that come back:
//
//   1. write a known 1024-byte pattern into a `host_shared` buffer (it has both a
//      host address and a device address, so the same buffer can be the DMA source
//      or destination);
//   2. H2D: copy that pattern to an `hbm_shared` buffer with a
//      `sched_arc_cmd_pdma_batch_transfer_t` in the PDMA TX data group;
//   3. D2H: copy it back from HBM into a second half of the host_shared buffer in
//      the PDMA RX group;
//   4. compare the read-back bytes against the pattern.
//
// **The two PDMA groups are independent queues.** In one submission the D2H can
// overtake the H2D and read stale bytes; the demo therefore submits the H2D, waits
// for its credit, then submits the D2H (the same two-sync pattern the direct path
// uses: `pdma_h2d_sync` then `pdma_d2h_sync`). The `--single-submit` flag shows the
// failure: both commands in one buffer, one fence wait, and the read-back is wrong.
//
// The PDMA command's completion is signalled by the command's own payload:
// `pay_data = 0x80000001` (the "+1 credit" SOB encoding) written to
// `pay_addr` (the host fence SOB). That is the same credit encoding the ring demo
// (06) uses.
//
// Needs a device (SynapseAI + libscal). Build and run via `./run_device.sh`, or:
//   g++ -std=c++17 -O2 -I headers/hcl -I headers/hl-thunk -I /usr/include/habanalabs \
//       07_pdma_copy.cpp -L /usr/lib/habanalabs -lSynapse -lscal -o /tmp/07_pdma_copy
//   SCAL_CONFIG_FILE_PATH=$PWD/headers/scal-g2m.json \
//   SCAL_CFG_FILE_PATH=$PWD/headers/scal-g2m.json /tmp/07_pdma_copy [module_id]
//
// Exit 0 = the H2D landed and the D2H read-back matches. Exit 1 = DRIFT / failure.

#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include "scal.h"
#include "gaudi2_arc_sched_packets.h"
#include "gaudi2_arc_eng_packets.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

static int g_fail = 0;

static void check(bool cond, const char* what) {
    if (cond) std::printf("  OK   %s\n", what);
    else { std::printf("  DRIFT %s\n", what); g_fail = 1; }
}

int main(int argc, char** argv) {
    int module_id = -1;
    bool single_submit = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--single-submit") == 0) single_submit = true;
        else module_id = std::atoi(argv[i]);
    }
    if (module_id < 0) {
        const char* v = std::getenv("HABANA_VISIBLE_MODULES");
        module_id = (v && *v) ? std::atoi(v) : 6;
    }

    if (synInitialize() != synSuccess) { std::fprintf(stderr, "synInitialize failed\n"); return 1; }
    synDeviceId dev = 0;
    synStatus st = synDeviceAcquireByModuleId(&dev, (synModuleId)module_id);
    if (st != synSuccess) {
        std::fprintf(stderr, "synDeviceAcquireByModuleId(%d) -> %d (8 = busy)\n", module_id, (int)st);
        synDestroy();
        return 1;
    }
    synDeviceInfoV2 info{};
    if (synDeviceGetInfoV2(dev, &info) != synSuccess) {
        std::fprintf(stderr, "synDeviceGetInfoV2 failed\n");
        synDeviceRelease(dev); synDestroy();
        return 1;
    }
    synStreamHandle sstream = nullptr;
    if (synStreamCreateGeneric(&sstream, dev, 0) != synSuccess) {
        std::fprintf(stderr, "synStreamCreateGeneric failed\n");
        synDeviceRelease(dev); synDestroy();
        return 1;
    }

    scal_handle_t scal = nullptr;
    if (scal_get_handle_from_fd((int)info.fd, &scal) != SCAL_SUCCESS || !scal) {
        std::fprintf(stderr, "scal_get_handle_from_fd failed\n");
        synDeviceRelease(dev); synDestroy();
        return 1;
    }
    scal_pool_handle_t host_pool = nullptr, hbm_pool = nullptr;
    scal_stream_handle_t stream = nullptr;
    scal_host_fence_counter_handle_t fence = nullptr;
    if (scal_get_pool_handle_by_name(scal, "host_shared", &host_pool) ||
        scal_get_pool_handle_by_name(scal, "hbm_shared", &hbm_pool) ||
        scal_get_stream_handle_by_name(scal, "mme_attention0", &stream) ||
        scal_get_host_fence_counter_handle_by_name(scal, "mme_attention_fence0", &fence)) {
        std::fprintf(stderr, "missing SCAL handles/pools (is SCAL_CONFIG_FILE_PATH set to scal-g2m.json?)\n");
        synDeviceRelease(dev); synDestroy();
        return 1;
    }

    // --- Ring in host_shared.
    const uint32_t ring = 65536;
    scal_buffer_handle_t cmdbuf = nullptr;
    if (scal_allocate_buffer(host_pool, ring, &cmdbuf) != SCAL_SUCCESS) return 1;
    scal_buffer_info_t rmem{};
    if (scal_buffer_get_info(cmdbuf, &rmem) || !rmem.host_address) return 1;
    std::memset(rmem.host_address, 0, ring);
    if (scal_stream_set_commands_buffer(stream, cmdbuf) != SCAL_SUCCESS) return 1;
    scal_stream_info_t sinfo{};
    if (scal_stream_get_info(stream, &sinfo) != SCAL_SUCCESS) return 1;
    const uint32_t sub_align = sinfo.submission_alignment ? sinfo.submission_alignment : 1;
    const uint32_t cmd_align = sinfo.command_alignment ? sinfo.command_alignment : 64;

    // --- Host fence counter and its SOB address.
    struct { scal_host_fence_counter_info_t info; unsigned char pad[512]; } fi{};
    if (scal_host_fence_counter_get_info(fence, &fi.info) != SCAL_SUCCESS) return 1;
    scal_so_pool_handle_t sos = nullptr;
    scal_so_pool_info soinfo{};
    if (scal_get_so_pool_handle_by_name(scal, "mme_attention_sos", &sos) ||
        scal_so_pool_get_info(sos, &soinfo) != SCAL_SUCCESS) return 1;
    const uint64_t host_sob_addr = soinfo.smBaseAddr + (uint64_t)fi.info.so_index * 4ull;

    // --- The host_shared staging buffer: host address AND device address.
    scal_buffer_handle_t stage = nullptr;
    if (scal_allocate_buffer(host_pool, 4096, &stage) != SCAL_SUCCESS) return 1;
    scal_buffer_info_t sbi{};
    if (scal_buffer_get_info(stage, &sbi) || !sbi.host_address || !sbi.device_address) {
        std::fprintf(stderr, "staging buffer has no host/device address\n");
        return 1;
    }
    // --- The hbm_shared target buffer: device address only.
    scal_buffer_handle_t devbuf = nullptr;
    if (scal_allocate_buffer(hbm_pool, 4096, &devbuf) != SCAL_SUCCESS) return 1;
    scal_buffer_info_t dbi{};
    if (scal_buffer_get_info(devbuf, &dbi) || !dbi.device_address) return 1;

    // --- Fill the pattern: 1024 bytes, value = (i*7+3) & 0xff.
    const uint32_t N = 1024;
    std::memset(sbi.host_address, 0, 4096);
    uint8_t* src = static_cast<uint8_t*>(sbi.host_address);
    for (uint32_t i = 0; i < N; ++i) src[i] = (uint8_t)(i * 7 + 3);
    std::printf("pattern: %02x %02x %02x %02x ... (1024 B)\n", src[0], src[1], src[2], src[3]);

    // --- Build the ring.
    uint32_t pi = 0;
    char* ringp = static_cast<char*>(rmem.host_address);
    auto emit = [&](const void* data, uint32_t bytes) {
        const uint32_t rem = cmd_align - (pi % cmd_align);
        if (rem < bytes) {
            auto* nop = reinterpret_cast<sched_arc_cmd_nop_t*>(ringp + pi);
            nop->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
            nop->padding_count = rem / 4 - 1;
            pi += rem;
        }
        std::memcpy(ringp + pi, data, bytes);
        pi += bytes;
    };
    // One PDMA transfer: a `sched_arc_cmd_pdma_batch_transfer_t` header (16 B) followed
    // by `batch_count` `sched_arc_pdma_commands_params_t` entries (20 B each). The
    // completion payload writes 0x80000001 (+1 credit) to the host fence SOB.
    auto pdma = [&](uint32_t group, uint32_t dir, uint64_t s, uint64_t d, uint32_t bytes) {
        struct __attribute__((aligned(4), packed)) Cmd {
            sched_arc_cmd_pdma_batch_transfer_t hdr;
            sched_arc_pdma_commands_params_t p[1];
        } cmd{};
        cmd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
        cmd.hdr.engine_group_type = group;
        cmd.hdr.watch_dog_sig_value = 0;
        cmd.hdr.signal_to_cg = 0;
        cmd.hdr.workload_type = ENG_PDMA_ARC_CMD_BATCH_NO_FRAGMENTATION;
        cmd.hdr.stream_ctxt_id = dir;          // [1:0] = sched_arc_pdma_dir_t
        cmd.hdr.api_id = 0;
        cmd.hdr.has_payload = 1;
        cmd.hdr.batch_count = 1;
        cmd.hdr.pay_data = 0x80000001u;
        cmd.hdr.pay_addr = uint32_t(host_sob_addr);
        cmd.p[0].transfer_size = bytes;
        cmd.p[0].src_addr = s;
        cmd.p[0].dst_addr = d;
        emit(&cmd, sizeof(cmd));
        std::printf("  PDMA group=%u dir=%u %u B: 0x%llx -> 0x%llx\n", group, dir, bytes,
                    (unsigned long long)s, (unsigned long long)d);
    };
    auto pad_and_submit = [&](uint32_t credits) -> int {
        const uint32_t rem = cmd_align - (pi % cmd_align);
        if (rem && rem < cmd_align) {
            auto* nop = reinterpret_cast<sched_arc_cmd_nop_t*>(ringp + pi);
            nop->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
            nop->padding_count = rem / 4 - 1;
            pi += rem;
        }
        __sync_synchronize();
        // pi is a CUMULATIVE producer index; the ring wraps at `ring` bytes.
        int rc = scal_stream_submit(stream, pi & (ring - 1), sub_align);
        if (rc != SCAL_SUCCESS) return rc;
        return scal_host_fence_counter_wait(fence, credits, 2000000);
    };

    const uint64_t stage_dev = sbi.device_address;
    const uint64_t dev_addr = dbi.device_address;
    const uint64_t back_dev = sbi.device_address + 2048;   // second half of the staging buffer

    if (single_submit) {
        // Both commands in ONE submission, one fence wait. The two PDMA groups are
        // independent queues, so the D2H can overtake the H2D.
        pdma(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, stage_dev, dev_addr, N);
        pdma(SCAL_PDMA_RX_GROUP, PDMA_DIR_DEV2HOST, dev_addr, back_dev, N);
        int rc = pad_and_submit(2);
        std::printf("single-submit: submit+wait(2) -> %d\n", rc);
    } else {
        // Order the two transfers with a host wait between them (the direct path's
        // pdma_h2d_sync then pdma_d2h_sync pattern).
        pdma(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, stage_dev, dev_addr, N);
        int rc = pad_and_submit(1);
        check(rc == SCAL_SUCCESS, "H2D submit + wait(1) returned SCAL_SUCCESS");
        if (rc == SCAL_SUCCESS) {
            pdma(SCAL_PDMA_RX_GROUP, PDMA_DIR_DEV2HOST, dev_addr, back_dev, N);
            rc = pad_and_submit(1);
            check(rc == SCAL_SUCCESS, "D2H submit + wait(1) returned SCAL_SUCCESS");
        }
    }

    // --- Read back: the second half of the staging buffer, after the D2H.
    const uint8_t* out = src + 2048;
    bool ok = true;
    for (uint32_t i = 0; i < N; ++i) {
        uint8_t want = (uint8_t)(i * 7 + 3);
        if (out[i] != want) {
            if (ok) std::printf("  first mismatch at %u: got %02x want %02x\n", i, out[i], want);
            ok = false;
            break;
        }
    }
    std::printf("read-back: %02x %02x %02x %02x ...\n", out[0], out[1], out[2], out[3]);

    if (single_submit) {
        // The single-submit path is expected to be WRONG (that is the point of the flag).
        std::printf("%s\n", ok ? "UNEXPECTED -- single submission happened to order correctly"
                               : "EXPECTED -- single submission raced (D2H overtook H2D)");
        scal_free_buffer(cmdbuf);
        scal_free_buffer(stage);
        scal_free_buffer(devbuf);
        synStreamDestroy(sstream);
        synDeviceRelease(dev); synDestroy();
        return ok ? 1 : 0;
    }

    check(ok, "read-back matches the staged pattern (D2H copied the H2D bytes)");

    synStreamDestroy(sstream);
    scal_free_buffer(cmdbuf);
    scal_free_buffer(stage);
    scal_free_buffer(devbuf);
    synDeviceRelease(dev);
    synDestroy();

    std::printf("\n%s\n", g_fail ? "DRIFT -- see the DRIFT lines above"
                                 : "PASS -- PDMA H2D and D2H round trip verified");
    return g_fail;
}
