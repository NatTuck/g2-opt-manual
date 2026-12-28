// 08_mme_gemm.cpp -- ON-DEVICE: a hand-built MME descriptor, dispatched from a bare
// SCAL ring, that computes a bit-exact BF16 GEMM. No graph compiler, no recipe.
//
// This is the MME counterpart to the direct TPC launch in
// `examples/02-tpc/lane_device.cpp`. It builds the **182-dword MME descriptor** by
// field name from the vendored `block_mme_ctrl_lo` register structs (so the offsets
// are the hardware's, not copied constants), writes it into an engine-0 QMAN program,
// dispatches the program on the `mme_attention0` stream through a hand-built command
// ring, waits for the host fence, and checks the result:
//
//   C[M, N] = A[M, K] @ B[K, N]     (BF16 in, BF16 out, M=16 K=256 N=512)
//
// **What the demo establishes on silicon:**
//
//   * The **182-dword descriptor** is exactly the 182 words the register block
//     `block_mme_ctrl_lo` holds between `arch_base_addr` (offset 8) and the end of
//     `arch_non_tensor_end` (offset 736): `sizeof(block_mme_ctrl_lo) == 4096`, and the
//     descriptor is the first `736 - 8 = 728 = 182 * 4` bytes of it. The program
//     writes those 182 words as one `PACKET_WREG_BULK` at `0xB008`, then `cmd`
//     (`0xB004`) = `0x3ff`, then a terminating `PACKET_NOP` with `swtc=1`.
//   * The **descriptor's own sync object** (`arch_sync_obj_dw0/addr0/val0`, words 80..84)
//     writes `0x80000001` (+1 credit) to the host fence SOB when the GEMM completes:
//     the descriptor's completion is *inside the descriptor*, not a separate packet.
//   * A **`PACKET_MSG_LONG` with `op=1`** placed before and after the descriptor
//     writes two 50 MHz hardware timestamps into HBM (the direct path's tick profiler
//     instrument); the read-back `end - start` is printed.
//
// The descriptor's shape (a 4w1h BF16 GEMM: `trans_a=1`, `trans_b=0`, `agu_reads_a=1`,
// `agu_reads_b=0x1e`, `double_accums=1`, `store_en0=1`, `dtype_in/out=BF16`) is the
// `make_attn_pv_4w1h_single` layout from GaudiRun (`src/direct_mme.cpp:331`, Apache-2.0).
//
// Needs a device (SynapseAI + libscal). Build and run via `./run_device.sh`, or:
//   g++ -std=c++17 -O2 -I headers/hcl -I headers/hl-thunk \
//       -I headers/synapseai-core -I headers/compat -I /usr/include/habanalabs \
//       08_mme_gemm.cpp -L /usr/lib/habanalabs -lSynapse -lscal -o /tmp/08_mme_gemm
//   SCAL_CONFIG_FILE_PATH=$PWD/headers/scal-g2m.json \
//   SCAL_CFG_FILE_PATH=$PWD/headers/scal-g2m.json /tmp/08_mme_gemm [module_id]
//
// `--no-anchor` is the negative control: the anchor graph is skipped and the direct
// dispatch then never signals the fence and the device reports a critical error
// (expected to FAIL).
//
// Exit 0 = the fence fired, C == A*B (max abs diff 0), and both timestamps are sane.

#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include "scal.h"
#include "gaudi2_arc_sched_packets.h"
#include "gaudi2_arc_eng_packets.h"
#include "gaudi2_packets.h"
#include "gaudi2/asic_reg_structs/mme_ctrl_lo_regs.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <array>
#include <cmath>
#include <vector>

static int g_fail = 0;

static void check(bool cond, const char* what) {
    if (cond) std::printf("  OK   %s\n", what);
    else { std::printf("  DRIFT %s\n", what); g_fail = 1; }
}

static int fail(const char* m) {
    std::fprintf(stderr, "[FAIL] %s\n", m);
    return 1;
}

// --- QMAN packet emitters (the engine's command buffer is a sequence of these). ---
static void push_reg(std::vector<char>& raw, uint16_t addr, uint32_t val,
                     bool eng_barrier = false, bool msg_barrier = true) {
    const size_t off = raw.size();
    raw.resize(off + sizeof(packet_wreg32), 0);
    auto* p = reinterpret_cast<packet_wreg32*>(raw.data() + off);
    p->opcode = PACKET_WREG_32;
    p->msg_barrier = msg_barrier ? 1 : 0;
    p->reg_offset = addr;
    p->value = val;
    p->eng_barrier = eng_barrier ? 1 : 0;
}

static void push_regs_bulk(std::vector<char>& raw, uint16_t addr, const uint32_t* words,
                           uint32_t count, bool eng_barrier, bool msg_barrier = true) {
    uint32_t i = 0;
    if ((addr & 7) == 4 && count >= 3) {
        push_reg(raw, addr, words[0], eng_barrier, msg_barrier);
        i = 1;
    }
    if (((addr + i * 4) & 7) == 0 && count - i >= 2) {
        const uint32_t pairs = (count - i) / 2;
        const size_t off = raw.size();
        raw.resize(off + sizeof(packet_wreg_bulk) + size_t(pairs) * 8, 0);
        auto* p = reinterpret_cast<packet_wreg_bulk*>(raw.data() + off);
        p->size64 = pairs;
        p->opcode = PACKET_WREG_BULK;
        p->msg_barrier = msg_barrier ? 1 : 0;
        p->eng_barrier = eng_barrier ? 1 : 0;
        p->reg_offset = uint16_t(addr + i * 4);
        std::memcpy(raw.data() + off + sizeof(packet_wreg_bulk), words + i, size_t(pairs) * 8);
        i += pairs * 2;
    }
    for (; i < count; ++i)
        push_reg(raw, uint16_t(addr + i * 4), words[i], i == 0 && eng_barrier, msg_barrier);
}

static void push_finish(std::vector<char>& raw, bool eng_barrier = true, bool msg_barrier = true) {
    const size_t off = raw.size();
    raw.resize(off + sizeof(packet_nop), 0);
    auto* p = reinterpret_cast<packet_nop*>(raw.data() + off);
    p->opcode = PACKET_NOP;
    p->eng_barrier = eng_barrier ? 1 : 0;
    p->msg_barrier = msg_barrier ? 1 : 0;
    p->swtc = 1;
}

// A `PACKET_MSG_LONG` with op=1 writes the QMAN's 32-bit 50 MHz hardware timestamp to
// `addr` (HBM). It is the direct path's tick-profiler instrument.
static void push_timestamp(std::vector<char>& raw, uint64_t addr, bool eng_barrier) {
    const size_t off = raw.size();
    raw.resize(off + sizeof(packet_msg_long), 0);
    auto* ml = reinterpret_cast<packet_msg_long*>(raw.data() + off);
    ml->value = 0u;
    ml->opcode = PACKET_MSG_LONG;
    ml->op = 1u;
    ml->weakly_ordered = 1u;
    ml->eng_barrier = eng_barrier ? 1u : 0u;
    ml->msg_barrier = 0u;
    ml->addr = addr;
}

// --- The descriptor: build the 182-dword MME descriptor from the register structs. ---
// `block_mme_ctrl_lo` is the full 4096-byte register block; the descriptor the QMAN
// program writes is the 182 words from `arch_base_addr` (offset 8) through the end of
// `arch_non_tensor_end` (offset 736). Fields are set by name; the hardware layout
// comes from the vendored header, not from hand-counted offsets.
static std::array<uint32_t, 182> make_mme_desc(uint32_t M, uint32_t K, uint32_t N,
                                               uint64_t a, uint64_t b, uint64_t c,
                                               uint32_t sob_addr32) {
    using namespace gaudi2;
    auto assoc = [](uint32_t x, uint32_t y, uint32_t z) -> uint32_t {
        return (x & 7u) | ((y & 7u) << 3) | ((z & 7u) << 6);
    };

    block_mme_ctrl_lo reg{};
    std::memset(&reg, 0, sizeof(reg));

    // Base addresses: A, B, C (COUT0); COUT1 unused.
    reg.arch_base_addr.a_low.v = uint32_t(a);
    reg.arch_base_addr.a_high.v = uint32_t(a >> 32);
    reg.arch_base_addr.b_low.v = uint32_t(b);
    reg.arch_base_addr.b_high.v = uint32_t(b >> 32);
    reg.arch_base_addr.cout0_low.v = uint32_t(c);
    reg.arch_base_addr.cout0_high.v = uint32_t(c >> 32);

    // Brains: all four AGU pairs enabled (master + slave), loop_mask 0.
    auto& nts = reg.arch_non_tensor_start;
    nts.brains_low.a_master_en = 1;         nts.brains_low.a_slave_en = 1;
    nts.brains_low.b_master_en = 1;         nts.brains_low.b_slave_en = 1;
    nts.brains_low.agu_cout0_master_en = 1; nts.brains_low.agu_cout0_slave_en = 1;
    nts.brains_low.agu_cout1_master_en = 1; nts.brains_low.agu_cout1_slave_en = 1;
    nts.brains_high.eu_master_en = 1;       nts.brains_high.eu_slave_en = 1;
    nts.brains_high.ap_master_en = 1;       nts.brains_high.ap_slave_en = 1;
    nts.brains_high.shuffle_a = 1;
    nts.brains_high.sba_cache_en = 1;       nts.brains_high.sbb_cache_en = 1;

    // Header: A transposed (row-major A[M,K]), B not transposed (row-major B[K,N]),
    // AGU read patterns, double accumulation, store COUT0, BF16 in and out.
    nts.header_low.trans_a = 1;
    nts.header_low.trans_b = 0;
    nts.header_low.agu_reads_a = 0x01;
    nts.header_low.agu_reads_b = 0x1E;
    nts.header_low.double_accums = 1;
    nts.header_low.store_en0 = 1;
    nts.header_low.data_type_in = 9;    // BF16
    nts.header_low.data_type_cout = 9;  // BF16
    nts.header_high.partial_height_loop_a = 1;  // kLoopConv0 (M loop)
    nts.header_high.partial_height_loop_b = 2;  // kLoopConv1 (N loop)

    // Crossbar EU control: the 4w1h master/slave configuration.
    nts.eus_master._raw = 0x10759C3Fu;
    nts.eus_slave._raw  = 0x10359CBFu;

    // Tensors A[M,K], B[K,N], COUT[M,N].
    const uint32_t a_mat = M * K, b_mat = K * N, c_mat = M * N;
    for (int i = 0; i < 5; ++i) reg.arch_tensor_a.valid_elements[i]._raw = (i == 0) ? K : a_mat;
    for (int i = 0; i < 5; ++i) reg.arch_tensor_a.loop_stride[i]._raw = (i >= 3) ? a_mat : 0u;
    for (int i = 0; i < 4; ++i) reg.arch_tensor_a.roi_size[i]._raw = (i == 0) ? K : a_mat;
    for (int i = 0; i < 4; ++i) reg.arch_tensor_a.spatial_strides[i]._raw = (i == 0) ? 2u * K : a_mat;

    for (int i = 0; i < 5; ++i) reg.arch_tensor_b.valid_elements[i]._raw = (i == 0) ? N : b_mat;
    for (int i = 0; i < 5; ++i) reg.arch_tensor_b.loop_stride[i]._raw = (i == 0) ? 512u : ((i >= 3) ? b_mat : 0u);
    for (int i = 0; i < 4; ++i) reg.arch_tensor_b.roi_size[i]._raw = (i == 0) ? 64u : b_mat;
    for (int i = 0; i < 4; ++i) reg.arch_tensor_b.spatial_strides[i]._raw = (i == 0) ? N : b_mat;

    for (int i = 0; i < 5; ++i) reg.arch_tensor_cout.valid_elements[i]._raw = (i == 0) ? N : c_mat;
    for (int i = 0; i < 5; ++i) reg.arch_tensor_cout.loop_stride[i]._raw = (i == 0) ? 512u : ((i >= 3) ? c_mat : 0u);
    for (int i = 0; i < 4; ++i) reg.arch_tensor_cout.roi_size[i]._raw = (i == 0) ? 256u : c_mat;
    for (int i = 0; i < 4; ++i) reg.arch_tensor_cout.spatial_strides[i]._raw = (i == 0) ? N : c_mat;

    // Sync object: master waits for slave; per-GEMM signal +1 on color 0 to `sob_addr32`.
    reg.arch_sync_obj_dw0._raw = 0x0001BF7Fu;
    reg.arch_sync_obj_addr0.v = sob_addr32;
    reg.arch_sync_obj_val0._raw = 0x80000001u;
    reg.arch_sync_obj_val1._raw = 0x80000001u;

    // AGU_IN: SB0 = A rows {0, K}; SB{2,3,4,1} x {master,slave} = B columns 0..448
    // (64 BF16 columns per stream, 4 streams x 2 halves).
    reg.arch_agu_in0_slave.roi_base_offset[1]._raw = K;
    constexpr uint32_t kBSbs[4] = {2u, 3u, 4u, 1u};
    block_mme_agu_core* in_cores[5][2] = {
        {&reg.arch_agu_in0_master, &reg.arch_agu_in0_slave},
        {&reg.arch_agu_in1_master, &reg.arch_agu_in1_slave},
        {&reg.arch_agu_in2_master, &reg.arch_agu_in2_slave},
        {&reg.arch_agu_in3_master, &reg.arch_agu_in3_slave},
        {&reg.arch_agu_in4_master, &reg.arch_agu_in4_slave},
    };
    for (uint32_t sl = 0u; sl < 2u; ++sl)
        for (uint32_t i = 0u; i < 4u; ++i)
            in_cores[kBSbs[i]][sl]->roi_base_offset[0]._raw = (sl * 4u + i) * 64u;
    reg.arch_a_ss.minus_1 = ((M + 1u) / 2u) - 1u;
    reg.arch_b_ss.minus_1 = K - 1u;

    // AGU_COUT: 4w1h master columns {0, 128}, slave columns {256, 384}.
    reg.arch_agu_cout0_master.roi_base_offset[0]._raw = 0u;
    reg.arch_agu_cout1_master.roi_base_offset[0]._raw = 128u;
    reg.arch_agu_cout0_slave.roi_base_offset[0]._raw = 256u;
    reg.arch_agu_cout1_slave.roi_base_offset[0]._raw = 384u;
    reg.arch_cout_ss.minus_1 = M - 1u;

    // Non-tensor tail: CONV dimension associations, OUTER_LOOP, rate limiter.
    reg.arch_non_tensor_end.conv_low._raw = assoc(1u, 5u, 1u) | (assoc(5u, 0u, 0u) << 16);
    reg.arch_non_tensor_end.conv_high._raw = assoc(5u, 5u, 2u) | (assoc(5u, 5u, 3u) << 16);
    reg.arch_non_tensor_end.outer_loop._raw = assoc(5u, 5u, 4u);
    reg.arch_non_tensor_end.rate_limiter._raw = 0x00040404u;

    std::array<uint32_t, 182> words{};
    std::memcpy(words.data(), reinterpret_cast<const char*>(&reg) + 8, 182 * 4);
    return words;
}


// run_direct_anchor -- one tiny Synapse graph with both an MME node (`gemm`) and a TPC
// node (`add_fwd_bf16`), the same anchor the direct path runs before its first plan.
// It initialises both engines' ARC static recipe state; the direct dispatch below does
// not work without it (measured: without the anchor the fence never fires and the
// device reports a critical error). See `examples/02-tpc/lane_device.cpp` for the TPC
// half of the same requirement.
static int run_anchor(synDeviceId dev, synStreamHandle stream) {
    synGraphHandle g = nullptr;
    if (synGraphCreate(&g, synDeviceGaudi2) != synSuccess) return 1;

    auto mk = [&](const char* name, unsigned s0, unsigned s1, synTensor* out) -> bool {
        if (synTensorHandleCreate(out, g, DATA_TENSOR, name) != synSuccess) return false;
        synTensorGeometry geo{};
        geo.dims = 2;
        geo.sizes[0] = s0;
        geo.sizes[1] = s1;
        if (synTensorSetGeometry(*out, &geo, synGeometrySizes) != synSuccess) return false;
        if (synTensorSetDeviceDataType(*out, syn_type_bf16) != synSuccess) return false;
        synSectionHandle sec = nullptr;
        if (synSectionCreate(&sec, 0, g) != synSuccess) return false;
        if (synSectionSetPersistent(sec, true) != synSuccess) return false;
        if (synTensorAssignToSection(*out, sec, 0) != synSuccess) return false;
        synSectionDestroy(sec);
        return true;
    };

    synTensor a = nullptr, b = nullptr, c = nullptr, d = nullptr;
    if (!mk("a", 128, 64, &a) || !mk("b", 128, 128, &b) ||
        !mk("c", 128, 64, &c) || !mk("d", 128, 64, &d))
        return 1;

    synTensor gi[2] = {a, b}, go[1] = {c};
    synGEMMParams gp(false, false);
    if (synNodeCreate(g, gi, go, 2, 1, &gp, sizeof(gp), "gemm", "gemm0", nullptr, nullptr) != synSuccess)
        return 1;
    synTensor ti[2] = {c, a}, to[1] = {d};
    if (synNodeCreate(g, ti, to, 2, 1, nullptr, 0, "add_fwd_bf16", "add0", nullptr, nullptr) != synSuccess)
        return 1;

    synRecipeHandle r = nullptr;
    if (synGraphCompile(&r, g, "direct_anchor", nullptr) != synSuccess) return 1;

    const char* names[4] = {"a", "b", "c", "d"};
    uint64_t ids[4] = {};
    if (synTensorRetrieveIds(r, names, ids, 4) != synSuccess) return 1;

    const uint64_t bytes[4] = {64 * 128 * 2, 128 * 128 * 2, 64 * 128 * 2, 64 * 128 * 2};
    uint64_t addrs[4] = {};
    for (int i = 0; i < 4; ++i)
        if (synDeviceMalloc(dev, bytes[i], 0, 0, &addrs[i]) != synSuccess) return 1;

    const unsigned sz0[4] = {128, 128, 128, 128};
    const unsigned sz1[4] = {64, 128, 64, 64};
    synLaunchTensorInfo li[4];
    std::memset(li, 0, sizeof(li));
    for (int i = 0; i < 4; ++i) {
        li[i].tensorName = names[i];
        li[i].tensorType = DATA_TENSOR;
        li[i].tensorId = ids[i];
        li[i].pTensorAddress = addrs[i];
        li[i].tensorSize[0] = sz0[i];
        li[i].tensorSize[1] = sz1[i];
    }

    uint64_t ws_size = 0;
    synWorkspaceGetSize(&ws_size, r);
    uint64_t ws = 0;
    if (ws_size && synDeviceMalloc(dev, ws_size, 0, 0, &ws) != synSuccess) return 1;

    synStatus st = synLaunch(stream, li, 4, ws, r, 0);
    if (st == synSuccess) st = synStreamSynchronize(stream);

    if (ws) synDeviceFree(dev, ws, 0);
    for (int i = 0; i < 4; ++i) synDeviceFree(dev, addrs[i], 0);
    synRecipeDestroy(r);
    synGraphDestroy(g);
    return st == synSuccess ? 0 : 1;
}

int main(int argc, char** argv) {
    int module_id = -1;
    bool no_anchor = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-anchor") == 0) no_anchor = true;
        else if (argv[i][0] == '-' && argv[i][1] == '-') {
            std::fprintf(stderr, "unknown option %s\n", argv[i]);
            return 1;
        } else module_id = std::atoi(argv[i]);
    }
    if (module_id < 0) {
        const char* v = std::getenv("HABANA_VISIBLE_MODULES");
        module_id = (v && *v) ? std::atoi(v) : 6;
    }

    if (synInitialize() != synSuccess) return fail("synInitialize");
    synDeviceId dev = 0;
    synStatus st = synDeviceAcquireByModuleId(&dev, (synModuleId)module_id);
    if (st != synSuccess) {
        std::fprintf(stderr, "synDeviceAcquireByModuleId(%d) -> %d (8 = busy; retry on an idle module)\n",
                     module_id, (int)st);
        synDestroy();
        return 1;
    }
    synDeviceInfoV2 info{};
    if (synDeviceGetInfoV2(dev, &info) != synSuccess) return fail("synDeviceGetInfoV2");
    synStreamHandle sstream = nullptr;
    if (synStreamCreateGeneric(&sstream, dev, 0) != synSuccess) return fail("synStreamCreateGeneric");

    // The anchor: one tiny Synapse graph so both engines have static recipe state.
    // `--no-anchor` is the negative control: the direct dispatch then never signals
    // the fence and the device reports a critical error.
    if (no_anchor) {
        std::printf("  --no-anchor: skipping the anchor graph (negative control)\n");
    } else {
        if (run_anchor(dev, sstream) != 0) return fail("anchor graph");
    }

    scal_handle_t scal = nullptr;
    if (scal_get_handle_from_fd((int)info.fd, &scal) != SCAL_SUCCESS || !scal)
        return fail("scal_get_handle_from_fd");

    scal_pool_handle_t host_pool = nullptr, hbm_pool = nullptr;
    scal_stream_handle_t stream = nullptr;
    scal_host_fence_counter_handle_t fence = nullptr;
    if (scal_get_pool_handle_by_name(scal, "host_shared", &host_pool) ||
        scal_get_pool_handle_by_name(scal, "hbm_shared", &hbm_pool) ||
        scal_get_stream_handle_by_name(scal, "mme_attention0", &stream) ||
        scal_get_host_fence_counter_handle_by_name(scal, "mme_attention_fence0", &fence))
        return fail("SCAL handles/pools (is SCAL_CONFIG_FILE_PATH set to scal-g2m.json?)");

    // --- Ring in host_shared.
    const uint32_t ring = 65536;
    scal_buffer_handle_t cmdbuf = nullptr;
    if (scal_allocate_buffer(host_pool, ring, &cmdbuf) != SCAL_SUCCESS) return fail("ring alloc");
    scal_buffer_info_t rmem{};
    if (scal_buffer_get_info(cmdbuf, &rmem) || !rmem.host_address) return fail("ring info");
    std::memset(rmem.host_address, 0, ring);
    if (scal_stream_set_commands_buffer(stream, cmdbuf) != SCAL_SUCCESS) return fail("set_commands_buffer");
    scal_stream_info_t sinfo{};
    if (scal_stream_get_info(stream, &sinfo) != SCAL_SUCCESS) return fail("stream info");
    const uint32_t sub_align = sinfo.submission_alignment ? sinfo.submission_alignment : 1;
    const uint32_t cmd_align = sinfo.command_alignment ? sinfo.command_alignment : 64;

    // --- Host fence counter and its SOB address.
    struct { scal_host_fence_counter_info_t info; unsigned char pad[512]; } fi{};
    if (scal_host_fence_counter_get_info(fence, &fi.info) != SCAL_SUCCESS) return fail("fence info");
    scal_so_pool_handle_t sos = nullptr;
    scal_so_pool_info soinfo{};
    if (scal_get_so_pool_handle_by_name(scal, "mme_attention_sos", &sos) ||
        scal_so_pool_get_info(sos, &soinfo) != SCAL_SUCCESS)
        return fail("SOB pool info");
    const uint64_t host_sob_addr = soinfo.smBaseAddr + (uint64_t)fi.info.so_index * 4ull;

    // --- The problem: C[16, 512] = A[16, 256] @ B[256, 512], BF16.
    const uint32_t M = 16, K = 256, N = 512;
    const size_t ab = size_t(M) * K * 2, bb = size_t(K) * N * 2, cb = size_t(M) * N * 2;
    uint64_t dA = 0, dB = 0, dC = 0, dTick = 0;
    if (synDeviceMalloc(dev, ab, 0, 0, &dA) != synSuccess) return fail("malloc A");
    if (synDeviceMalloc(dev, bb, 0, 0, &dB) != synSuccess) return fail("malloc B");
    if (synDeviceMalloc(dev, cb, 0, 0, &dC) != synSuccess) return fail("malloc C");
    if (synDeviceMalloc(dev, 256, 0, 0, &dTick) != synSuccess) return fail("malloc tick");

    auto f2bf = [](float f) -> uint16_t { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t(u >> 16); };
    auto bf2f = [](uint16_t b) -> float { uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; };
    std::vector<uint16_t> hA(size_t(M) * K), hB(size_t(K) * N), hC(size_t(M) * N, 0xDEADu);
    uint32_t rng = 0x12345678u;
    auto xr = [&]() -> uint32_t { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (auto& x : hA) x = f2bf(float(int(xr() % 7) - 3));
    for (auto& x : hB) x = f2bf(float(int(xr() % 7) - 3));

    void* hst = nullptr;
    auto upload = [&](const void* src, size_t bytes, uint64_t dst) -> bool {
        if (synHostMalloc(dev, bytes, 0, &hst) != synSuccess) return false;
        std::memcpy(hst, src, bytes);
        if (synMemCopyAsync(sstream, (uint64_t)hst, bytes, dst, HOST_TO_DRAM) != synSuccess) return false;
        if (synStreamSynchronize(sstream) != synSuccess) return false;
        synHostFree(dev, hst, 0);
        hst = nullptr;
        return true;
    };
    uint32_t zeros[64] = {};
    if (!upload(hA.data(), ab, dA) || !upload(hB.data(), bb, dB) ||
        !upload(hC.data(), cb, dC) || !upload(zeros, 256, dTick))
        return fail("input upload");

    // --- Build the MME program for engine 0; engine 1 gets a bare terminating NOP.
    //     Program 0: timestamp, the 182-word descriptor at 0xB008, cmd (0xB004) = 0x3ff,
    //     timestamp, terminating NOP (swtc=1).
    auto w = make_mme_desc(M, K, N, dA, dB, dC, (uint32_t)host_sob_addr);
    std::vector<std::vector<char>> progs(2);
    push_timestamp(progs[0], dTick, /*eng_barrier=*/false);
    push_regs_bulk(progs[0], 0xb008, w.data(), 182, /*eng_barrier=*/false, /*msg_barrier=*/true);
    push_reg(progs[0], 0xb004, 0x3ff, false, true);
    push_timestamp(progs[0], dTick + 4, /*eng_barrier=*/false);
    push_finish(progs[0], true, true);
    push_finish(progs[1], false, true);
    std::printf("descriptor: 182 words (%zu B), program 0 = %zu B, program 1 = %zu B\n",
                size_t(182) * 4, progs[0].size(), progs[1].size());

    std::vector<char> code;
    std::vector<uint32_t> offsets(2);
    for (int i = 0; i < 2; ++i) {
        code.resize((code.size() + 63) & ~size_t(63), 0);
        offsets[i] = uint32_t(code.size());
        code.insert(code.end(), progs[i].begin(), progs[i].end());
    }
    code.resize((code.size() + 255) & ~size_t(255), 0);

    // --- ECB meta (host_shared, needs a core address) and the code (hbm_shared).
    scal_buffer_handle_t meta_buf = nullptr, code_buf = nullptr;
    if (scal_allocate_aligned_buffer(host_pool, 512, 256, &meta_buf) != SCAL_SUCCESS)
        return fail("meta alloc");
    if (scal_allocate_aligned_buffer(hbm_pool, code.size(), 256, &code_buf) != SCAL_SUCCESS)
        return fail("code alloc");
    scal_buffer_info_t mbi{}, cbi{};
    if (scal_buffer_get_info(meta_buf, &mbi) || !mbi.host_address || !mbi.core_address)
        return fail("meta info");
    if (scal_buffer_get_info(code_buf, &cbi) || !cbi.device_address) return fail("code info");

    {
        char* md = static_cast<char*>(mbi.host_address);
        std::memset(md, 0, 512);
        for (uint32_t part = 0; part < 2; ++part) {
            auto* sz = reinterpret_cast<eng_arc_cmd_list_size_t*>(md + 256 * part);
            sz->cmd_type = ECB_CMD_LIST_SIZE;
            sz->topology_start = 1;
            sz->list_size = 256;
        }
        auto* dyn = reinterpret_cast<eng_arc_cmd_nop_t*>(md + 4);
        dyn->cmd_type = ECB_CMD_NOP;
        dyn->switch_cq = 1;
        dyn->yield = 1;
        dyn->padding = 62;
        auto* entries = reinterpret_cast<eng_arc_cmd_static_desc_v2_t*>(md + 260);
        for (uint32_t i = 0; i < 2; ++i) {
            entries[i].cmd_type = ECB_CMD_STATIC_DESC_V2;
            entries[i].cpu_index = i;
            entries[i].addr_index = 6;
            entries[i].size = uint32_t(progs[i].size());
            entries[i].addr_offset = offsets[i];
            entries[i].yield = (i == 1) ? 1 : 0;
        }
        const uint32_t used = 4 + 2 * uint32_t(sizeof(*entries));
        auto* pad = reinterpret_cast<eng_arc_cmd_nop_t*>(md + 256 + used);
        pad->cmd_type = ECB_CMD_NOP;
        pad->padding = (256 - used) / 4 - 1;
    }
    {
        void* chost = nullptr;
        if (synHostMalloc(dev, code.size(), 0, &chost) != synSuccess) return fail("code host");
        std::memcpy(chost, code.data(), code.size());
        if (synMemCopyAsync(sstream, (uint64_t)chost, code.size(), cbi.device_address, HOST_TO_DRAM) != synSuccess)
            return fail("code upload");
        if (synStreamSynchronize(sstream) != synSuccess) return fail("code sync");
        synHostFree(dev, chost, 0);
    }

    // --- The ring: reset the SOB, point recipe base 6 at the code buffer, dispatch
    //     the ECB list to the MME compute group.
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
    {
        sched_arc_cmd_lbw_write_t lw{};
        lw.opcode = SCHED_COMPUTE_ARC_CMD_LBW_WRITE;
        lw.dst_addr = uint32_t(host_sob_addr);
        lw.src_data = 0;
        emit(&lw, sizeof(lw));
    }
    {
        struct {
            sched_arc_cmd_update_recipe_base_v2_t command;
            uint64_t address;
        } update{};
        update.command.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        update.command.num_recipe_addrs = 1;
        update.command.num_engine_group_type = 1;
        update.command.recipe_base_index0 = 6;
        update.command.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
        update.address = cbi.device_address;
        emit(&update, sizeof(update));
    }
    {
        sched_arc_cmd_dispatch_compute_ecb_list_t d{};
        d.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
        d.engine_group_type = SCAL_MME_COMPUTE_GROUP;
        d.cmpt_stream_index = 3;
        d.single_static_chunk = 1;
        d.single_dynamic_chunk = 1;
        d.static_ecb_list_offset = 1;
        d.dynamic_ecb_list_addr_256 = mbi.core_address >> 8;
        emit(&d, sizeof(d));
    }
    {
        const uint32_t rem = cmd_align - (pi % cmd_align);
        if (rem && rem < cmd_align) {
            auto* nop = reinterpret_cast<sched_arc_cmd_nop_t*>(ringp + pi);
            nop->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
            nop->padding_count = rem / 4 - 1;
            pi += rem;
        }
    }
    __sync_synchronize();

    const uint64_t ctr_before = fi.info.ctr ? *fi.info.ctr : 0ull;
    int rc = scal_stream_submit(stream, pi, sub_align);
    check(rc == SCAL_SUCCESS, "scal_stream_submit returned SCAL_SUCCESS");
    if (rc == SCAL_SUCCESS) {
        rc = scal_host_fence_counter_wait(fence, 1, 5000000);
        const uint64_t ctr_after = fi.info.ctr ? *fi.info.ctr : 0ull;
        std::printf("  host fence ctr %llu -> %llu (wait rc=%d)\n",
                    (unsigned long long)ctr_before, (unsigned long long)ctr_after, rc);
        check(rc == SCAL_SUCCESS, "scal_host_fence_counter_wait returned SCAL_SUCCESS (descriptor's sync object fired)");
        check(ctr_after == ctr_before + 1, "host fence counter advanced by exactly 1");
    }

    // --- Read back C and check against a CPU reference.
    if (synHostMalloc(dev, cb, 0, &hst) != synSuccess) return fail("C host");
    if (synMemCopyAsync(sstream, dC, cb, (uint64_t)hst, DRAM_TO_HOST) != synSuccess) return fail("C readback");
    if (synStreamSynchronize(sstream) != synSuccess) return fail("C readback sync");
    const uint16_t* got = static_cast<const uint16_t*>(hst);
    double maxdiff = 0.0;
    uint32_t bad = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k)
                acc += double(bf2f(hA[size_t(m) * K + k])) * double(bf2f(hB[size_t(k) * N + n]));
            const double g = bf2f(got[size_t(m) * N + n]);
            const double d = std::fabs(g - acc);
            if (d > maxdiff) maxdiff = d;
            if (g != acc) ++bad;
        }
    }
    std::printf("  max |C - A*B| = %g  (%u / %u elements differ)  C[0,0] = %g\n",
                maxdiff, bad, M * N, bf2f(got[0]));
    check(maxdiff == 0.0 && bad == 0, "MME GEMM is bit-exact (max |C - A*B| == 0)");
    synHostFree(dev, hst, 0);
    hst = nullptr;

    // --- Read back the two timestamps (PACKET_MSG_LONG op=1, 50 MHz).
    {
        uint32_t tk[64] = {};
        if (synHostMalloc(dev, 256, 0, &hst) != synSuccess) return fail("tick host");
        if (synMemCopyAsync(sstream, dTick, 256, (uint64_t)hst, DRAM_TO_HOST) != synSuccess)
            return fail("tick readback");
        if (synStreamSynchronize(sstream) != synSuccess) return fail("tick sync");
        std::memcpy(tk, hst, 256);
        synHostFree(dev, hst, 0);
        const double us = double(tk[1] - tk[0]) / 49.97681;
        std::printf("  timestamps: start=%u end=%u  delta=%u ticks (%.2f us at 49.97681 MHz)\n",
                    tk[0], tk[1], tk[1] - tk[0], us);
        check(tk[0] != 0 && tk[1] != 0, "both PACKET_MSG_LONG op=1 timestamps written (nonzero)");
        check(tk[1] >= tk[0], "end timestamp >= start timestamp");
    }

    synDeviceFree(dev, dA, 0);
    synDeviceFree(dev, dB, 0);
    synDeviceFree(dev, dC, 0);
    synDeviceFree(dev, dTick, 0);
    scal_free_buffer(cmdbuf);
    scal_free_buffer(meta_buf);
    scal_free_buffer(code_buf);
    synStreamDestroy(sstream);
    synDeviceRelease(dev);
    synDestroy();

    std::printf("\n%s\n", g_fail ? "DRIFT -- see the DRIFT lines above"
                                 : "PASS -- hand-built MME descriptor computed a bit-exact BF16 GEMM");
    return g_fail;
}
