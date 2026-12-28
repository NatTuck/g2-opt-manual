// lane_device.cpp -- ON-DEVICE: launch a TPC kernel directly through SCAL, no graph
// compiler, no glue library, no GUID. The kernel (`lane_id_kernel.c`) writes
// read_lane_id_4b_b() into a 64-element i32 tensor; this program uploads the kernel's
// .text into the hbm_binary pool, builds a Gaudi2TpcDesc, dispatches it on the
// `mme_attention0` stream through a hand-built command ring, waits on the host fence
// SOB, reads the output back and checks out[i] == i for all 64 lanes.
//
// Needs a device (SynapseAI + libscal) and a TPC kernel object. Build and run via
// `./run_lane_device.sh`, or:
//   tpc-clang -march=gaudi2 -O2 -c lane_id_kernel.c -o /tmp/lane_id_kernel.o
//   g++ -std=c++17 -O2 -I ../04-scal/headers/hcl -I ../04-scal/headers/hl-thunk \
//       -I ../04-scal/headers/synapseai-core -I ../04-scal/headers/compat \
//       -I /usr/include/habanalabs lane_device.cpp \
//       -L /usr/lib/habanalabs -lSynapse -lscal -o /tmp/lane_device
//   SCAL_CONFIG_FILE_PATH=$PWD/../04-scal/headers/scal-g2m.json \
//   SCAL_CFG_FILE_PATH=$PWD/../04-scal/headers/scal-g2m.json \
//       /tmp/lane_device [module_id] /tmp/lane_id_kernel.o
//
// Two things this program demonstrates that the chapter states:
//
//   * **The anchor is required.** Before the direct dispatch it runs one tiny Synapse
//     graph with both an MME node (`gemm`) and a TPC node (`add_fwd_bf16`), the same
//     run_direct_anchor pattern the direct path uses. Without it, the direct TPC
//     dispatch does not signal the fence and the device reports a critical error.
//     Pass `--no-anchor` to run the negative control (the run is expected to fail).
//   * **A TPC kernel needs no graph compile.** The .text section of the object is
//     uploaded to hbm_binary; the descriptor points at it. The kernel's scalar
//     parameters go in the descriptor's SRF registers (num_valid_srfs = 32).
//
// Exit 0 = the fence fired and out[i] == i for all 64 lanes. Exit 1 = DRIFT / failure.

#include <synapse_api.h>
#include <synapse_common_types.hpp>

#include "scal.h"
#include "gaudi2_arc_sched_packets.h"
#include "gaudi2_arc_eng_packets.h"
#include "gaudi2_packets.h"
#include "gaudi2/asic_reg_structs/tpc_regs.h"
#include "gaudi2/gaudi2_tpc_descriptor.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include <elf.h>

static int g_fail = 0;

static void check(bool cond, const char* what) {
    if (cond) std::printf("  OK   %s\n", what);
    else { std::printf("  DRIFT %s\n", what); g_fail = 1; }
}

static int fail(const char* m) {
    std::fprintf(stderr, "[FAIL] %s\n", m);
    return 1;
}

// Read the .text section out of a TPC object (ELF32 or ELF64). The graph path embeds
// the whole object in a glue library; the direct path wants only the code.
static std::vector<char> extract_elf_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), {});
    if (buf.size() < EI_NIDENT || std::memcmp(buf.data(), ELFMAG, SELFMAG) != 0) return {};
    if (buf[EI_CLASS] == ELFCLASS32) {
        const auto* eh = reinterpret_cast<const Elf32_Ehdr*>(buf.data());
        const auto* shs = reinterpret_cast<const Elf32_Shdr*>(buf.data() + eh->e_shoff);
        const char* shstr = buf.data() + shs[eh->e_shstrndx].sh_offset;
        for (uint16_t i = 0; i < eh->e_shnum; ++i)
            if (std::strcmp(shstr + shs[i].sh_name, ".text") == 0)
                return std::vector<char>(buf.begin() + shs[i].sh_offset,
                                         buf.begin() + shs[i].sh_offset + shs[i].sh_size);
    } else if (buf[EI_CLASS] == ELFCLASS64) {
        const auto* eh = reinterpret_cast<const Elf64_Ehdr*>(buf.data());
        const auto* shs = reinterpret_cast<const Elf64_Shdr*>(buf.data() + eh->e_shoff);
        const char* shstr = buf.data() + shs[eh->e_shstrndx].sh_offset;
        for (uint16_t i = 0; i < eh->e_shnum; ++i)
            if (std::strcmp(shstr + shs[i].sh_name, ".text") == 0)
                return std::vector<char>(buf.begin() + shs[i].sh_offset,
                                         buf.begin() + shs[i].sh_offset + shs[i].sh_size);
    }
    return {};
}

// --- QMAN packet emitters. The engine's command buffer is a sequence of these
//     fixed-size packets; WREG_32 writes one 32-bit register, WREG_BULK writes a run
//     of registers as 64-bit pairs, NOP with swtc=1 terminates the program. ---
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

// run_direct_anchor -- one tiny Synapse graph with both an MME node (gemm) and a TPC
// node (add_fwd_bf16), the same anchor the direct path runs before its first plan.
// It initialises both engines' ARC static recipe state; the direct dispatch below
// does not work without it (measured: without the anchor the fence never fires and
// the device reports a critical error).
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
    const char* obj_arg = nullptr;
    bool no_anchor = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-anchor") == 0) no_anchor = true;
        else if (argv[i][0] == '-' && argv[i][1] == '-') {
            std::fprintf(stderr, "unknown option %s\n", argv[i]);
            return 1;
        } else if (obj_arg == nullptr && std::strchr(argv[i], '.') != nullptr) obj_arg = argv[i];
        else module_id = std::atoi(argv[i]);
    }
    if (module_id < 0) {
        const char* v = std::getenv("HABANA_VISIBLE_MODULES");
        module_id = (v && *v) ? std::atoi(v) : 6;
    }
    const std::string obj_path = obj_arg ? obj_arg : "lane_id_kernel.o";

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
    // `--no-anchor` is the negative control: the direct dispatch below then never
    // signals the fence and the device reports a critical error.
    if (no_anchor) {
        std::printf("  --no-anchor: skipping the anchor graph (negative control)\n");
    } else {
        if (run_anchor(dev, sstream) != 0) return fail("anchor graph");
    }

    scal_handle_t scal = nullptr;
    if (scal_get_handle_from_fd((int)info.fd, &scal) != SCAL_SUCCESS || !scal)
        return fail("scal_get_handle_from_fd");

    scal_pool_handle_t host_pool = nullptr, hbm_pool = nullptr, bin_pool = nullptr;
    scal_stream_handle_t stream = nullptr;
    scal_host_fence_counter_handle_t fence = nullptr;
    if (scal_get_pool_handle_by_name(scal, "host_shared", &host_pool) ||
        scal_get_pool_handle_by_name(scal, "hbm_shared", &hbm_pool) ||
        scal_get_pool_handle_by_name(scal, "hbm_binary", &bin_pool) ||
        scal_get_stream_handle_by_name(scal, "mme_attention0", &stream) ||
        scal_get_host_fence_counter_handle_by_name(scal, "mme_attention_fence0", &fence))
        return fail("SCAL handles/pools (is SCAL_CONFIG_FILE_PATH set to scal-g2m.json?)");

    // --- 1. The command ring: 64 KiB in host_shared.
    scal_buffer_handle_t cmdbuf = nullptr;
    if (scal_allocate_buffer(host_pool, 65536, &cmdbuf) != SCAL_SUCCESS) return fail("ring alloc");
    scal_buffer_info_t rmem{};
    if (scal_buffer_get_info(cmdbuf, &rmem) || !rmem.host_address) return fail("ring info");
    std::memset(rmem.host_address, 0, 65536);
    if (scal_stream_set_commands_buffer(stream, cmdbuf) != SCAL_SUCCESS) return fail("set_commands_buffer");
    scal_stream_info_t sinfo{};
    if (scal_stream_get_info(stream, &sinfo) != SCAL_SUCCESS) return fail("stream info");
    const uint32_t sub_align = sinfo.submission_alignment ? sinfo.submission_alignment : 1;
    const uint32_t cmd_align = sinfo.command_alignment ? sinfo.command_alignment : 64;

    // --- 2. The host fence counter and the address of its SOB.
    struct { scal_host_fence_counter_info_t info; unsigned char pad[512]; } fi{};
    if (scal_host_fence_counter_get_info(fence, &fi.info) != SCAL_SUCCESS) return fail("fence info");
    scal_so_pool_handle_t sos = nullptr;
    scal_so_pool_info soinfo{};
    if (scal_get_so_pool_handle_by_name(scal, "mme_attention_sos", &sos) ||
        scal_so_pool_get_info(sos, &soinfo) != SCAL_SUCCESS)
        return fail("SOB pool info");
    const uint64_t host_sob_addr = soinfo.smBaseAddr + (uint64_t)fi.info.so_index * 4ull;

    // --- 3. Upload the TPC kernel's .text into hbm_binary.
    std::vector<char> isa = extract_elf_text(obj_path);
    if (isa.empty() || isa.size() > 4 * 65536) {
        std::fprintf(stderr, "cannot read .text from %s\n", obj_path.c_str());
        return 1;
    }
    const uint64_t cap = (uint64_t(isa.size()) + 65535) / 65536 * 65536;
    scal_buffer_handle_t elf_buf = nullptr;
    if (scal_allocate_aligned_buffer(bin_pool, cap, 256, &elf_buf) != SCAL_SUCCESS)
        return fail("hbm_binary alloc");
    scal_buffer_info_t ebi{};
    if (scal_buffer_get_info(elf_buf, &ebi) || !ebi.device_address) return fail("hbm_binary info");
    void* ehost = nullptr;
    if (synHostMalloc(dev, cap, 0, &ehost) != synSuccess) return fail("ELF host staging");
    std::memset(ehost, 0, cap);
    std::memcpy(ehost, isa.data(), isa.size());
    if (synMemCopyAsync(sstream, (uint64_t)ehost, cap, ebi.device_address, HOST_TO_DRAM) != synSuccess)
        return fail("ELF upload");
    if (synStreamSynchronize(sstream) != synSuccess) return fail("ELF sync");
    const uint64_t isa_addr = ebi.device_address;

    // --- 4. The output tensor: 64 x i32, filled with a sentinel first.
    const uint64_t out_bytes = 64 * sizeof(uint32_t);
    uint64_t d_out = 0;
    if (synDeviceMalloc(dev, out_bytes, 0, 0, &d_out) != synSuccess) return fail("output alloc");
    uint32_t* h_out = nullptr;
    if (synHostMalloc(dev, out_bytes, 0, (void**)&h_out) != synSuccess) return fail("output host");
    std::memset(h_out, 0xAA, out_bytes);
    if (synMemCopyAsync(sstream, (uint64_t)h_out, out_bytes, d_out, HOST_TO_DRAM) != synSuccess)
        return fail("output init");
    if (synStreamSynchronize(sstream) != synSuccess) return fail("output init sync");

    // --- 5. Build one QMAN program per TPC (24 of them). TPC 0 runs the kernel; the
    //     other 23 programs are a bare terminating NOP. Each program writes the
    //     descriptor's tensor block (16 tensors), then the sync object + non-tensor
    //     descriptor, then tpc_cmd (cache invalidates) and tpc_execute (1).
    const uint32_t t0_reg = uint16_t(0xb000 + offsetof(gaudi2::block_tpc, qm_tensor_0));
    std::vector<std::vector<char>> progs(24);
    for (uint32_t i = 0; i < 24; ++i) {
        if (i != 0) {
            push_finish(progs[i], false, true);
            continue;
        }
        gaudi2::Gaudi2TpcDesc desc{};
        auto& t = desc.m_tensors[0];
        t.base_addr_low._raw = uint32_t(d_out);
        t.base_addr_high._raw = uint32_t(d_out >> 32);
        t.padding_value._raw = 0;
        t.tensor_config.data_type = 2;        // i32
        t.tensor_config.valid_dim_mask = 0x1f;
        t.tensor_config.last_dim = 0;         // 1-D tensor: dim 0 is the last dim
        t.dim_0_size.v = 64;  t.dim_0_stride.v = 1;
        t.dim_1_size.v = 1;   t.dim_1_stride.v = 64;
        t.dim_2_size.v = 1;   t.dim_2_stride.v = 64;
        t.dim_3_size.v = 1;   t.dim_3_stride.v = 64;
        t.dim_4_size.v = 1;   t.dim_4_stride.v = 64;

        // The descriptor's sync object: +1 credit to the host fence SOB on completion.
        desc.m_so.message._raw = 0x80000001u;
        desc.m_so.addr.v = uint32_t(host_sob_addr);

        auto& d = desc.m_desc;
        d.kernel_base_address_low._raw = uint32_t(isa_addr);
        d.kernel_base_address_high._raw = uint32_t(isa_addr >> 32);
        d.tid_base_dim_0.v = 0; d.tid_size_dim_0.v = 1;
        d.tid_base_dim_1.v = 0; d.tid_size_dim_1.v = 1;
        d.tid_base_dim_2.v = 0; d.tid_size_dim_2.v = 1;
        d.tid_base_dim_3.v = 0; d.tid_size_dim_3.v = 1;
        d.tid_base_dim_4.v = 0; d.tid_size_dim_4.v = 1;
        d.kernel_config.aso_evict_l0 = 1;
        d.kernel_config.num_valid_srfs = 32;
        d.kernel_config.rd_rate_limit_rst_token = 32;
        d.kernel_config.wr_rate_limit_rst_token = 6;
        d.kernel_config.irf_32bit_compatibility = 1;

        const auto* t_words = reinterpret_cast<const uint32_t*>(&desc.m_tensors[0]);
        const uint32_t t_cnt = uint32_t(sizeof(desc.m_tensors[0]) / 4);
        push_regs_bulk(progs[i], t0_reg, t_words, t_cnt, true, true);

        const auto* tail_words = reinterpret_cast<const uint32_t*>(&desc.m_so);
        const uint32_t tail_off = uint32_t(offsetof(gaudi2::block_tpc, qm_tensor_0) +
                                           offsetof(gaudi2::Gaudi2TpcDesc, m_so));
        const uint32_t tail_cnt = uint32_t((sizeof(desc.m_so) + sizeof(desc.m_desc)) / 4);
        push_regs_bulk(progs[i], uint16_t(0xb000 + tail_off), tail_words, tail_cnt, false, true);

        // tpc_cmd: bit 1 dcache_invalidate | bit 3 tcache_invalidate = 0xa
        push_reg(progs[i], uint16_t(0xb000 + offsetof(gaudi2::block_tpc, tpc_cmd)), 0xau, true, true);
        push_reg(progs[i], uint16_t(0xb000 + offsetof(gaudi2::block_tpc, tpc_execute)), 1u, false, true);
        push_finish(progs[i], true, true);
    }

    // Concatenate the programs: each 64-byte aligned, the whole buffer 256-aligned.
    std::vector<char> code;
    std::vector<uint32_t> offsets(24);
    for (uint32_t i = 0; i < 24; ++i) {
        code.resize((code.size() + 63) & ~size_t(63), 0);
        offsets[i] = uint32_t(code.size());
        code.insert(code.end(), progs[i].begin(), progs[i].end());
    }
    code.resize((code.size() + 255) & ~size_t(255), 0);

    // --- 6. The ECB meta list (host_shared, must have a core address) and the code
    //     buffer (hbm_shared, device address).
    scal_buffer_handle_t meta_buf = nullptr, code_buf = nullptr;
    if (scal_allocate_aligned_buffer(host_pool, 512, 256, &meta_buf) != SCAL_SUCCESS)
        return fail("meta alloc");
    if (scal_allocate_aligned_buffer(hbm_pool, code.size(), 256, &code_buf) != SCAL_SUCCESS)
        return fail("code alloc");
    scal_buffer_info_t mbi{}, cbi{};
    if (scal_buffer_get_info(meta_buf, &mbi) || !mbi.host_address || !mbi.core_address)
        return fail("meta info");
    if (scal_buffer_get_info(code_buf, &cbi) || !cbi.device_address) return fail("code info");

    // One 512-byte ECB meta slot: two list-size headers and 24 static-desc-v2 entries.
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
        for (uint32_t i = 0; i < 24; ++i) {
            entries[i].cmd_type = ECB_CMD_STATIC_DESC_V2;
            entries[i].cpu_index = i;
            entries[i].addr_index = 6;
            entries[i].size = uint32_t(progs[i].size());
            entries[i].addr_offset = offsets[i];
            entries[i].yield = (i == 23) ? 1 : 0;
        }
        const uint32_t used = 4 + 24 * uint32_t(sizeof(*entries));
        auto* pad = reinterpret_cast<eng_arc_cmd_nop_t*>(md + 256 + used);
        pad->cmd_type = ECB_CMD_NOP;
        pad->padding = (256 - used) / 4 - 1;
    }

    // Upload the code buffer to hbm_shared.
    {
        void* chost = nullptr;
        if (synHostMalloc(dev, code.size(), 0, &chost) != synSuccess) return fail("code host");
        std::memcpy(chost, code.data(), code.size());
        if (synMemCopyAsync(sstream, (uint64_t)chost, code.size(), cbi.device_address, HOST_TO_DRAM) != synSuccess)
            return fail("code upload");
        if (synStreamSynchronize(sstream) != synSuccess) return fail("code sync");
        synHostFree(dev, chost, 0);
    }

    // --- 7. The ring: reset the SOB, point recipe base 6 at the code buffer, and
    //     dispatch the ECB list to the TPC compute group.
    uint32_t pi = 0;
    char* ring = static_cast<char*>(rmem.host_address);
    auto emit = [&](const void* data, uint32_t bytes) {
        const uint32_t rem = cmd_align - (pi % cmd_align);
        if (rem < bytes) {
            auto* nop = reinterpret_cast<sched_arc_cmd_nop_t*>(ring + pi);
            nop->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
            nop->padding_count = rem / 4 - 1;
            pi += rem;
        }
        std::memcpy(ring + pi, data, bytes);
        pi += bytes;
    };
    {
        sched_arc_cmd_lbw_write_t w{};
        w.opcode = SCHED_COMPUTE_ARC_CMD_LBW_WRITE;
        w.dst_addr = uint32_t(host_sob_addr);
        w.src_data = 0;
        emit(&w, sizeof(w));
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
        update.command.engine_group_type[0] = SCAL_TPC_COMPUTE_GROUP;
        update.address = cbi.device_address;
        emit(&update, sizeof(update));
    }
    {
        sched_arc_cmd_dispatch_compute_ecb_list_t d{};
        d.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
        d.engine_group_type = SCAL_TPC_COMPUTE_GROUP;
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
            auto* nop = reinterpret_cast<sched_arc_cmd_nop_t*>(ring + pi);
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
        rc = scal_host_fence_counter_wait(fence, 1, 2000000);
        const uint64_t ctr_after = fi.info.ctr ? *fi.info.ctr : 0ull;
        std::printf("  host fence ctr %llu -> %llu (wait rc=%d)\n",
                    (unsigned long long)ctr_before, (unsigned long long)ctr_after, rc);
        check(rc == SCAL_SUCCESS, "scal_host_fence_counter_wait returned SCAL_SUCCESS");
    }

    // --- 8. Read back and check: out[i] == i for all 64 lanes.
    if (synMemCopyAsync(sstream, d_out, out_bytes, (uint64_t)h_out, DRAM_TO_HOST) != synSuccess)
        return fail("output readback");
    if (synStreamSynchronize(sstream) != synSuccess) return fail("output readback sync");

    bool lanes_ok = true;
    for (int i = 0; i < 64; ++i) {
        if (h_out[i] != (uint32_t)i) {
            if (lanes_ok) std::printf("  first mismatch out[%d] = %u (want %d)\n", i, h_out[i], i);
            lanes_ok = false;
        }
    }
    std::printf("  out[0..7] = %u %u %u %u %u %u %u %u\n",
                h_out[0], h_out[1], h_out[2], h_out[3], h_out[4], h_out[5], h_out[6], h_out[7]);
    check(lanes_ok, "out[i] == i for all 64 lanes (read_lane_id_4b_b)");

    synDeviceFree(dev, d_out, 0);
    synHostFree(dev, h_out, 0);
    synHostFree(dev, ehost, 0);
    scal_free_buffer(cmdbuf);
    scal_free_buffer(elf_buf);
    scal_free_buffer(meta_buf);
    scal_free_buffer(code_buf);
    synStreamDestroy(sstream);
    synDeviceRelease(dev);
    synDestroy();

    std::printf("\n%s\n", g_fail ? "DRIFT -- see the DRIFT lines above"
                                 : "PASS -- direct TPC launched, fence fired, lane ids verified");
    return g_fail;
}
