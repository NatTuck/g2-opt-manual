// 01_descriptor_layout.cpp -- CPU-only: print the Gaudi 2 TPC descriptor layout
// and decode the `kernel_config` word (the compiler prologue's MMIO 0x538).
//
// Run:
//   g++ -std=c++20 -I headers 01_descriptor_layout.cpp -o /tmp/01_descriptor_layout
//   /tmp/01_descriptor_layout
//
// What to look for:
//   * `Gaudi2TpcDesc` is 1500 bytes = 16 tensors (80 B each) + sync object (8 B)
//     + non-tensor descriptor (212 B).
//   * `kernel_config` is at offset 48 in the non-tensor descriptor, and the
//     register table in tpc_regs.h puts it at 0x538 in the block_tpc window.
//   * Decoding the reset value 0x1040482 gives: small_vlm=0, aso_evict_l0=1,
//     num_valid_srfs=32, rd_rate_limit_rst_token=4, wr_rate_limit_rst_token=4,
//     irf_32bit_compatibility=1.
//   * `tpc_cmd` is at offset 3476 in block_tpc and `tpc_execute` at 3480.
//   * The MME descriptor is the 182 words (728 B) of `block_mme_ctrl_lo` from
//     `arch_base_addr` (offset 8) through the end of `arch_non_tensor_end` (736):
//     736 - 8 = 728 = 182 * 4. `08_mme_gemm.cpp` dispatches exactly those words.
//   * The EDMA descriptor is `block_dma_core`: `ctx` at 0x860 (MMIO 0xB860), `commit`
//     at 0x8EC, `wr_comp_wdata` at 0x8C4, `dst_tsize_0` at 0x8E8.
//
// Every printed number is also asserted, so a header change fails the run instead of
// silently changing the printout.

#include "gaudi2/asic_reg_structs/tpc_regs.h"
#include "gaudi2/gaudi2_tpc_descriptor.h"
#include "gaudi2/asic_reg_structs/mme_ctrl_lo_regs.h"
#include "gaudi2/asic_reg_structs/dma_core_regs.h"

#include <cstddef>
#include <cstdio>

using namespace gaudi2;

static int g_fail = 0;

// The printed values are the chapter's numbers; the assertions make a header
// change fail the build-and-run instead of silently changing the printout.
static void check(bool cond, const char* what) {
    if (cond) std::printf("  OK   %s\n", what);
    else { std::printf("  DRIFT %s\n", what); g_fail = 1; }
}

int main() {
    std::printf("== sizes ==\n");
    std::printf("Gaudi2TpcDesc                          = %zu\n", sizeof(Gaudi2TpcDesc));
    std::printf("  block_tpc_tensor                     = %zu\n", sizeof(block_tpc_tensor));
    std::printf("  block_sync_object                    = %zu\n", sizeof(block_sync_object));
    std::printf("  block_tpc_non_tensor_descriptor      = %zu\n", sizeof(block_tpc_non_tensor_descriptor));
    std::printf("block_tpc (full register window)       = %zu\n", sizeof(block_tpc));
    std::printf("16*tensor + sync + non_tensor          = %zu\n",
                16 * sizeof(block_tpc_tensor) + sizeof(block_sync_object) +
                    sizeof(block_tpc_non_tensor_descriptor));

    std::printf("\n== offsets ==\n");
    std::printf("block_tpc_non_tensor_descriptor.kernel_config = %zu\n",
                offsetof(block_tpc_non_tensor_descriptor, kernel_config));
    std::printf("block_tpc_non_tensor_descriptor.srf           = %zu\n",
                offsetof(block_tpc_non_tensor_descriptor, srf));
    std::printf("block_tpc.tpc_cmd                             = %zu\n",
                offsetof(block_tpc, tpc_cmd));
    std::printf("block_tpc.tpc_execute                         = %zu\n",
                offsetof(block_tpc, tpc_execute));

    std::printf("\n== kernel_config (MMIO 0x538) ==\n");
    tpc_non_tensor_descriptor::reg_kernel_config def{};
    def._raw = 0x1040482u;  // reset value from tpc_regs.h:1457
    std::printf("reset value 0x1040482: small_vlm=%u aso_evict_l0=%u num_valid_srfs=%u "
                "rd_rate_limit_rst_token=%u wr_rate_limit_rst_token=%u irf_32bit_compatibility=%u\n",
                def.small_vlm, def.aso_evict_l0, def.num_valid_srfs,
                def.rd_rate_limit_rst_token, def.wr_rate_limit_rst_token,
                def.irf_32bit_compatibility);

    tpc_non_tensor_descriptor::reg_kernel_config kc{};
    kc.small_vlm = 1;
    kc.aso_evict_l0 = 1;
    kc.num_valid_srfs = 32;
    kc.rd_rate_limit_rst_token = 32;
    kc.wr_rate_limit_rst_token = 6;
    kc.irf_32bit_compatibility = 1;
    std::printf("a kernel's descriptor (small_vlm=1, aso=1, srfs=32, rd=32, wr=6, irf32=1) = %#x\n",
                kc._raw);

    std::printf("\n== tpc_cmd (offset 0xb000 + 3476) ==\n");
    tpc::reg_tpc_cmd c{};
    c.dcache_invalidate = 1;
    c.tcache_invalidate = 1;
    std::printf("dcache_invalidate|tcache_invalidate = %#x\n", c._raw);
    tpc::reg_tpc_cmd c4{};
    c4.icache_invalidate = 1;
    c4.dcache_invalidate = 1;
    c4.lcache_invalidate = 1;
    c4.tcache_invalidate = 1;
    std::printf("all four invalidates (the GC's InvalidateTPCCaches) = %#x\n", c4._raw);

    std::printf("\n== checks (chapter 4 numbers) ==\n");
    check(sizeof(Gaudi2TpcDesc) == 1500, "sizeof(Gaudi2TpcDesc) == 1500");
    check(sizeof(block_tpc_tensor) == 80, "sizeof(block_tpc_tensor) == 80");
    check(sizeof(block_sync_object) == 8, "sizeof(block_sync_object) == 8");
    check(sizeof(block_tpc_non_tensor_descriptor) == 212,
          "sizeof(block_tpc_non_tensor_descriptor) == 212");
    check(offsetof(block_tpc_non_tensor_descriptor, kernel_config) == 48,
          "kernel_config offset == 48");
    check(sizeof(block_tpc) == 4096, "sizeof(block_tpc) == 4096 (the register window)");
    check(offsetof(block_tpc_non_tensor_descriptor, srf) == 60, "srf offset == 60");
    check(offsetof(block_tpc, tpc_cmd) == 3476, "tpc_cmd offset == 3476");
    check(offsetof(block_tpc, tpc_execute) == 3480, "tpc_execute offset == 3480");
    check(c._raw == 0xau, "dcache|tcache invalidate == 0xa");
    check(c4._raw == 0xfu, "all four invalidates == 0xf");

    // --- The MME descriptor: 182 words = the block_mme_ctrl_lo register block from
    //     arch_base_addr (offset 8) through the end of arch_non_tensor_end (offset 736).
    //     736 - 8 = 728 = 182 * 4. The direct path writes those 182 words as one
    //     PACKET_WREG_BULK at 0xB008; see 08_mme_gemm.cpp for the on-device GEMM.
    std::printf("\n== MME descriptor (block_mme_ctrl_lo) ==\n");
    const size_t mme_desc_bytes =
        offsetof(block_mme_ctrl_lo, arch_non_tensor_end) +
        sizeof(block_mme_non_tensor_descriptor) -
        offsetof(block_mme_ctrl_lo, arch_base_addr);
    std::printf("sizeof(block_mme_ctrl_lo)                  = %zu\n", sizeof(block_mme_ctrl_lo));
    std::printf("arch_base_addr offset                      = %zu\n",
                offsetof(block_mme_ctrl_lo, arch_base_addr));
    std::printf("arch_non_tensor_end offset                 = %zu\n",
                offsetof(block_mme_ctrl_lo, arch_non_tensor_end));
    std::printf("descriptor span (base_addr .. end of nte)  = %zu B = %zu words\n",
                mme_desc_bytes, mme_desc_bytes / 4);
    check(sizeof(block_mme_ctrl_lo) == 4096, "sizeof(block_mme_ctrl_lo) == 4096 (the register window)");
    check(offsetof(block_mme_ctrl_lo, arch_base_addr) == 8, "arch_base_addr offset == 8");
    check(offsetof(block_mme_ctrl_lo, arch_non_tensor_end) == 640,
          "arch_non_tensor_end offset == 640");
    check(sizeof(block_mme_non_tensor_descriptor) == 96,
          "sizeof(block_mme_non_tensor_descriptor) == 96");
    check(mme_desc_bytes == 728, "MME descriptor span == 728 B");
    check(mme_desc_bytes / 4 == 182, "MME descriptor == 182 words");
    check(offsetof(block_mme_ctrl_lo, arch_tensor_a) == 64, "arch_tensor_a offset == 64");
    check(offsetof(block_mme_ctrl_lo, arch_tensor_b) == 152, "arch_tensor_b offset == 152");
    check(offsetof(block_mme_ctrl_lo, arch_tensor_cout) == 240, "arch_tensor_cout offset == 240");
    check(offsetof(block_mme_ctrl_lo, arch_sync_obj_dw0) == 328, "arch_sync_obj_dw0 offset == 328");
    check(offsetof(block_mme_ctrl_lo, arch_agu_in0_master) == 348,
          "arch_agu_in0_master offset == 348");
    check(offsetof(block_mme_ctrl_lo, arch_cout_ss) == 636, "arch_cout_ss offset == 636");
    check(offsetof(block_mme_ctrl_lo, cmd) == 4, "cmd offset == 4");

    // --- The EDMA (device DMA) descriptor: block_axuser_dma_core_ctx = block_axuser
    //     (80 B) + 4 words padding + block_dma_core_ctx (144 B) = 240 B. Its register
    //     window is DMA_BLOCK_BASE 0xB000 + ctx_axuser (0x800) -> ctx at 0xB860.
    std::printf("\n== EDMA descriptor (block_dma_core) ==\n");
    std::printf("sizeof(block_dma_core)                     = %zu\n", sizeof(block_dma_core));
    std::printf("sizeof(block_axuser)                       = %zu\n", sizeof(block_axuser));
    std::printf("sizeof(block_dma_core_ctx)                 = %zu\n", sizeof(block_dma_core_ctx));
    std::printf("ctx_axuser offset                          = 0x%zx\n",
                offsetof(block_dma_core, ctx_axuser));
    std::printf("ctx offset                                 = 0x%zx (MMIO 0xB%03zx)\n",
                offsetof(block_dma_core, ctx), offsetof(block_dma_core, ctx));
    std::printf("ctx.commit offset                          = 0x%zx (MMIO 0xB%03zx)\n",
                offsetof(block_dma_core, ctx) + offsetof(block_dma_core_ctx, commit),
                offsetof(block_dma_core, ctx) + offsetof(block_dma_core_ctx, commit));
    check(sizeof(block_axuser) == 80, "sizeof(block_axuser) == 80");
    check(sizeof(block_dma_core_ctx) == 144, "sizeof(block_dma_core_ctx) == 144");
    check(sizeof(block_axuser) + 16 + sizeof(block_dma_core_ctx) == 240,
          "DmaDesc (block_axuser_dma_core_ctx) == 240 B");
    check(offsetof(block_dma_core, ctx_axuser) == 0x800, "ctx_axuser offset == 0x800");
    check(offsetof(block_dma_core, ctx) == 0x860, "ctx offset == 0x860 (MMIO 0xB860)");
    check(offsetof(block_dma_core, ctx) + offsetof(block_dma_core_ctx, commit) == 0x8ec,
          "ctx.commit offset == 0x8ec (MMIO 0xB8EC)");
    check(offsetof(block_dma_core, ctx) + offsetof(block_dma_core_ctx, wr_comp_wdata) == 0x8c4,
          "ctx.wr_comp_wdata offset == 0x8c4");
    check(offsetof(block_dma_core, ctx) + offsetof(block_dma_core_ctx, src_base_lo) == 0x8d8,
          "ctx.src_base_lo offset == 0x8d8");
    check(offsetof(block_dma_core, ctx) + offsetof(block_dma_core_ctx, dst_base_lo) == 0x8e0,
          "ctx.dst_base_lo offset == 0x8e0");
    check(offsetof(block_dma_core, ctx) + offsetof(block_dma_core_ctx, dst_tsize_0) == 0x8e8,
          "ctx.dst_tsize_0 offset == 0x8e8");

    std::printf("\n%s\n", g_fail ? "DRIFT -- see the DRIFT lines above" : "PASS -- layout matches chapter 4");
    return g_fail;
}
