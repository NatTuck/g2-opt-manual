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

#include "gaudi2/asic_reg_structs/tpc_regs.h"
#include "gaudi2/gaudi2_tpc_descriptor.h"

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
    check(offsetof(block_tpc, tpc_cmd) == 3476, "tpc_cmd offset == 3476");
    check(offsetof(block_tpc, tpc_execute) == 3480, "tpc_execute offset == 3480");
    check(c._raw == 0xau, "dcache|tcache invalidate == 0xa");
    check(c4._raw == 0xfu, "all four invalidates == 0xf");
    std::printf("\n%s\n", g_fail ? "DRIFT -- see the DRIFT lines above" : "PASS -- layout matches chapter 4");
    return g_fail;
}
