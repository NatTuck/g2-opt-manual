// 02_packets_layout.cpp -- CPU-only: print the Gaudi 2 QMAN packet layout and the
// sync-object masks.
//
// Run:
//   g++ -std=c++20 -I headers/hl-thunk 02_packets_layout.cpp -o /tmp/02_packets_layout
//   /tmp/02_packets_layout
//
// What to look for:
//   * PACKET_MSG_LONG is opcode 0x3 and is 16 bytes: value (4) + ctl (4) + addr (8).
//   * `op` is a 2-bit field in `ctl`: op=0 writes a value, op=1 writes a timestamp.
//   * `eng_barrier`, `msg_barrier`, `weakly_ordered` are single bits in `ctl`.
//   * SOB_OBJ_VAL_MASK is 0x7FFF (15-bit counter), SOB_OBJ_INC_MASK is 0x80000000,
//     SOB_OBJ_LONG_SOB_MASK is 0x1000000.
//   * Writing 0x80000001 to an SOB sets the INC bit and value 1, i.e. "+1 credit".

#include "gaudi2_packets.h"
#include "dcore0_sync_mngr_objs_masks.h"

#include <cstddef>
#include <cstdio>

int main() {
    std::printf("== packet ids ==\n");
    std::printf("PACKET_WREG_32   = %#x\n", PACKET_WREG_32);
    std::printf("PACKET_WREG_BULK = %#x\n", PACKET_WREG_BULK);
    std::printf("PACKET_MSG_LONG  = %#x\n", PACKET_MSG_LONG);
    std::printf("PACKET_MSG_SHORT = %#x\n", PACKET_MSG_SHORT);
    std::printf("PACKET_FENCE     = %#x\n", PACKET_FENCE);
    std::printf("PACKET_NOP       = %#x\n", PACKET_NOP);

    std::printf("\n== packet sizes (bytes) ==\n");
    std::printf("packet_wreg32    = %zu\n", sizeof(packet_wreg32));
    std::printf("packet_wreg_bulk = %zu\n", sizeof(packet_wreg_bulk));
    std::printf("packet_msg_long  = %zu\n", sizeof(packet_msg_long));
    std::printf("packet_msg_short = %zu\n", sizeof(packet_msg_short));
    std::printf("packet_fence     = %zu\n", sizeof(packet_fence));

    std::printf("\n== packet_msg_long field offsets ==\n");
    std::printf("value = %zu, ctl = %zu, addr = %zu\n",
                offsetof(packet_msg_long, value), offsetof(packet_msg_long, ctl),
                offsetof(packet_msg_long, addr));

    packet_msg_long ml{};
    ml.value = 0;
    ml.opcode = PACKET_MSG_LONG;
    ml.op = 1;  // write a 32-bit 50 MHz timestamp to `addr`
    ml.weakly_ordered = 1;
    ml.eng_barrier = 0;
    ml.msg_barrier = 0;
    ml.addr = 0x1000007FFC0CA2DCull;
    std::printf("a timestamp packet: ctl = %#x, size = %zu\n", ml.ctl, sizeof(ml));

    std::printf("\n== sync-object masks (SOB_OBJ) ==\n");
    std::printf("SOB_OBJ_VAL_MASK      = %#x\n", (unsigned)DCORE0_SYNC_MNGR_OBJS_SOB_OBJ_VAL_MASK);
    std::printf("SOB_OBJ_INC_MASK      = %#x\n", (unsigned)DCORE0_SYNC_MNGR_OBJS_SOB_OBJ_INC_MASK);
    std::printf("SOB_OBJ_LONG_SOB_MASK = %#x\n", (unsigned)DCORE0_SYNC_MNGR_OBJS_SOB_OBJ_LONG_SOB_MASK);

    const unsigned credit = 0x80000001u;
    std::printf("\n0x%08x -> INC bit = %u, value = %u\n", credit,
                (credit & DCORE0_SYNC_MNGR_OBJS_SOB_OBJ_INC_MASK) ? 1u : 0u,
                credit & DCORE0_SYNC_MNGR_OBJS_SOB_OBJ_VAL_MASK);
    return 0;
}
