/*
 * lane_probe.c -- the three TPC facts the manual gets from the compiler's own
 * output, in one kernel:
 *
 *   1. `read_lane_id_4b_b()` is a real intrinsic: it emits
 *        READ  %V0, V_LANE_ID_32
 *   2. `SW_L0CS` is a load cache hint: it emits
 *        ld_tnsr l0cs %V1, 0x0, %I2
 *   3. Every kernel opens with the `kernel_config` prologue:
 *        ld_l mmio %S0, 0x538 / or.i32 %S0, %S0, 0x1000000 / st_l mmio 0x538, %S0
 *
 * And `tpc-clang -march=gaudi2 -dM -E` defines the local-memory limits:
 *   MAX_SLM 16384   (16 KiB scalar local memory)
 *   MAX_VLM 81920   (80 KiB vector local memory)
 *
 * Run `./run.sh` to compile it and check all four claims.
 */

void main(tensor in, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 lid = (int64)read_lane_id_4b_b();

    for (int i = start[0]; i < end[0]; ++i) {
        int5 c = {i, 0, 0, 0, 0};
        uchar256 v = v_u8_ld_tnsr_b(c, in, SW_L0CS);
        v = v_u8_add_b(v, (uchar256)(lid & 0xff));
        v_u8_st_tnsr(c, out, v);
    }
}
