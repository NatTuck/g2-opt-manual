/*
 * lane_id_kernel.c -- the smallest TPC kernel that proves the lane id is real.
 *
 * `read_lane_id_4b_b()` reads this lane's index inside the 64-lane f32/i32 vector
 * register (0..63). This kernel stores it, lane by lane, into a 64-element i32
 * output tensor: out[i] = i. There are no inputs and no scalar parameters.
 *
 * It is compiled by run_lane_device.sh with `tpc-clang -march=gaudi2 -O2 -c`, and
 * launched directly from a hand-built SCAL command buffer by lane_device.cpp --
 * no graph compiler, no glue library, no GUID.
 *
 * The sibling lane_probe.c is the CPU-only listing check (it greps the compiler's
 * -S output); this kernel is the one that runs on a device and whose output is
 * read back and checked.
 */
void main(tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 lanes = (int64)read_lane_id_4b_b();

    for (int i = start[0]; i < end[0]; ++i) {
        int5 c = {i, 0, 0, 0, 0};
        v_i32_st_tnsr(c, out, lanes);
    }
}
