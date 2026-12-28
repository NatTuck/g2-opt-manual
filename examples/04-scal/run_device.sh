#!/usr/bin/env bash
#
# Build and run the ON-DEVICE SCAL examples for chapter 4.
#
#   05_scal_device_info   open a device, reach SCAL via the fd, print and CHECK the
#                         SRAM aperture, the usable SRAM (2 KiB reservation), the
#                         memory pools, SOB/monitor pools, stream alignment and a
#                         host fence counter.
#   06_ring_submit        build a 2-instruction command buffer (NOP + LBW_WRITE
#                         0x80000001), submit it to a stream, wait for the host fence
#                         credit to advance 0 -> 1. Also probes the ring-budget
#                         boundary (ring - 512 and ring - 256 fire; pi = 2*ring wraps).
#   07_pdma_copy          a PDMA (host<->device) round trip: H2D a pattern to HBM, D2H
#                         it back, and compare the bytes. Also shows the failure when
#                         both PDMA groups share one submission (they are independent
#                         queues, so the D2H can overtake the H2D).
#   08_mme_gemm           a hand-built 182-dword MME descriptor dispatched from a bare
#                         ring: computes C = A @ B in BF16 and checks it bit-exact, and
#                         reads back two PACKET_MSG_LONG op=1 50 MHz timestamps.
#                         `--no-anchor` (negative control) skips the anchor graph; the
#                         fence then never fires and the device errors out.
#
# Needs a device (SynapseAI + libscal). Exit 0 = all four programs passed their checks.
#
# Usage:
#   ./run_device.sh [module_id]
#
# module_id is the physical AIP module (see `hl-smi -m`); defaults to the first entry
# of HABANA_VISIBLE_MODULES, or 6. A module another process holds fails with status 8.

set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here"

CXX=${CXX:-g++}
MODULE=${1:-${HABANA_VISIBLE_MODULES%%,*}}
MODULE=${MODULE:-6}

# The config file MUST be named before the device is constructed: SCAL reads it at
# init. With tpc_barrier_in_sram=false (this file) scal_get_sram_size() returns the
# full info.sramSize; with the default (true) it is 2 KiB smaller.
SCAL_CONFIG="$here/headers/scal-g2m.json"
export SCAL_CONFIG_FILE_PATH="$SCAL_CONFIG"
export SCAL_CFG_FILE_PATH="$SCAL_CONFIG"

out=${TMPDIR:-/tmp}/scal-device.$$
mkdir -p "$out"
trap 'rm -rf "$out"' EXIT

echo "== building 05_scal_device_info =="
"$CXX" -std=c++17 -O2 \
    -I headers/hcl -I /usr/include/habanalabs \
    05_scal_device_info.cpp \
    -L /usr/lib/habanalabs -lSynapse -lscal \
    -o "$out/05_scal_device_info"

echo "== 05_scal_device_info (module $MODULE) =="
"$out/05_scal_device_info" "$MODULE"

echo
echo "== building 06_ring_submit =="
"$CXX" -std=c++17 -O2 \
    -I headers/hcl -I headers/hl-thunk -I /usr/include/habanalabs \
    06_ring_submit.cpp \
    -L /usr/lib/habanalabs -lSynapse -lscal \
    -o "$out/06_ring_submit"

echo "== 06_ring_submit (module $MODULE) =="
"$out/06_ring_submit" "$MODULE"

echo
echo "== building 07_pdma_copy =="
"$CXX" -std=c++17 -O2 \
    -I headers/hcl -I headers/hl-thunk -I /usr/include/habanalabs \
    07_pdma_copy.cpp \
    -L /usr/lib/habanalabs -lSynapse -lscal \
    -o "$out/07_pdma_copy"

echo "== 07_pdma_copy (module $MODULE) =="
"$out/07_pdma_copy" "$MODULE"

echo
echo "== 07_pdma_copy --single-submit (negative control: the D2H races the H2D) =="
# The negative control exits 0 when the race IS observed (the expected outcome) and
# 1 when the two groups happen to order correctly; either way the suite continues.
if "$out/07_pdma_copy" "$MODULE" --single-submit; then
    echo "  (race observed, as expected)"
else
    echo "  WARNING: the two PDMA groups happened to order correctly this run"
fi

echo
echo "== building 08_mme_gemm =="
"$CXX" -std=c++17 -O2 \
    -I headers/hcl -I headers/hl-thunk -I headers/synapseai-core -I headers/compat \
    -I /usr/include/habanalabs \
    08_mme_gemm.cpp \
    -L /usr/lib/habanalabs -lSynapse -lscal \
    -o "$out/08_mme_gemm"

echo "== 08_mme_gemm (module $MODULE) =="
"$out/08_mme_gemm" "$MODULE"
