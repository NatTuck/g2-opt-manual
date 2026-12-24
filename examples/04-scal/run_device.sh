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
#                         credit to advance 0 -> 1.
#
# Needs a device (SynapseAI + libscal). Exit 0 = both programs passed their checks.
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
