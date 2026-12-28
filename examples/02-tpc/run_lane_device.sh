#!/usr/bin/env bash
#
# ON-DEVICE: launch the lane-id TPC kernel directly through SCAL, with no graph
# compiler, no glue library and no GUID.
#
#   1. tpc-clang compiles lane_id_kernel.c to an object (its .text is the ISA).
#   2. g++ builds lane_device.cpp (SynapseAI + libscal + the vendored SCAL/descriptor
#      headers from examples/04-scal/headers).
#   3. The program runs the tiny anchor graph, uploads the kernel's .text to
#      hbm_binary, builds a Gaudi2TpcDesc, dispatches it on the mme_attention0
#      stream, waits on the host fence, and checks out[i] == i for all 64 lanes.
#
# Needs a device and tpc-clang. Exit 0 = the lane ids were verified.
#
# Usage:
#   ./run_lane_device.sh [module_id] [--no-anchor]
#
# `--no-anchor` is the negative control: the anchor graph is skipped, and the direct
# dispatch then never signals the fence and the device reports a critical error
# (expected to FAIL).
#
# module_id is the physical AIP module (see `hl-smi -m`); defaults to the first entry
# of HABANA_VISIBLE_MODULES, or 6. A module another process holds fails with status 8.

set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here"

TPC_CLANG=${TPC_CLANG:-/usr/bin/tpc-clang}
CXX=${CXX:-g++}
MODULE=${1:-${HABANA_VISIBLE_MODULES%%,*}}
MODULE=${MODULE:-6}
NO_ANCHOR=${2:-}

SCAL_HEADERS="$here/../04-scal/headers"
SCAL_CONFIG="$SCAL_HEADERS/scal-g2m.json"

out=${TMPDIR:-/tmp}/lane_device.$$
mkdir -p "$out"
trap 'rm -rf "$out"' EXIT

echo "== compiling lane_id_kernel.c with $TPC_CLANG -march=gaudi2 -O2 -c =="
"$TPC_CLANG" -march=gaudi2 -O2 -c lane_id_kernel.c -o "$out/lane_id_kernel.o"
echo "  kernel object: $(stat -c %s "$out/lane_id_kernel.o") bytes"

echo "== building lane_device.cpp =="
"$CXX" -std=c++17 -O2 \
    -I "$SCAL_HEADERS/hcl" -I "$SCAL_HEADERS/hl-thunk" \
    -I "$SCAL_HEADERS/synapseai-core" -I "$SCAL_HEADERS/compat" \
    -I /usr/include/habanalabs \
    lane_device.cpp \
    -L /usr/lib/habanalabs -lSynapse -lscal \
    -o "$out/lane_device"

echo "== running lane_device on module $MODULE =="
SCAL_CONFIG_FILE_PATH="$SCAL_CONFIG" \
SCAL_CFG_FILE_PATH="$SCAL_CONFIG" \
    timeout 120 "$out/lane_device" "$MODULE" "$out/lane_id_kernel.o" ${NO_ANCHOR:+--no-anchor}
