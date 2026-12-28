#!/usr/bin/env bash
#
# Build and run the CPU-only examples for chapter 4 (SCAL).
# Needs only g++ (C++20). No device, no SynapseAI install.
#
#   01_descriptor_layout  TPC descriptor sizes/offsets; decode kernel_config (MMIO 0x538)
#   02_packets_layout     QMAN packet sizes/fields; SOB masks (0x80000001 = +1 credit)
#   03_scal_config        read scal-g2m.json: tpc_barrier_in_sram, pools, streams, ISR
#   04_sync_audit         the sync-manager budget auditor on three plans
#
# Exit 0 = every example built and ran.

set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here"

CXX=${CXX:-g++}
out=${TMPDIR:-/tmp}/scal-examples.$$
mkdir -p "$out"
trap 'rm -rf "$out"' EXIT

echo "== 01_descriptor_layout =="
"$CXX" -std=c++20 -I headers/synapseai-core -I headers/compat \
    01_descriptor_layout.cpp -o "$out/01"
"$out/01"

echo
echo "== 02_packets_layout =="
"$CXX" -std=c++20 -I headers/hl-thunk 02_packets_layout.cpp -o "$out/02"
"$out/02"

echo
echo "== 03_scal_config =="
"$CXX" -std=c++20 -O2 03_scal_config.cpp -o "$out/03"
"$out/03" headers/scal-g2m.json

echo
echo "== 04_sync_audit =="
"$CXX" -std=c++20 -O2 04_sync_audit.cpp -o "$out/04"
"$out/04"
