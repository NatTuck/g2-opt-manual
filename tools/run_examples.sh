#!/usr/bin/env bash
#
# run_examples.sh -- build and run a selection of the manual's examples and check
# that they have not drifted.
#
# Two groups of checks:
#
#   CPU-only (always run; need only g++, python3, tpc-clang):
#     examples/04-scal/run.sh                            descriptor + packet layout,
#                                                        SCAL config inspector, sync auditor
#     examples/02-tpc/run_lane_probe.sh                  compiler-listing check for the lane
#                                                        id, SW_L0CS, kernel_config, limits
#     examples/01-hardware/gap_histogram.py --selftest   the alignment control
#     examples/01-hardware/handle_count.py --selftest    the per-trace vs pooled handle count
#     examples/07-overlap/03_inspect_graph_dumps.py --demo   synthetic post-graph dump
#     examples/08-profiling/attribute_chain.py --selftest    positive + negative control
#     examples/09-iteration/traced_state_gate.py --selftest  gate-on-the-gate
#     examples/10-porting/fp8_scale_adjustment.py        the e8m0 scale adjustment
#
#   On-device (run unless --no-device; need SynapseAI + libscal + one free AIP):
#     examples/01-hardware/synapse_cpp_minimal.cpp       GEMM graph, bit-exact check
#     examples/04-scal/run_device.sh                     05 device probe + 06 ring submit + 07 PDMA copy + 08 MME GEMM
#     examples/02-tpc/run_lane_device.sh                 direct-SCAL TPC lane-id kernel
#
# Every program exits non-zero when its own check fails, so a non-zero exit from this
# script means at least one example DRIFTED. Nothing here is a benchmark.
#
# Usage:
#   tools/run_examples.sh [--no-device] [--module N] [--list]
#
# Module selection: the physical AIP module id (see `hl-smi -m`). Default is the first
# entry of HABANA_VISIBLE_MODULES, or 6. A module another process already holds fails
# with synStatus 8 (busy) -- that is a loud failure, not a silent skip. Give each
# concurrent run its own module.

set -uo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"

CXX=${CXX:-g++}
PYTHON=${PYTHON:-python3}

run_device=1
module_arg=""
list_only=0
while [ $# -gt 0 ]; do
    case "$1" in
        --no-device) run_device=0 ;;
        --module) shift; module_arg=${1:-} ;;
        --list) list_only=1 ;;
        -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

if [ -z "$module_arg" ]; then
    module_arg=${HABANA_VISIBLE_MODULES%%,*}
    module_arg=${module_arg:-6}
fi

tmp=${TMPDIR:-/tmp}/run-examples.$$
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT

pass=0
fail=0
failed_names=()

run() {
    local name="$1"; shift
    if [ "$list_only" = 1 ]; then
        echo "  $name"
        return 0
    fi
    echo "================================================================================"
    echo "== $name"
    echo "================================================================================"
    local log="$tmp/$(echo "$name" | tr ' /:' '___').log"
    if "$@" > "$log" 2>&1; then
        tail -n 4 "$log" | sed 's/^/    /'
        echo "---- PASS: $name"
        pass=$((pass + 1))
    else
        echo "---- FAIL: $name (rc=$?)"
        tail -n 30 "$log" | sed 's/^/    /'
        fail=$((fail + 1))
        failed_names+=("$name")
    fi
}

if [ "$list_only" = 1 ]; then
    echo "CPU-only checks:"
    run "04-scal CPU examples" true
    run "02-tpc lane_probe" true
    run "01-hardware gap_histogram --selftest" true
    run "01-hardware handle_count --selftest" true
    run "07-overlap 03_inspect_graph_dumps --demo" true
    run "08-profiling attribute_chain --selftest" true
    run "09-iteration traced_state_gate --selftest" true
    run "10-porting fp8_scale_adjustment" true
    if [ "$run_device" = 1 ]; then
        echo "On-device checks (module $module_arg):"
        run "01-hardware synapse_cpp_minimal" true
        run "04-scal device probe + ring submit + PDMA + MME GEMM" true
        run "02-tpc direct TPC lane id" true
    fi
    exit 0
fi

# --- CPU-only checks ------------------------------------------------------------
run "04-scal CPU examples" bash examples/04-scal/run.sh
run "02-tpc lane_probe" bash examples/02-tpc/run_lane_probe.sh
run "01-hardware gap_histogram --selftest" "$PYTHON" examples/01-hardware/gap_histogram.py --selftest
run "01-hardware handle_count --selftest" "$PYTHON" examples/01-hardware/handle_count.py --selftest
run "07-overlap 03_inspect_graph_dumps --demo" "$PYTHON" examples/07-overlap/03_inspect_graph_dumps.py --demo
run "08-profiling attribute_chain --selftest" "$PYTHON" examples/08-profiling/attribute_chain.py --selftest
run "09-iteration traced_state_gate --selftest" "$PYTHON" examples/09-iteration/traced_state_gate.py --selftest
run "10-porting fp8_scale_adjustment" "$PYTHON" examples/10-porting/fp8_scale_adjustment.py

# --- On-device checks -----------------------------------------------------------
if [ "$run_device" = 1 ]; then
    # synapse_cpp_minimal: compile here (it takes no build script) and run on the module.
    build_and_run_minimal() {
        "$CXX" -O2 -std=c++17 examples/01-hardware/synapse_cpp_minimal.cpp \
            -I/usr/include/habanalabs -L/usr/lib/habanalabs -lSynapse \
            -o "$tmp/synapse_cpp_minimal" || return 1
        timeout 120 "$tmp/synapse_cpp_minimal" "$module_arg"
    }
    run "01-hardware synapse_cpp_minimal" build_and_run_minimal

    run "04-scal device probe + ring submit + PDMA + MME GEMM" bash examples/04-scal/run_device.sh "$module_arg"
    run "02-tpc direct TPC lane id" bash examples/02-tpc/run_lane_device.sh "$module_arg"
fi

echo
echo "================================================================================"
echo "== summary: $pass passed, $fail failed"
if [ "$fail" -ne 0 ]; then
    for n in "${failed_names[@]}"; do echo "   FAILED: $n"; done
    exit 1
fi
echo "== all selected examples passed their checks"
