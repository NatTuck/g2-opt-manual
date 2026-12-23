#!/usr/bin/env bash
#
# Compile lane_probe.c and check the compiler's own output for the three facts
# the manual states about the TPC:
#
#   1. read_lane_id_4b_b() emits `READ %V0, V_LANE_ID_32`
#   2. SW_L0CS emits a load with the `l0cs` cache hint
#   3. the kernel prologue touches MMIO 0x538 (the kernel_config word)
#   4. `tpc-clang -dM -E` defines MAX_SLM 16384 and MAX_VLM 81920
#
# Needs only tpc-clang (no device). Exit 0 = all four checks pass.

set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here"

TPC_CLANG=${TPC_CLANG:-/usr/bin/tpc-clang}
out=${TMPDIR:-/tmp}/lane_probe.$$
mkdir -p "$out"
trap 'rm -rf "$out"' EXIT

fail=0
check() {
    local name="$1" pattern="$2" file="$3"
    if grep -qE "$pattern" "$file"; then
        echo "  OK   $name"
    else
        echo "  FAIL $name (no match for: $pattern)"
        fail=1
    fi
}

echo "== compiling lane_probe.c with $TPC_CLANG -march=gaudi2 -O2 -S =="
"$TPC_CLANG" -march=gaudi2 -O2 -S lane_probe.c -o "$out/lane_probe.s"

echo "== listing checks =="
check "lane id"        'READ[[:space:]]+%V[0-9]+, V_LANE_ID_32' "$out/lane_probe.s"
check "SW_L0CS hint"   'ld_tnsr[[:space:]]+l0cs'              "$out/lane_probe.s"
check "kernel_config"  '0x538'                                "$out/lane_probe.s"

echo "== macro checks (tpc-clang -dM -E) =="
"$TPC_CLANG" -march=gaudi2 -dM -E -x c /dev/null 2>/dev/null > "$out/macros.txt"
check "MAX_SLM 16384"  '#define MAX_SLM 16384'  "$out/macros.txt"
check "MAX_VLM 81920"  '#define MAX_VLM 81920'  "$out/macros.txt"
check "V_LANE_ID_32"   '#define V_LANE_ID_32 read_lane_id_4b_b' "$out/macros.txt"

echo
if [ "$fail" = 0 ]; then
    echo "PASS -- all checks matched"
else
    echo "FAIL -- see the checks above"
fi
exit "$fail"
