#!/bin/bash
# Build the manual with -W (warnings as errors) into a private directory.
# Usage: tools/build_manual.sh <name>
#   <name> is a short slug for this caller (so parallel builds don't collide).
set -u
name="${1:-default}"
root="$(cd "$(dirname "$0")/.." && pwd)"
out="/tmp/strong-cod-root/build-$name"
log="/tmp/strong-cod-root/build-$name.log"
mkdir -p "$out"
cd "$root" || exit 1
/tmp/strong-cod-root/sphinxvenv/bin/sphinx-build -b html -W --keep-going . "$out" > "$log" 2>&1
status=$?
tail -n 25 "$log"
echo "----"
echo "build exit=$status  (log: $log)"
exit $status
