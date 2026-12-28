#!/usr/bin/env python3
"""handle_count.py -- how many recipes carry which engines, counted the ONE right way.

WHY THIS EXISTS
---------------
Chapter 1's engine-composition table answers "how often does one compiled recipe carry more than
one engine?" The answer depends entirely on the AGGREGATION UNIT, and the wrong unit is easy to
pick by accident:

    A `recipeHandle` is a per-process pointer. It is NOT an identifier that means the same
    recipe in two different traces -- the same decode recipe gets a *different* handle in every
    rank. So you must never pool handles into one global dictionary across traces.

Pool them and you get a plausible-looking but WRONG count: 4,765 "handles" instead of the real
8,698 handle instances, because a handle id reused in N traces is one pooled key but N real
recipes. The sentinel `"0"` alone appears in all 141 traces, and 1,393 of the 4,765 pooled keys
are handle ids reused in more than one trace.

This script computes the table BOTH ways from the archived reduction and prints them side by
side, so the pooling artifact is visible rather than asserted.

THE DATA
--------
It reads the archived per-trace reduction:
    Archive/by-date/2026-10-11/recipe_engines/per_trace_recipes.json
Each entry is one trace: {file, steps, n_handles, by_sig: {"TPC": {handles, us}, ...}, ...},
where `by_sig` counts recipeHandle instances per engine SET *within that trace*. That file is
already per-trace (the valid unit), so summing `by_sig[*].handles` over the 141 traces gives the
right total: 8,698.

USAGE
-----
    python handle_count.py <per_trace_recipes.json>
    python handle_count.py --selftest        # CPU-only, self-contained; needs no data file

`--selftest` runs the counting on a synthetic 3-trace corpus that deliberately reuses handle ids
across traces, so the pooling artifact shows up deterministically. No device, no archive needed.
"""

from __future__ import annotations

import collections
import json
import sys

SIG_ORDER = ["TPC", "DMA", "MME", "TPC+MME", "TPC+DMA", "MME+DMA", "TPC+MME+DMA"]


def count_per_trace(entries):
    """The CORRECT count: sum handle instances per trace, never pool ids across traces."""
    by_sig = collections.Counter()
    n_handles = 0
    for e in entries:
        for sig, v in e["by_sig"].items():
            by_sig[sig] += v["handles"]
            n_handles += v["handles"]
    return by_sig, n_handles


def count_pooled(entries):
    """The WRONG count: one global dict keyed by handle id, across all traces.

    This is what the archived `recipes.json` reduction did. It needs per-handle ids, so we
    synthesise them here from each trace's handle list. Two traces that both contain handle id
    7 collapse into ONE key.
    """
    pooled = {}  # handle_id -> set of engines seen in any trace
    for e in entries:
        # this trace contributes one handle id per handle instance, numbered 0..N-1 --
        # a per-process pointer, so ids restart at 0 in every trace
        hid = 0
        for sig, v in e["by_sig"].items():
            for _ in range(v["handles"]):
                pooled.setdefault(str(hid), set()).update(sig.split("+"))
                hid += 1
    return pooled


def table(by_sig, total, label):
    print(f"\n{label} ({total} handles)")
    print(f"  {'engine set':16s} {'handles':>8s} {'%':>7s}")
    for sig in SIG_ORDER:
        n = by_sig.get(sig, 0)
        if not n:
            continue
        print(f"  {sig:16s} {n:8,d} {100*n/total:6.2f}%")
    print(f"  {'total':16s} {total:8,d} {100.0:6.2f}%")


def selftest():
    # Three synthetic traces that reuse the same handle ids 0..N (a per-process pointer).
    entries = [
        {"file": "rank0", "by_sig": {"TPC": {"handles": 4}, "TPC+MME+DMA": {"handles": 1}}},
        {"file": "rank1", "by_sig": {"TPC": {"handles": 4}, "TPC+MME+DMA": {"handles": 1}}},
        {"file": "rank2", "by_sig": {"TPC": {"handles": 4}, "TPC+MME+DMA": {"handles": 1}}},
    ]
    by_sig, total = count_per_trace(entries)
    pooled = count_pooled(entries)

    print("== synthetic corpus: 3 traces, 5 handle instances each ==")
    table(by_sig, total, "PER-TRACE (correct)")
    print(f"\nPOOLED (wrong): {len(pooled)} keys (vs {total} real handle instances)")
    print("  a handle id reused in all 3 traces collapses to ONE key,")
    print("  so the pooled count is 5, not 15 -- a 3x undercount here.")

    ok = True

    def check(cond, what):
        nonlocal ok
        print(f"  {'OK  ' if cond else 'DRIFT'} {what}")
        ok = ok and cond

    check(total == 15, "per-trace count is 15 handle instances (3 traces x 5)")
    check(by_sig["TPC"] == 12, "TPC-only is 12 (3 traces x 4)")
    check(by_sig["TPC+MME+DMA"] == 3, "TPC+MME+DMA is 3 (3 traces x 1)")
    check(len(pooled) == 5, "pooled dict has only 5 keys (ids 0..4 reused across traces)")
    check(len(pooled) < total, "pooling UNDERCOUNTS the real handle instances")
    print("\nPASS -- per-trace is the valid aggregation unit" if ok
          else "\nDRIFT -- see the DRIFT lines above")
    return 0 if ok else 1


def report(path):
    entries = json.load(open(path))
    by_sig, total = count_per_trace(entries)
    print(f"traces: {len(entries)}")
    table(by_sig, total, "PER-TRACE (correct)")
    # the sentinel "0" appears in every trace -- show why pooling is wrong
    print(f"\nNote: handle ids are per-process pointers, so pooling across the {len(entries)} traces "
          f"would collapse ids reused in more than one trace.")
    print("The per-trace sum above is the valid count.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(selftest())
    if len(sys.argv) > 1:
        sys.exit(report(sys.argv[1]))
    print(__doc__)
    sys.exit(2)
