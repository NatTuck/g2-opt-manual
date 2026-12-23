# Intentional specialization parameters (later optimization)

Status: **plan only** — nothing here is implemented. Written after measuring what the
compiled graphs actually cost (2026-09-24). Related: `PLAN.md` phases L5/L6,
`notes/continue.md` §1 (device-bound diagnosis), `AGENTS.md` (specialization rules).

## The question

HPU has no dynamic shapes: every tensor shape **and every Python int used in the traced
code** is part of the guard set, so each distinct value produces its own compiled graph.
Which means we *choose* the instance count by choosing the parameters we pass:

* **shapes** — forced on us by the static-shape model (buckets). Not on the table.
* **ints** — ours. Today the DSv4 path bakes per-layer values in (e.g. each layer's cache
  page is built in-graph from its own layer int, `_dsv4_page`, `deepseek_v4.py:252-279`),
  so the instance count scales with `n_layers` (43).

Observed scale: **~194 distinct recipes per decode step, 160 used by exactly one layer(`notes/continue.md`, `AGENTS.md`) — i.e. almost all specialization is per-layer and
`S n_layers`, not `S ∝ region kinds`.

## The tradeoff, stated correctly

Reducing instances is **never host-side cost** — it *saves* host work (fewer compiles,
fewer recompiles, fewer guards evaluated) and saves device **memory** (each instance holds
its own graph buffers). The only thing it can cost is **device runtime**, because a baked-in
constant is an immediate the compiler can fold (layer offsets become addresses instead of
runtime index arithmetic) and an exact shape gives optimal fusion/tiling.

So both sides of the ledger are device-side:

| | benefit of specializing | cost of specializing |
|---|---|---|
| device runtime | baked constants + shapes ⇒ less index math, better fusion | — |
| device memory | — | ~55 MB/instance (arithmetic below) |
| host | — | compile + guard churn (**a saving when instances are removed**) |

> **The actual question: how much device runtime does a given specialization *parameter*
> buy, and is that worth the device memory it consumes?**

## What we measured2026-09-24)

Pool = 94.62 GiB/rank, weights = 43.78 GiB, `gpu_memory_utilization=0.`:

| point | allocated | max allocated |
|---|---|---|
| post-build (weights + KV) | 64.31 GiB | 64.31 GiB |
| post-warmup (+ compiled graphs) | 75.30 GiB | **94.50 GiB** (99.9% of the pool) |

* retained graph/activation footprint ≈ **11 GiB** (= 75.30 − 64.31)
* transient demand during the first decode's compilation ≈ **30 GiB** above post-build
* with the default `VLLM_GRAPHERVED_MEM=0.1` (~4 GiB of headroom) the run dies at the
  first warmup decode with `PT_DEVMEM Allocation failed for size::1073741824 (1024)MB`
* ~11 GiB / ~194 instances ≈ **~55 MB per compiled instance** (hypothesis, see below)
* KV in that run: 20.5 GiB — for a workload (2048 ctx, 1 sequence) needing <1 GiB

## Plan (de-guard A/B on device time)

1. **Baseline**: current per-layer int guards, S ≈ 194/step. Read from the profile trace:
   per-region device op counts and device time (the *benefit* half of the ledger), plus
   `[mem] post-warmup` for the memory half.
2. **Variant**: de-guard. Pass each layer's typed page as a graph **argument** instead of
   building it in-graph from a per-layer int (`PLAN.md` L6). Known blocker: the
   `aot_autograd` view-mutation assertion on typed views of one shared base;
   candidate fix is one distinct base tensor per group. Expected: S collapses toward the
   shape-forced floor.
3. **Measure, per variant**: device op count, step wall, and `[mem] post-warmup` footprint.
   * device time ≈ same ⇒ the specialization bought nothing on device: take the memory and
     the compile/guard savings — it was pure cost.
   * device time worse by X ms ⇒ X is the price of the freed memory; price it against what
     the memory buys (KV blocks ×256 tokens, or headroom to keep the run inside the pool).
4. **Keep an instance only where it measurably cuts device time.** Everything else should be
   collapsed — that is a strict win (host churn and device memory both drop).

## Notes / open questions

* The ~55 MB/instance figure assumes the footprint scales with instance count. Step 3 is
  what tests that; if the footprint does *not* fall with S, the memory is in something else
  (transient activation workspace, recipe/kernel state per launch) and this plan is void.
* Coalescing regions (L5) alone does **not** reduce S when the coalesced region still guards
  on each layer's ints — the parameter, not the region boundary, is what sets S.
* The graph/KV split is expressed by `VLLMGRAPH_RESERVED_MEM` (fraction of `available`
  reserved for HPUGraphs; the rest minus a dummy block becomes KV), with
  `gpu_memory_utilization` as the overall cap/`, see `hpu_worker.py:446-470* For the measurement runs we provision KV to the workload (<1 GiB needed): e.g.
  `VLLM_GRAPH_RESERVED_MEM=0.9` at util 0.8 gives KV ≈ 4 GiB and leaves the rest of the pool
  for graphs + transient, which is what a 2k-context, single-sequence profile needs.
