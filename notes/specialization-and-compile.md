# Specialization and compile contract

Status: **requirement (Part A) + plan (Part B)**. Merged 2026-10-04 from
`notes/zero-compile-after-warmup.md` + `notes/intentional-specialization-params.md`
(both archived to `Archive/by-date/2026-10-04/old-notes/`).

Enforced by `notes/enforce-validation.md` **S4** (specialization count exact + headroom) and
**S11** (both compile levels, keyed, with the per-region checklist below). Related:
`PLAN.md` §2.2 criterion 4 (launch/sync budget), `AGENTS.md` (specialization rules).

---

# Part A — the requirement: zero compiles after warmup

**This is a requirement, not a proxy.** Like "no single uncompiled-dispatch op", it is a property we are
sure must hold. Compilation during warmup is expected. Compilation during steady state means
the shapes / specialization parameters / op set the steady state uses were **not covered by
warmup**, so **any timing measured over that window is invalid**.

There are **two independent compile levels**, each with its own cache and key. **Both** must
be zero after warmup.

## A1. Condition 1 — zero new **recipes** (`recipe_key`)

* Level: dynamo + the HPU compile backend.
* Pipeline: Python → FX graph → (partition into XPU clusters) → TorchScript JIT IR
  (`_fx_to_jit_lowering`) → `graph_compile(jit_ir, range_infos=..., in_symbol_idx_map=...)`
  → **recipe** (`RecipeValueSpec` / `InternalRecipeHandle`).
* Key: **`recipe_key`** — the JIT IR plus the *declared shape ranges* (`RangeInfo`), **not**
  concrete shapes.
* Guarded by: `PostWarmupCompileGuard` layers 1–2 (`torch._dynamo.config.error_on_recompile`,
  `PT_HPU_DISALLOW_TORCH_COMPILE`).
* Observed by: `TORCH_TRACE` → `compilation_metrics` / `guard_added_fast`.

## A2. Condition 2 — zero new **Synapse graphs** (`graph_key`)

* Level: Synapse, at **launch** time.
* Pipeline: `HabanaLaunchOpPT::CompileGraphWithRange(recipe, inputs, Bucket&,
  ShapeTensorStruct, DynamicBucketInfo, ...)` → `synGraphCompile(InternalRecipeHandle**,
  InternalGraphHandle*, ...)` → **Synapse graph** (`InternalGraphHandle`).
* Key: **`graph_key`** — the recipe plus concrete shapes plus the `Bucket`, the
  `ShapeTensorStruct` map and `DynamicBucketInfo`. Folds in `get_active_graph_unique_key`.
* Guarded by: **nothing today. This is the gap.** `get_active_recipe_counter` exists in the
  backend `.so` but is not bound to Python.
* Observed by: the profiler's `compileGraph` events (`recipeName ".graph_dumps/NNNN"`), and
  the bridge log `"HabanaOp recipe cache :: adding new recipe to cache ::"`.

## A3. Naming trap

The profiler event named **`compileGraph` is the Synapse graph compile (condition 2)**, *not*
a dynamo/FX compile. Our guard passing while `compileGraph` stayed at 93/step is exactly this:
**condition 1 was clean, condition 2 was untouched.**

## A4. Per-region checklist

Every compiled region is tracked (see `src/spec_manifest.py`, and the per-region review
checklist now carried by `notes/enforce-validation.md` §3.3). For each region **both**
conditions are reviewed:

| check | what to review | source |
|---|---|---|
| 1a | **recipe count** — how many recipes the region compiles | `compilation_metrics` variants |
| 1b | **recipe guard keys** — shape + *all* other specialization parameters, Python ints included | `guard_added_fast` exprs |
| 1c | each key is **intentional** — a fixed bucket value is expected; a Python int that **varies between steps** is a bug to fix, not a case to warm | human/LLM review |
| 2a | **Synapse graph count** — how many `graph_key`s the region produces at launch | `compileGraph` events / bridge log |
| 2b | the `graph_key` inputs (`Bucket` / `ShapeTensorStruct` / `DynamicBucketInfo`) are stable across steps | level-2 investigation |

A region is "clean" only when 1a–1c **and** 2a–2b hold.

## A5. Measured status (2026-09-21)

Harness warm phase (8 decode steps) + `collective_rpc("arm_compile_guard")`, then a measured
window. The guard armed on all 4 workers and **never tripped**:

* **Condition 1: clean.** No dynamo/backend compile after arming.
* **Condition 2: VIOLATED.** The measured **decode** window still shows **93 `compileGraph`**
  events per step (233,744 kernels). The measured **prefill** window shows **0**.
* Wall unchanged: **0.324 s** for the decode step (vs 0.316 s before). So condition 1 was
  never the wall; **condition 2 is still open.**

### A5.1 Condition-2 root cause (2026-09-21)

From the bridge logs (`HABANA_LOGS=… LOG_LEVEL_ALL=1 LOG_LEVEL_ALL_PT=1`):

* The **JIT IR hash is stable** for a given graph (`hash_code : 8260599134091856690,
  is dynamic : false`).
* But every decode step produces a **new `recipe_key`**, and every lookup is a **miss**
  (`Can't read metadata file …/recipe-cache/<key>_…metadata`), so it recompiles and re-stores.
* The graph name suffix `syn_<X>_<X>` increments by **1000 per step** (`…1239000`, `…1240000`,
  `…1247000`, …).
* The graph inputs include **non-bucket sizes**: `[2177, 1024]` (= 2048+129), `[2053, 64]`
  (= 2048+5), `[21908, 1600000]`. The leading dims look like **live-entry counts**.
* Recipe cache on disk: **12,138 recipes / 2.9 GB**.

This matches the manifest: `forward_decode`'s guard provenance is the compressor
(`_run_compressor_decode` → `_run_compressor_impl` → `_compressor_compilable`) and its keys
are symbolic dims (`s33 >= 512`, `s68 >= 512`, `Ne(s68 - 512, 0)`).

**So the shapes are data-dependent**, and that is what makes both keys miss. The fix is code:
make those dims static (fixed-size buffers + masks). The function's docstring already claims
"no dynamic shapes ever reach the graph", so this is a gap between stated intent and behaviour.

**Not yet pinned:** the exact tensor/line introducing the varying leading dim. Candidate: the
compressor sparse-gather / state path (`_gather_paged_entries`,
`_comp_state_paged_vectorized`), whose `N` is a live count.

## A6. Trace-window gotcha

The vLLM HPU profiler names its traces `<rank>.<ts>.pt.trace.json.gz` — the `decode` /
`prefill` prefix is **not** in the filename. Distinguish them by content (`forward_decode` vs
`forward_prefill` python frames, or the kernel count: ~234k for decode, ~3.0M for prefill).
When counting condition-2 `compileGraph` events, make sure you are looking at the decode trace.

---

# Part B — the policy: which specialization parameters to keep

Status: **plan only — nothing here is implemented.** Written after measuring what the compiled
graphs actually cost (2026-09-24). Related: `PLAN.md` phases L5/L6.

## B1. The question

HPU has no dynamic shapes: every tensor shape **and every Python int used in the traced code**
is part of the guard set, so each distinct value produces its own compiled graph. Which means
we *choose* the instance count by choosing the parameters we pass:

* **shapes** — forced on us by the static-shape model (buckets). Not on the table.
* **ints** — ours. Today the DSv4 path bakes per-layer values in (e.g. each layer's cache page
  is built in-graph from its own layer int, `_dsv4_page`, `deepseek_v4.py:252-279`), so the
  instance count scales with `n_layers` (43).

Observed scale: **~194 distinct recipes per decode step, 160 used by exactly one layer** — i.e.
almost all specialization is per-layer and `S ∝ n_layers`, not `S ∝ region kinds`.

## B2. The tradeoff, stated correctly

Reducing instances is **never host-side cost** — it *saves* host work (fewer compiles, fewer
recompiles, fewer guards evaluated) and saves device **memory** (each instance holds its own
graph buffers). The only thing it can cost is **device runtime**, because a baked-in constant
is an immediate the compiler can fold (layer offsets become addresses instead of runtime index
arithmetic) and an exact shape gives optimal fusion/tiling.

So both sides of the ledger are device-side:

| | benefit of specializing | cost of specializing |
|---|---|---|
| device runtime | baked constants + shapes ⇒ less index math, better fusion | — |
| device memory | — | ~55 MB/instance (arithmetic below) |
| host | — | compile + guard churn (**a saving when instances are removed**) |

> **The actual question: how much device runtime does a given specialization *parameter* buy,
> and is that worth the device memory it consumes?**

## B3. What we measured (2026-09-24)

Pool = 94.62 GiB/rank, weights = 43.78 GiB, `gpu_memory_utilization=0.8`:

| point | allocated | max allocated |
|---|---|---|
| post-build (weights + KV) | 64.31 GiB | 64.31 GiB |
| post-warmup (+ compiled graphs) | 75.30 GiB | **94.50 GiB** (99.9 % of the pool) |

* retained graph/activation footprint ≈ **11 GiB** (= 75.30 − 64.31)
* transient demand during the first decode's compilation ≈ **30 GiB** above post-build
* with the default `VLLM_GRAPH_RESERVED_MEM=0.1` (~4 GiB of headroom) the run dies at the first
  warmup decode with `PT_DEVMEM Allocation failed for size::1073741824 (1024)MB`
* ~11 GiB / ~194 instances ≈ **~55 MB per compiled instance** (hypothesis — see B5)
* KV in that run: 20.5 GiB — for a workload (2048 ctx, 1 sequence) needing < 1 GiB

## B4. Plan (de-guard A/B on device time)

1. **Baseline**: current per-layer int guards, S ≈ 194/step. Read from the profile trace:
   per-region device op counts and device time (the *benefit* half of the ledger), plus
   `[mem] post-warmup` for the memory half.
2. **Variant**: de-guard. Pass each layer's typed page as a graph **argument** instead of
   building it in-graph from a per-layer int (`PLAN.md` L6). Known blocker: the `aot_autograd`
   view-mutation assertion on typed views of one shared base; candidate fix is one distinct
   base tensor per group. Expected: S collapses toward the shape-forced floor.
3. **Measure, per variant**: device op count, step wall, and `[mem] post-warmup` footprint.
   * device time ≈ same ⇒ the specialization bought nothing on device: take the memory and the
     compile/guard savings — it was pure cost.
   * device time worse by X ms ⇒ X is the price of the freed memory; price it against what the
     memory buys (KV blocks ×256 tokens, or headroom to keep the run inside the pool).
4. **Keep an instance only where it measurably cuts device time.** Everything else should be
   collapsed — that is a strict win (host churn and device memory both drop).

## B5. Notes / open questions

* The ~55 MB/instance figure assumes the footprint scales with instance count. Step 3 is what
  tests that; if the footprint does *not* fall with S, the memory is in something else
  (transient activation workspace, recipe/kernel state per launch) and this plan is void.
* **Coalescing regions (L5) alone does *not* reduce S** when the coalesced region still guards
  on each layer's ints — the parameter, not the region boundary, is what sets S. (Confirmed
  empirically 2026-10-02: `DSV4_LAYER_GROUP=4` coalesced the compiled units and moved no
  operational count.)
* The graph/KV split is expressed by `VLLM_GRAPH_RESERVED_MEM` (fraction of `available`
  reserved for HPUGraphs; the rest minus a dummy block becomes KV), with
  `gpu_memory_utilization` as the overall cap — see `hpu_worker.py:446-470`.
* For the measurement runs we provision KV to the workload (<1 GiB needed): e.g.
  `VLLM_GRAPH_RESERVED_MEM=0.9` at util 0.8 gives KV ≈ 4 GiB and leaves the rest of the pool
  for graphs + transient, which is what a 2k-context, single-sequence profile needs.
