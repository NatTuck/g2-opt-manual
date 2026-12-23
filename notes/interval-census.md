# The interval census — what "serial device intervals" means, how many there are, and whether the count is what the wall responds to

Status: **product.** CPU-only (archived traces + archived run logs + source). No engine run,
no HPU use. **Files written: `notes/interval-census.md` and `scratch/interval_census/` only**
(everything under `Archive/`, `notes/` and `scratch/` else was read, never modified; nothing
committed). Written 2026-10-09 by `interval-census`.

**Instruments used (reused first, as instructed):**

| instrument | status | what it gives |
|---|---|---|
| `scratch/wall_bound/wb_whole.py` | **reused, unmodified** | the project's `merged` = `|union(kernel ∪ hpu_op Dma*)|` ÷ steps (whole-trace clip) |
| `scratch/wall_bound/wb_census.py` | **reused, unmodified** | window clip (`_execute_model_generic` frames): region executions, cache lookups, guards, exclusive host ms |
| `scratch/wall_bound/wb_exposed.py` | **reused, unmodified** | exposed decomposition (host self-time split device-busy / device-idle) |
| `scratch/lutptr_review/loo_union.py` | **reused, unmodified** | fp4 leave-one-out on `merged` |
| `Archive/by-date/2026-10-09/wall_experiments/wx_metrics.py` | **reused, unmodified** | the metric set of the wall experiment (its `wall_from_log` is the wall rule used here) |
| `scratch/interval_census/ic_census.py` | **new** | the interval census: maximal runs of `merged`, duration/gap distributions, tolerance sweep, gap-mass histograms, per-gap host attribution, per-family union |
| `scratch/interval_census/ic_table.py` | **new** | joins the census to the unprofiled wall; the fits |
| `scratch/interval_census/ic_loo.py` | **new** | per-family leave-one-out on `merged` (the ranked list of §5) |

**Reproduction check run before any conclusion.** `ic_census.py`'s whole-trace
`kernel ∪ DMA` union reproduces `wb_whole.py`'s `merged` **to 0.000 ms on all 14 traces**
(W0 66.135, W4 65.525, W0b 71.080, W1 51.546, S2 70.696, E1 70.418, S2cold 70.394, F 70.528,
E4flat 63.966, E4ablR 63.655, E3a 60.861, E4 382.333, E4ablW 382.946, E4probe 382.371).
Nothing below is inherited without being re-measured; where a figure is quoted from another
note it is marked *(from …)*.

```bash
source activate.sh
./venv/bin/python scratch/interval_census/ic_census.py Archive/by-date/2026-10-09/wall_experiments/raw/lad_traceW0 --json out/W0.json --top 15
./venv/bin/python scratch/interval_census/ic_table.py            # the counts table + the fits
./venv/bin/python scratch/interval_census/ic_loo.py Archive/by-date/2026-10-09/wall_experiments/raw/lad_traceW0 --top 16
# the whole set (≈2 min, 8-way):
# ⚠ RETENTION PASS (2026-10-11): the four `lad_traceW*` dirs were deleted from `scratch/`; their
# authoritative copies are `Archive/by-date/2026-10-09/wall_experiments/raw/lad_traceW{0,0b,1,4}`. The other ten operands below are
# still in `scratch/`, so the command as written no longer resolves — split it by root:
./scratch/interval_census/runall.sh scratch/lad_trace{W0,W0b,W1,W4,S2,E1,F,E4flat,E4,E3a,E4ablW,E4ablR,S2cold,E4probe}
# →
./scratch/interval_census/runall.sh Archive/by-date/2026-10-09/wall_experiments/raw/lad_trace{W0,W0b,W1,W4} scratch/lad_trace{S2,E1,F,E4flat,E4,E3a,E4ablW,E4ablR,S2cold,E4probe}
```

---

## 0. The three answers, up front

**(1) "Serial device interval" is not a well-defined quantity until you fix a tolerance.**
The literal definition — a maximal contiguous run of `merged` = `kernel ∪ hpu_op Dma*` —
gives **21,068 intervals/step** on W0 at native (ns) resolution, with a **median duration of
0.16 µs**. Close gaps smaller than 2 µs and the count falls to **556**; at 5 µs, **100**; at
50 µs, **86**; at 250 µs, **23**. The count is a monotone function of the tolerance and
nothing else, so any sentence of the form "we need fewer serial device intervals" is
unfalsifiable until the tolerance is stated.

**(2) The wall does not respond to the count — it responds to total busy.** Over the 12
runs that have both a wall and a trace: `wall = 21.73 + 0.9968 × merged`, **r² = 0.99993**;
`wall ~ interval count` gives slope **−0.024 ms per interval** with **r² = 0.10** (the wrong
sign). The single cleanest pair: **E4flat has 10 intervals/step at ε = 50 µs against W0's 86
(−88 %), and its wall is 3.8 ms lower — of which 2.2 ms is the `merged` difference and 1.6 ms
is the `exposed` difference.**
And E4, the slowest run in the archive (403 ms), has the *fewest* intervals (18,100 vs W0's
21,068). **"Fewer intervals" is the wrong objective.**

**(3) The count *is* worth something — but ≤ 0.05 ms of it.** There is no floor in the
interval-duration distribution (durations run to 0), so no per-interval fixed device cost is
visible there. The one direct measurement of a per-launch device floor is the freeze
experiment: 387 `fp4_dequant` launches/step with an identical event count (9,288/step) cost
**0.045 ms/step of device busy when the kernel body is removed** ⇒ **X ≈ 0.12 µs per launch**.
Scaled to all 394 launches/step that is **≤ 0.05 ms of `merged`**. Merging intervals buys
essentially nothing; the fixed cost that *does* matter is host-side (per compiled-region
entry) and is already the ~21.5 ms intercept.

---

## 1. The counts table (Q1)

Every count in play, with its clip. **Clip matters**: the record mixes three clips and two
of the "contradictions" in it are just different clips (see §1.4).

Legend for the value columns: **W0** = `Archive/by-date/2026-10-09/wall_experiments/raw/lad_traceW0`
*(the `scratch/lad_traceW0` copy was **removed by the retention pass**; the **Archive copy is
authoritative**)* (current baseline: break ON, flat write); **S2** = `scratch/lad_traceS2` (2026-10-02 baseline: break ON, 3-D write);
**E4flat** = `scratch/lad_traceE4flat` (break OFF, flat write). All are rank-0 (the
alphabetically first `.gz`), which is what every project instrument uses.

| # | name as the profiler/log emits it | cat | clip | W0 | S2 | E4flat | definition |
|---|---|---|---|---|---|---|---|
| 1 | `enqueueWithExternalEventsExt (accel0)` | `hpu_op` | whole ÷4 | **401.0** | 401.0 | 227.0 | one per Synapse HAL enqueue |
| 2 | `enqueueWithExternalEventsExt (accel0)` | `hpu_op` | window | 399.0 | 399.0 | 225.25 | same, clipped to the decode window |
| 3 | `LaunchRecipe` | `privateuse1_runtime` | whole ÷4 | **394.0** | 394.0 | 220.0 | one per recipe launch (runtime side) |
| 4 | `launch_recipe` | `privateuse1_runtime` | whole ÷4 | 394.0 | 394.0 | 220.0 | device-side record of the same launch |
| 5 | `<built-in method graph_launch of pybind11…>` | `python_function` | whole ÷4 | 394.0 | 394.0 | 220.0 | `recipe_compiler.py:341` |
| 6 | `batch_empty` (pybind) | `python_function` | whole ÷4 | 394.0 | 394.0 | 220.0 | allocator call before each launch |
| 7 | `recipe_compiler.py(258): __call__` | `python_function` | whole ÷4 | 394.0 | 394.0 | 220.0 | the recipe backend entry |
| 8 | `launch` / `Launch` | `privateuse1_runtime` | whole ÷4 | 401.0 | 401.0 | 227.0 | 1:1 with #1 |
| 9 | `run` | `privateuse1_runtime` | whole ÷4 | 408.0 | — | — | 1:1 with #1 + 7 (the 28 non-recipe enqueues) |
| 10 | `TorchDynamo Cache Lookup` | `python_function` | window | **306.75** | 306.75 | 48.75 | one guard-set evaluation per region execution |
| 11 | `Torch-Compiled Region: <compile_id>` | `python_function`/`cpu_op` | window | **306.75** | 306.75 | 48.75 | the region body; 1:1 with #10 |
| 12 | distinct `Torch-Compiled Region` labels | — | run | **121** | 121 | 49 | distinct dynamo `compile_id`s that execute |
| 13 | `guards.py(2201): fn` | `python_function` | window | **4,346.75** | 4,346.75 | 1,854.75 | guard-clause evaluations |
| 14 | `guards.py(2186): hooks_ids_fn` | `python_function` | window | 4,346.75 | 4,346.75 | 1,854.75 | a second, equal-count guard family |
| 15 | `AOTDispatcher Runtime Wrapper Prologue` = `Pregraph bytecode` | `python_function`/`cpu_op` | window | **220.75** | 220.75 | 48.75 | one per AOTAutograd graph = one per segment |
| 16 | `torch/_dynamo/decorators.py(600): graph_break` | `python_function` | window | **86.0** | 86.0 | **0** | 2 per decoder layer (`deepseek_v4.py:1618,1622` / `:1633,1637`) |
| 17 | `compileGraph` | `hpu_op` | window | 5.75 | 5.75 | 5.25 | first-call recipe compiles (7.0 whole ÷4) |
| 18 | `synchronizeEvent (accel0)` | `hpu_op` | whole ÷4 | **651.0** | 678.0 | 481.0 | host syncs |
| 19 | `synchronizeEvent (accel0)` | `hpu_op` | window | 556.25 | 556.75 | 271.0 | same, window clip |
| 20 | kernel events | `kernel` | whole ÷4 | **214,406** | 224,055 | 213,582 | **one per (launch × TPC)** — replication-inflated |
| 21 | `hpu_op` `Dma*` events | `hpu_op` | whole ÷4 | **91,845** | 119,195 | 92,865 | one per (launch × DMA engine) |
| 22 | **device ops** = #20 + #21 | — | whole ÷4 | **306,251** | 343,250 | 306,447 | the PLAN's "306,251 device ops/step" |
| 23 | distinct `recipeHandle` (kernel events) | — | whole | 108 | 127 | 85 | distinct recipes actually enqueued |
| 24 | distinct `recipeHandle` (kernel events) | — | window | 103 | 123 | 73 | ← **this is the record's "123 / 73"** |
| 25 | distinct `recipeHandle` (enqueue events) | — | window | 105 | 124 | 81 | ← the record's "124 / 81" |
| 26 | distinct kernel **names** | — | whole | 707 | 1,606 | 1,842 | includes `fused_kernel_0x<hash>` per recipe ⇒ **not comparable across runs** |
| 27 | distinct kernel `tid`s | — | whole | 33 | — | — | 24 TPCs + 5+ DMA engines + host pseudo-tids |
| 28 | **maximal runs of `merged`** (new, §2) | — | whole ÷4 | **21,068** | 22,328 | 19,097 | the literal "serial device intervals" |

### 1.1 The exact identities (all verified, exact integers)

1. **`TorchDynamo Cache Lookup` = `Torch-Compiled Region` events = region executions**, in
   every trace. (W0: 1227 events over 4 window steps = 306.75; whole-trace ÷4 = 307.00 — the
   1-event difference is the clip, not a discrepancy.) One guard-set evaluation per region
   execution. **This is the honest definition of "region executions".**
2. **region executions = `AOTDispatcher Prologue` + `graph_break`**, exactly.
   S2: `1227 = 883 + 344`; E4flat: `195 = 195 + 0`. (Extends `notes/eager-structure.md` §3.1.1;
   I reproduce it and have no disagreement — the mechanism is still undetermined.)
3. **`graph_launch` = `LaunchRecipe` = `launch_recipe` = `batch_empty` = `recipe_compiler.__call__`**,
   exactly, in every trace (W0 1576 each). This is the only honest "launch" count that is 1:1
   with the recipe backend.
4. **`enqueueWithExternalEventsExt` = `privateuse1_runtime launch` = `privateuse1_runtime Launch`**
   exactly (W0 1604), and **= #3 + 28** (whole trace) / **= #3 + 21** (window). The residual
   is the non-recipe launch path. *(Correction to `notes/eager-structure.md` §3.1.4, which
   says the residual "is `privateuse1_runtime run`, 1632 events whole-trace": `run` is
   **1632 = 408/step**, i.e. 1:1 with the enqueue count **plus** the 28, so it is the runtime
   entry wrapper, not the residual. The residual is 28 whole / 21 window, and it is
   clip-dependent, as that note itself warns.)*
5. **`guards.py: fn` = 14.17 × region executions** (S2/W0 family: 17387/1227) and
   **38.0 ×** (E4flat family: 7419/195). Not a constant.
6. **kernel events ÷ recipe launches is not a constant**: 544 (W0), 569 (S2), 971 (E4flat);
   Dma events ÷ recipe launches: 233 (W0), 303 (S2), 422 (E4flat); device ops ÷ recipe
   launches: 777 (W0), 871 (S2), 1,393 (E4flat). So "device ops" is a per-TPC-launch
   replication count, not a launch count, and it is not even a fixed multiple of one.
7. **`privateuse1_runtime` decomposes exactly** (W0 whole): `run` 1632 + `launch` 1604 +
   `Launch` 1604 + `launch_recipe` 1576 + `LaunchRecipe` 1576 = 7992.

### 1.2 The three "launch" definitions, and which one the wall responds to

| definition | W0 | what it is | does the wall respond? |
|---|---|---|---|
| **L1 — recipe launches** = `LaunchRecipe` = `graph_launch` = `batch_empty` | **394.0** | one per compiled-recipe launch from the dynamo backend | **no** (E4/E4ablR have identical L1 across a 4.8× wall range) |
| **L2 — HAL enqueues** = `enqueueWithExternalEventsExt` = `privateuse1_runtime launch` | **401.0** | L1 + 7 non-recipe enqueues | **no** (same pair; cross-run r² = 0.24, wrong sign) |
| **L3 — device ops** = `kernel` events + `hpu_op Dma*` events | **306,251** | **one event per (launch × TPC / DMA engine)** — a replication count, ~777 per recipe launch | **no as a count** — but it is *collinear with `merged`* in most pairs, which is why it looks predictive (cross-run r² = 0.52, and the E4 pair alone implies 5.37 µs/op vs 0.248 µs/op for the healthy family) |
| **L4 — union runs of `merged`** (new) | **21,068** | maximal contiguous device-busy runs | **no** (r² = 0.10, negative slope) |

**What the wall responds to is none of them — it responds to `merged`**, the *coverage* of
the `kernel ∪ DMA` union (total device busy), with slope 1.0 and a 21.5 ms constant. L3 is
only a proxy for `merged` when the device work is homogeneous; §3 shows the pair that
separates them.

### 1.3 The "region" definitions

| definition | W0 | S2 | E4flat | note |
|---|---|---|---|---|
| distinct `Torch-Compiled Region` labels | **121** | 121 | **49** | distinct `compile_id`s executing |
| region **executions**/step (= `TorchDynamo Cache Lookup`) | **306.75** | 306.75 | **48.75** | 1:1 with #10 |
| recipe **handles** (kernel, window) | 103 | 123 | 73 | distinct recipes enqueued |
| recipe **handles** (enqueue, window) | 105 | 124 | 81 | a different object |
| distinct **segments** (= AOT graphs) | 220.75 | 220.75 | 48.75 | one per AOTAutograd graph |

**The `121 vs 123 vs 124 vs 127` puzzle is solved: they are four different objects on three
different clips.** For S2: 121 = distinct region labels (a *compile_id* count); 123 = distinct
`recipeHandle` on kernel events **in the window**; 124 = distinct `recipeHandle` on **enqueue**
events in the window; 126 = distinct `recipeHandle` over *all* window events; 127 = kernel
events over the *whole trace*; 128 = enqueue events over the whole trace. `wb_census.py`'s
`n_recipe_handles` (kernel events in the window) should be 123 and reads 123 here;
`scratch/eager_structure/census2.txt` prints **125** for the same S2 trace and I could not
reproduce that value from its stated definition — **flagged, unexplained.**

### 1.4 Where I disagree with `notes/eager-structure.md`

That note's reconciliation is correct on every number I re-derived (§2.2's `merged` column
reproduces to 0.000 ms; §3's identities 1–3 hold). Four disagreements:

1. **§3.1.4's attribution of the `enqueue − launch` residual to `privateuse1_runtime run`** —
   wrong; `run` = 1632 whole = 408/step, the residual is 28 whole / 21 window. See §1.1.4.
2. **§2.2 / §2.6 quote `E4`'s wall as 401.0 ms.** By the note's own stated rule (mean of the
   last five `[warmup]` values: `0.410, 0.401, 0.402, 0.401, 0.401`) it is **403.0 ms**. The
   same rule gives **E4ablW = 403.2** (which that note does catch). Neither changes any
   conclusion — the slope is still 1.0 — but the archive's quoted pair (401.0 / 402.0) is
   inconsistent with the archive's own rule. I use 403.0 / 403.2 below.
3. **§3.3 says "the reason 121 ≠ 124 is not determined."** It is determined now (§1.3): they
   are different objects on different clips, not a partition of one object.
4. **It never counts intervals**, so its "(B) DOES NOT SURVIVE" verdict is about region
   *executions*, not about "serial device intervals". The sentence the reviewer objected to
   (`PLAN.md:280`) is a different claim, and §2–§3 below settle *that* one: the interval count
   is a tolerance artefact and the wall is insensitive to it.

---

## 2. "Serial device interval", defined, and counted (Q2)

### 2.1 The definition

> **Interval family** `F` (this is exactly the family the project's `merged` uses, and no
> other): every event with `cat == "kernel"`, plus every event with `cat == "hpu_op"` whose
> name starts with `Dma` (`DmaMemcpy`, `DmaBroadcast`, `DmaMemset`, `DmaTranspose`,
> `StridedDmaViaTranspose`). **Excluded**: all other `hpu_op` events
> (`synchronizeEvent`, `enqueueWithExternalEventsExt`, `eventRecord`, `streamWaitEvent`,
> `getRecipeDebugInfo`, `H2D`, `sibo`, `lin_memset`, `compileGraph`), all `cpu_op`,
> `python_function`, `privateuse1_runtime`, `gpu_memcpy`.

> **Interval.** Let `U = ⋃_{e∈F} [ts_e, ts_e+dur_e]` (the `merged` union). A **maximal
> contiguous device-busy run** is a maximal `[a,b] ⊆ U` with no gap. A **serial device
> interval at tolerance ε ≥ 0** is a maximal run of `U` after every gap `< ε` is closed.
> ε = 0 is the literal definition.

The tolerance is not optional: it is the whole ball game (§2.3).

### 2.2 The census (W0, whole trace, ÷4 steps unless stated)

```
union runs               21,068 /step      (rank spread 19,854 – 21,090 over the 4 TP ranks, ±6 %)
busy (= merged)          66.135 ms/step    (rank spread 65.25 – 66.13)
whole-trace span         113.33 ms/step    (= merged + 47.19 ms of gap)
interior gap             46.39 ms/step     (window clip)
before first interval     0.23 ms/step
after last interval       0.00 ms/step
```

*(`after-last` is reported as a small negative number for E4/E4ablW/W1 because a run that
overlaps the window extends past its last frame; the window-clip bookkeeping is approximate at
the edges by ≤ 0.1 ms/step. Nothing depends on it.)*

**Duration distribution of the intervals** (window clip; counts are over the 4-step window,
mass in ms/step):

| bucket | n | n/step | mass ms/step | % of busy |
|---|---|---|---|---|
| 0–1 µs | 65,132 | 16,283 | 3.12 | 4.7 % |
| 1–2 µs | 9,720 | 2,430 | 3.53 | 5.4 % |
| 2–5 µs | 4,781 | 1,195 | 3.52 | 5.4 % |
| 5–10 µs | 1,618 | 405 | 2.72 | 4.1 % |
| 10–20 µs | 1,275 | 319 | 4.52 | 6.9 % |
| 20–50 µs | 858 | 215 | 7.35 | 11.2 % |
| 50–100 µs | 21 | 5 | 0.51 | 0.8 % |
| 100–200 µs | 409 | 102 | 15.57 | 23.7 % |
| 200–500 µs | 0 | 0 | 0 | 0 |
| 500–1000 µs | 171 | 43 | 24.97 | 38.0 % |

min 0.002 µs · p10 0.00 · median **0.16 µs** · mean 3.14 µs · p90 2.08 µs · max 587 µs.

**The count is dominated by fragments that carry no time.** Splitting at 0.5 µs (whole trace):
**53,304 of the 84,272 runs are < 0.5 µs**, they contain 83,311 events (44,669 of them
single-event runs) and carry **1.006 ms/step = 1.5 % of `merged`**. The device-busy time
lives in the 30,968 runs ≥ 0.5 µs (36.9 events each). The sub-0.5 µs runs are mostly isolated
`DmaTranspose` (13,014), `reduce_sum_fwd_f32` (11,574), `DmaBroadcast` (4,630),
`DmaMemset` (3,587).

**Gap distribution between consecutive intervals** (window clip):

| bucket | n | n/step | mass ms/step |
|---|---|---|---|
| 0–1 µs | 40,163 | 10,041 | 3.14 |
| 1–2 µs | 41,620 | 10,405 | **14.74** |
| 2–5 µs | 1,808 | 452 | 1.43 |
| 5–10 µs | 2 | 0.5 | 0.00 |
| 10–20 µs | 22 | 6 | 0.10 |
| 20–50 µs | 34 | 9 | 0.31 |
| 50–100 µs | 55 | 14 | 1.04 |
| 100–200 µs | 132 | 33 | 4.74 |
| 200–500 µs | 110 | 28 | 7.68 |
| 500–1000 µs | 19 | 5 | 3.61 |
| 1000–2000 µs | 15 | 4 | 4.99 |
| 2000–5000 µs | 1 | 0.25 | 0.71 |
| 5000–10000 µs | 3 | 0.75 | 3.90 |

min 0.00 · median **1.04 µs** · mean 2.24 µs · p90 1.68 µs · max 5,349 µs. **The gap
distribution is bimodal with an almost empty valley at 5–10 µs**: 81,783 gaps below 2 µs and
a tail of ~380 gaps above 10 µs. There are two distinct phenomena, not one.

**The largest gaps, and what device work precedes / follows each** (whole trace; the three
biggest are the three step boundaries — the frames end at t+116.2 / +227.8 / +339.2 and the
holes sit at t+121.8–127.2, +232.8–238.0, +343.7–348.8):

| gap | last device work before | first device work after |
|---|---|---|
| 5,349 µs | `memcpy_i32` (kernel) | `memcpy_i32` (kernel) |
| 5,128 µs | `memcpy_i32` | `memcpy_i32` |
| 5,123 µs | `memcpy_i32` | `memcpy_i32` |
| 2,831 µs | `GEMM` | `cast_bf16_to_f32` |
| 1,992 µs | `fused_kernel_0x16B8BE31_4FE_…` | `DmaMemset` |
| 1,962 µs | `GEMM` | `cast_bf16_to_f32` |
| 1,632 µs | `GEMM` | `DmaMemset` |
| 1,569 µs | `DmaMemcpy` | `cast_i64_to_i32` |
| 1,502 µs | `GEMM` | `cast_bf16_to_f32` |
| 1,329 / 1,324 / 1,245 µs | `GEMM` | `DmaMemset` |

Note the boundary structure: the *frame* gaps are 10.68 / 9.92 / 9.33 ms but the *device-idle
holes* at the boundary are only 5.35 / 5.13 / 5.12 ms — during the first ~5 ms of each
step boundary the device is still draining step *n*.

### 2.3 The count is a function of the tolerance, and of nothing else

Whole-trace runs/step, closing every gap `< ε`:

| ε | W0 | W4 | W0b | W1 | S2 | E1 | S2cold | F | E4flat | E4ablR | E3a | E4 | E4ablW | E4probe |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (native) | 21,068 | 21,073 | 22,384 | 21,650 | 22,328 | 22,097 | 22,220 | 22,261 | 19,097 | 18,728 | 18,270 | 18,100 | 20,755 | 18,095 |
| 0.5 µs | 14,311 | 14,214 | 14,811 | 14,674 | 14,771 | 14,564 | 14,609 | 14,702 | 13,059 | 13,064 | 12,411 | 12,768 | 14,281 | 12,776 |
| 1 µs | 10,994 | 10,811 | 11,308 | 11,288 | 11,284 | 10,992 | 11,046 | 11,132 | 10,326 | 10,035 | 9,652 | 10,004 | 11,025 | 10,052 |
| **2 µs** | **556** | 470 | 538 | 482 | 572 | 529 | 512 | 483 | 340 | 304 | 330 | 285 | 318 | 283 |
| 5 µs | 100 | 82 | 75 | 72 | 85 | 120 | 70 | 71 | 55 | 89 | 94 | 90 | 48 | 90 |
| 10 µs | 100 | 82 | 75 | 71 | 84 | 118 | 69 | 71 | 55 | 89 | 94 | 90 | 48 | 90 |
| 50 µs | 86 | 77 | 66 | 61 | 58 | 94 | 67 | 68 | **10** | **6** | **7** | **2** | **3** | **2** |
| 250 µs | 23 | 41 | 28 | 36 | 24 | 46 | 31 | 34 | 6 | 4 | 5 | 2 | 2 | 2 |
| 1000 µs | 5 | 3 | 5 | 6 | 5 | 4 | 5 | 5 | 3 | 2 | 2 | 2 | 2 | 0 |

The **20×** collapse between ε = 1 µs and ε = 2 µs is the phase transition: the sub-2 µs gaps
are the "comb" of §2.2, and once they are closed what remains is ~500–600 real work units per
step. At ε = 5 µs only ~100 remain — **fewer than the 394 recipe launches** — so the device's
recipe-level work is pipelined, not serialized.

---

## 3. THE DECISIVE QUESTION (Q3): count, or busy + gap?

### 3.1 The fits (12 runs with both a wall and a trace; wall = `wx_metrics.py` rule)

| model | fit | r² |
|---|---|---|
| **wall ~ `merged`** | **wall = 21.731 + 0.99681 · merged** | **0.99993** |
| wall ~ interval count (ε=0) | wall = 635.04 − 0.02399 · n | 0.103 |
| wall ~ interval count (ε=2 µs) | wall = 403.94 − 0.60566 · n | 0.297 |
| wall ~ interval count (ε=50 µs) | wall = 220.58 − 1.81015 · n | 0.279 |
| wall ~ device ops (L3) | wall = −988.2 + 0.00342 · ops | 0.523 |
| wall ~ launches (L2) | wall = 324.99 − 0.58236 · launches | 0.238 |
| wall ~ trace gap/step | wall = 328.70 − 4.94296 · gap | 0.300 |
| wall ~ whole-trace span/step (the "kspan" metric) | wall = −25.07 + 1.05223 · span | 0.992 |
| exposed ~ `merged` | exposed = 21.731 − 0.00319 · merged | 0.128 |
| exposed ~ interval count (ε=0) | exposed = 10.077 + 0.000546 · n | 0.672 |
| exposed ~ interval count (ε=2 µs) | exposed = 17.693 + 0.008388 · n | 0.714 |

**Every count model has a negative slope for the wall** — the runs with fewer intervals are
the slower ones. The only count model with any fit at all is `exposed ~ n`, and its coefficient
is **0.55 ns per interval** (ε=0) / **8.4 ns** (ε=2 µs): 20,000 intervals × 0.55 ns =
**0.011 ms**, 556 intervals × 8.4 ns = **0.005 ms**. Both are proxies for "the healthy family
has both more intervals and a bigger constant", not a per-interval cost. For comparison, the
*mean interval duration* is 3.14 µs — i.e. the count is being priced at 1/5700 of the time
each interval actually occupies.

### 3.2 The pairs that decide it

**(a) Two runs with very different interval counts and similar busy + gap — the wall tracks
busy + gap.** At ε = 50 µs:

| | interval count | `merged` | wall | exposed |
|---|---|---|---|---|
| **W0** | **86 /step** | 66.135 | **88.0** | 21.87 |
| **E4flat** | **10 /step** (−88 %) | 63.966 (−3.3 %) | **84.2** (−4.3 %) | 20.23 |

An **88 % cut in the interval count** buys **3.8 ms of an 88 ms wall**, and **2.2 ms of that
3.8 ms is the `merged` difference alone** (0.9968 × 2.17); the remaining 1.6 ms is exactly the
`exposed` difference (20.23 vs 21.87), i.e. the code-state/extra-env confound. *Caveat: W0 and
E4flat are different code states (2026-10-09 vs 2026-10-03) and E4flat carries extra env; the
pair is the best available, not a one-variable experiment.*

**(b) The same pair at ε = 0 and the extreme run.** E4 (the slowest run in the archive,
**403.0 ms**) has **18,100** intervals/step — **14 % fewer** than W0's 21,068 (E4probe, the
other 403 ms arm, has 18,095) — and **2** intervals at ε = 50 µs against W0's 86 (a **43×**
cut) with a **4.6× larger** wall. The count is anti-correlated with the wall.

**(c) Does the flat write change the count or only the total DMA busy? — both, and the wall
follows the total.** W0b (3-D write) → W0 (flat write), same session, same code state:
`DmaMemcpy` events 113,965 → 84,090 (−26 %), `union(DmaMemcpy)` 21.633 → 16.940 (−4.69 ms),
`union(DmaTranspose)` 7.155 → 7.045 (−0.11 ms, unchanged), total `merged` 71.080 → 66.135
(−4.95 ms), interval count (ε=0) 22,384 → 21,068 (−5.9 %), **wall 93.6 → 88.0 (−5.6 ms)**.
So the flat write is a **device-work** change that happens to also move the count by 6 %;
the wall moves with the 4.95 ms of busy (Δwall/Δmerged = 1.13).

**(d) Does the freeze change the count or only the total? — only the total, and that is the
cleanest test in the archive.** W0 → W1 (`libfp4_dequant_frozen.so`, one build flag, same op,
same signature, same launches, same regions, same recipes):

| | fp4 events/step | fp4 launches/step | `union(fp4)` | interval count (ε=0) | `merged` | wall |
|---|---|---|---|---|---|---|
| W0 | 9,288 | 387 | 22.633 | 21,068 | 66.135 | 88.0 |
| W1 | **9,288** | **387** | **0.045** | 21,650 (+2.8 %) | 51.546 (−14.59) | **73.0** (−15.0) |

**Identical event count, identical launch count, 22.59 ms of device-busy removed, wall down
15.0 ms** (Δwall/Δmerged = 1.029). The wall responds to the busy, not the count.

### 3.3 Sub-question: is there a per-interval FIXED device cost?

**At the union-run level: no floor.** Interval durations run down to 0.002 µs; the median is
0.16 µs; 63 % of the runs carry 1.5 % of the busy (§2.2). A fixed cost X per interval would
show as a floor at X; there is none. The gap distribution has no floor either.

**At the launch level: the floor is measured directly, and it is tiny.** The freeze is a
measurement of exactly this: the same 387 `fp4_dequant` launches/step, with the body removed,
still cost **0.045 ms/step** of `merged` ⇒ **X ≈ 0.116 µs per launch** of device busy
(the 24 TPC events of a frozen launch overlap almost completely: median event duration in W1
is 0.004 µs, max 0.80 µs). Extrapolated to all **394 launches/step: ≤ 0.046 ms**. Compare with
the fp4 family's LOO of 12.09 ms — **the fixed part is 0.4 % of it.**

**The fixed cost that is real is host-side, and it is the ~21.5 ms intercept — but it is NOT
proportional to the region count either.** The standalone `kchain` fit gives
`wall_us = 9.62 + 67.43 × K` for K region *entries* (r² = 0.9992; *from* `JOURNAL.md:17599`
/ `PLAN.md:216`, instrument `src/custom_ops/kchain/`, not re-run here). In the engine,
306.75 entries × 67.4 µs = **20.7 ms** — which matches the 21.5 ms intercept numerically. But
**E4flat has 48.75 entries/step (6.3× fewer) and its exposed is 20.23 ms** (W0's is 21.87 ms).
So the engine's intercept is *not* 48.75 × 67.4 = 3.3 ms. **The `n_entries × 67.4 µs` model
does not survive the 49-label family.** The engine's own per-entry host price is 138 µs
(42.58 ms of `TorchDynamo Cache Lookup` self-time ÷ 306.75) — and that *does* scale with
entries (E4flat 19.58 ms ÷ 48.75 = 402 µs/entry, which is *larger*, because each entry now
runs a much bigger region). Either way: **merging intervals is worth ≤ 0.05 ms; merging
region *entries* is worth something, but its price is not the whole 21.5 ms.**

---

## 4. Attributing the idle (Q4)

### 4.1 The split: between intervals vs before-first / after-last

On the profiled decode window (W0, ms/step):

| component | W0 | W1 | E4flat | E4 |
|---|---|---|---|---|
| window span | 112.45 | 99.58 | 62.64 | 225.54 |
| `merged` (window clip) | 65.83 | 48.56 | 43.57 | 212.69 |
| **device idle** | **46.62** | 51.02 | 19.08 | 12.85 |
| — between intervals (interior gaps) | **46.39 (99.5 %)** | 50.83 | 18.99 | 12.89 |
| — before the first interval | **0.23 (0.5 %)** | 0.21 | 0.09 | 0.05 |
| — after the last interval | **0.00** | −0.01 | 0.00 | −0.10 |

**The idle is essentially all *between* device intervals; the edges are ~0.2 ms/step (0.5 %).**
Nothing is to be won by shrinking the head or tail.

### 4.2 Is it many small gaps or a few large ones? Both — and the small ones dominate the count

From §2.2's gap-mass table (W0, window, ms/step):

* gaps **< 5 µs**: **83,591 of the 83,985 gaps (99.5 % by count)** → **19.31 ms/step (41 % by
  time)** of the idle;
* gaps **≥ 50 µs**: **335 gaps (0.4 % by count)** → **26.67 ms/step (57 % by time)**;
* the **three step-boundary holes** (5.35 / 5.13 / 5.12 ms) → **3.90 ms/step (8 %)**;
* the remaining **56 gaps of 10–50 µs → 0.41 ms/step (1 %)**.

So: the *count* is a sub-µs phenomenon, the *time* is split roughly 41 % sub-5 µs / 57 % above
50 µs, and the step boundary — the thing one would naturally blame — is only 8 % of it.

### 4.3 What the host is doing during it, and what the trace cannot say

`wb_exposed.py`'s split, reproduced by `ic_census.py`, runner thread only, self-time of events
that fall inside a device-idle interval (W0, ms/step):

| | W0 | W1 | E4flat | E4 |
|---|---|---|---|---|
| device idle | 46.62 | 51.02 | 19.08 | 12.85 |
| runner-thread `python_function` self-time inside it | **28.36 (61 %)** | 31.46 | 11.71 | 10.59 |
| `cpu_op` self-time inside it | 17.42 | 19.24 | 5.99 | 1.97 |
| `privateuse1_runtime` self-time inside it | 2.31 | 2.79 | 2.25 | 0.47 |

(`cpu_op` and `privateuse1_runtime` nest inside `python_function`; **do not add the three** —
the `python_function` tree is the only internally-consistent one.)

Top named frames inside the idle (W0): `TorchDynamo Cache Lookup` **9.89**,
`launch_recipe` 2.28, `aten::_copy_from` 2.25, `guards.py(2201): fn` 1.80,
`eval_frame.py(1240): _fn` 1.34, `graph_launch` (pybind) 1.29, `Pregraph bytecode` 1.27,
`batch_empty` 1.24, `AOTDispatcher Prologue` 1.19, `runtime_wrappers.py(534)` 1.12,
`torch/__init__.py(2526): __eq__` 1.06. Rolled up: **dynamo guard machinery ≈ 15.6 ms**,
**launch handshake ≈ 5.6 ms**, **aot wrapper ≈ 4.5 ms**.

**The largest idle intervals are host-covered only partly.** For W0's three 5.3 ms boundary
holes the host self-time inside is ~1.25 ms each (24 %); the rest has *no* runner-thread
event, because the host is blocked in the C++/runtime layer.

**What the trace cannot attribute — stated plainly.** `synchronizeEvent` carries a Synapse
**stream** id, not an OS tid: verified on W0, its 2,604 events live on 5 pseudo-tids
(1948238552, 1940841176, 1931453144, 1793068328, …) while the runner thread is **tid 789**;
`enqueueWithExternalEventsExt` is on a single pseudo-tid 700154584 and `LaunchRecipe` on
1314. **None of them intersects the runner thread**, so the trace cannot split the idle into
"host computing" vs "host blocked in a sync". `46.62 − 28.36 = 18.3 ms/step` (39 %) of the
window idle has no runner-thread `python_function` self-time at all. **The unprofiled 21.5 ms
`exposed` therefore cannot be attributed by the trace**; all that can be said is that on the
profiled window 61 % of the idle is runner-thread Python self-time dominated by
guard/launch/aot machinery, and the profiler inflates the window by 24.5 ms relative to the
wall on this run.

---

## 5. The ranked list (Q5)

**The list is meaningful — but it is a list of device-busy *totals*, not of interval counts.**
The two are not the same ordering: `DmaTranspose` is #4 by union and #5 by leave-one-out,
`gather_nd_mxnet_fwd_u8` is #6 by union and #4 by LOO. What has to shrink is **`merged`**, and
the honest per-family number is the **leave-one-out** (LOO) — how much of `merged` disappears
if that family's intervals vanish — because families overlap: on W0 the 710 family unions sum
to **88.65 ms** against a `merged` of **66.14 ms**, i.e. **22.5 ms (25 %) of the summed union
is cross-family overlap.**

### 5.1 W0 (current baseline) — ranked by LOO, ms/step

| # | family | n/step | union | **LOO** | overlap | % of merged |
|---|---|---|---|---|---|---|
| 1 | **`fp4_dequant_fwd_gaudi2`** | 9,288 (387 launches) | 22.633 | **12.086** | 10.547 | **18.3 %** |
| 2 | **`DmaMemcpy`** (DMA) | 84,090 | 16.940 | **10.784** | 6.156 | **16.3 %** |
| 3 | **`GEMM`** | 8,924 | 11.477 | **7.515** | 3.961 | **11.4 %** |
| 4 | `gather_nd_mxnet_fwd_u8` | 3,096 | 4.382 | 2.069 | 2.313 | 3.1 % |
| 5 | `DmaTranspose` | 50,790 | 7.045 | 1.647 | 5.398 | 2.5 % |
| 6 | `DmaBroadcast` (DMA) | 6,235 | 5.075 | 1.536 | 3.539 | 2.3 % |
| 7 | `reduce_sum_fwd_f32` | 3,909 | 1.472 | 1.330 | 0.142 | 2.0 % |
| 8 | `generate_bitonic_chunks_f32` | 104 | 0.978 | 0.810 | 0.168 | 1.2 % |
| 9 | `bitshift_fwd_i32` | 9,288 | 0.793 | 0.742 | 0.051 | 1.1 % |
| 10 | `gather_elements_fwd_bf16` | 946 | 0.655 | 0.655 | 0.000 | 1.0 % |
| 11 | `gather_fwd_bf16` | 4,191 | 0.719 | 0.529 | 0.190 | 0.8 % |
| 12 | `reduce_max_fwd_bf16` | 516 | 0.660 | 0.430 | 0.230 | 0.7 % |
| 13 | `cast_bf16_to_f32` | 3,594 | 0.428 | 0.333 | 0.095 | 0.5 % |
| 14 | `cast_i64_to_i32` | 1,749 | 0.483 | 0.193 | 0.290 | 0.3 % |
| 15 | `constant_i64` | 1,534 | 0.621 | 0.118 | 0.503 | 0.2 % |
| 16 | `gather_nd_mxnet_fwd_f32` | 3,268 | 2.523 | 0.196 | 2.327 | 0.3 % |
| | **all 16 together** | | 76.884 | **55.302** | | 83.6 % |
| | the other 694 families (derived: total − top 16) | | 11.768 | ~10.8 | | ~16 % |

**Three families are 46 % of `merged`** (fp4 12.09 + DmaMemcpy 10.78 + GEMM 7.52 = 30.38 ms).
Add `gather_nd_mxnet_fwd_u8` and `DmaTranspose` and it is 54 %.

### 5.2 The same ranking on the other arms (LOO, ms/step)

| family | W0 | W1 (freeze) | W0b (3-D) | E4flat | E3a | E4 |
|---|---|---|---|---|---|---|
| `fp4_dequant_fwd_gaudi2` | **12.086** | **0.000** | 12.079 | 12.289 | 12.284 | 12.286 |
| `DmaMemcpy` | 10.784 | **12.814** | 13.317 | 8.363 | 7.796 | **325.074** |
| `GEMM` | 7.515 | 7.488 | 7.036 | 6.374 | 5.763 | 6.448 |
| `gather_nd_mxnet_fwd_u8` | 2.069 | 2.011 | 2.096 | 1.885 | 2.232 | 2.189 |
| `DmaTranspose` | 1.647 | **4.100** | 1.718 | 1.564 | 1.562 | 1.523 |
| `DmaBroadcast` | 1.536 | 3.605 | 1.538 | 1.476 | 1.584 | 1.509 |
| `reduce_sum_fwd_f32` | 1.330 | — | — | — | — | — |
| `generate_bitonic_chunks_f32` | 0.810 | — | — | — | — | — |
| `bitshift_fwd_i32` | 0.742 | — | — | — | — | — |

Two things to read off it. (i) **The freeze zeroes exactly one row and nothing else** — the
LOO of every other family is unchanged within 0.06 ms except three, which *rise* because the
fp4 overlap was hiding them: `DmaMemcpy` +2.03, `DmaTranspose` +2.45, `DmaBroadcast` +2.07
(and the fp4 row itself 12.086 → 0.000). (ii) **E4 is one row**: `DmaMemcpy` LOO 325.07 of a
382.33 `merged` (85 %); the 3-D paged write materialises ~50,000 extra `DmaMemcpy`
events/step into a single family.

### 5.3 What the list says to do (and not do)

* **The list is not a list of things to merge.** Merging `DmaTranspose`'s 50,790 events/step
  into fewer launches would touch its *union* (7.05 ms) but its **LOO is 1.65 ms** — 77 % of
  it is already covered by other device work.
* **The list is a list of things to make cheaper or remove.** The three rows that matter are
  `fp4_dequant` (a kernel rewrite — the W1 fusion budget), `DmaMemcpy` (the flat write already
  took 4.7 ms of it; the rest is the KV/compressor traffic) and `GEMM` (fp8 expert GEMM).
* **The interval count does not appear in the list at all**, because it is not a property of
  the device work — it is a property of the tolerance you chose to look at it with.

---

## 6. What I could not determine

| unknown | why | cheapest settlement |
|---|---|---|
| whether the 0.5–2 µs "comb" gaps are real device idle or a profiler timestamp artefact | the trace gives ns timestamps but no independent ground truth for the holes; the 4 TP ranks disagree by ±6 % on the count | a Synapse-level DMA/TPC utilisation counter, or a run with `--hpu-profiler` at a coarser granularity |
| what the ~110 gaps of 200–500 µs per trace *are* (27/step) | the neighbours name the device work but not the host cause | per-gap host frames with `with_stack=True` on the gap boundaries |
| `census2.txt`'s 125 recipe handles for S2 (I get 123 window / 127 whole from its stated definition) | not reproducible from the note's definition | re-read `scratch/eager_structure/census2.py`'s handle expression |
| whether the 49-label family's 20.2 ms exposed is the same object as the 121-label family's 21.9 ms | E4flat is a different code state + extra env; W6 (the same-session cell) hangs the engine | unobtainable per `Archive/by-date/2026-10-09/wall_experiments/README.md` §5.1 |
| whether the interval count *causes* anything | no arm in the archive changes the count without changing `merged` (the freeze changes `merged` at constant count; the flat write changes both) | an arm that changes the count at constant `merged` — e.g. `PT_HPU_ENABLE_*_GRAPH_SPLIT` (unmeasured since 2026-09-20, `notes/launch-path-residual.md` §3), which changes launches with kernels unchanged |
| the unprofiled 21.5 ms's split between sync-wait and host compute | `synchronizeEvent` has a Synapse stream id, not an OS tid (§4.3) | a runtime change, or a `record_function` around each `torch.hpu.synchronize`-class call |

---

## 7. Corrections to the record

1. **`PLAN.md:280` / `JOURNAL.md:17845` — "an order-of-magnitude reduction in the number of
   *serial device intervals* and *region entries*".** The second half is a real lever; the
   first half is not, because the interval count is a tolerance artefact (§2.3), the wall is
   insensitive to it (§3.1: r² = 0.10, negative slope), the run with the fewest intervals has
   the largest wall (§3.2b), and the fixed per-interval device cost is ≤ 0.12 µs
   (§3.3). **Suggested replacement: "an order-of-magnitude reduction in `merged` (device
   busy) and in the number of compiled-region entries."**
2. **`PLAN.md:222` / `JOURNAL.md:17605` — "`TorchDynamo Cache Lookup` is exactly 1:1 with
   region entry (verified three ways; the engine's 306.8 == 306.8)."** Correct, and reproduced
   exactly (306.75 == 306.75 window; 307.00 == 307.00 whole ÷4).
3. **The `kchain` pricing "one more region entry costs 67.4 µs".** True standalone, but the
   engine's exposed is **not** `n_entries × 67.4 µs`: E4flat has 48.75 entries and 20.23 ms
   exposed (§3.3). Quote the pricing as a standalone-harness result, not as an engine model.
4. **`notes/eager-structure.md` §3.1.4's `privateuse1_runtime run` residual** — `run` is
   408/step, the residual is 7.0/step whole (5.25 window) (§1.1.4).
5. **`E4`'s wall is 403.0 ms, not 401.0** by the archive's own stated rule (mean of the last
   five `[warmup]` values); `E4ablW` is 403.2, not 402.0 (§1.4.2). No conclusion changes.
6. **"device ops = 306,251/step" is a per-TPC replication count**, ~777 events per recipe
   launch (§1.1.6). It is not a count of device work units. Any sentence of the form
   "306,251 device ops in 66.5 ms = 0.217 µs/op, perfectly serial" is a restatement of
   `merged ÷ events`, not an independent measurement.
7. **All window-clip numbers in this project come from one TP rank.** The four ranks of W0
   disagree by **±6 %** on the interval count (19,854–21,090/step), by **±0.9 ms** on
   `merged` (65.25–66.13) and by up to **14.5 ms** on the profiled window (98.41–112.94
   ms/step). `wb_census.py` / `wx_metrics.py` / `ic_census.py` all take
   `sorted(glob)[0]`. Quote the rank.
