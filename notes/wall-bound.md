# What actually bounds the decode step's wall time

Status: **product.** CPU-only attribution from archived traces and archived run logs.
**No engine run, no HPU use.** Instruments written for this note (both new, both
re-runnable, both under `scratch/wall_bound/`):

| instrument | what it does |
|---|---|
| `scratch/wall_bound/wb_whole.py` | per-step **whole-trace** device census: launches, syncs, device ops, `kernel ∪ DMA` merged, kernel span, distinct region labels. `steps` = number of `_execute_model_generic` python frames. |
| `scratch/wall_bound/wb_census.py` | the same plus **per-category exclusive host time** on the runner thread, clipped to the decode window. |
| `scratch/wall_bound/wb_exposed.py` | splits each runner-thread host frame's **exclusive (self) time** between *device-busy* and *device-idle* (= exposed) by the fraction of the frame that lies inside the `kernel ∪ DMA` union. This is the exposed-time decomposition. |

Reproduction checks run before any conclusion was drawn:

* `wb_census.py scratch/lad_traceF` reproduces the `op_census` headline **exactly** —
  `315,975` device ops/step, `kernel ∪ DMA merged = 64.32 ms`, `exposed = 48.30 ms`
  (window = `forward_decode` frames, 4 steps). *(The whole-trace clip gives 346,404 /
  70.53 — a different clip, both correct.)*
* `phaseL_metrics.py scratch/lad_traceS2 --spec-dir scratch/lad_specS2 --check-baseline`
  reproduces `runS2` exactly: launches 395.8/step, syncs 554.0/step, kernel busy 48.3 %,
  cadence 232.1 µs, 246 compile ids over 25 regions, per-region max 43.
* `launch_path_probe.py` reproduces the S2 host partition (115.8 ms/step exclusive,
  101 % of the window, 0 nesting violations).

Re-run everything in this note with:

```bash
source activate.sh
# per-step device census (launches/syncs/ops/merged/regions) for any trace dir:
./venv/bin/python scratch/wall_bound/wb_whole.py scratch/lad_traceS2 scratch/lad_traceE4flat ...
# the same + per-category exclusive host time:
./venv/bin/python scratch/wall_bound/wb_census.py scratch/lad_traceS2 --json /tmp/s2.json
# the exposed decomposition (host self-time split by device-busy / device-idle):
./venv/bin/python scratch/wall_bound/wb_exposed.py scratch/lad_traceS2 scratch/lad_traceE4flat
# the launch/sync clip check (395.8/554.0) and the runS2 baseline comparison:
./venv/bin/python src/validation/phaseL_metrics.py scratch/lad_traceS2 \
    --spec-dir scratch/lad_specS2 --check-baseline
# the op-census headline (315,975 / 64.32 / 48.30):
./venv/bin/python src/validation/op_census.py scratch/lad_traceF --window decode
# the wall frame:
rg -n '^\[warmup\] [0-9.]+s steps=' Archive/by-date/2026-10-02/run*.log
```

---

## 0. The single most important thing: two frames, and the record mixes them

Every number below is tagged with **which clock it is on**:

| frame | how it is obtained | property |
|---|---|---|
| **W (wall)** | the unprofiled `[warmup] Ns steps=[...]` line in the run log | the ground truth for "how long is a step". 5 steady values, 4 steps each. |
| **P (profiled window)** | the trace's own step window (`forward_decode` frames, or `_execute_model_generic` frames) | **profiler-inflated.** S2: P = 114.6 ms/step against W = 93.2 ms (+21.4 ms). The 2026-09-19 state: `with_stack=True` 0.316 s vs the low-overhead control 0.303 s (`JOURNAL.md:6531-6534`) — both profiled, so that +13 ms is a lower bound on the inflation. |
| **K (kernel span)** | `max(kernel end) − min(kernel start)`, ÷ steps | device-side, profiler-insensitive, ≈ W for device-bound configs (E4: 403.7 vs W 403; E4flat: 88.9 vs W 84.2) but ≠ W for host-bound ones (S2: 115.5 vs 93.2). |

**`merged` (the `kernel ∪ DMA` union) is a device-side quantity and is essentially
profiling-insensitive** — S2 window 70.62 vs whole-trace 70.70. So it is legitimate to
compare a W-frame wall against a K-frame merged. This note therefore defines

> **exposed ≡ wall(W) − merged(kernel ∪ DMA, whole-trace ÷ steps)**

and states separately, where the note's own 48.30 ms figure is quoted, that it is on the
**P** frame and inflated by the profiler.

The two "contradictory" launch/sync pairs in the record are **not** contradictions — they
are the same S2 trace on two different clips:

| clip | launches/step | syncs/step | source |
|---|---|---|---|
| `_execute_model_generic` frames (4) | **399.0** | **556.8** | `notes/launch-path-residual.md` §0.1; reproduced here |
| `forward_decode` frames (172) | **395.8** | **554.0** | `phaseL_metrics.py --check-baseline`; reproduced here |
| whole trace ÷ 4 | 401.0 | 678.0 | `wb_whole.py` — includes the profiler start barrier (~487 syncs / 260 ms) |

The 573/1048 pair is a **different code state** (2026-09-19/20, `with_stack=True`) — see §1.

---

## 1. TASK 1 — the per-run launch / sync / wall / ops table

### 1a. Runs with a surviving trace (all numbers re-measured here, not inherited)

All rows: TP=4, one decode step, `LAD_WARM_STEPS=6`, `LAD_PROF_STEPS=6`,
`LAD_PREFILL_WINDOW=0`, `DSV4_FP4_CUSTOM=1`, `GC_KERNEL_PATH=…/libfp4_dequant_kernels.so`.
`launches/syncs/ops/merged/recipes/regions` are **whole-trace ÷ 4** (`wb_whole.py`);
`wall` is the mean of the 5 steady `[warmup]` values in the run's log; `exposed = wall − merged`.

| run | code state (the one thing that differs) | **wall W (ms)** | **merged (ms)** | **exposed (ms)** | launches | syncs | device ops | distinct recipe handles | distinct region labels |
|---|---|---|---|---|---|---|---|---|---|
| **S2** | baseline (break ON, 3-D paged write) | **93.2** | 70.70 | **22.5** | 401.0 | 678.0 | 343,250 | 123 | 121 |
| **E1** | S2 + `DSV4_LAYER_GROUP=4` | **92.6** | 70.42 | 22.2 | 401.0 | 649.8 | 346,320 | 123 | 121 |
| **S2cold** | S2, cold recipe cache | **92.4** | 70.39 | 22.0 | 401.0 | 658.8 | 346,255 | 124 | 121 |
| **E4flat** | break OFF + flat write + all work real | **84.2** | 63.97 | 20.2 | 227.0 | 481.0 | 306,447 | 73 | 49 |
| **E4ablR** | break OFF, reads real, write **stubbed** | **84.6** | 63.66 | 20.9 | 186.0 | 428.2 | 307,616 | 70 | 49 |
| **E3a** | break OFF + compressor op stubbed | **80.0** | 60.86 | 19.1 | 186.0 | 429.8 | 301,721 | 70 | 49 |
| **E4** | break OFF, real compressor, **3-D paged write** | **403.0** | 382.33 | 20.7 | 186.0 | 429.8 | 366,585 | 70 | 49 |
| **E4ablW** | break OFF, write real, reads **stubbed** | **403.2** | 382.95 | 20.3 | 227.0 | 445.0 | 370,005 | 92 | 49 |
| traceF | S2 + fp4 custom op, `VLLM_HPU_PROFILER_ACTIVITY=1` | (no log) | 70.53 | — | 401.0 | 662.2 | 346,404 | 123 | 121 |

Sources: wall — the `[warmup] … steps=[…]` line of
`Archive/by-date/2026-10-02/run{S2,E1,S2cold,E4flat,E4ablW,E4ablR}_*.log:404`, and of
`runE4_clean_BREAK0_2026-10-02.log:421` and `runE3a_census_GUARDwarn_2026-10-02.log:421`;
trace — `scratch/lad_trace{S2,E1,S2cold,E4flat,E4,E3a,E4ablW,E4ablR}`, rank file 0 of each dir;
recipes/regions — `wb_whole.py` (`recipeHandle` of `cat=kernel` events;
`Torch-Compiled Region: *` event labels in the decode window).

> **Correction (2026-10-11) — the `wall` column of the 1a table.** `E4` and `E4ablW` were
> quoted as 401.0 / 402.0 ms. By this note's own rule (the mean of the 5 steady `[warmup]`
> values) the archived logs give **403.00** (`runE4_clean_BREAK0_2026-10-02.log:421`) and
> **403.20** (`runE4ablW_2026-10-03.log:404`). Both rows are corrected above, together with
> their `exposed` (= wall − merged) and the same two values wherever else they appear in this
> note. **No conclusion changes** — the same correction is recorded independently in
> `notes/interval-census.md` §1.4.2 / §5.5 and in `JOURNAL.md`. The note's *derived* figures
> were computed with the superseded pair and are **left standing, flagged**: §3a's fit becomes
> `21.29 + 0.9979·merged` (r² 0.99994), §3b's become `16.35 + 0.00884·syncs` (8.8 µs/sync) and
> `18.30 + 0.00972·launches` (9.7 µs/launch), and §7c's intercept becomes 18.3 ms.

> **The pair that decides most of it is E4 vs E4ablR.** Same launches (186.0 / 186.0), same
> syncs (429.8 / 428.2), same recipe count (70 / 70), same region count (49). The wall
> differs by **4.76×** (403.0 vs 84.6 ms) and **100 % of that difference is in `merged`**
> (382.33 vs 63.66, Δ = 318.7 ms against Δwall = 318.4 ms). E4ablW reproduces E4
> (403.2 / 382.95) and E4flat reproduces E4ablR (84.2 / 63.97), so the pair is a 2×2, not a
> coincidence.
>
> **What that pair does and does not separate.** It separates the *counts* (launches, syncs,
> regions, recipes) from device work: the counts are identical while the wall moves 4.8×.
> It does **not** separate *op count* from *`merged`*: the slow run has **19 % more device
> ops** (366,585 vs 307,616, Δ = 58,969 at 5.40 µs/op) — and those extra ops *are* the
> 55,833 `DmaMemcpy ≥ 50 µs` that make the `merged` difference. Any op-count model fitted on
> this pair gets 5.40 µs/op; fitted on the other six runs it gets 0.248 µs/op. **Separating
> op count from device time is exactly what §6's experiment is for.**

### 1b. Runs whose traces do not survive (2026-09-19/20 code state — inherited, marked)

`scratch` copies of the 1a/1b traces were `/tmp/opencode/lad_trace_1{a,b}` and are **gone**.
These rows are read from `JOURNAL.md` and are **inherited-and-unverified** except where I
reproduced them (nothing here is reproducible — the artifacts are gone).

| run | launches | syncs | kernels | wall | source |
|---|---|---|---|---|---|
| A (before 1a) | *not recorded* | *not recorded* | 312,015 | 0.307 s | `JOURNAL.md:6490-6495` |
| 1a | *not recorded* | *not recorded* | 242,432 | 0.319 s | `JOURNAL.md:6490-6495` |
| 1b | **573** (control) | **1048** (control) | 233,912 | **0.316 s** (0.303 s control) | `JOURNAL.md:6531-6539` |
| collective splits OFF | **444** (−23 %) | 979–1020 | 233,578 | **0.308 s** | `JOURNAL.md:6674-6677` |
| B1 (o_proj dequant cache) | **573** (0 %) | **1008** (−50) | 233,917 | 0.326 s | `JOURNAL.md:6736-6737` |
| L5 `DSV4_LAYER_GROUP=4` | **573** (0 %) | **1102** (+44) | 233,914 | 0.324 s | `JOURNAL.md:6762-6767` |
| L0d (RMSNorm region) | **573** (0 %) | **1104** (+46) | 233,927 | 0.317 s | `JOURNAL.md:6645-6646` |
| L6 (de-guard) | 573 | — | — | 0.324 → 0.318 s | `JOURNAL.md:6914` |
| low-overhead control (1b state) | **573** | **1048** | 233,912 | **0.303 s** | `JOURNAL.md:6531-6539` |

`573 / 1048 / 194 recipes / 20.2 % busy` is the 2026-09-20 `with_stack=True` trace;
`phaseL_metrics.py`'s own docstring (`src/validation/phaseL_metrics.py:57-79`) says so and
prints it side by side with `runS2` precisely so it cannot be re-mixed. **1a/1b's launch
count is not recorded anywhere**; the two changes (1a = the fp4 op emitting the interleave
in native `[o0‖o1]` order instead of a `torch.stack`; 1b = the fp8 expert GEMM) are both
*inside* a compiled region and remove no graph break, so the launch count is 573 by
construction — but that is an inference, not a measurement. **Mark it as inferred.**

---

## 2. TASK 2 — decomposing the exposed time

### 2a. The budget, on the wall frame

| run | wall W | merged | **exposed** | exposed share of W |
|---|---|---|---|---|
| E3a | 80.0 | 60.86 | **19.1** | 24 % |
| E4flat | 84.2 | 63.97 | **20.2** | 24 % |
| E4ablR | 84.6 | 63.66 | **20.9** | 25 % |
| S2cold | 92.4 | 70.39 | **22.0** | 24 % |
| E1 | 92.6 | 70.42 | **22.2** | 24 % |
| S2 | 93.2 | 70.70 | **22.5** | 24 % |
| E4 | 403.0 | 382.33 | **20.7** | 5.1 % |
| E4ablW | 403.2 | 382.95 | **20.3** | 5.0 % |

**The exposed time is a ~19–22.5 ms constant across a 5× range of wall time.** It is not
proportional to anything the project has been optimising.

The note's own **48.30 ms exposed** is the same quantity on the **P frame** of `traceF`
(P window 112.62 ms vs S2's unprofiled 93.2). The profiler's own overhead lands entirely in
the exposed bucket: S2 exposed is 43.98 ms on P and 22.5 ms on W, a **21.5 ms** difference
which is the same order as the P−W window inflation (21.4 ms). **Quote 48.30 only with the
P-frame label.**

### 2b. What the host is doing during the exposed time (the decomposition asked for)

`wb_exposed.py`, window = the 4 `_execute_model_generic` frames, runner thread only,
exclusive (self) time of every `python_function` / `cpu_op` / `privateuse1_runtime` event,
split by whether the event lies in a device-busy or a device-idle interval. **This is a
partition: the host self-time attributed to device-idle ≈ the exposed interval length.**

| run | window/step | dev busy | dev idle | host self-time | of which **during dev-busy** | **during dev-idle (=exposed)** |
|---|---|---|---|---|---|---|
| S2 | 114.6 | 70.62 | 43.98 | 121.97 | 75.40 | **46.56** |
| E1 | 124.1 | 70.35 | 53.78 | 132.22 | 76.01 | **56.21** |
| S2cold | 115.8 | 67.37 | 48.47 | 123.26 | 71.83 | **51.43** |
| E4flat | 62.6 | 43.57 | 19.08 | 70.87 | 50.05 | **20.82** |
| E3a | 61.4 | 43.11 | 18.34 | 67.19 | 47.50 | **19.69** |
| E4ablR | 62.3 | 44.78 | 17.52 | 68.72 | 49.94 | **18.79** |
| E4 | 225.5 | 212.60 | 12.95 | 306.78 | 292.95 | **13.83** |

By category, **exposed-attributed** self-time, ms/step:

| run | python_function | cpu_op | privateuse1_runtime | total |
|---|---|---|---|---|
| S2 | 27.64 | 16.35 | 2.57 | 46.56 |
| E1 | 33.46 | 19.91 | 2.83 | 56.21 |
| S2cold | 30.63 | 17.69 | 3.11 | 51.43 |
| E4flat | 12.58 | 5.99 | 2.25 | 20.82 |
| E3a | 11.85 | 6.14 | 1.70 | 19.69 |
| E4ablR | 10.93 | 6.14 | 1.71 | 18.79 |
| E4 | 11.40 | 1.97 | 0.47 | 13.83 |

By named frame (S2, exposed ms/step — the largest items):

| ms | frame | bucket |
|---|---|---|
| **9.56** | `TorchDynamo Cache Lookup` | dynamo guard evaluation |
| 2.55 | `launch_recipe` | launch handshake |
| 1.75 | `torch/_dynamo/guards.py(2201): fn` | dynamo guards |
| 1.51 | `aten::_copy_from` | activation plumbing |
| 1.34 | `graph_launch` (pybind) | launch handshake |
| 1.32 | `torch/_dynamo/eval_frame.py(1240): _fn` | dynamo |
| 1.31 | `aot_autograd/runtime_wrappers.py(534): runtime_wrapper` | aot wrapper |
| 1.29 | `batch_empty` (pybind) | launch handshake |
| 1.22 | `Pregraph bytecode` | aot wrapper |
| 1.18 | `AOTDispatcher Runtime Wrapper Prologue` | aot wrapper |
| 1.04 | `torch/__init__.py(2526): __eq__` | dynamo guards |
| 0.96 | `recipe_compiler.py(258): __call__` | recipe/compile backend |
| 0.95 | `aten::view` | plumbing |
| 0.85 | `<eval_with_key>.859(4): forward` | aot wrapper |
| 0.79 | `guards.py(2186): hooks_ids_fn` | dynamo guards |
| 0.67 | `_top_saved_tensors_default_hooks` | aot wrapper |
| 0.64 | `eval_frame.py(956): compile_wrapper` | dynamo |

Rolled up, S2's 46.56 ms of exposed host self-time is:

| bucket | ms/step | share |
|---|---|---|
| **dynamo guard machinery** (`Cache Lookup` + `guards.py:fn` + `eval_frame:_fn` + `__eq__` + `hooks_ids_fn` + `compile_wrapper` + `_top_saved_tensors_hooks`) | **≈ 15.8** | 34 % |
| **launch handshake** (`launch_recipe` + `graph_launch` + `batch_empty` + the two unnamed pybind methods) | **≈ 6.0** | 13 % |
| **aot_autograd runtime wrapper** (`runtime_wrapper` + `Pregraph bytecode` + `AOTDispatcher Prologue` + `<eval_with_key>.forward`) | **≈ 4.6** | 10 % |
| recipe/compile backend | 0.96 | 2 % |
| tensor plumbing (`_copy_from`, `view`) | 2.46 | 5 % |
| long tail (< 0.6 ms each) | ≈ 16.7 | 36 % |

and the same roll-up for E4flat's 20.82 ms: dynamo ≈ 5.3 (25 %), launch handshake ≈ 4.0
(19 %), aot wrapper ≈ 1.9 (9 %), tail ≈ 9.6 (46 %).

**What the traces cannot separate, and what is missing:**

1. **There is no `user_annotation` category in any of these traces** (checked: `traceF`,
   `S2`, `E1`, `E4flat` — 0 events). The categories that exist are `kernel` (897,516 in
   traceF), `hpu_op` (518,428), `python_function` (283,047), `cpu_op` (9,878),
   `privateuse1_runtime` (7,992), `gpu_memcpy` (136). So the decomposition is
   `python_function` + `cpu_op` + `privateuse1_runtime` + `hpu_op`, and only
   `python_function` nests exactly (0 nesting violations inside its own tree).
2. **`cpu_op` and `privateuse1_runtime` overlap `python_function` and cannot be added to
   it.** Summing the three categories gives 228 ms/step for S2 in a 114.6 ms window — a
   2× over-count. Each category is a separate, internally-consistent tree.
3. **The `hpu_op` sync/launch events are runtime-side and their summed durations exceed the
   step**, so they cannot be attributed to the exposed interval: S2 `synchronizeEvent`
   sums to **184.3 ms/step** (window clip, 556.8 events) inside a 114.6 ms window;
   whole-trace 219.0 ms/step inside a 93.2 ms step. **The syncs overlap each other**, which
   alone refutes "exposed = n_syncs × per_sync_cost" as a serial model (§3).
4. **Nothing in the trace separates "host computing" from "host blocked in a sync".** The
   `hpu_op` `synchronizeEvent` events have a Synapse stream id as their `tid`, not the OS
   thread id, so they cannot be intersected with the runner-thread frames. This is the
   measurement that is missing, and it is the only thing that would let one split the
   20 ms constant into "sync waiting" vs "real host work".

---

## 3. TASK 3 — the fits

### 3a. The right regression is `wall ~ merged`, not `wall ~ syncs`

| model | fit (n = 8) | r² |
|---|---|---|
| **wall ~ merged** | **wall = 21.63 + 0.9929 · merged** | **0.99994** |
| wall ~ device ops | wall = −1178 + 0.00400 · ops | 0.565 |
| wall ~ syncs | wall = 459.2 − 0.5580 · syncs | 0.195 |
| wall ~ launches | wall = 316.1 − 0.5412 · launches | 0.151 |
| wall ~ recipes | wall = 300.0 − 1.4367 · recipes | 0.066 |

`wall ~ merged` has slope **0.993** — 1 ms of extra `kernel ∪ DMA` occupancy costs 1 ms of
wall — and intercept **21.6 ms**, which is exactly the exposed constant of §2a. The three
launch/sync/recipe fits have the **wrong sign** (E4/E4ablW are the low-launch, low-sync,
low-recipe, huge-wall runs) and r² ≤ 0.20. Excluding the two 3-D-write runs, every model
correlates (n = 6: merged 1.29×/r²=0.996, launches 48.6 µs/r²=0.93, syncs 45.0 µs/r²=0.93,
ops 0.248 µs/r²=0.95) — **because in that subset everything moves together** (S2-family vs
E4-family). The subset fit cannot separate them; the full set can, and it says launches and
syncs are not the binding variable.

### 3b. `exposed ~ n_syncs × per_sync_cost` — **refuted by ~28×**

Fitted on the 8 runs with both numbers (all on the wall frame):

| model | fit | r² | implied marginal cost |
|---|---|---|---|
| exposed ~ syncs | exposed = 14.32 + **0.01194 · syncs** | 0.795 | **11.9 µs/sync** |
| exposed ~ launches | exposed = 17.02 + **0.01290 · launches** | 0.761 | **12.9 µs/launch** |

Both fit about equally (launches and syncs are collinear, r ≈ 0.99, so **the data cannot
separate them**), and both are dominated by their intercept: **14–17 ms of the ~20 ms
exposed is a constant that neither count explains.**

The per-sync costs the record quotes are *summed* durations, not marginal costs:

| | S2 | E4flat | ratio |
|---|---|---|---|
| syncs/step (window clip) | 556.8 | 271.0 | |
| summed `synchronizeEvent` ms/step | 184.3 | 152.8 | |
| **implied per-sync (summed)** | **331 µs** | **564 µs** | — |
| **fitted marginal (this fit)** | **11.9 µs** | | **28–47× smaller** |
| `LaunchRecipe` per launch (summed) | 93.8 µs | 107.8 µs | |
| **fitted marginal per launch** | **12.9 µs** | | **7–8× smaller** |

> **Both `LaunchRecipe` columns are now one instrument** — the `eager-structure.md` §2.2 census
> (S2 36.95 ms ÷ 393.8 = 93.8 µs; E4flat 23.68 ms ÷ 219.75 = 107.8 µs). The E4flat cell read
> **122.3 µs** until 2026-10-11; that figure is a *different instrument* —
> `Archive/by-date/2026-10-08/launch-path-residual.md` §0.2's `LaunchRecipe` summed host
> (107.5 ms ÷ 4 = 26.9 ms/step, ÷ 219.8 = 122.3 µs) — and is recorded here so the
> two-instrument history stays visible rather than erased. The derived multiple moves with it:
> **7–8×**, not 7–9×.

**Verdict.** The sync hypothesis is refuted as a *serial* model: the summed sync time
(184–219 ms/step) exceeds the whole step, so the syncs overlap; and the marginal cost
implied by the cross-run fit is 12 µs, not 331–610 µs. The launch hypothesis is refuted by
the same argument plus the E4 pair (identical launches, 4.8× wall). **The data supports
"exposed ≈ a ~17 ms constant + ~10–13 µs per launch/sync"**, i.e. the launch/sync path is a
small, bounded contributor inside the constant — consistent with the independent
attribution of §2b, where the whole launch handshake contributes only **~6.0 ms** to S2's
exposed (and 12.9 µs × 399 launches = 5.2 ms agrees).

**Caveat, stated plainly:** n = 8, three distinct launch values, two code families, and the
exposed range is only 19.1–22.5 ms. The launch/sync slopes are weak; the *intercept* is the
robust part.

---

## 4. TASK 4 — reconciling the 1a/1b contradiction

**The contradiction as posed:** 1a/1b removed 78,103 kernels/step (312,015 → 233,912, −25 %)
and 540 ms of summed kernel time (−34 %), and the wall was flat (0.307 → 0.316 s). An
op-count model at 0.295 µs/op predicts −23 ms.

**Resolution — three independent reasons, all from artifacts:**

1. **The 0.295 µs/op coefficient is a cross-sectional ratio at one operating point, not a
   marginal cost.** It is literally `93.2 ms ÷ 315,975 ops` (`notes/op-census.md` §1) — one
   run, one division. Applied to its *own* run set it is not even self-consistent: on the
   2026-09-19 state (0.307 s wall, 312,015 kernels) the same arithmetic gives 0.98 µs/op,
   3.3× the value quoted. A coefficient that changes by 3.3× between the two runs being
   compared has no causal content.
2. **Op count is not a stable instrument across runs.** E4 vs E4ablR: 366,585 vs 307,616
   device ops, walls 403.0 vs 84.6 ms — the same direction, but at **5.40 µs/op**. Cross-run,
   `wall ~ ops` gives r² = 0.565 with a slope (0.0040 ms/op) that is 13.6× the 0.295 µs
   figure, and 0.248 µs/op if E4/E4ablW are dropped. **Three different slopes for the same
   quantity in one 8-point set** — and the 5.40 µs/op pair is *the same phenomenon* as the
   merged difference (the extra ops are the big copies), so it does not measure an
   independent op-issue cost.
3. **What 1a/1b actually changed is `merged`, and we do not know by how much — that is the
   missing measurement.** The traces are gone. What *is* recorded is that the same code
   state's `merged`/busy was **~20 % of the step** (`JOURNAL.md:6531-6532`: device busy/idle
   19.7 %/80.3 % `with_stack`, 20.2 %/79.8 % control), i.e. the step was **host-bound** at
   that time. Under `wall = merged + const` a flat wall is exactly what you get when
   `merged` is unchanged — and with the device only 20 % occupied, removing 25 % of kernels
   is expected to leave the *union* nearly unchanged (the removed work was overlapped).

**Did 1a/1b change the launch or sync count?** Not measured (traces gone). Inferred: no —
both changes are inside a region. The strongest *measured* statement is the pair of runs on
that same code state where the count was moved deliberately and the wall did not follow:

| change | launches | syncs | kernels | wall | source |
|---|---|---|---|---|---|
| B1 | 573 → **573 (0 %)** | 1058 → **1008 (−50)** | 233,912 → 233,917 | 0.316 → 0.326 | `JOURNAL.md:6736-6737` |
| L5 G=4 | 573 → **573 (0 %)** | 1058 → **1102 (+44)** | 233,912 → 233,914 | 0.316 → 0.324 | `JOURNAL.md:6762-6767` |
| L0d | 573 → 573 | 1058 → **1104 (+46)** | 233,927 | 0.317 | `JOURNAL.md:6645-6646` |
| splits OFF | 573 → **444 (−129, −23 %)** | 1058 → 979–1020 | 233,578 | 0.316 → **0.308** | `JOURNAL.md:6674-6677` |

±50 syncs moved the wall by ∓10 ms (i.e. not at all / noise); −129 launches moved it by
−8 ms. **On that code state the wall was insensitive to both counts** — which is the honest
answer to "did 1a/1b change the binding constraint": no, and neither did the changes that
did move the counts.

**So: the op-count model is the wrong instrument, but not because the step is
launch-bound.** The step at that time was *host*-bound (device 20 % occupied) — a third
thing, and one that the project has since fixed (see §7).

---

## 5. TASK 5 — the specialization axis

### 5a. What I can measure

| run | distinct recipe handles / 4 steps | distinct region labels | region events/step | `TorchDynamo Cache Lookup`/step | wall |
|---|---|---|---|---|---|
| S2 | 123 | 121 | **306.8** | **306.8** (42.4 ms) | 93.2 |
| E1 | 123 | 121 | 306.8 | 306.8 (46.8 ms) | 92.6 |
| S2cold | 124 | 121 | 306.8 | 306.8 (43.0 ms) | 92.4 |
| traceF | 123 | 121 | 306.8 | 306.8 (43.7 ms) | — |
| E4flat | 73 | 49 | **48.8** | **48.8** (19.6 ms) | 84.2 |
| E4ablR | 70 | 49 | 48.8 | 48.8 (19.5 ms) | 84.6 |
| E3a | 70 | 49 | 48.8 | 48.8 (19.7 ms) | 80.0 |
| **E4** | **70** | 49 | 48.8 | 48.8 (25.4 ms) | **403.0** |
| E4ablW | 92 | 49 | 48.8 | 48.8 (29.5 ms) | 403.2 |

`region events/step == TorchDynamo Cache Lookup/step` exactly in every run — one guard
evaluation per compiled-region execution. That is the honest definition of "region
executions per step", and it is the number the guard machinery is proportional to.

### 5b. Does the recipe count correlate with the wall? **No.**

* **Full set (n = 8): `wall ~ recipes` gives r² = 0.066 with a *negative* slope**
  (−1.44 ms per recipe). E4 has **70 recipes and a 403 ms wall**; S2 has **123 recipes and
  a 93.2 ms wall**. The run with the *fewest* specializations is the slowest by 4.3×.
* **Within the healthy family there is a weak, confounded correlation**: E4flat (73
  recipes, 84.2 ms) vs S2 (123, 93.2 ms) → ~0.18 ms per recipe. But E4flat differs from S2
  in the break, the write form, the region count, the launch count, the sync count and the
  op count simultaneously. It is not a recipe-count experiment.
* **The `194 recipes/step` figure is from the 2026-09-20 `with_stack=True` trace** and is
  not the current count. The same trace's own low-overhead control says 573/1048/20.2 %.
  On the current artifacts, the count is **123 distinct recipe handles per 4 decode steps**
  (S2 family) and **70–73** (E4 family); `phaseL_metrics.py` reports 246 distinct compile
  ids over 25 regions with per-region max 43 for S2. The 172 in `spec_manifest.py` is the
  ×4 rank inflation of 43 (`notes/phaseL-fixlist.md` §6.1).

### 5c. Is the coalescing/cache-limit mechanism happening?

* **Coalescing does not reduce specializations** — confirmed empirically *and* in the
  current artifacts. `DSV4_LAYER_GROUP=4` took S2 from 43 per-layer modules to 11 stacks
  (`JOURNAL.md:8337-8352`) and every operational count was **identical** (launches 401.0,
  syncs 649.8, recipes 123, region labels 121, region events 306.8/step) with a wall of
  92.6 vs 93.2 ms. Same conclusion as the 2026-09-20 L5 run (0.316 → 0.324 s) at a very
  different code state. The AGENTS.md prediction ("a coalesced region spanning G layers
  still needs G specializations if it guards on each layer's int constants") is **borne
  out**.
* **`cache_size_limit` recompile thrash is NOT happening in the steady state.**
  `scratch/metrics{S2,E1,E4flat,E3a,E4ablW}/compile_metrics_measured.json` →
  `graph_compilation.TotalNumber == 0` for all five (S2/E1 ran with the post-warmup compile
  guard armed `mode=fail` and the run survived). The `recipe` list is non-empty only for
  E4, E4ablR and S2cold — the three runs that deliberately recompile (E4 had the compile
  guard set to `warn` precisely because the slab-copy recipe churns; S2cold is the cold
  recipe-cache control). **So a single region exceeding `cache_size_limit` is not the
  current state.**
* **What the recipe count does drive is the guard machinery, and that is only ~5–16 ms of
  the exposed.** E4flat cut region executions **6.3×** (306.8 → 48.8) and cut
  `TorchDynamo Cache Lookup` from 42.4 to 19.6 ms/step and the whole exposed from 46.6 to
  20.8 ms — and bought **9.0 ms of a 93.2 ms wall**. Reducing region executions is a
  ~10 ms lever, not a 3× one.

---

## 6. TASK 6 — THE decisive experiment

**The question it must settle:** is the wall set by `merged` device occupancy (in which
case every device-work reduction buys wall 1:1 and W1 is the lever), or by the host
tail/launch-serialization (in which case device work buys ~0 and W1 is not)?

**Why the experiments already in the record do not settle it:** the E4 pair settles it
*for a 318 ms pathology* (identical launches/syncs/recipes, Δwall = Δmerged), but it is a
single 2×2 with an extreme effect size, and every other available pair changes several
dimensions at once (S2 → E4flat changes regions, launches, syncs, ops, merged *and* the
break). The 1a/1b ablation is the only op-only experiment ever run and its `merged` was
never recorded.

### The experiment: **freeze the fp4 dequant kernel's device time to ~0 while keeping its launches, op count, region structure and recipes byte-identical.**

Concretely: in `src/custom_ops/fp4_dequant/`, add a build flag that makes
`fp4_dequant_fwd_gaudi2` return immediately (write the output buffer unmodified, or a
constant) instead of running its 1,367-iteration loop. Everything else is untouched: the op
still launches, still occupies its slot in the compiled region, still appears in the trace
with its name and shape. **This is a timing experiment; it invalidates numerics and must be
labelled as such** (run it with the margin probe disabled and do not report a MATCH).

Why this and not the W1 fusion: the fusion is a kernel *rewrite* (weeks) and removes ops
*and* merged *and* changes traffic. This removes **device duration only**, which is exactly
the dimension in dispute, and it is a one-line kernel change plus `build.sh`.

**It also has a symmetric twin, which is better if the no-op is folded away by the
compiler:** run the kernel's loop **twice** per invocation (2× the ALU, same shape, same
output). That *adds* ~20.7 ms of merged with the op count, launches, syncs, regions and
recipes all unchanged.

**The reporting set (all six, in one run):** wall (unprofiled `[warmup]` mean), launches,
syncs, distinct recipes, device ops, `merged kernel ∪ DMA`, **and exposed = wall − merged**.
`wb_whole.py` + `wb_census.py` produce all of them from the trace plus the log line.

**Predicted signatures — they are disjoint:**

| hypothesis | predicted Δmerged | predicted Δops | predicted Δlaunches/syncs | predicted **Δwall** |
|---|---|---|---|---|
| **H1 device-occupancy** (`wall = merged + 21.6`) | **−20.7 ms** | 0 | 0 | **−20.7 ms → 72.5 ms** |
| **H2 host/launch-serialization** | −20.7 | 0 | 0 | **0 → 93.2 ms** |
| **H3 op-count-bound** (0.295 µs/op) | −20.7 | 0 | 0 | **0 → 93.2 ms** |
| H4 partial (device work only partly on the critical path) | −20.7 | 0 | 0 | −5 … −15 ms |

`fp4_dequant` is 494.08 ms/step summed and **20.66 ms/step merged** (`notes/op-census.md`
§2), and it is a single-op family, so the merged removal is a clean, pre-measurable
20.7 ms. **H1 and H2/H3 differ by 20 ms on a 93 ms step — a 22 % effect, an order of
magnitude above the run-to-run spread of the unprofiled steady wall** (S2 is the noisy
outlier at an 8 ms range; E1/E4flat/E3a/S2cold/E4 all have a 0–1 ms range).

**If the run comes back flat (H2/H3), the follow-up that separates them is a launch-only
change and is one env var:** `PT_HPU_ENABLE_ALLREDUCE_GRAPH_SPLIT=0` +
`PT_HPU_ENABLE_WAITTENSOR_GRAPH_SPLIT=0`, which removed 23 % of launches (573 → 444) with
kernels unchanged at the 2026-09-20 state (`JOURNAL.md:6674-6677`) and has **never been
re-measured on the current baseline** (`notes/launch-path-residual.md` §3, lever 2).
H2 predicts the 2026-09-20 rate (−8 ms, 62 µs/launch); H1 predicts −1.7 ms (12.9 µs × 129).

---

## 7. TASK 7 — the lever

### 7a. The answer

**The decode step's wall is `merged (kernel ∪ DMA device occupancy) + ~21 ms`, with slope
0.993 and r² = 0.99994 over the 8 runs that have both numbers.**

The step has *changed character* since the launch-path work began, and this is the single
most consequential correction in this note:

| | 2026-09-19/20 state | 2026-10-02 baseline (S2) | E4flat |
|---|---|---|---|
| wall | 0.303–0.316 s | **93.2 ms** | 84.2 ms |
| device busy (kernel-only) | **60.3 ms = 19.2 %** (`JOURNAL.md:6778`) | 55.8 ms = 48.3 % (K) | 53.9 ms = 60.7 % (K) |
| device busy (kernel ∪ DMA) | not recorded | **70.7 ms = 76 % of the wall** | 64.0 ms = 76 % |
| exposed (wall − kernel-only busy) | ≈ 243 ms | 37.4 ms (kernel-only) / **22.5 ms (kernel ∪ DMA)** | 30.3 / 20.2 ms |
| verdict | **host-bound** (device idle 80 %) | **device-occupancy-bound** | device-occupancy-bound |

The 3.3× wall reduction from 0.316 s to 93 ms was achieved almost entirely by removing
**host** work — the device busy time barely moved (kernel-only 60.3 → 55.8 ms; kernel ∪ DMA
70.7 ms, a category that was not measured at the time). That host work is done. The current
step is **76 % device-occupancy** and 24 % host tail. **The "device idle ~80 % /
launch-bound" framing in `AGENTS.md`, `PLAN.md` and `notes/continue.md` describes the
2026-09-19 code state and is stale for the current one.**

### 7b. What that makes the lever, with numbers

| lever | Δmerged (ms/step) | predicted Δwall at slope 0.99 | source of Δmerged |
|---|---|---|---|
| **W1 fp4 fusion** (21,672 → 43 events) | −5.3 … −9.5 | **−5 … −9.5 ms** | `notes/moe-fusion-budget.md` §5(i), re-derived there from the fp4 path's own merged |
| kexp `repeat_interleave` expansion removal | −9.83 | **−9.8 ms** (upper bound) | `notes/w2-bound.md` §4 |
| F14 `>>23` (`bitshift_fwd_i32`) | ≤ −0.67 | **≤ −0.7 ms** | `notes/w2-bound.md` §4 |
| all non-`fp4_dequant` TPC (239.5 ms summed) | within TPC's 40.98 union | **≈ 0–10 ms** | same |
| the whole non-`fp4_dequant` device budget | — | **≤ 10 ms** | `notes/w2-bound.md` §4 |

**So the lever is `merged`, and `merged` is much smaller than the summed device time.**
925.1 ms/step of device work is executed inside 70.5 ms of occupancy (`traceF`: 925.1 / 70.53
= **13.1×**) — the device is already running at ~13× parallelism. Removing a kernel reduces
`merged` only by the part of its interval that no other device work covers. That is why:
* `notes/w2-bound.md`'s warning — "a floor-ms reduction buys **at most** that many ms of
  wall, and realistically ~0 while the resource has headroom" — is right for *summed*
  reductions but wrong about the *merged* ones; and
* `notes/op-budget.md`'s "do not bound a fusion round with a time-share rule … the binding
  resource is the op-issue/serialization path" is **refuted** for the current state: the
  binding resource is occupancy, and the op-issue path is the 21 ms constant.

### 7c. The host-side lever, and its ceiling

The host tail is ~21 ms and is **76 % a constant** (fitted intercept 17.0 ms) and 24 %
launch/sync-proportional (~5 ms). Its decomposition (§2b) is: dynamo guard machinery ~16 ms
(S2, P frame), launch handshake ~6 ms, aot wrapper ~4.6 ms, long tail ~17 ms.

The only measured way to shrink it is to reduce **region executions**: E4flat cut them 6.3×
(306.8 → 48.8) and cut the exposed from 46.6 to 20.8 ms (P frame), which is worth **9.0 ms
of wall** (93.2 → 84.2) — and part of that 9 ms is E4flat's other changes. **Ceiling on all
host work: 21 ms (the wall would become ~70 ms), i.e. −23 %.**

### 7d. What is *not* the lever

* Launch count: E4/E4ablR identical (186.0) across a 4.8× wall range; cross-run r² = 0.15
  with the wrong sign.
* Sync count: same pair (429.8 vs 428.2); ±50 syncs moved the 09-19 wall by ∓10 ms
  (`JOURNAL.md:6736`, `:6762`).
* Region count / module coalescing: `DSV4_LAYER_GROUP=4` moved 43 modules → 11 stacks and
  **nothing** (launches 401.0, syncs 649.8, recipes 123, wall 92.6 vs 93.2).
* Recipe/specialization count: E4 has 70 recipes and a 403 ms wall; r² = 0.066.
* Op count as a *coefficient*: the 0.295 µs/op figure is one division at one operating
  point; three different slopes fall out of the same 8-point set (0.248 µs/op excluding the
  3-D-write runs, 0.0040 µs/op over all 8, 5.40 µs/op on the E4 pair alone). **Op count is
  not separable from `merged` in any pair currently in the archive** — §6 is the run that
  separates them.
* Recompile thrash: `graph_compilation.TotalNumber == 0` post-warmup for S2/E1/E4flat/E3a/
  E4ablW.

### 7e. If the data cannot decide

It can decide `merged` vs launches/syncs/recipes/ops as the *correlate* of the wall. It
**cannot** decide how much of the 21 ms constant is sync *waiting* vs host *computing* —
because `synchronizeEvent` carries a Synapse stream id, not the OS thread id, so it cannot
be intersected with the runner-thread frames. **The measurement that would settle it:** a
trace in which the sync events carry the calling thread's tid (a Synapse/runtime change),
or a host-side `torch.profiler.record_function` around each `torch.hpu.synchronize`-class
call at the point the C++ runtime issues it. Until then, "the step is launch/serialization-
bound" is **not a measured statement** for the current code state, and neither is my
"21 ms of host tail is unavoidable".

---

## 8. What I could not establish

| unknown | why | cheapest settlement |
|---|---|---|
| 1a/1b's `merged` | the traces (`/tmp/opencode/lad_trace_1{a,b}`) are gone; no log carries it | not recoverable; supersede with a fresh op-only ablation at the current baseline (§6) |
| 1a/1b's launch/sync counts | same | same |
| what the ~17 ms constant *is* | sync events are runtime-side, not thread-attributable | see §7e |
| whether `merged` from `hpu_op` DMA intervals is execution time or submission time | `hpu_op` `ts` is runtime-side | a run with kernel-level (not `hpu_op`) DMA metrics; the E4 pair corroborates execution (the host blocks 183 ms/step in `aten::_copy_from` in exactly those runs) but does not prove it |
| whether the `wall = 0.993·merged + 21.6` relation holds *within* a config for a change smaller than 20 ms | needs the §6 run | the §6 run |
| whether the collective-split knobs still cut 23 % of launches on the current baseline | measured once, 2026-09-20, on a different code state | one engine run, 2 env vars |

---

## 9. Corrections to the record

1. **"399.0 vs 395.8 launches" and "556.8 vs 554.0 syncs" are not a discrepancy.** They are
   the S2 trace on two window clips: `_execute_model_generic` (4 frames) → 399.0 / 556.8;
   `forward_decode` (172 frames) → 395.8 / 554.0. Both reproduce. Quote the clip.
2. **"573 launches / 1048 syncs" is the 2026-09-19/20 `with_stack=True` code state**, not a
   stale measurement of the current one. Its own low-overhead control says 573 / 1048 and
   0.303 s; the same *code state*'s live numbers are 573 / 1058 (with_stack) and
   573 / 1102–1104 after the L5/L0d changes. Three different sync counts, all at wall
   ≈ 0.316 s.
3. **"~194 distinct recipes per decode step"** is the 2026-09-20 `with_stack` trace. Current
   artifacts: **123** distinct recipe handles per 4 steps (S2 family), **70–73** (E4
   family); `phaseL_metrics.py` says 246 compile ids over 25 regions, per-region max 43.
4. **`notes/launch-path-residual.md`'s "the step is device-bound after Step 0: 63.7 ms of
   merged busy per step against an 83 ms wall, 71 % of the kernel span" is right**, and it
   is the load-bearing observation. Its §4 conclusion — "that is why 55 ms of host deletion
   bought 10 ms of wall, and it is the strongest available argument for **W1**" — is also
   right, and §3 of this note quantifies the argument: slope 0.993, so W1's 5.3–9.5 ms of
   merged is worth 5.3–9.5 ms of wall, *not* 0.
5. **`notes/moe-fusion-budget.md` §5(ii) predicts "0 to −5 ms" for the W1 fusion on the
   grounds that the step is launch/serialization-bound.** On this note's fit it is
   **−5.3 to −9.5 ms** — the prediction is directionally right and ~2× low, because the
   launch path is ~6 ms of the 21 ms tail, not the whole of it. The two predictions are not
   far enough apart to be separated by one run of the fusion; the §6 stub separates them by
   20 ms.
6. **`lad_critical_path.py`'s `P2` verdict is not falsifiable as written.** It prints
   `overlap(device-idle, host-busy) = 100.0 % of device idle -> HOST-BOUND` for **every**
   run in the archive, including E4 and E4ablW, where the device is busy 382.33 ms of a
   403 ms step (95 %). The cause: "host busy" is the union over *all* host categories and
   *all* threads, and it includes blocking `queue.get`/`shm_broadcast.wait` frames, so it is
   ~100 % whenever the host is alive. **Do not use `P2`'s verdict to support "host-bound".**
   The usable part of `P2` is the raw `device busy / idle` line.
7. **`phaseL_metrics.py` prints two different sync totals in one run**: `L1-b … host
   182.7 ms/step` and the `hpu_op device accounting` table's `405.0 ms n=2216` for the same
   events (ratio 1.8×). Whichever is right, neither is additive (§2b.3).
   ⚠️ **This row is internally inconsistent and NOT citable as-is:** the stated ratio does not
   match its own stated operands — `405.0 ÷ 182.7 = 2.22×`, not 1.8×. One of the three numbers
   is wrong, and which one cannot be determined without re-running `phaseL_metrics.py`, which
   has **not** been done. The three numbers are deliberately left untouched.
8. **`AGENTS.md`'s "the DSv4 decode step is launch/serialization-bound … ~573 graph
   launches and ~1048 host syncs per step, device idle ~80 %"** describes the 2026-09-19
   state. For the current baseline: **401 launches, 678 syncs (whole trace) / 399 / 556.8
   (window), device busy 76 %.**

---

## 10. One-paragraph answer

**The decode step's wall is device-occupancy-bound.** Over the eight runs that have both an
unprofiled wall and a trace, `wall = 21.6 ms + 0.993 × merged(kernel ∪ DMA)`, r² = 0.99994,
and the exposed time is a 19–22.5 ms constant across a 5× range of wall. Launch count,
sync count and recipe count each fail to predict the wall (r² = 0.15 / 0.20 / 0.07, all
with the wrong sign), and the cleanest available pair — E4 vs E4ablR, identical launches
(186.0), identical syncs (429.8 vs 428.2), identical recipes (70) and regions (49) — shows a
4.8× wall difference entirely inside `merged` (that pair does *not* separate op count from
`merged`: the slow run has 19 % more ops, and they are the same big copies). The project's
1a/1b ablation is reconciled by the same model: it removed 25 % of kernels at a code state
whose device was only 20 % occupied, so the union barely moved and the wall was flat; the
op-count coefficient (0.295 µs/op) is a single cross-sectional division with no marginal
meaning. **The lever is `merged` device occupancy — but `merged` is only 70.7 of 925.1 ms
of summed device work, so only work that is not already overlapped counts.** Realistic
ceiling: W1 ~−5 to −9.5 ms, the whole non-`fp4_dequant` device budget ≤ −10 ms, all host
work ≤ −21 ms. **One run decides it: freeze the `fp4_dequant` kernel's device time to zero
(launches, op count, regions, recipes all unchanged). H1 predicts −20.7 ms of wall; H2/H3
predict 0.**
