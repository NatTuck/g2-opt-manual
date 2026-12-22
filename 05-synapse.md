# Synapse

**Kind: reference.** Synapse: what `@torch.compile` actually produces, the AOT-Autograd-plus-
partitioner backend, what a recipe is and where it lives, what every submission costs, the memory
budget, the four caches, where each constraint lives, and the objects a region is made of.

**Evidence:** {doc}`evidence/05-synapse` carries the measurements, provenance tables, source
reads and the UNKNOWN register this chapter cites.

(sec-the-objects-and-the-one-word-that-matters)=
## The objects, and the one word that matters

You need four nouns. They are nested:

| object | what it is | how you see it |
|---|---|---|
| **region** | one dynamo-traced FX graph from a `torch.compile` region | `Torch-Compiled Region: *` events; `TorchDynamo Cache Lookup` events (one per region execution) |
| **node** | one op in that graph, carrying a **placement** | the graph dump (`DUMP_POST_GRAPHS`, {numref}`sec-the-instrument-dumppostgraphs`) or a registered backend pass |
| **recipe** | one compiled binary, produced from one **maximal contiguous run of `hpu_cluster`-placed nodes** | `LaunchRecipe` events; the recipe name in the dump |
| **submission** | one Synapse `Launch` — the thing the device actually schedules | the `Launch`/`enqueueWithExternalEventsExt` record |

**The word that matters is *submission*.** Not region. Not recipe. Not op. The Synapse scheduler
co-schedules **independent nodes inside one submission**; it does nothing across submissions.
Every rule in {numref}`sec-the-four-condition-overlap-law`–{numref}`sec-region-strategy-breaks-coalescing-and-the-specialization-cou` is a consequence of that sentence.

> **A submission has a *constructor* on this stack, not only a reader.** A hand-built Synapse C-API
> graph — nodes created with `synNodeCreate`, edges expressed as **shared tensor handles** (there is
> no explicit edge call; that is the normal Synapse idiom) — compiles to **one recipe** and dispatches
> with **one `synLaunch`**. A 4-node dependent DAG (`relu` → `relu` → `concat` → `gemm`) compiles and
> runs as one submission with every stage verified non-zero. **MEASURED.**
>
> **One lever that does *not* exist.** `synNodeSetUserProgrammability` **does** set a node's execution
> rank, and the GC honours it by emitting `blocking_nodes` — but it is **coupled to a dependency**.
> Applied to *independent* work it serialises the pair: forcing an independent DMA node to rank 0 made
> the span **worse in 3 of 3 rounds** (min-of-3 **0.798 → 0.890 ms**, +11 %) and landed within 11 % of
> the pure serial prediction `T(dma) + T(mme)`. **You cannot reorder independent work in this API
> without creating an edge to it** — so "reorder without changing the dependency structure" is not
> expressible, and any experiment that needs it must say so. **MEASURED.** *(Source:
> `Archive/by-date/2026-10-13/recipe-capability/`; `synNodeDependencySet` is accepted and **inert** in
> this configuration — an exported symbol returning `synSuccess` is not evidence the GC honours it.)*

> **Two counts that are easy to confuse, and only one of them is the submission count.**
> `LaunchRecipe` counts **recipe launches**, not device submissions. An `eager`-placed node runs
> *outside* every recipe and emits **no** `LaunchRecipe` — so a body consisting only of one eager
> node reports `LaunchRecipe/step = 0` while the op runs every step. **MEASURED** (a one-custom-op
> body: `LaunchRecipe = 0`, yet 9.6 kernel events/step). When you need the submission count, read
> `Launch`/`enqueueWithExternalEventsExt`, not `LaunchRecipe`.

---

(sec-recipe-boundaries-are-placement-not-op-identity)=
## Recipe boundaries are **placement**, not op identity

The previous section says the submission count is what matters. This section says what sets it.

> **There is one Synapse recipe per maximal contiguous run of `hpu_cluster`-placed nodes in the
> compiled region's FX graph.** A node that the HPU **shared-layer op validator** rejects is placed
> `eager`; an eager node is not clusterable and **splits the run** into two recipes.
>
> **Nothing else tested does this** — not op count, not dtype, not a Python-int guard, not a D2D
> copy, not `mark_step`.

**MEASURED**, verified **24/24** arms against the live FX graph, with the profiler trace and the
graph inspected independently.

| construct | placement of the inserted node | recipes/step | why |
|---|---|---:|---|
| 2 / 4 / 8 / 16 / 32 **native** adds in one body | `hpu_cluster` | **1** every time | growing a body with clusterable ops does not split |
| custom `kchain::alu` mid-body | **eager** | 1 → **2** | fails `shared_layer_validation` — *but read the correction below: that validator is only **reached** at all because the op is not in the `custom_op` namespace* |
| two custom ops, separated | eager ×2 | 1 → **3** | two splits |
| two custom ops, **adjacent** | eager ×2 | 1 → **2** | one eager *run* adds one split |
| custom op at the very **start or end** | eager | **1** (unchanged) | the eager node lies outside every clusterable run |
| custom op **alone** | eager | 1 → **0** | there is no clusterable run at all |
| `torch._dynamo.graph_break()` | — | 1 → **2** | two *regions*, one run each |
| `x.cpu().to('hpu')` (**native** D2H+H2D) | **eager** (`aten._to_copy` ×2) | 1 → **2** | non-HPU input ⇒ eager |
| `int(x.sum().item())` (**native** host read) | — | 1 → **2** | dynamo graph break ⇒ two regions |
| Python-int guard (extra int argument) | unchanged | **1** | guards are not nodes |
| `x * 3`, `x.clone()` (native) | `hpu_cluster` | **1** | a D2D copy **is** clusterable |
| `torch.hpu.mark_step()` | — | **does not compile** | lazy-mode-only API; raises inside a traced region |

> **One row in that table needs a warning, because it is easy to misread.** *"Python-int guard:
> recipes/step 1, unchanged"* means an int guard does **not** split a single compilation into more
> recipes — a guard is not a node, so the partitioner never sees it. It does **not** mean ints are
> free: an int used in traced code becomes part of the guard set and produces a **separate compiled
> graph per distinct value** ({doc}`00-tldr`, fact 2). Those are two different counts —
> recipes *within* one compiled graph, versus compiled graphs *per* region — and {numref}`sec-region-strategy-breaks-coalescing-and-the-specialization-cou` is about the
> second one.

### The rule is "cannot be clustered", not "is custom"

Read the last few rows carefully. **`x.cpu().to('hpu')` is a native PyTorch construct and it splits
the recipe exactly like a custom op**, because `aten._to_copy` with a non-HPU source also fails the
shared-layer validation. Conversely a *custom* op (`fp4_dequant`, {numref}`sec-customness-is-not-the-discriminator-and-this-trap-is-worth-a`) lowers into the graph and
does **not** split.

**So the boundary condition is not the op's origin. It is whether the op can be placed in an HPU
cluster.** The placement decision is made once per node:

```
aten.add.Tensor     -> hpu_cluster   shared_layer_validation -> True
kchain.alu.default  -> eager         shared_layer_validation -> False   <-- the boundary
```

Both ops have `default_fallback=False` and both are absent from the hpu fallback list, so the
discriminator is the **shared-layer op-support table** — not the fallback list, and not the custom
namespace. **MEASURED** (read out of the backend, then reproduced from a registered optimization
pass that prints the placement and the reason per node).

> ### ⚠ CORRECTION 2026-10-12 — that discriminator is true for `aten` ops and **FALSE** for `custom_op`-namespace custom ops
>
> **The claim as it was made (kept above, not deleted):** *"the discriminator is the **shared-layer
> op-support table** — not the fallback list, and not the custom namespace."*
>
> **As stated it is wrong, and wrong in the direction that matters: it does not decide placement at
> all for a custom op.** **MEASURED**, in **one process holding both custom extensions**, by a
> registered `PRE_PARTITIONER` pass reading `node.meta["placement"]` per node:
>
> | node | namespace | `check_for_default_op_support` | `shared_layer_validation` | **placement** |
> |---|---|---:|---:|---|
> | `custom_op.fp4_dequant.default` | **`custom_op`** | **True** ("Graph support for user's CustomOp") | **False** | **`hpu_cluster`** |
> | `kchain.alu.default` | `kchain` | False | False | **`eager`** |
> | `aten.add.Tensor` | `aten` | False | **True** | `hpu_cluster` |
>
> **`custom_op::fp4_dequant` is clustered *despite* `shared_layer_validation = False`.** The
> validator is never consulted for it, because the backend **short-circuits on the namespace first**
> (`shared_layer.py:273`):
>
> ```python
> # Enable torch.compile for user's CustomOp API
> if hasattr(node.target, "namespace") and node.target.namespace == "custom_op":
>     return True, "Graph support for user's CustomOp"
> ```
>
> `check_for_default_op_support` returning `True` makes `is_eager_fallback_required` exit `False`
> **before** the `shared_layer_validation` call is reached — so the node is placed `hpu_cluster`,
> joins the clusterable run, and lands in the same Synapse submission as the GEMM.
>
> **So read the split precisely:**
>
> * **for an `aten` op** the original claim holds — `shared_layer_validation` decides
>   (`aten.add` → True → clustered);
> * **for an op in the `custom_op` namespace** it is false — placement is `hpu_cluster`
>   **regardless of what the validator would say**.
>
> The two nodes above with `shared_layer_validation = False` therefore land in **different** places,
> and the stated discriminator cannot separate them. **The real rule is the namespace
> short-circuit.** `kchain::alu` is `eager` because its namespace is not `custom_op` — nothing about
> its kernel makes it eager. *(Source: `Archive/by-date/2026-10-12/engine-overlap/REPORT.md` {numref}`sec-the-failure-measured`. Run on
> physical module 3.)*

> ### THE ENGINEERING RECIPE — how to get a hand-written `tpc-clang` kernel co-scheduled
>
> This is actionable and it is not obvious, so it is written as a procedure. To make a new
> `tpc-clang` kernel **co-schedule with MME/DMA in ONE submission**:
>
> 1. **Register it in the EXISTING `custom_op` library — do not create a new namespace.** Add its
>    `m.def` / `m.impl` lines to the existing `TORCH_LIBRARY(custom_op, …)` block and to the
>    `TORCH_LIBRARY_IMPL(custom_op, HPU/Meta, …)` blocks (in this project,
>    `src/custom_ops/fp4_dequant/hpu_custom_fp4_dequant.cpp`), rather than shipping a new
>    extension under a new namespace.
>    * **A defensive new namespace is exactly what costs you the overlap.** It is the natural thing
>      to do — it is what `kchain` did, and the reason recorded in its own header is mechanical:
>      `TORCH_LIBRARY` may be called only once per process per namespace, so a second extension
>      cannot re-declare `custom_op`, and loading two would be a hard `c10::Error`. **The namespace
>      short-circuit above is a better justification for the one-library design than that reason
>      was:** one extension, one `custom_op` namespace, **all** of its ops clusterable — whereas a
>      separate namespace buys isolation and **pays for it with the overlap**. *(That the `kchain`
>      namespace costs `kchain::alu` the overlap is **MEASURED**; that it does the same for the
>      other four `kchain` ops — `fp4_base`, `fp4_arith2`, `fp4_lutptr`, `ident` — follows from the
>      same measured namespace rule and is **INFERRED**, not separately measured.)*
> 2. **Keep the body a DAG with no dataflow edge to the MME/DMA branch.** A **cross-engine** edge
>    lowers to a monitor on the producer engine, and it drops every **TPC-involving** pairwise
>    intersection to exactly `0.000` (measured above with three engines);
>    the `MME∥DMAk` pair survives at 0.0939, which is what the residual `CROSS` becomes. *(A
>    **same-engine** TPC→TPC elementwise edge is the opposite case — the compiler fuses the two
>    nodes into one kernel; see {numref}`sec-the-four-condition-overlap-law`.)*
> 3. **Duration-match** the branches to within ~2× (condition 4).
> 4. **Verify; do not assume.** Register a `PRE_PARTITIONER` pass and print
>    `node.meta["placement"]` — `hpu_cluster` means it is in the recipe. The whole check is ~100
>    lines (`Archive/by-date/2026-10-12/engine-overlap/eo_placement.py`). **Do not infer from the op's
>    name or its namespace** ({numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 3): read the placement. This is the check that produced the table
>    above; without it, the superseded claim in this section would still be standing.
> 5. **Confirm at the trace level** that `Launch`/step == 1 and the ops share one `recipeHandle` —
>    and read the `Launch` count, not the handle count ({numref}`sec-the-objects-and-the-one-word-that-matters`).

### The trap: `LaunchRecipe` is not a submission count

Restating {numref}`sec-the-objects-and-the-one-word-that-matters` because it is load-bearing here. An `eager`-placed node runs **outside** the recipe
and emits **no** `LaunchRecipe`. In the one-custom-op-alone arm the recipe count is **0** while the
op executes every step. **A "recipes/step" figure must always be read as *recipe launches*.**
Likewise a `recipeHandle` **count** is not a recipe count — handles in a one-recipe arm ranged from
1 to 13 across runs as the recipe cache re-missed — while the **per-step recipe count was stable
20/20 identical**. **MEASURED.** Use the launch count; treat the handle count as diagnostic only.

### What this means for a large model

**INFERRED, clearly labelled.** The engine's per-region recipe multiplicity is *this* rule. In one
archived trace a region launches **5 recipes per execution** while another launches 1; by this rule
frame 23's region graph must contain **5 clusterable runs** (i.e. 4 eager-placed nodes). **Not
verified** — it needs one engine run with the placement pass registered, which turns "1/2/5 recipes
per region" from a trace count into a structural fact. *(The recipe dump in this manual's source
project, `Archive/by-date/2026-10-11/recipe_boundary/`, is the harness that does this for any
`torch.compile` region.)*

### What is **UNKNOWN**

* **The exact content of the shared-layer op-support table.** We measured *that* a node's placement
  is decided by `shared_layer_validation`, and we measured the outcome per construct; we did not
  enumerate the table. **UNKNOWN.** What would settle it: read the table out of the backend, or run
  the placement pass over a candidate op set.
* **Whether the eager-run-vs-split accounting holds for more than two eager nodes in a row**, and
  for an eager node adjacent to a region boundary. **UNKNOWN** (tested only for the cases in the
  table).

---

(sec-the-instrument-dumppostgraphs)=
## The instrument: `DUMP_POST_GRAPHS`

For structural questions — *which engine is this node on, which recipe is it in, what is the modelled
cost* — the right instrument is the compiler's own post-graph dump, not the profiler trace. A trace
tells you what executed and when; the dump tells you **what the compiler built**, per node, before
anything ran. The two answer different questions, and for the questions in {numref}`sec-the-four-condition-overlap-law`–{numref}`sec-region-strategy-breaks-coalescing-and-the-specialization-cou` the dump is the
one that is definitive.

### What it gives

Set `DUMP_POST_GRAPHS=<dir>` and the GC writes **one JSON per compiled graph** into
`<dir>/.graph_dumps/`. Each file is
`{graphs:[{name, id, recipe_debug_id, device, nodes, tensors}]}`, and **every node carries a literal
`engine` field** — `"TPC"` / `"MME"` / `"DMA"` / `None`. **MEASURED.**

| field | present on | what it is |
|---|---|---|
| `engine` | all nodes | the literal engine: `TPC`/`MME`/`DMA`/`None` (`None` = logical/host wrapper) |
| `guid`, `type` | all nodes | op identity (e.g. `gemm`/`GEMM`, `memcpy_dma`/`DmaMemcpy`) |
| `exec_order_idx` | all nodes | position in the execution order |
| `bundle_index` | many nodes | which bundle/slice group the node belongs to |
| `origin_nodes` | all nodes | the IR node ids this physical task came from. **Present and non-empty in all 118 staging nodes censused, but not always resolvable** — treat it as a hint, never as a naming instrument (trap 4) |
| `is_logical` | all nodes | `true` for wrappers only — **all `engine=None`** |
| `input_tensors` / `output_tensors` | all nodes | tensor ids into the graph's own `tensors` list, which carries `max_shape`/`min_shape`/`dtype` |
| `mme_node_strategy` | MME | the geometry string (`Name=`, `Width=`, `Height=`, `Pattern=`, `BatchConcurrency=`, …) |
| `mme_expected_compute_cycles`, `unsliced_expected_compute_cycles`, `unsliced_expected_compute_utilization`, `rollups` | MME | the MME cost model |
| `dma_expected_duration` | DMA | the DMA cost model, µs (**a lower bound — see below**) |
| `tpc_working_engines` | all TPC | **the number of TPCs that ROI runs on** — an array with **one entry per ROI** (`[24]`, `[24,24,24]`), not a list of TPC ids. It is present on every TPC node in the census behind {numref}`sec-the-cost-models-and-their-error-signs` (**766 of 766** nodes) and equals the trace's `tid` count in **14 of 14** dumped shapes. *(The TPC *cycle* fields `tpc_tpc_cycles` / `tpc_asic_cycles` / `tpc_asic_time` are **not obtainable** — {numref}`sec-the-cost-models-and-their-error-signs`.)* |
| `num_of_ROIs` | all nodes | how many **passes** the node's index space is cut into — one `tpc_working_engines` entry per ROI. It is the **wave counter**: stock `relu_fwd_bf16` = 3, an archived `relu_fwd_f32` on 128 MB = 8, our custom nodes = 1 even at 128 MB. **The ROIs execute serially.** |
| `blocking_nodes` | all nodes | the compiler's own statement of which nodes this one waits on — **`[]` means independent**, and it is the field to read before claiming two nodes can co-schedule. It is also the observable for a **user-imposed** order: `synNodeSetUserProgrammability` makes the GC emit them ({numref}`sec-the-objects-and-the-one-word-that-matters`). |

**Three things the dump gives you that a trace cannot:**

1. **The per-node engine identity, from the compiler, not from a name heuristic.** Kernel-name
   bucketing is op taxonomy; this is the compiler's own field.
2. **The recipe membership.** Nodes that share a recipe file share a submission. This is how you
   check {numref}`sec-the-four-condition-overlap-law` condition 1 *structurally* rather than from a launch count.
3. **The modelled cost**, which you can compare against a measured window to get an error *sign*
   (see the caveat below).

### Four traps

1. **`mkdir -p` the dump directory first, every time.** A dump target that does not exist is treated
   as a **FILE**; concurrent dump writers then race and **fail the compile**:
   `Graph compile failed … synStatus 26`, `size mismatch after 3 retries … expected 29855 got 0`,
   `rename failed after 3 retries … errno: 2`. **MEASURED** (it cost a run). With four worker
   processes compiling concurrently this is not a risk, it is a certainty.
2. **`**`-globbing silently skips the hidden `.graph_dumps/` directory.** One recon saw **24 of 1,141**
   files on its first pass. **MEASURED.** Use `os.walk` / `find`, or glob `*/.graph_dumps/*.post.json`
   explicitly.
3. **`dma_expected_duration` is a modelled lower bound, not a measurement.** It is a per-node
   execution estimate at an assumed peak (~2.08 TB/s) plus a small constant, with **no queue wait and
   no contention** — i.e. the *optimistic* side. Measured against real transfers it is **~16 %
   optimistic at 64 MB and ~3 % at ≥256 MB** (**MEASURED**). Two consequences: (a) never treat it as
   a time; (b) when you divide a measured window by it, you are computing *"measured ÷ optimistic
   estimate"*, which is why a ratio near 1.15 validates and a ratio of 5.5 does not. **Its sign is
   not global** — on a **243-ROI** node of the model's own decode graph the same field is
   **1.19× HIGH** against the trace's summed descriptor durations ({numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`). The two readings are not
   the same quantity: a node's *window* versus a *sum of descriptor durations over a multi-ROI node*.
   Say which you mean.
4. **`origin_nodes` is not a naming instrument, and its ids may not resolve.** On the model's own
   decode graph the staging node carries `origin_nodes: [97147]`, and **that id is not in the post
   graph's own node-id set** (the graph's ids run 97422…97661) — so the field cannot name the tensor
   it came from, even though it is present and non-empty (which is why "absent/empty" tests do not
   fire on it either). **The instrument that does name the tensor is `input_tensors` /
   `output_tensors` resolved through the graph's own `tensors` table**, which carries `dtype`,
   `max_shape`, `strides`, `alias_of`, `offset`, `allocation` and `persistent`. **MEASURED**
   *({numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`; `Archive/by-date/2026-10-13/staging-origin-nodes-dump/`.)*

### The cold-cache rule has a dual: warm the cache before any **fixed-time-budget** comparison

The last bullet of "what the dump does not give you" is a rule about **dumps**: a recipe-cache **hit**
builds no graph, so a warm cache yields an **empty dump** — a **false negative**. Its dual is a rule
about **timing**, and it points the other way. A **cold** cache puts **compilation inside the
measurement window**, so a comparison whose metric is *work completed in a fixed wall-clock budget* —
steps per budget, tokens per budget, any throughput figure taken over a fixed window — is **inflated by
the compile**, not deflated, and the charge falls on each arm in proportion to what it has to compile,
so two arms on a cold cache are **not penalised equally**. The error has nothing to do with the change
under test.

**The rule: before any fixed-time-budget comparison, run each arm once to compile, discard that run,
and take the real measurement on the second.** One throwaway run, and the compile term sits outside the
budget the metric is computed over.

**When the same run is both a dump and a fixed-budget measurement, the two rules cannot share a cache
state: take the dump on the cold run and the metric on the warm one.** Applying both to one run gets the
empty dump the dump rule warns about.

**Tier: INFERRED.** The mechanism is the one the dump rule already rests on — a warm hit loads a
prebuilt recipe blob and builds nothing — and the direction of the error follows from it by reasoning,
so the rule is sound. What we have **not** done is run the A/B ourselves: we hold no arm that measures
one change against a cold and a warm cache. **So do not attach a size to the inflation from this
manual** — its magnitude is a property of the workload's compile time against its budget, and it is not
a number we have taken.

### A note on the MME cost model

*({numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at` has both cost models in full, including the TPC side. What matters for this
chapter is only the error signs.)*

The MME cost model is **accurate to 0.5 %**: the engine library carries its own clock constant
(**1650 MHz**, hardcoded, matching the SoC clock `hl-smi` reports) and
`262144 FLOP/cycle × 1.65 GHz = 432.5 TFLOP/s` against a measured **430.0–432.7**. **MEASURED** for
the clock and the agreement; the `262144` constant itself is **INFERRED** (it is not present as an
immediate in the disassembly; it is derived from geometry). *(Artifact for both:
`Archive/by-date/2026-10-11/synapse_cpp/GC_COST_MODEL_CLOCK.md` — §8 for the clock and its
`hl-smi` agreement, §9 for the absent `262144`/`131072` immediates.)*

**The two models have different error signs.** The MME model is accurate; the DMA model is optimistic.
**Neither may be used as a neutral reference without saying which one you are quoting.**

### What the dump does **not** give you

* **No timings.** It is a static artifact. Pair it with a trace when you need time.
* **No submission count.** Use `Launch`/`enqueueWithExternalEventsExt` for that.
* **No per-rank uniqueness by default.** With TP > 1 the workers share one dump directory unless you
  rewrite `DUMP_POST_GRAPHS` per rank *before any compile happens*; a shared directory reproduces the
  `synStatus 26` race above. **MEASURED.**
* **No byte field on a node or in the `tensors` table — and therefore no byte count for anything a node
  moves.** A dump node carries `engine`, `guid`, `type`, `exec_order_idx`, `blocking_nodes`,
  `input_tensors`/`output_tensors`, `params` and the MME/DMA cost fields; the graph's `tensors` table
  carries `dtype`, `dtype_bit_size`, `max_shape`, `strides`, `offset`, `allocation` and the rest.
  **Nothing in either is a byte count.** So **every byte figure for *data movement* derived from a dump
  is a shape × call-count model, not a counter** — a dump-based byte total can never be *"measured bytes
  moved"*. **MEASURED** (the field list, read off the model's own decode dump). *(The profiler trace is
  no better — it too carries no byte field, except on the HCCL collectives; {numref}`sec-the-traffic-amplification-ratio-rank-spans-by-removable-byte`.)*
* **No live-memory count — and a sum over dump entries double-counts.** A tensor's `offset` in the dump
  is `user_mem_section_index × 2^40` **plus** its within-section `user_mem_offset` (0 for 110 of the 123
  tensors of a live dump, 128–524288 for the other 13), not a live byte address; and one buffer appears
  once in every per-op dump that touches it — so **a sum over dump entries is not a live-memory count**.
  The instance: a census that summed per-op dumps nearly published **6 whole-buffer clones / 23.25 GB**,
  where the same dumps counted by **distinct storage** say **3 — itself only an upper bound** (the dump
  cannot say whether two equal-sized entries in one section are one allocation re-typed or two) — the
  census was the view that over-counted. **Count by distinct storage** (a section that is not an input's
  own section), **never by dump entry**; and the 23.25 GB there is a **shape-derived total, not a
  measured "bytes copied"**. **MEASURED.** *(The general form — two views of the same quantity are not
  two instruments — is {numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 9.)*
* **Not every graph — and a warm recipe cache gives an EMPTY dump.** Recipes deserialised from the
  recipe cache are never re-dumped, so a dump directory can under-represent what actually executed.
  **The cold-cache requirement and the run are MEASURED (2026-10-13):** the dump run pointed
  `LAD_RECIPE_CACHE_ROOT` at a fresh empty directory, cold-compiled every decode recipe, and wrote
  **21,763** post-graph files. **The warm-cache consequence is the *stated mechanism* for that
  precaution, not an observation (`source read`):** `DUMP_POST_GRAPHS` is written by the graph
  compiler, and a Synapse **recipe-cache hit loads a compiled blob and builds no graph** — so a warm
  cache yields an **empty dump directory and a false negative**, not an error. **Point
  `LAD_RECIPE_CACHE_ROOT` at a fresh empty directory whenever a dump is the instrument.** *(No
  warm-cache dump attempt exists in the archive, so the consequence itself is not measured; the size
  of the gap on a *partially* warm cache is still **UNKNOWN**.)*

---

(sec-what-decides-placement)=
## What decides placement

(sec-graph-structure-not-execution-mode)=
### Graph structure, not execution mode

The determinant is **whether a tensor has a producer chain inside the graph**. A tensor that arrives
as a bare graph input, with no producer, stays in DRAM even though the slicer is running — because a
slicer with nothing to slice has nothing to place.

**MEASURED**, two runs, same shapes, `torch.compile(backend="hpu_backend", fullgraph=True,
dynamic=False)`:

| run | graph shape | result |
|---|---|---|
| A | weights passed in as **function arguments** | slicer runs; both weights `inSram: false`; only a 27 KB activation placed |
| B | weights **created inside** the compiled region | both MME weight operands `inSram: true`, sliced 3×, double-buffered |

```
[SRAM_SOL_GEN] Operand [1] 6 : 4608x5120, Sliced : 2048x5120, Num of slices: 3, Buffers: 2, inSram: true
```

**But "has a producer" is not enough — only a real compute node qualifies:**

| producer on a persistent parameter | weight placed in SRAM? |
|---|---|
| `reshape` (a view) | **no** — `inSram: true` = 1 (activation only) |
| `split` + `cat` (views) | **no** |
| elementwise `* 1.0` | **YES** — `inSram: true` = 2 |

**Pure views are treated as trivial and are never sliced.** A `nn.Parameter` **is** placeable, but only
behind a genuine compute node. **MEASURED**

**⇒ This is the lever, and it is a graph-structure lever.** A model whose weights are produced by a
real op — a dequant, a cast, a scale — is **structurally in the placeable category**; a model that
passes them in as parameters is not. If you want SRAM for a weight, **give it a producer that costs
nothing**.

> **Execution mode is a separate question, and the old answer was wrong.** The requirement is that
> **Synapse receives a multi-node graph**; lazy mode is only one way to get one. Raw eager ops compile
> to **one node per op** and the slicer has nothing to bundle. `torch.compile(backend="hpu_backend")`
> — what vllm-gaudi uses — gives it the whole captured region, and **does** get SRAM slicing. Lazy
> and `torch.compile` are **mutually exclusive** in this bridge, so forcing lazy mode would disable
> the Dynamo path a modern port is built around: **not a viable lever.**
>
> The binary makes this explicit — it contains the refusals **"Unsupported SRAM usage in Eager-mode"**
> and *"Node {} has {} {} in SRAM. SRAM is not supported at Eager mode"*. **A measurement taken in raw
> eager mode therefore says nothing about SRAM slicing**; an experiment that produced five GC lines
> and zero `SRAM_SLICE` lines did so because each op compiled to a one-node graph.

**⇒ Placement is a property of the graph's CONSTRUCTION, not of its shapes.** This is the one that
silently costs you the whole lever. The same logical span, the same shapes, built two ways:

| construction | what the slicer does |
|---|---|
| a single `bmm` | bundles it and **places the tile** — 6 slices, 2 buffers, epoch 13,117,440 (26.3 % of `maxRange`) |
| **6 per-expert GEMMs plus a `cat`** | picks the `5120x1` *activation* as master operand (`numberOfUsesA: 2`, `numberOfUsesB: 1`) and **gives up**: `Cannot slice master operand 15 on dim 2 - too small` → `No slicing dims were found` → `Allocate 0 Tensors in Sram, epoch size: 0` |

**The second graph still runs — just from HBM, silently, with no error.** So **"placement is proven"
must be re-gated on the exact graph every time**, and a span that looks equivalent to one that was
placed can lose placement entirely.

**⇒ For a real port that makes this an audit, not a footnote:** if the MoE path expands a batch GEMM
into per-expert GEMMs plus a `cat`, it will **not** get SRAM placement even though the same shapes do
when built as a single `bmm`. **Check the construction, not the shape.** **MEASURED**

(sec-using-sram-directly-the-two-routes-that-work)=
### Using SRAM directly: the two routes that work

Placement is the compiler's decision ({numref}`sec-graph-structure-not-execution-mode`, {numref}`sec-graph-tensors-the-mechanism-that-matters-and-no-route-to-it`). But SRAM is not sealed off: there are **two
verified routes** by which you can put bytes there yourself and read them back. **Neither of them
places a tensor** — they populate and observe, while the compiler decides what lives where. Keep that
distinction, because it is the one that gets lost.

#### (a) Host DMA to a raw address

The aperture is in the same "driver device map" address space that `synDeviceMalloc` hands out, so
`synMemCopyAsync` reaches it at a raw address. **MEASURED:** with every host buffer from
`synHostMalloc`, it round-trips **byte-exactly** into `SRAM_BASE + 1 MiB`, and at **five** separate
in-window offsets (1 / 2 / 4 / 8 / 16 MiB), **each reading back its own distinct pattern** — so it is
the real aperture, not one shadow page. Pre-existing content at `SRAM+1 MiB` was non-zero and
structured (`0x40000e38, 0x40000dbc`); it was overwritten and **restored exact**.

> **This retracts an earlier conclusion, and the retraction is the useful part.** A previous probe got
> `synMappingNotFound (34)` and concluded *"SRAM is not DMA-addressable."* **Code 34 is returned when
> the *host* side of the copy is ordinary heap rather than `synHostMalloc` memory** — it says nothing
> about the device address. The old test passed a Python ctypes array. **A return code is a statement
> about the call, not about the address.**

**The host staging buffer must come from `synHostMalloc`.** That is the whole of the trap.

#### (b) A TPC via an aux tensor

`AuxTensor.sramAlloc` is documented as *"This flag instruct GC to allocate the aux tensor in SRAM
memory"* and is a **dead field** — one declaration, no readers anywhere, and three GUIDs differing
only in `(sramAlloc, noInit)` produced an **identical** recipe address. **Do not use it.**

What actually decides aux placement is whether the buffer has data, and its size:

```
pData == nullptr  AND  write-space < GCFG_SCRATCHPAD_SRAM_MAX_SIZE (10 MiB by default)   => SRAM
```

`noInit` controls **initialisation**, not placement. **MEASURED**, same ELF and same glue, only
`bufferSize` changed:

| aux `bufferSize` | placement | workspace |
|---|---|---|
| 4 KiB | SRAM `0x1000fffffd080000` | 256 B |
| 1 MiB | SRAM `0x1000fffffd080000` | 256 B |
| 12 MiB | **no SRAM address** | 25,166,080 B |

**In a graph with a *single* aux tensor, the DRAM arm's workspace has a computable size: `2 × the
buffer + 256 B`.** The 12 MiB row above is `2 × 12 MiB + 256 B` **exactly**, and the 64 MB fallback
further down is `2 × 64 MiB + 256 B` **exactly** — **MEASURED**, two independent witnesses. So a lone
4 MiB aux should show **8,388,864 B** and a lone 32 MB aux **67,109,120 B**.

**Scope that before you use it as a gate, because it does not survive to a multi-node graph.** With N
independent aux allocations in one graph the workspace is a **single pool**, not N × the per-tensor
figure: the one case we have — **16 × 4 MB, DRAM arm** — reads **92,274,944 B** (88 MiB + 256 B), which
is not `2 × 4 MiB + 256 B` ({numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`). So use the arithmetic for one aux, and for N aux use the
**qualitative** form: **256 B means nothing was materialised; anything substantially larger means a DRAM
copy was.** A remembered figure from someone else's run is not a gate either way.

So at the **default** the usable ceiling is **~10 MiB per aux tensor** — *per tensor, not per node* —
against a 48 MiB aperture shared with every TPC and every concurrent kernel.

**The gate is the knob, not the pool, and it is worth being precise about which binds.**
`GCFG_SCRATCHPAD_SRAM_MAX_SIZE` *is* that ~10 MiB, so raising it moves the gate: with it set to 48 MB,
a **32 MB** aux lands in SRAM (workspace **256 B**, {numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`). What binds next is the **48 MiB aperture**
itself, and it binds **silently** — a **64 MB** aux exceeds it and falls back to the DRAM workspace
**in the arm you believe is the SRAM arm**, with `workspace = 134,217,984 B` as the only evidence
(`2 × 64 MiB + 256 B`, exactly the rule above). **Read the workspace size, not the intent.**
**MEASURED.**

**And it works end to end. MEASURED:** the aux tensor lands at `0x1000fffffd080000` inside the
aperture, the kernel writes `0x5A5A1234` **through its descriptor**, and the host DMAs those exact
bytes back from that address. Reproduced **3x**. Host -> SRAM -> compute engine, all three legs. Two
nodes in one graph, each with its own 4 KiB SRAM aux, get addresses `SRAM+0x80000` and `SRAM+0x81000`
— delta exactly `0x1000`, each signature found exactly once. **No collision.**

**What this buys, stated plainly:** a declared **scratch buffer** up to the **default ~10 MiB**, or as
large as `GCFG_SCRATCHPAD_SRAM_MAX_SIZE` allows ({numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small` used **32 MB**). It is **not** a way to hold model
weights, and it is **not** a way to place a tensor. It is how you get a small hot buffer somewhere you
can prove, and it is one of the instruments for proving that the compiler's own placement is real
({numref}`sec-verifying-that-a-tensor-is-actually-in-sram`).

**And the neighbouring header comment is wrong too:** `auxiliaryTensorNr` is documented as *"will be
set by GC to MAX_AUX_NUM"* and arrives as **0** on first instantiation. A glue that treats it as a
capacity and returns `GLUE_FAILED` surfaces as **`synGraphCompile -> synFail (26)` with a 0-byte build
log**. The array is a real `std::array<AuxTensor, MAX_TENSOR_NR>`; index 0 is always writable. **Do
not gate on the incoming value.**

(sec-graph-tensors-the-mechanism-that-matters-and-no-route-to-it)=
### Graph tensors — the mechanism that matters, and no route to it that we could find

A graph tensor *can* be SRAM-resident, and this is the only route that can serve an **MME** (an aux
tensor is a TPC-only mechanism — it arrives as an extra kernel parameter, so an MME cannot read one).

`Tensor::setTensorInSram()` sets the tensor's memory section ID to `getSramMemoryID()` and
`memory.location = TENSOR_IN_SRAM`; `SramTensorsEpochAllocator` then allocates every tensor carrying
that ID into the SRAM heap. **source read**

**And that ID is the problem.** `getSramMemoryID()` returns `getMaxMemorySectionID()` — the **maximum**
section ID, a sentinel encoded into the tensor's virtual address. `synSectionCreate` only hands out
ordinary low-numbered IDs, so **no user can produce it**. That is precisely the missing request, and
there is no supported way around it. **source read**

**⇒ What is left for you is influence, not control:** shape your graph so the compiler's own passes
place the tensor ({numref}`sec-graph-structure-not-execution-mode`), and **verify** ({numref}`sec-how-to-observe-it`). Do not write code that tries to place a tensor.

(sec-over-subscription-aborts-it-does-not-spill)=
### Over-subscription aborts; it does not spill

`SramTensorsEpochAllocator::allocateTensorInDram` is `HB_ASSERT(0)`. A graph that asks for more
SRAM-resident tensors than the aperture holds does **not** quietly fall back to DRAM — **it aborts the
process.** Any change that exposes SRAM placement must enforce the capacity itself. **source read**

---

(sec-what-there-is-to-place-the-fp8-dequant-tile)=
### What there is to place: the fp8 dequant tile

The candidate tensor this topic keeps returning to is the fp8 tile the fp4→fp8 dequant materialises
for the MoE experts. Its size belongs on the page, because **"would it even fit?" is answerable
without a device.**

The op's output formula is `{6, q.size(2)/32, q.size(1)*128}`, and both prepared checkpoints resolve
to the same totals:

| | gate+up | down | per layer |
|---|---|---|---|
| fp8 tile | **37.50 MB** | **18.75 MB** | **56.25 MB** |

- **Per decode step** (40 MoE layers): **2.20 GB** materialised.
- **Against the ~47.25 MB budget** ({numref}`sec-the-budget-is-the-device-s-size-minus-a-graph-dependent-rese`): gate+up (37.50 MB) **fits**, and down (18.75 MB)
  **fits**. Both together do not, but they are sequential anyway — so **each tile is individually
  placeable with roughly 10 MB of headroom.**
- **Two premises worth correcting, because both are easy to get wrong.** The prepared op's **dim0 is
  the 6 routed experts; there is no token dimension**, so **BS = 2 does not double the tile.** And the
  prepared op is **top-6 only** (its contract requires `ids.size(1) == 6`), so an `experts 12`
  variation is **invalid**, not merely slow. *(Only the `n256` variant has `slots = tokens × experts`
  and would scale with batch — and that variant is currently unrunnable in the harness, {numref}`sec-what-this-chapter-does-not-establish-4`.)*

**MEASURED / source read** — checkpoint safetensors headers plus the op's own output formula. *(The
in-code fastpath guard still tests `(384, 18, 163840)` / `(384, 40, 36864)`, which matches neither
checkpoint. It is a stale guard, not a size oracle.)*

> **What this does *not* give you is a time.** Summed write+read for 2.20 GB at 873 / 1,889 GB/s is
> ~3.7 ms, and that figure is **summed work** — the recoverable amount is the un-overlapped part of
> the union, and it has to be measured ({numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 1). **Capacity is what this section answers; cost is
> {numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`'s, and it is open.**

---

(sec-the-chain-in-one-page)=
## The chain in one page

One `@torch.compile` call walks this chain. Each stage produces something with a different lifetime,
and only one of them is device memory.

| # | stage | produces | counted as | evidence |
|---|---|---|---|---|
| 1 | **dynamo** traces the Python frame | one FX graph per frame; a graph break splits a frame | **graphs** | {numref}`sec-what-torch-compile-actually-produces-frames-graphs-breaks` (MEASURED) |
| 2 | **`hpu_backend`** hands the graph to AOT Autograd | a joint fwd/bwd graph, then a partitioned forward | — | `backends.py:52-79` (*source read*) |
| 3 | **bridge FX passes** | a graph whose every node carries `meta["placement"]` | — | `passes.py:1596` (*source read*) |
| 4 | **partitioner** groups `hpu_cluster` nodes | one fused submodule per maximal contiguous run | **recipes** | `partitioner.py:27-38`, `cluster_compiler.py:132` (*source read*) |
| 5 | **`get_callable_recipe`** compiles each submodule | one Synapse recipe (host-side program) | **recipes** | `recipe_compiler.py:361-372` (*source read*) |
| 6 | **each execution** | one `synLaunch` that re-downloads the program | **submissions** | {numref}`sec-what-every-submission-costs` (MEASURED + *source read*) |

**The three counts, and why they are not each other:**

- **graphs** (dynamo) ≥ **recipes** (maximal clusterable runs) ≥ **submissions** (one launch per
  recipe per execution).
- A graph break **increases graphs**; it does not by itself increase recipes-per-graph — it ends one
  region and starts another, each of which still contributes its own runs ({numref}`sec-what-torch-compile-actually-produces-frames-graphs-breaks`, case C).
- Ops **do not** multiply recipes. Three clusterable ops in one body are one recipe ({numref}`sec-what-torch-compile-actually-produces-frames-graphs-breaks`, cases B and
  D).
- **`torch.compile`'s boundary is not a recipe boundary.** The backend is
  `aot_autograd(partition_fn=hpu_partition)` (`backends.py:72-79`): the region is partitioned *first*,
  and each maximal contiguous clusterable run becomes its own recipe.

The measured table that establishes *which* constructs split a run — placement, not op identity — is
{numref}`sec-recipe-boundaries-are-placement-not-op-identity`, 24/24 arms against the live FX graph. **This chapter does not re-argue it.** What
this chapter adds is the machinery that produces those boundaries, and what each boundary costs.

---

(sec-what-a-recipe-is-and-where-it-lives)=
## What a recipe is, and where it lives

A compiled recipe is a **host-side program**. Everything the device will later walk is allocated as
host pages and *mapped* into the device address space, not allocated in HBM (**source read**, 1.16
`src/runtime/common/recipe/recipe_allocator.cpp:15-30` and
`src/runtime/common/memory_utils/memory_allocator_utils.cpp:12-40`):

```cpp
const bool mappedAlloc = !m_ignoreDeviceMapping && shouldBeMappedToDevice;
if (mappedAlloc) buf = (char*)MemoryAllocatorUtils::alloc_memory_to_be_mapped_to_device(sizeInBytes);
else             buf = new char[sizeInBytes];
```

and the allocator's comment says why the pages are pinned down:

> *in order to prevent physical pages mapped to device from being swapped, thus causing MMU mapping
> problems* — followed by `madvise(MADV_DONTFORK)`.

The buffers allocated this way are exactly the ones the device walks: the execution, patching and
dynamic blob buffers, both ECB command buffers, and the program-data blob buffer. Four consequences:

1. **`synGraphCompile` allocates no device memory.** A compiled, never-launched recipe holds **zero
   HBM**. (**MEASURED**: 8 distinct recipes, each compiled *and launched*, moved free HBM by
   **0.0 MiB** — [notes §2b](notes/recipe-residency-and-memory-budget.md).)
2. **`synRecipeDestroy` frees host memory only** (**source read**, 1.16
   `recipe_handle_impl.cpp:18-24`: it frees the `RecipeAllocator` and deletes the handle). There is no
   device free on that path because there is no device allocation to free.
3. **The workspace is not per-recipe.** `synLaunch` takes `pWorkspace` from the caller
   (`include/synapse_api.h:612-617`, *source read*, 1.16), and the bridge keeps **one device-wide**
   workspace buffer sized by the largest recipe. So the workspace is a *max*, not a sum.
4. **The attribution tools exist, and they are the ones to use.** `synRecipeGetAttribute` reports
   `WORKSPACE_SIZE`, `DEVICE_MEMORY_SIZE`, `HOST_MEM_SIZE`, `CONST_SECTIONS_SIZE` and
   `PERSISTENT_TENSORS_SIZE` per recipe; `synRecipeSectionGetProp` reports a **const** section's size
   and its *host* pointer, and nothing about device addresses. Do not guess a per-recipe device cost —
   query it. ({numref}`sec-the-memory-budget` uses the same call set to build the budget.)

**The mental model to keep, and the two wrong ones to drop.** A recipe is a program image on the host
with a device-side execution window that is **shared and rotating**. "Compiled recipe ⇒ HBM occupied"
is wrong. "There is a recipe cache in HBM holding my compiled graphs" is also wrong on this card
({numref}`sec-the-four-caches-and-which-one-people-confuse`).

---

(sec-what-every-submission-costs)=
## What every submission costs

**Every launch downloads the program again.** `RecipeLauncher::launch()` calls `prepareForDownload()`
then `downloadToDev()` unconditionally — there is no "already resident" branch — and `downloadToDev`
runs `memcpyToMapped` → patch → **`pdmaDownload`** (mapped host → HBM, by CpDma commands) → fence wait →
`scalEnqueue` (**source read**, 1.16 `src/runtime/scal/common/recipe_launcher/recipe_launcher.cpp`,
quoted in [notes §1](notes/recipe-residency-and-memory-budget.md); that file is one of the 80 the patched
tree modifies, so no clean line number can be quoted for it).

**The destination is a rotating ring, not a cache.** `ArcHbmMemMgr` and `HbmGlblMemMgr` derive from
`NBuffAllocator`, which splits a fixed window into `NUM_BUFF` chunks and hands out the next one,
returning *"an offset and the long-sync-object to wait for"*; `prepareForDownload` then waits on that
long-SO — *wait until this slot is free on the device*. The 1.16 source has `NUM_BUFF = 16`
(`src/runtime/scal/common/recipe_launcher/nbuff_allocator.hpp:28`) and chunk size `size / NUM_BUFF`
(`hbm_global_mem_mgr.cpp:39-43`); on 1.24.2 the measured count is **64** ({numref}`sec-the-memory-budget`).

The vendor states the design and its limitation in the header itself (**source read**, 1.16
`arc_hbm_mem_mgr.hpp:9,14`, repeated at `hbm_global_mem_mgr.hpp:8,13` — both headers are unmodified in
the patched tree, so these are clean 1.16 lines):

> This class is used to allocate memory of the Arc-HBM for running a recipe. It is currently
> implemented in a very simple way, **assuming no caching**. It splits the given memory into chunks
> (downloadedRecipes) and each time assigns a new chunk. … **In the future, we can consider adding
> caching here to avoid the pdma**

So the one-line summary for the manual:

> **A graph costs one program download per launch, not one HBM allocation per compile.**

**What that download costs in time.** The *first* call is size-independent — **103.6 ms at 1 K and at
1 M elements** — and the steady-state call is **~0.5–0.7 ms** (**MEASURED**,
[notes §5](notes/recipe-residency-and-memory-budget.md)). The per-launch cost is therefore dominated by
the fixed path (ring walk, long-SO wait, enqueue), not by program bytes, until the program gets large.
That is why graph breaks hurt beyond the CPU side: two one-node graphs pay two downloads, two ring
waits and two enqueues where one two-node graph pays one.

**When the ring is full, the launch does not spill — it throws.** A single recipe's program must fit
in one chunk; past the window the launch fails outright (**MEASURED**, notes §2).

---

(sec-the-memory-budget)=
## The memory budget

This is the section to read before sizing a KV cache, and its headline is a negative result.

(sec-the-fixed-reservation-before-your-first-tensor)=
### The fixed reservation, before your first tensor

**All MEASURED** on 1.24.2 / Gaudi2, one card ([notes §2b](notes/recipe-residency-and-memory-budget.md);
the driver and idle rows re-confirmed for this chapter with `hl-smi` on 2026-11-13). **Three "total HBM"
figures are in circulation and they are three views of one card** — quote the one you measured, with its
instrument:

| view | figure | instrument |
|---|---|---|
| **driver** | **98304 MiB = 96.00 GiB** | `hl-smi -Q memory.total -f csv,nounits,noheader` |
| **Synapse** — **the budget base** | **97376 MiB = 95.09 GiB** | `synDeviceGetMemoryInfo(dev, &free, &total)`, take `total` |
| **torch** | **96895.2 MiB = 94.62 GiB** | `torch.hpu.mem_get_info()[1]` — **bytes**, divide by 2²⁰ |
| **driver `memory.used` at idle** | **768 MiB** | `hl-smi -Q memory.used …`, no process holding the card |

The driver's total is **928 MiB** larger than Synapse's (firmware and driver reservation, which Synapse
never sees and you can never allocate). Synapse's is **481 MiB** larger than torch's (the program
windows, carved out at device acquire). The **768 MiB** is a *usage* figure, not a fourth total — it is
the idle baseline this manual already publishes ({numref}`sec-memory`, `01-basics.md:394`: *"an idle
baseline of ~768 MiB. **MEASURED**"*) — and it is **not** something to subtract on top of the 481 MiB.

| item | size | when | scales with recipe count? |
|---|---|---|---|
| card HBM, Synapse view — **the budget base** | **97376 MiB** = 95.09 GiB | — | no |
| ↳ global program window | **192 MiB** = 3 × `HBM_GLOBAL_MEM_SIZE_MEGAS`(64) | device acquire, before any tensor | **no** |
| ↳ arc program window | **127.5 MiB** (`0x7F80000`) | device acquire | **no** |
| ↳ streams, monitors, TDR, profiler | **~161 MiB** (remainder) | device acquire | no |
| **total reserved before your first tensor** | **~481 MiB (0.47 GiB)** — which is exactly why torch reports 96895.2 | | **no** |
| your workspace | `synWorkspaceGetSize`, **one** device-wide buffer in the bridge | first launch | no (sized by the max, not the count) |
| your tensors (weights, KV cache, activations) | the rest | you | you |

The window figures come from the runtime itself, printed once at device acquire with
`LOG_LEVEL_SYN_PROG_DWNLD=0` (**MEASURED**):

```
ArcHbmMemMgr: buffer addrCore given/actual 52000000/52000000
               addrDev given/actual 1001600152000000/1001600152000000
               size given/actual 7f80000/7f80000   chunkSize 1f8000
HbmGlblMemMgr: buffer addr given/actual 100160015a000000/100160015a000000
               size given/actual c000000/c000000   chunkSize 300000
```

`0x7F80000` = 127.5 MiB with a `0x1F8000` (≈1.97 MiB) chunk; `0xC000000` = 192 MiB with a 3 MiB chunk.

**The 64-chunk count holds for the global window only, and it is INFERRED.** One method at three
settings of one key — 192/3, 768/12 and 3072/48 MiB — gives 64 every time, so the *global* window has
64 chunks and 1.16's `NUM_BUFF = 16` was raised. The **arc** window does not divide: 64 × `0x1F8000`
= `0x7E00000` = 126 MiB against a `0x7F80000` window, so **1.5 MiB is never handed out**. The 1.16
source has the two terms that could explain it — `round_down(chunkSize, ALIGN)` with `ALIGN = 128`
(`arc_hbm_mem_mgr.cpp:44-48`, `arc_hbm_mem_mgr.hpp:36`), and `m_size = size - (m_addr - addr)`
(`hbm_global_mem_mgr.cpp:24-27`), the size after the base address is rounded up — but which one applies
in 1.24.2 is **UNKNOWN** (the log prints the *given* size in both fields). The budget uses the 127.5 MiB
**window**, not the chunk, so nothing below depends on it. It is UNKNOWN #2.

**The practical rule:**

> Budget = **97376 MiB − 481 MiB** − workspace − weights.
> **Do not subtract a per-recipe term.** If HBM is filling up as the graph count grows, the recipes are
> not what is filling it — look at persistent/const sections, the workspace being sized by the largest
> recipe, or tensors retained by the host-side cache.

(sec-what-does-grow-measured)=
### What *does* grow, measured

24 distinct recipes, each compiled **and launched** (**MEASURED**,
[notes §2c](notes/recipe-residency-and-memory-budget.md)):

| resource | 0 recipes | 24 recipes | growth | where the bound comes from |
|---|---|---|---|---|
| device memory (free) | 96889.7 MiB | 96889.7 MiB | **+0.0 MiB** | the 64-chunk ring; constant per stream |
| host RSS | 2104.6 MiB | 2215.2 MiB | **+110.6 MiB** (~4.6 MiB/recipe) | one `recipe_t` + its mmap'd program buffers **per live recipe** |
| disk (`.recipe` files) | 0 | 0.4 MiB / 9 files | grows with distinct recipes | `PT_HPU_RECIPE_CACHE_CONFIG`'s `max_dir_size_mb` (default 1024) |

So the inversion, which is the sentence to carry into a design review:

> **A million recipes costs the same HBM as one recipe, and is impossible in host memory.** The device
> holds a fixed window; the *host* holds one program image per live recipe, in `mmap`ed pages that are
> mapped into the device address space and marked `MADV_DONTFORK` — they cannot be swapped out.

Two corollaries that are worth more than the table:

- **A "recipe count" HBM problem is almost certainly a host-memory problem wearing HBM clothes.** When
  the bridge's LRU evicts under host pressure ({numref}`sec-the-four-caches-and-which-one-people-confuse`), the evicted recipes *recompile* on their next
  launch — which presents as a rising `compileGraph` count and a slower steady state, easily misread as
  device pressure. {numref}`sec-the-specialization-count-is-a-first-class-metric` lists exactly this signature ("count rises and keeps rising
  in the steady state → cache-limit thrash").
- **Executing a million recipes is compile-bound, not memory-bound.** First execution of a distinct
  recipe measured **~50 ms dynamo + ~52 ms bridge/Synapse ≈ 100 ms**; a million of them is **~28 hours**
  of compilation, and each launch still pays a program download. (**MEASURED**, notes §2c.)

(sec-the-one-knob-and-why-it-is-not-linear)=
### The one knob, and why it is not linear

`HBM_GLOBAL_MEM_SIZE_MEGAS` scales the global window — but it is **private** and **per-stream**
(**MEASURED**, notes §2):

| env | logged global window | device total reported | delta vs default |
|---|---|---|---|
| (unset, default 64) | `0xC000000` = 192 MiB | 96895.2 MiB | — |
| `HBM_GLOBAL_MEM_SIZE_MEGAS=32` alone | 192 MiB — **silently ignored** | 96895.2 MiB | 0 |
| `ENABLE_EXPERIMENTAL_FLAGS=true …=256` | `0x30000000` = 768 MiB | 96319.2 MiB | **−576 MiB** = the window delta, exactly |
| `ENABLE_EXPERIMENTAL_FLAGS=true …=1024` | `0xC0000000` = 3072 MiB | 91359.2 MiB | **−5536 MiB** ≠ window delta (2880) |

Read it as three separate lessons:

1. **Private keys need `ENABLE_EXPERIMENTAL_FLAGS=true`**, and the API cannot set them at all —
   `synConfigurationSet` passes `enableExperimental=false`. Environment only, before start.
2. **The reservation is 3 × the key**, because it is per compute stream and there are three
   (`MaxNumOfComputeStreams = 3`, *source read*, 1.16 `scal_dev.hpp:58`; the pools are allocated
   `Size × MaxNumOfComputeStreams`, `device_scal.cpp:242-247`).
3. **A size knob here is not linear.** At 1024 the device lost 5536 MiB rather than 2880: the larger
   allocation crossed a 4 GB address boundary and triggered the allocator's *"not aligned, moving to
   next 4GB alignment"* workaround (**source read**, 1.16 `device_scal.cpp:266-290`), which throws away
   the difference. Budget by differencing the **total**, not by arithmetic on the key.

**And it is a size, never a policy.** A bigger window means a bigger maximum single-recipe program and
fewer ring waits; it does **not** make anything resident.

**Two instrument traps.** `synDeviceGetMemoryInfo()` on this build returns **`free = 0`** (status
`synSuccess`, total correct). Use `torch.hpu.mem_get_info()`. And that call returns **bytes, not MiB** —
`101601996800` is 96895.2 MiB — so reading it as MiB is a **2²⁰×** error. (Re-measured for this chapter:
`free = 101596229504 B`, `total = 101601996800 B` = 96895.21 MiB.) The reported `total` *falls* as you
raise the window — Synapse carves it out of the pool — so measure by differencing `total`.

---

(sec-the-four-caches-and-which-one-people-confuse)=
## The four caches, and which one people confuse

Four different things are called "the cache". Only one is on the device, and it is not on this device.

| cache | what it holds | where it lives | how it is bounded | on Gaudi 2? |
|---|---|---|---|---|
| **dynamo's code cache** | traced frames and guards | host, per process | dynamo's own limits | yes |
| **bridge disk recipe cache** | serialized `.recipe` files | **disk** | `PT_HPU_RECIPE_CACHE_CONFIG`'s `max_dir_size_mb` (default **1024**) — and its key **cannot see a kernel edit** ({numref}`sec-the-disk-cache-s-key-cannot-see-your-build`) | yes |
| **bridge host LRU** | live `synRecipeHandle`s | **host memory** | `HABANA_PGM_LRU_MAX` (defaults **100 000** eager / **30 000** lazy); evicts on a host threshold | yes |
| **device recipe cache** | recipe programs in HBM, LRU blocks | **device HBM** | `RECIPE_CACHE_SIZE` (default **500 MiB**), block **128 KiB** | **no — Gaudi1 only** |

Two names that are *not* the same cache and are routinely conflated: `GCFG_RECIPE_CACHE_*` is
Synapse's **on-device** cache (Gaudi1), and `PT_HPU_RECIPE_CACHE_CONFIG` is the bridge's **disk** cache.
Different layer, different medium, different owner.

(sec-the-one-that-does-not-exist-here)=
### The one that does not exist here

There **is** a genuine device-HBM recipe cache in the tree — on the **Gaudi1 / qman** path
(**source read**, 1.16): `GCFG_RECIPE_CACHE_SIZE` (default **500 MiB** — `500 * 1024` KB, private) and
`GCFG_RECIPE_CACHE_BLOCK_SIZE` (**128 KiB**, private) size one device buffer, wrapped in a
`RecipeCacheManager` with per-recipe refcounts and an LRU invalidation policy
(`recipe_cache_manager.cpp:40` calls it an *"on-device cache that stores recently used static part of
recipes on pre allocated memory"*; the allocation is
`allocateMemory(cache_size + MANDATORY_KERNEL_ALIGNMENT, synMemFlags::synMemDevice, …)` at
`device_recipe_addresses_generator.cpp:139-160`, refcounts at `:219-260`; defaults at
`habana_global_conf.cpp:1121-1133`). **Device HBM, not disk.**

The SCAL/Gaudi2 path (`DeviceScal`) references it **nowhere** — a grep over
`synapse/src/runtime/scal` for `RecipeCacheManager|RECIPE_CACHE` is empty — and setting
`ENABLE_EXPERIMENTAL_FLAGS=true RECIPE_CACHE_SIZE=262144` on this Gaudi2 box produces **no** cache log
line and changes neither program window (**MEASURED**, notes §4).

> **If anyone writes "set `RECIPE_CACHE_SIZE` to cache recipes in HBM", that is a Gaudi1 statement.**
> On Gaudi 2 there is no cache to size; what exists is the rotating ring of {numref}`sec-what-every-submission-costs`.

(sec-the-one-that-makes-you-think-you-have-an-hbm-leak)=
### The one that makes you think you have an HBM leak

The bridge's host LRU is the cache that actually evicts in a long run, and it evicts on **host** memory,
calling `synRecipeDestroy` on the GC thread. Because eviction destroys the recipe, the next launch of
that graph **recompiles it**. So the symptom of host pressure is a rising compile count and a slower
steady state — which reads as device pressure and is not. {numref}`sec-what-does-grow-measured`'s corollary is the diagnosis; this is
the mechanism.

The threshold is a **two-level story, and a grep misleads**:

- The gcfg default for `PT_HPU_HOST_MEMORY_THRESHOLD_PERCENT` is **0**, and 0 **disables the check
  entirely** (`scripts/env_flags.yaml:428-430`; `pytorch_helpers/habana_helpers/misc_utils.cpp:32-34`
  tests `!= 0U`).
- The familiar **90 %** comes from the *bridge*, which substitutes its own default the first time a
  dynamic bucket is created: `RecipeCacheLRU::default_host_memory_threshold = 90`
  (`backend/kernel/hpu_recipe_cache.h:130`), written into the flag if it is unset.

So "default 90 %" is true of a process that compiled something and false of the gcfg. Eviction runs in
**512 MiB** chunks (`512LL * 1024 * 1024`, `backend/kernel/hpu_habana_launch_op_pt.cpp:4211` — the code
comment says "512MB", the constant is MiB), and it is only *attempted* when a graph is built or a recipe
inserted, never on a timer.

(sec-the-disk-cache-s-key-cannot-see-your-build)=
### The disk cache's key cannot see your build

The disk cache's **filename is its key** — `recipe_cache_.store(hashCode + cache_id_suffix_, …)` at
`backend/kernel/hpu_recipe_cache.cpp:317` — and the suffix is built at `:294-308`:

```
<RecipeArgumentSpec::hashCode()>_<CacheVersion::libs_env_hash()>_syn<synDriverGetVersion()>
```

The leading field is the graph (ops, shapes, attributes). The trailing field is the **driver** version
string, so a Synapse or driver upgrade changes every filename. The middle field is *meant* to change
when the **kernel library** or a compiler flag changes, so that a rebuild misses the cache. **It does
not.** Both halves of it are dead code, for two independent reasons.

**The file half.** `hash64_file_content()`
(`pytorch_helpers/habana_helpers/habana_serialization/cache_version.cpp:100-139`) declares
`size_t hashRes{0}` at `:107` and then a **second, shadowing** `size_t hashRes{0}` inside the `mmap`
branch at `:123`. The loop at `:126-127` fills the **inner** one; `:138` returns the **outer** one. It
therefore returns **0 for every file, whatever its size or contents** — the `mmap` and the per-byte loop
are wasted work. (**source read**: `cache_version.cpp:107,123,126-127,138`.)

**The env half.** `check_env_fo_hashing()` (`cache_version.cpp:141-172`) decides with `env_var.find(v)`
(`:170`) whether an environment entry is on its list. The needles are **space-padded to a column** so
they line up in the source — `"ENABLE_RAGGED_SOFTMAX_OPT             "` (`:150`) — and the haystack is a
`"NAME=VALUE"` string taken from `environ` (`:208-215`). `"NAME=VALUE"` contains no run of spaces, so
**no needle ever matches**: no environment variable has ever been hashed. (**source read**:
`cache_version.cpp:141-172,150,165,170,208-215`.)

So `libs_env_hash()` (`cache_version.cpp:174-222`) is `at::hash_combine` applied N times to 0. It varies
with the *number* of files it was asked to hash and with nothing else. (That number is 2 or 3 — the
habana device path, the Synapse library, and one `GC_KERNEL_PATH` entry. The multi-path branch at
`:184-198` splits on `:`, but a colon-list `GC_KERNEL_PATH` is **rejected at device init** — `FATAL
ERROR … Path is not a regular file`, exit 134 — so that branch is unreachable in practice.)

**Measured: three arms, one filename.** One graph (`x * 2.0 + 1.0`, `fullgraph=True`, `dynamic=False`), a
**fresh cache directory per arm**, `PT_HPU_RECIPE_CACHE_CONFIG=<dir>,true,1024,false` — `true` is
`delete_on_init`, which is harmless *here* because each arm starts empty anyway (it is not harmless for
a cross-run test; {numref}`sec-two-more-traps-in-the-same-configuration-string`). All three arms produced the **identical** file:

| arm | `GC_KERNEL_PATH` | environment | recipe file |
|---|---|---|---|
| 1 | the stock `libtpc_kernels.so` | — | `4757981558864380105_a16fb581eee_syn1.24.2.79e284b.recipe` |
| 2 | a copy of the same library with **one byte appended** | — | **identical** |
| 3 | the stock library | `DISABLE_TENSORS_PINNING=true` — a name on the hashed list (`:165`) | **identical** |

`_a16fb581eee_` is also the field in every filename this project has ever produced, including every
filename in {numref}`sec-why-a-new-shape-or-a-new-int-is-a-new-program-and-where-that`'s measurements. A constant is exactly what a hash of "0, 0, 0" looks like.
**MEASURED.**

**The consequence is the opposite of the obvious one.** The cache cannot see a kernel edit or a
configuration change, so:

1. **Editing a TPC kernel and rebuilding will be served the stale recipe wherever the cache hits** —
   and it does hit ({numref}`sec-there-is-an-escape-hatch-and-it-is-a-0-d-tensor` measures it). The name is unchanged, the file is there, the graph is the
   same graph. When you iterate on a kernel, **clear the cache directory** — or set the config's second
   field, `delete_on_init`, to `true` — as part of the rebuild. The key and the hit are MEASURED; the
   byte substitution after a rebuild is INFERRED (third tag, below).
2. **A cache directory shared across two configurations silently mixes recipes** built under different
   compiler flags: two builds of one kernel library, one directory, one key.
3. **Maintain your own key: one cache directory per *(build, configuration)* pair.** Nothing in the
   filename provides that separation, so it has to come from you.
4. **`PT_RECIPE_CACHE_IGNORE_VERSION=1`** drops the `_<hash>_syn<version>` suffix altogether
   (`hpu_recipe_cache.cpp:299-301`). It exists, it makes the sharing worse, and it is a reminder that
   this suffix is the cache's only version guard.

**What does still invalidate:** `RecipeArgumentSpec::hashCode()` — the graph, i.e. ops, shapes and
attributes — and the driver version string. A **Synapse or driver upgrade** changes every filename; a
**kernel-library rebuild does not**. Two different things are called "the build", and only one of them
is in the key.

**Three claims, three tags — and the third is the one to run.**

- **The key is constant — MEASURED.** The three arms above, and `_a16fb581eee_` in every filename this
  project has produced.
- **The cache hits — MEASURED.** With `delete_on_init=false`, a second process at an unseen integer
  value created **0 new recipes** and took an 83.7 ms disk hit ({numref}`sec-there-is-an-escape-hatch-and-it-is-a-0-d-tensor`);
  [`recipe-launch-notes.md`](notes/recipe-launch-notes.md) §4 records the same on a same-config reboot.
- **A rebuilt kernel is then served the old bytes — INFERRED.** The key is constant and the cache hits,
  but nobody has rebuilt a kernel and inspected which recipe came back. That is UNKNOWN #8, and it is
  one experiment away.

**The instrument that hid this was ours.** The experiment that first concluded "the disk cache does not
hit" ran `PT_HPU_RECIPE_CACHE_CONFIG=<dir>,true,1024,false` — and the second field is `delete_on_init`,
which wipes the directory at **every** process start ({numref}`sec-two-more-traps-in-the-same-configuration-string`). **A cache wiped at init cannot hit**, so
that experiment could not have observed a hit whatever the truth was: it recompiled and rewrote the
`.recipe` on all four runs (sizes 3366 B, 3144 B) because it was told to. An instrument that overwrites
its own evidence. The same `true` is harmless in the three arms above only because each arm starts from
a fresh directory; the cross-process arm in {numref}`sec-there-is-an-escape-hatch-and-it-is-a-0-d-tensor` needs `false`.

(sec-two-more-traps-in-the-same-configuration-string)=
### Two more traps in the same configuration string

1. **The second field is `delete_recipe_cache_on_init`, and the third is MB — not entries**
   (`bridge_config.py:71-86`: `path, delete_on_init, max_size_MB, allow_NFS`; the gcfg default is
   `",false,1024,false"` at `scripts/env_flags.yaml:96-97`, so with no path there is no disk cache at
   all). With `true`, **every
   process wipes the directory at init**, so `.recipe` counts are destroyed as evidence and
   cross-process reuse cannot be measured at all. Per-arm counts taken with `true` are fine for
   *within-process* counting and invalid for anything cross-process. The fourth field, NFS, makes the
   second and third be ignored entirely.
2. **The recipe filename does not determine the bytes.** The same graph compiled into two fresh cache
   directories produced the same filename at the same size — 26,270 B — and **different md5s**
   (`1ca32f92…` vs `a76dd872…`) (**MEASURED**: `md5sum` over the two `.recipe` files; reproduce with two
   runs of the `ints.py` listing in {numref}`sec-examples-2`). The name keys graph **structure**, not content. Sharing a
   directory was measured safe for the integer case — the 0-d operand is an input *slot* bound at launch
   ({numref}`sec-there-is-an-escape-hatch-and-it-is-a-0-d-tensor`) — but "same filename" is not "same recipe", and {numref}`sec-the-disk-cache-s-key-cannot-see-your-build`'s whole hazard is that the name is
   the only thing the cache checks.

---

(sec-where-each-constraint-lives)=
## Where each constraint lives

Every rule in this manual is a rule *somewhere* in the stack, and the layers do not have the same
strength. The distinction matters because a policy is a thing you can argue with a flag, a capability
limit is not, and we have never measured the bottom layer at all.

| constraint | layer | status |
|---|---|---|
| traced frames are guarded; a break splits a frame into graphs | **dynamo** | **MEASURED** — {numref}`sec-what-torch-compile-actually-produces-frames-graphs-breaks`'s table, and `TORCH_LOGS=graph_code` prints each graph as it is produced |
| each op still compiles to its own one-node recipe in eager mode | **bridge** | **source read** — `graph::compile()` always calls `synGraphCompile` (`backend/synapse_helpers/graph.cpp:646`), and `eager_mode_` only chooses `synGraphCreateEager` over `synGraphCreate` (`:140-146`) and otherwise touches the recipe name (`:643`) and bookkeeping (`:685`). **MEASURED**: 768 TPC kernel events for one eager `y.copy_(x)` ({numref}`sec-recipe-boundaries-are-placement-not-op-identity`) |
| the default is **static** compilation: a new shape is a new recipe | **bridge** | **MEASURED** at the recipe level — {numref}`sec-what-torch-compile-actually-produces-frames-graphs-breaks`'s table, notes §7 |
| "`dynamic=True` is turned into static compilation" | **bridge** | **ASSUMED (vendor)** — the standard account, not something we instrumented ({numref}`sec-there-are-no-dynamic-shapes`) |
| the bridge **has** a dynamic path — this is a *default*, not a capability limit | **bridge** | **source read** — `get_dynamic_config_value()` reads dynamo's `assume_static_by_default` (`passes.py:543-556`, the read at `:554`) and the DS/SIF path is gated on `optim_output_sif_ds` (`passes.py:2260,2282`); `force_static_compile` short-circuits both (`:523,2278`). We have never seen it produce a dynamic recipe on the default path |
| a recipe **can** be declared size-parametric, and is exact | **Synapse** | **MEASURED** — `DATA_TENSOR_DYNAMIC` with a `[min,max]` bound: exact M, N **and K** down to 1, rejects outside the bound with `synStatus 35` (notes §9.1) |
| a **static** recipe silently ignores the launch size | **Synapse** | **MEASURED** — the control: compiled for M=512, launched at M=64, returned `synSuccess` and wrote 262,144 elements (229,376 sentinel violations) (notes §9.1) |
| the recipe is genuinely re-parameterised, not masked | **Synapse** | **MEASURED** — `m_mappedSizePatch` 263,264 B (87 % of the image) for the dynamic recipe against 208 B (0.07 %) static (notes §9.1) |
| the HPU itself | — | **UNKNOWN** — nothing we have run is below Synapse |

**Read the row, not the headline.** "There are no dynamic shapes" is a **bridge** statement — tagged
ASSUMED as a mechanism and MEASURED as a recipe count. It is the right operating rule, because the
bridge will not hand you a dynamic recipe on any path we have seen, so every new shape is a new program.
It is the **wrong** conclusion about the device. The bridge defaults to static compilation; it is not
incapable of anything else, and the measurements above show the layer beneath it is size-parametric. Do
not infer a hardware limit from a layer above it — and do not let this section replace the fixed-shape
discipline until the throughput question below is answered.

**What keeps this from being a recommendation.** Exactness is not a schedule. Nothing measured above
says the MME is **re-tiled** for a smaller shape rather than **re-parameterised at the tiling chosen for
the compiled maximum** — a 64×64×64 GEMM run at a 512×512×512 tiling would be exact and slow. So
"dynamic shapes" may be true for correctness and still be "one big bucket" for throughput. That is
UNKNOWN #10, and it is the question that decides usability: measure per-size efficiency of a dynamic
recipe against static-per-shape before recommending it.

**Two practical traps, both measured** (notes §9.3–{numref}`sec-the-host-side-entry-points-the-guid-and-how-synapse-resolves`):

- **A user-section intermediate breaks the dynamic path.** Put the MME output that feeds the TPC node
  into an **application section** — persistent or not — and the recipe fails at the *exact* compiled
  shape with `Failed to perform DSD SIF patching` / status 35. Each node alone patches fine; the trigger
  is specifically the MME→TPC edge into a user section. **Keep intermediate tensors compiler-owned.**
- **`ENABLE_WIDE_BUCKET` is a footgun.** It removes the lower-bound *check* without making the recipe
  correct: at N=1 it wrote 138 elements and returned success. **Declare `min=1` instead. Never relax the
  bound.**

**Why you cannot reach the dynamic path from a caller at all:** it is a **kernel-library
declaration**, not an option. `GetKernelGuids` must set `supportsDynamicShapes = 1`
**and** a non-zero `nameHash.hashValue` (the SIF id), and `GetShapeInference` must actually resize the
output — all three mandatory. The upstream `add1` kernel has none of them, so "make add1
shape-parametric" means **editing the kernel library**.

---

(sec-how-to-see-it-yourself)=
## How to see it yourself

Five instruments, cheapest first. None needs a profiler.

| want | do this | what you get |
|---|---|---|
| **recipe count** | run with a **cold** recipe cache, then count the `.recipe` files in it (exact command in {numref}`sec-examples-2`) | the number {numref}`sec-what-torch-compile-actually-produces-frames-graphs-breaks`'s table is built from |
| **subgraph count** | bridge log line `Number of subgraphs created: N` (`cluster_compiler.py:158`) | recipes per compilation, without touching disk |
| **program windows** | `LOG_LEVEL_ALL=6 LOG_LEVEL_SYN_PROG_DWNLD=0` with `HABANA_LOGS=<dir>`, then grep that directory for `ArcHbmMemMgr` / `HbmGlblMemMgr` (exact command in {numref}`sec-examples-2`) | the {numref}`sec-the-fixed-reservation-before-your-first-tensor` block, printed once at device acquire |
| **the graph itself** | `DUMP_POST_GRAPHS=1` and read the dump ({numref}`sec-the-instrument-dumppostgraphs`) | per-node `engine`, recipe membership, modelled cost |
| **which library did I load?** | grep `/proc/self/maps` from inside the process; `dpkg -V habanalabs-graph`; `nm -D --defined-only` on `libSynapse.so` for a symbol | whether the runtime is the packaged one, and whether a mechanism still exists by name |

**The trap that costs the most time: `hl_logger` levels are inverted.** `TRACE=0 DEBUG=1 INFO=2 WARN=3
ERROR=4 CRITICAL=5 OFF=6` (**source read**, 1.16
`swtools_sdk/hl_logger/include/hl_logger/hllog_core.hpp:27-33`). `LOG_LEVEL_ALL=5` is **near-silence**,
not maximum verbosity; `LOG_LEVEL_ALL=0` is loudest. This cost three wasted runs on this project, and it
is the single most likely reason a "the log prints nothing" investigation goes nowhere.

---

## What to carry forward

1. **Three counts, three units.** Graphs (dynamo frames, split by breaks) ≥ recipes (maximal
   `hpu_cluster` runs) ≥ submissions (one launch per recipe per execution). A `torch.compile` boundary
   is not a recipe boundary.
2. **One decorated function is not one program.** Case C: two graphs, two recipes, from one function
   with one host read in it.
3. **Ops do not multiply recipes; boundaries do.** Three clusterable ops are one recipe; one eager node
   between them is three.
4. **A compiled recipe holds no HBM.** `synGraphCompile` allocates host pages mapped into the device;
   `synRecipeDestroy` frees host memory only; an unlaunched recipe costs zero device memory.
5. **Every launch downloads the program again**, into a rotating chunk of a fixed per-stream window —
   the vendor's own "assuming no caching … to avoid the pdma". Past one chunk the launch throws; it
   does not spill.
6. **Budget `97376 MiB − 481 MiB − workspace − weights`, then stop subtracting per-recipe terms.** 24
   recipes compiled and launched moved free HBM by **0.0 MiB**; host RSS moved ~4.6 MiB per recipe.
   Three totals are in circulation (98304 driver / 97376 Synapse / 96895.2 torch) and the 768 MiB idle
   baseline is a *usage*, not a fourth one.
7. **The graph count costs host memory and disk, not device memory.** If HBM grows with the graph
   count, look at sections, the workspace's max-sizing, or retained tensors — not at recipes.
8. **`RECIPE_CACHE_SIZE` is a Gaudi1 key.** On Gaudi 2 there is no device recipe cache; there is a
   rotating ring, and the cache that evicts is the bridge's **host** LRU (eviction ⇒ recompile).
9. **Only compiled is a target.** Eager is a reference point (**81×** off, {numref}`sec-the-gate-must-run-the-region-the-engine-runs`)
   and compiles one one-node recipe per op; lazy is legacy, not deprecated; eager *placement* is
   neither.
10. **`hl_logger` levels are inverted.** `LOG_LEVEL_ALL=0` is loudest, `=5` is near-silence.
11. **The disk cache's key cannot see your build.** The filename's middle field is the constant
    `_a16fb581eee_`: `libs_env_hash()` hashes every file to zero and never matches an environment name,
    so a kernel rebuild or a flag change does not miss the cache. Keep one cache directory per
    *(build, configuration)* pair, or use `delete_on_init=true`.
12. **An `int` can be data or structure.** As a 0-d tensor it is a graph *input* — one recipe across
    values and across processes. As a Python int it is two recipes in a process (one per value if you
    force `dynamic=False`), and one per **cold process** — which is the unbounded case. A structural int
    (`x[:n]`) cannot be escaped at all.

---

(sec-examples-2)=
## Examples

The chapter adds no files, so these are inline and runnable. They are the smallest commands that
reproduce {numref}`sec-what-torch-compile-actually-produces-frames-graphs-breaks`, {numref}`sec-what-every-submission-costs`, {numref}`sec-the-memory-budget` and {numref}`sec-why-a-new-shape-or-a-new-int-is-a-new-program-and-where-that`.

**Count recipes for a set of tiny cases** (cold cache each time — {numref}`sec-what-torch-compile-actually-produces-frames-graphs-breaks`'s table):

```bash
export PT_HPU_RECIPE_CACHE_CONFIG="$PWD/rc-cache",false,1024,false
for case in a b c d; do
  rm -rf "$PWD/rc-cache"    # cold, so the count is unambiguous
  python case_${case}.py    # one decorated function per case
  echo "$case: $(ls "$PWD"/rc-cache/*.recipe 2>/dev/null | wc -l) recipes"
done
```

**See the program windows** ({numref}`sec-the-fixed-reservation-before-your-first-tensor`):

```bash
HABANA_LOGS="$PWD/habana-logs" \
LOG_LEVEL_ALL=6 LOG_LEVEL_SYN_PROG_DWNLD=0 LOG_LEVEL_SYN_DEVICE=0 \
  python your_probe.py
grep -h 'ArcHbmMemMgr\|HbmGlblMemMgr' "$PWD"/habana-logs/* | sed 's/.*\] //'
```

**Watch a graph count fail to cost device memory** ({numref}`sec-what-does-grow-measured`):

```python
import torch, torch_hpu
MiB = 2 ** 20                      # mem_get_info returns BYTES
f = torch.compile(lambda t: t + 1, backend="hpu_backend")
free0, total0 = torch.hpu.mem_get_info()
handles = [f(torch.arange(1024, dtype=torch.float32, device="hpu")) for _ in range(24)]
free1, total1 = torch.hpu.mem_get_info()
print(f"free {free0 / MiB:.1f} -> {free1 / MiB:.1f} MiB, total {total0 / MiB:.1f} -> {total1 / MiB:.1f} MiB")
```

Read the **total**, not the free: `synDeviceGetMemoryInfo()` reports `free = 0` on this build, and the
window is carved out of the total ({numref}`sec-the-one-knob-and-why-it-is-not-linear`).

**Count the recipes an `int` costs** ({numref}`sec-why-a-new-shape-or-a-new-int-is-a-new-program-and-where-that`). Save as `ints.py`; the cache directory is the last
argument and must persist between runs for the cross-process arm:

```python
# python ints.py tensor 1,2,3,4,5 ./rc    -> 1 recipe
# python ints.py int    1,2,3     ./rc    -> 2 recipes   (3 with dynamic=False)
import glob, os, sys, time
mode, values, cache = sys.argv[1], [int(v) for v in sys.argv[2].split(",")], sys.argv[3]
os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = f"{cache},false,1024,false"   # false: keep across runs
import torch, torch_hpu

def n_recipes():
    return len(glob.glob(os.path.join(cache, "*.recipe")))

# Compile ONCE. Compiling inside the loop resets dynamo's cache and measures nothing.
f = torch.compile(lambda x, k: x + k, backend="hpu_backend", fullgraph=True, dynamic=None)
t = torch.arange(1024, dtype=torch.float32, device="hpu")
for n in values:
    arg = torch.tensor(n, dtype=torch.int64, device="hpu") if mode == "tensor" else n
    t0 = time.perf_counter()
    f(t, arg)
    torch.hpu.synchronize()
    print(f"{mode} n={n} {(time.perf_counter() - t0) * 1e3:7.1f} ms  recipes={n_recipes()}")
```

Three arms settle {numref}`sec-why-a-new-shape-or-a-new-int-is-a-new-program-and-where-that`: run `tensor 1,2,3,4,5` (one recipe), then `tensor 42` **in a new process**
against the same directory (**zero** new recipes), then `int 1,2,3` (two recipes — or three if you
change `dynamic=None` to `dynamic=False`). For the structural case, replace the body with
`lambda x, n: x[:n] * 2` and pass Python ints; the recipe count grows with the value set.

**Dump the graph and read placement** ({numref}`sec-how-to-see-it-yourself`, and {numref}`sec-the-instrument-dumppostgraphs` for the reader):

```bash
DUMP_POST_GRAPHS=1 python your_probe.py
ls .graph_dumps/ | head            # a dot-directory: a non-recursive ls of the parent hides it
```

**See the integer graph, not just the count** ({numref}`sec-a-python-int-costs-two-recipes-on-the-default-path-or-one-pe`): `TORCH_LOGS=graph_code` prints the two graphs —
the first with `add = l_x_ + 1`, the second with `L_k_: "Sym(s16)"`.
