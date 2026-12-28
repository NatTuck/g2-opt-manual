# Synapse

**Kind: reference.** Synapse: what `@torch.compile` actually produces, the AOT-Autograd-plus-
partitioner backend, what a recipe is and where it lives, what every submission costs, the memory
budget, the four caches, where each constraint lives, and the objects a region is made of.

**Evidence:** {doc}`evidence/05-synapse` carries the measurements, provenance tables, source
reads and the register of what this chapter does not establish.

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
> with **one `synLaunch`**.
>
> **One lever that does *not* exist.** `synNodeSetUserProgrammability` **does** set a node's execution
> rank, and the GC honours it by emitting `blocking_nodes` — but it is **coupled to a dependency**.
> Applied to *independent* work it serialises the pair. **You cannot reorder independent work in this
> API without creating an edge to it** — so "reorder without changing the dependency structure" is
> not expressible, and any experiment that needs it must say so. (`synNodeDependencySet` is accepted
> and **inert** in this configuration — an exported symbol returning `synSuccess` is not evidence the
> GC honours it.)

> **Two counts that are easy to confuse, and only one of them is the submission count.**
> `LaunchRecipe` counts **recipe launches**, not device submissions. An `eager`-placed node runs
> *outside* every recipe and emits **no** `LaunchRecipe` — so a body consisting only of one eager
> node reports `LaunchRecipe/step = 0` while the op runs every step. When you need the submission
> count, read `Launch`/`enqueueWithExternalEventsExt`, not `LaunchRecipe`.

**Measurements:** the hand-built C-API graph, the `synNodeSetUserProgrammability` serialisation
result, and the `LaunchRecipe`-versus-kernel-event counts —
{numref}`Evidence %s <ev-submission-constructor>`.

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

**Measurements:** the arms were verified against the live FX graph, with the profiler trace and the
graph inspected independently — {numref}`Evidence %s <ev-recipe-boundary-arms>`.

| construct | placement of the inserted node | splits the run? | why |
|---|---|---|---|
| 2 / 4 / 8 / 16 / 32 **native** adds in one body | `hpu_cluster` | **no** | growing a body with clusterable ops does not split |
| custom `kchain::alu` mid-body | **eager** | **yes** | fails `shared_layer_validation` — *but read the correction below: that validator is only **reached** at all because the op is not in the `custom_op` namespace* |
| two custom ops, separated | eager ×2 | **yes — twice** | two splits |
| two custom ops, **adjacent** | eager ×2 | **yes — once** | one eager *run* adds one split |
| custom op at the very **start or end** | eager | **no** | the eager node lies outside every clusterable run |
| custom op **alone** | eager | **no — there is no clusterable run at all** | nothing to split |
| `torch._dynamo.graph_break()` | — | **yes** | two *regions*, one run each |
| `x.cpu().to('hpu')` (**native** D2H+H2D) | **eager** (`aten._to_copy` ×2) | **yes** | non-HPU input ⇒ eager |
| `int(x.sum().item())` (**native** host read) | — | **yes** | dynamo graph break ⇒ two regions |
| Python-int guard (extra int argument) | unchanged | **no** | guards are not nodes |
| `x * 3`, `x.clone()` (native) | `hpu_cluster` | **no** | a D2D copy **is** clusterable |
| `torch.hpu.mark_step()` | — | **does not compile** | lazy-mode-only API; raises inside a traced region |

**Measurements:** the per-construct recipe counts behind that table —
{numref}`Evidence %s <ev-recipe-boundary-arms>`.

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

Both ops have `default_fallback=False` and both are absent from the hpu fallback list, so for an
`aten` op the discriminator is the **shared-layer op-support table** — not the fallback list, and
not the custom namespace. For an op in the `custom_op` namespace the validator is not consulted at
all: the correction below is the rule.

> ### ⚠ CORRECTION 2026-10-12 — that discriminator is true for `aten` ops and **FALSE** for `custom_op`-namespace custom ops
>
> A node in the `custom_op` namespace is clustered **despite** `shared_layer_validation = False`.
> The validator is never consulted for it, because the backend **short-circuits on the namespace
> first** (`shared_layer.py:273`):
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
> | node | namespace | `check_for_default_op_support` | `shared_layer_validation` | **placement** |
> |---|---|---:|---:|---|
> | `custom_op.fp4_dequant.default` | **`custom_op`** | **True** ("Graph support for user's CustomOp") | **False** | **`hpu_cluster`** |
> | `kchain.alu.default` | `kchain` | False | False | **`eager`** |
> | `aten.add.Tensor` | `aten` | False | **True** | `hpu_cluster` |
>
> **So read the split precisely:**
>
> * **for an `aten` op** the original claim holds — `shared_layer_validation` decides
>   (`aten.add` → True → clustered);
> * **for an op in the `custom_op` namespace** it is false — placement is `hpu_cluster`
>   **regardless of what the validator would say**;
> * **a custom op in any other namespace is `eager`** — `kchain::alu` is eager because its namespace
>   is not `custom_op`; nothing about its kernel makes it eager.
>
> **The real rule is the namespace short-circuit.**
>
> **Measurements:** the three-node placement table, read per node by a registered `PRE_PARTITIONER`
> pass in one process holding both custom extensions —
> {numref}`Evidence %s <ev-placement-namespace>`.

> ### The engineering recipe — how to get a hand-written `tpc-clang` kernel co-scheduled
>
> This is actionable and it is not obvious, so it is written as a procedure. To make a new
> `tpc-clang` kernel **co-schedule with MME/DMA in ONE submission**:
>
> 1. **Register it in the EXISTING `custom_op` library — do not create a new namespace.** Add its
>    `m.def` / `m.impl` lines to the existing `TORCH_LIBRARY(custom_op, …)` block and to the
>    `TORCH_LIBRARY_IMPL(custom_op, HPU/Meta, …)` blocks (in this project,
>    `src/custom_ops/fp4_dequant/hpu_custom_fp4_dequant.cpp`), rather than shipping a new extension
>    under a new namespace.
>    * **A defensive new namespace is exactly what costs you the overlap.** It is the natural thing
>      to do — it is what `kchain` did, and the reason recorded in its own header is mechanical:
>      `TORCH_LIBRARY` may be called only once per process per namespace, so a second extension
>      cannot re-declare `custom_op`, and loading two would be a hard `c10::Error`. **The namespace
>      short-circuit above is a better justification for the one-library design than that reason
>      was:** one extension, one `custom_op` namespace, **all** of its ops clusterable — whereas a
>      separate namespace buys isolation and **pays for it with the overlap**.
> 2. **Keep the body a DAG with no dataflow edge to the MME/DMA branch.** A **cross-engine** edge
>    lowers to a monitor on the producer engine, and it drops every **TPC-involving** pairwise
>    intersection to nothing; the `MME∥DMAk` pair is the one that survives, and that is what the
>    residual `CROSS` becomes. *(A **same-engine** TPC→TPC elementwise edge is the opposite case —
>    the compiler fuses the two nodes into one kernel; see
>    {numref}`sec-the-four-condition-overlap-law`.)*
> 3. **Duration-match** the branches to within ~2× (condition 4).
> 4. **Verify; do not assume.** Register a `PRE_PARTITIONER` pass and print
>    `node.meta["placement"]` — `hpu_cluster` means it is in the recipe. **Do not infer from the op's
>    name or its namespace**
>    ({numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 3): read the
>    placement. This is the check that produced the table above; without it, the superseded claim in
>    this section would still be standing.
> 5. **Confirm at the trace level** that `Launch`/step == 1 and the ops share one `recipeHandle` —
>    and read the `Launch` count, not the handle count
>    ({numref}`sec-the-objects-and-the-one-word-that-matters`).
>
> **Measurements and provenance:** the pairwise-intersection numbers, the per-node placement read,
> and the source note — {numref}`Evidence %s <ev-engineering-recipe>`.

### The trap: `LaunchRecipe` is not a submission count

Restating {numref}`sec-the-objects-and-the-one-word-that-matters` because it is load-bearing here. An `eager`-placed node runs **outside** the recipe
and emits **no** `LaunchRecipe`, so a body whose only node is eager reports a recipe count of zero
while the op executes every step. **A "recipes/step" figure must always be read as *recipe
launches*.** Likewise a `recipeHandle` **count** is not a recipe count. Use the launch count; treat
the handle count as diagnostic only.

**Measurements:** the one-custom-op arm's `LaunchRecipe = 0` against its kernel-event count, and the
per-step recipe count's stability against the handle count's run-to-run variation —
{numref}`Evidence %s <ev-engineering-recipe>`.

### What this means for a large model

The engine's per-region recipe multiplicity follows from this rule: a region that launches N recipes
per execution contains N clusterable runs. That reading is not verified here — it needs one engine
run with the placement pass registered —
{numref}`Evidence %s <ev-placement-large-model>`.

### Open questions

Two things this section does not establish — the exact content of the shared-layer op-support table,
and whether the eager-run-vs-split accounting holds beyond the arms above —
{numref}`Evidence %s <ev-placement-unknown>`.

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
`engine` field** — `"TPC"` / `"MME"` / `"DMA"` / `None`.

**Measurements:** the field census, read off a real decode dump —
{numref}`Evidence %s <ev-dump-fields>`.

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
| `num_of_ROIs` | all nodes | how many **passes** the node's index space is cut into — one `tpc_working_engines` entry per ROI. It is the **wave counter**: greater than 1 for stock kernels (stock `relu_fwd_bf16` = 3; an archived `relu_fwd_f32` on 128 MB = 8), 1 for our custom nodes even at 128 MB. **The ROIs execute serially.** |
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
   `rename failed after 3 retries … errno: 2`. With four worker processes compiling concurrently
   this is not a risk, it is a certainty.
2. **`**`-globbing silently skips the hidden `.graph_dumps/` directory.** Use `os.walk` / `find`, or
   glob `*/.graph_dumps/*.post.json` explicitly.
3. **`dma_expected_duration` is a modelled lower bound, not a measurement.** It is a per-node
   execution estimate at an assumed peak plus a small constant, with **no queue wait and no
   contention** — i.e. the *optimistic* side. Two consequences: (a) never treat it as a time; (b) when
   you divide a measured window by it, you are computing *"measured ÷ optimistic estimate"*, which is
   why a ratio near 1.15 validates and a ratio of 5.5 does not. **Its sign is not global** — on a
   multi-ROI node of the model's own decode graph the same field can read *high* against the trace's
   summed descriptor durations
   ({numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`). The two readings are
   not the same quantity: a node's *window* versus a *sum of descriptor durations over a multi-ROI
   node*. Say which you mean.
4. **`origin_nodes` is not a naming instrument, and its ids may not resolve.** An id in `origin_nodes`
   need not be in the post graph's own node-id set, so the field cannot name the tensor it came from,
   even though it is present and non-empty (which is why "absent/empty" tests do not fire on it
   either). **The instrument that does name the tensor is `input_tensors` / `output_tensors` resolved
   through the graph's own `tensors` table**, which carries `dtype`, `max_shape`, `strides`,
   `alias_of`, `offset`, `allocation` and `persistent`
   *({numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`).*

**Measurements:** the four incidents — the `synStatus 26` race, the hidden-directory glob, the
optimism percentages, and the unresolvable `origin_nodes` id —
{numref}`Evidence %s <ev-dump-traps>`.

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

**Tier: reasoned, not run.** The mechanism is the one the dump rule already rests on — a warm hit
loads a prebuilt recipe blob and builds nothing — and the direction of the error follows from it by
reasoning, so the rule is sound. What has **not** been done is the A/B: no arm here measures one
change against a cold and a warm cache. **So do not attach a size to the inflation from this
manual** — its magnitude is a property of the workload's compile time against its budget, and it is
not a number we have taken.

**Provenance:** {numref}`Evidence %s <ev-dump-traps>`.

### A note on the MME cost model

*({numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at` has both cost models in full, including the TPC side. What matters for this
chapter is only the error signs.)*

The MME cost model is accurate: the engine library carries its own clock constant, matching the SoC
clock `hl-smi` reports, and its FLOP/cycle constant is derived from geometry rather than read as an
immediate out of the disassembly.

**Measurements and source reads:** the clock constant, its `hl-smi` agreement and the absent
`262144`/`131072` immediates — {numref}`Evidence %s <ev-dump-limits>`.

**The two models have different error signs.** The MME model is accurate; the DMA model is optimistic.
**Neither may be used as a neutral reference without saying which one you are quoting.**

### What the dump does **not** give you

* **No timings.** It is a static artifact. Pair it with a trace when you need time.
* **No submission count.** Use `Launch`/`enqueueWithExternalEventsExt` for that.
* **No per-rank uniqueness by default.** With TP > 1 the workers share one dump directory unless you
  rewrite `DUMP_POST_GRAPHS` per rank *before any compile happens*; a shared directory reproduces the
  `synStatus 26` race above.
* **No byte field on a node or in the `tensors` table — and therefore no byte count for anything a node
  moves.** A dump node carries `engine`, `guid`, `type`, `exec_order_idx`, `blocking_nodes`,
  `input_tensors`/`output_tensors`, `params` and the MME/DMA cost fields; the graph's `tensors` table
  carries `dtype`, `dtype_bit_size`, `max_shape`, `strides`, `offset`, `allocation` and the rest.
  **Nothing in either is a byte count.** So **every byte figure for *data movement* derived from a dump
  is a shape × call-count model, not a counter** — a dump-based byte total can never be *"measured bytes
  moved"*. *(The profiler trace is no better — it too carries no byte field, except on the HCCL
  collectives; {numref}`sec-the-traffic-amplification-ratio-rank-spans-by-removable-byte`.)*
* **No live-memory count — and a sum over dump entries double-counts.** A tensor's `offset` in the dump
  is `user_mem_section_index × 2^40` **plus** its within-section `user_mem_offset`, not a live byte
  address; and one buffer appears once in every per-op dump that touches it — so **a sum over dump
  entries is not a live-memory count**. **Count by distinct storage** (a section that is not an input's
  own section), **never by dump entry**; a shape-derived total is not a measured "bytes copied"
  either. *(The general form — two views of the same quantity are not two instruments — is
  {numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 9.)*
* **Not every graph — and a warm recipe cache gives an EMPTY dump.** Recipes deserialised from the
  recipe cache are never re-dumped, so a dump directory can under-represent what actually executed.
  `DUMP_POST_GRAPHS` is written by the graph compiler, and a Synapse **recipe-cache hit loads a
  compiled blob and builds no graph** — so a warm cache yields an **empty dump directory and a false
  negative**, not an error. **Point `LAD_RECIPE_CACHE_ROOT` at a fresh empty directory whenever a dump
  is the instrument.**

**Measurements:** the per-rank `synStatus 26` race, the byte-field census, the whole-buffer census
that double-counted, and the cold-cache dump run — {numref}`Evidence %s <ev-dump-limits>`.

---

(sec-what-decides-placement)=
## What decides placement

(sec-graph-structure-not-execution-mode)=
### Graph structure, not execution mode

The determinant is **whether a tensor has a producer chain inside the graph**. A tensor that arrives
as a bare graph input, with no producer, stays in DRAM even though the slicer is running — because a
slicer with nothing to slice has nothing to place.

**And "has a producer" is not enough — only a *real compute node* qualifies. Pure views are treated
as trivial and are never sliced.** A `nn.Parameter` **is** placeable, but only behind a genuine
compute node: `reshape`, or `split` plus `cat` (views), leaves the weight in DRAM, while an
elementwise `* 1.0` places it.

**Measurements:** the two-run comparison — weights passed as function arguments versus weights
created inside the compiled region — the `[SRAM_SOL_GEN]` line it prints, and the
view-versus-elementwise producer table — {numref}`Evidence %s <ev-sram-graph-structure>`.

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
| a single `bmm` | bundles it and **places the tile** — it gets slices, buffers and an epoch |
| **6 per-expert GEMMs plus a `cat`** | picks the `5120x1` *activation* as master operand (`numberOfUsesA: 2`, `numberOfUsesB: 1`) and **gives up**: `Cannot slice master operand 15 on dim 2 - too small` → `No slicing dims were found` → `Allocate 0 Tensors in Sram, epoch size: 0` |

**The second graph still runs — just from HBM, silently, with no error.** So **"placement is proven"
must be re-gated on the exact graph every time**, and a span that looks equivalent to one that was
placed can lose placement entirely.

**⇒ For a real port that makes this an audit, not a footnote:** if the MoE path expands a batch GEMM
into per-expert GEMMs plus a `cat`, it will **not** get SRAM placement even though the same shapes do
when built as a single `bmm`. **Check the construction, not the shape.**

**Measurements:** the two constructions and their slicer output —
{numref}`Evidence %s <ev-sram-graph-structure>`.

(sec-using-sram-directly-the-two-routes-that-work)=
### Using SRAM directly: the two routes that work

Placement is the compiler's decision ({numref}`sec-graph-structure-not-execution-mode`, {numref}`sec-graph-tensors-the-mechanism-that-matters-and-no-route-to-it`). But SRAM is not sealed off: there are **two
verified routes** by which you can put bytes there yourself and read them back. **Neither of them
places a tensor** — they populate and observe, while the compiler decides what lives where. Keep that
distinction, because it is the one that gets lost.

#### (a) Host DMA to a raw address

The aperture is in the same "driver device map" address space that `synDeviceMalloc` hands out, so
`synMemCopyAsync` reaches it at a raw address — and it round-trips byte-exactly at several in-window
offsets, each reading back its own distinct pattern, so it is the real aperture and not one shadow
page.

> **This retracts an earlier conclusion, and the retraction is the useful part.** A previous probe got
> `synMappingNotFound (34)` and concluded *"SRAM is not DMA-addressable."* **Code 34 is returned when
> the *host* side of the copy is ordinary heap rather than `synHostMalloc` memory** — it says nothing
> about the device address. The old test passed a Python ctypes array. **A return code is a statement
> about the call, not about the address.**

**Measurements:** the round-trip, the five offsets, the pre-existing-content check and the retracted
probe — {numref}`Evidence %s <ev-sram-direct-routes>`.

**The host staging buffer must come from `synHostMalloc`.** That is the whole of the trap.

#### (b) A TPC via an aux tensor

`AuxTensor.sramAlloc` is documented as *"This flag instruct GC to allocate the aux tensor in SRAM
memory"* and is a **dead field** — one declaration, no readers anywhere, and three GUIDs differing
only in `(sramAlloc, noInit)` produced an **identical** recipe address. **Do not use it.**

What actually decides aux placement is whether the buffer has data, and its size:

```
pData == nullptr  AND  write-space < GCFG_SCRATCHPAD_SRAM_MAX_SIZE (10 MiB by default)   => SRAM
```

`noInit` controls **initialisation**, not placement.

**In a graph with a *single* aux tensor, the DRAM arm's workspace has a computable size: `2 × the
buffer + 256 B`** — the gate to read, in place of guessing.

**Scope that before you use it as a gate, because it does not survive to a multi-node graph.** With N
independent aux allocations in one graph the workspace is a **single pool**, not N × the per-tensor
figure. So use the arithmetic for one aux, and for N aux use the **qualitative** form: **256 B means
nothing was materialised; anything substantially larger means a DRAM copy was.** A remembered figure
from someone else's run is not a gate either way.

**Measurements:** the `bufferSize` sweep with its workspace column, the two independent witnesses to
`2 × the buffer + 256 B`, and the 16-allocation pool case —
{numref}`Evidence %s <ev-sram-direct-routes>`.

So at the **default** the usable ceiling is **~10 MiB per aux tensor** — *per tensor, not per node* —
against a 48 MiB aperture shared with every TPC and every concurrent kernel.

**The gate is the knob, not the pool, and it is worth being precise about which binds.**
`GCFG_SCRATCHPAD_SRAM_MAX_SIZE` *is* that ~10 MiB, so raising it moves the gate: a 32 MB aux lands in
SRAM once the knob allows it. What binds next is the **48 MiB aperture** itself, and it binds
**silently** — an aux larger than the aperture falls back to the DRAM workspace **in the arm you
believe is the SRAM arm**, with the workspace size as the only evidence. **Read the workspace size,
not the intent.**

**And it works end to end:** the aux tensor lands inside the aperture, the kernel writes through its
descriptor, and the host DMAs those exact bytes back from that address — host → SRAM → compute
engine, all three legs. Two nodes in one graph, each with its own small SRAM aux, get distinct
addresses with no collision.

**Measurements:** the raised-knob arm, the silent fallback, the end-to-end round trip and the
two-node address delta — {numref}`Evidence %s <ev-sram-direct-routes>`.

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

The mechanism is `Tensor::setTensorInSram()`: it sets the tensor's memory section ID to
`getSramMemoryID()` and `memory.location = TENSOR_IN_SRAM`, and `SramTensorsEpochAllocator` then
allocates every tensor carrying that ID into the SRAM heap.

**And that ID is the problem.** `getSramMemoryID()` returns `getMaxMemorySectionID()` — the **maximum**
section ID, a sentinel encoded into the tensor's virtual address. `synSectionCreate` only hands out
ordinary low-numbered IDs, so **no user can produce it**. That is precisely the missing request, and
there is no supported way around it.

**Source reads:** {numref}`Evidence %s <ev-sram-graph-tensors>`.

**⇒ What is left for you is influence, not control:** shape your graph so the compiler's own passes
place the tensor ({numref}`sec-graph-structure-not-execution-mode`), and **verify** ({numref}`sec-how-to-observe-it`). Do not write code that tries to place a tensor.

(sec-over-subscription-aborts-it-does-not-spill)=
### Over-subscription aborts; it does not spill

`SramTensorsEpochAllocator::allocateTensorInDram` is `HB_ASSERT(0)`. A graph that asks for more
SRAM-resident tensors than the aperture holds does **not** quietly fall back to DRAM — **it aborts the
process.** Any change that exposes SRAM placement must enforce the capacity itself.

**Source reads:** {numref}`Evidence %s <ev-sram-graph-tensors>`.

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
  and would scale with batch — and that variant is currently unrunnable in the harness, {numref}`Evidence %s <sec-what-this-chapter-does-not-establish-4>`.)*

**Measurements and source read:** the checkpoint safetensors headers plus the op's own output formula,
and the stale in-code fastpath guard — {numref}`Evidence %s <ev-fp8-dequant-tile>`.

> **What this does *not* give you is a time.** Summed write+read for 2.20 GB at 873 / 1,889 GB/s is
> ~3.7 ms, and that figure is **summed work** — the recoverable amount is the un-overlapped part of
> the union, and it has to be measured ({numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 1). **Capacity is what this section answers; cost is
> {numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`'s, and it is open.**

---

(sec-the-chain-in-one-page)=
## The chain in one page

One `@torch.compile` call walks this chain. Each stage produces something with a different lifetime,
and only one of them is device memory.

| # | stage | produces | counted as | provenance |
|---|---|---|---|---|
| 1 | **dynamo** traces the Python frame | one FX graph per frame; a graph break splits a frame | **graphs** | {numref}`sec-what-torch-compile-actually-produces-frames-graphs-breaks` |
| 2 | **`hpu_backend`** hands the graph to AOT Autograd | a joint fwd/bwd graph, then a partitioned forward | — | `backends.py:52-79` |
| 3 | **bridge FX passes** | a graph whose every node carries `meta["placement"]` | — | `passes.py:1596` |
| 4 | **partitioner** groups `hpu_cluster` nodes | one fused submodule per maximal contiguous run | **recipes** | `partitioner.py:27-38`, `cluster_compiler.py:132` |
| 5 | **`get_callable_recipe`** compiles each submodule | one Synapse recipe (host-side program) | **recipes** | `recipe_compiler.py:361-372` |
| 6 | **each execution** | one `synLaunch` that re-downloads the program | **submissions** | {numref}`sec-what-every-submission-costs` |

**Source reads:** the file:line provenance behind every row —
{numref}`Evidence %s <ev-chain-stages>`.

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
host pages and *mapped* into the device address space, not allocated in HBM
(`src/runtime/common/recipe/recipe_allocator.cpp:15-30`,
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
   HBM**.
2. **`synRecipeDestroy` frees host memory only** (`recipe_handle_impl.cpp:18-24`: it frees the
   `RecipeAllocator` and deletes the handle). There is no device free on that path because there is no
   device allocation to free.
3. **The workspace is not per-recipe.** `synLaunch` takes `pWorkspace` from the caller
   (`include/synapse_api.h:612-617`), and the bridge keeps **one device-wide** workspace buffer sized
   by the largest recipe. So the workspace is a *max*, not a sum.
4. **The attribution tools exist, and they are the ones to use.** `synRecipeGetAttribute` reports
   `WORKSPACE_SIZE`, `DEVICE_MEMORY_SIZE`, `HOST_MEM_SIZE`, `CONST_SECTIONS_SIZE` and
   `PERSISTENT_TENSORS_SIZE` per recipe; `synRecipeSectionGetProp` reports a **const** section's size
   and its *host* pointer, and nothing about device addresses. Do not guess a per-recipe device cost —
   query it. ({numref}`sec-the-memory-budget` uses the same call set to build the budget.)

**Measurements and source reads:** the compiled-and-launched recipe device-memory measurement, the
allocator source, the `synRecipeDestroy` path and the attribute-call set —
{numref}`Evidence %s <ev-recipe-residency>`.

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
`scalEnqueue` (`src/runtime/scal/common/recipe_launcher/recipe_launcher.cpp`; that file is one of the
80 the patched tree modifies, so no clean line number can be quoted for it).

**This is the graph path's cost.** A direct-SCAL plan is pre-uploaded and only patched
(`mme_diff` / `flush_patches_fence63` — {doc}`evidence/04-scal` §PDMA and HCL), so its per-launch cost is a few patched
bytes, not a program download. The two paths are different regimes; do not read this paragraph as a
hardware limit.

**The destination is a rotating ring, not a cache.** `ArcHbmMemMgr` and `HbmGlblMemMgr` derive from
`NBuffAllocator`, which splits a fixed window into `NUM_BUFF` chunks and hands out the next one,
returning *"an offset and the long-sync-object to wait for"*; `prepareForDownload` then waits on that
long-SO — *wait until this slot is free on the device*. The 1.16 source has `NUM_BUFF = 16`
(`src/runtime/scal/common/recipe_launcher/nbuff_allocator.hpp:28`) and chunk size `size / NUM_BUFF`
(`hbm_global_mem_mgr.cpp:39-43`); on 1.24.2 the measured count is **64** ({numref}`sec-the-memory-budget`).

The vendor states the design and its limitation in the header itself (`arc_hbm_mem_mgr.hpp:9,14`,
repeated at `hbm_global_mem_mgr.hpp:8,13` — both headers are unmodified in the patched tree, so these
are clean 1.16 lines):

> This class is used to allocate memory of the Arc-HBM for running a recipe. It is currently
> implemented in a very simple way, **assuming no caching**. It splits the given memory into chunks
> (downloadedRecipes) and each time assigns a new chunk. … **In the future, we can consider adding
> caching here to avoid the pdma**

So the one-line summary for the manual:

> **A graph costs one program download per launch, not one HBM allocation per compile.**

**What that download costs in time.** The *first* call is size-independent, and the steady-state call
is sub-millisecond. The per-launch cost is therefore dominated by the fixed path (ring walk, long-SO
wait, enqueue), not by program bytes, until the program gets large. That is why graph breaks hurt
beyond the CPU side: two one-node graphs pay two downloads, two ring waits and two enqueues where one
two-node graph pays one.

**When the ring is full, the launch does not spill — it throws.** A single recipe's program must fit
in one chunk; past the window the launch fails outright.

**Measurements:** the first-call and steady-state timings, and the full-ring failure —
{numref}`Evidence %s <ev-submission-cost>`.

---

(sec-the-memory-budget)=
## The memory budget

This is the section to read before sizing a KV cache, and its headline is a negative result.

(sec-the-fixed-reservation-before-your-first-tensor)=
### The fixed reservation, before your first tensor

**Three "total HBM" figures are in circulation and they are three views of one card** — quote the one
you measured, with its instrument:

| view | figure | instrument |
|---|---|---|
| **driver** | **98304 MiB = 96.00 GiB** | `hl-smi -Q memory.total -f csv,nounits,noheader` |
| **Synapse** — **the budget base** | **97376 MiB = 95.09 GiB** | `synDeviceGetMemoryInfo(dev, &free, &total)`, take `total` |
| **torch** | **96895.2 MiB = 94.62 GiB** | `torch.hpu.mem_get_info()[1]` — **bytes**, divide by 2²⁰ |
| **driver `memory.used` at idle** | **768 MiB** | `hl-smi -Q memory.used …`, no process holding the card |

The driver's total is larger than Synapse's (firmware and driver reservation, which Synapse never sees
and you can never allocate). Synapse's is larger than torch's (the program windows, carved out at
device acquire). The `memory.used` figure at idle is a *usage* figure, not a fourth total — it is the
idle baseline this manual already publishes ({numref}`sec-memory`) — and it is **not** something to
subtract on top of the reservation.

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
`LOG_LEVEL_SYN_PROG_DWNLD=0`:

```
ArcHbmMemMgr: buffer addrCore given/actual 52000000/52000000
               addrDev given/actual 1001600152000000/1001600152000000
               size given/actual 7f80000/7f80000   chunkSize 1f8000
HbmGlblMemMgr: buffer addr given/actual 100160015a000000/100160015a000000
               size given/actual c000000/c000000   chunkSize 300000
```

`0x7F80000` = 127.5 MiB with a `0x1F8000` (≈1.97 MiB) chunk; `0xC000000` = 192 MiB with a 3 MiB chunk.

**The 64-chunk count holds for the global window only, and it is not read out of a 1.24.2 source
drop.** One method at three settings of one key gives the same chunk count every time, so the *global*
window has 64 chunks and the 1.16 source's `NUM_BUFF = 16` was raised. The **arc** window does not
divide evenly, so a sliver of it is never handed out. The 1.16 source has two terms that could explain
the shortfall — `round_down(chunkSize, ALIGN)` with `ALIGN = 128` (`arc_hbm_mem_mgr.cpp:44-48`,
`arc_hbm_mem_mgr.hpp:36`), and `m_size = size - (m_addr - addr)` (`hbm_global_mem_mgr.cpp:24-27`), the
size after the base address is rounded up — but which one applies in 1.24.2 is open (the log prints
the *given* size in both fields). The budget uses the 127.5 MiB **window**, not the chunk, so nothing
below depends on it.

**Measurements and source reads:** the three-setting sweep, the 1.5 MiB shortfall arithmetic, and the
two candidate 1.16 terms — {numref}`Evidence %s <ev-memory-budget>`.

**The practical rule:**

> Budget = **97376 MiB − 481 MiB** − workspace − weights.
> **Do not subtract a per-recipe term.** If HBM is filling up as the graph count grows, the recipes are
> not what is filling it — look at persistent/const sections, the workspace being sized by the largest
> recipe, or tensors retained by the host-side cache.

**This rule is about the *graph* path.** A direct-SCAL plan is the different regime: its device-side
code lives in a fixed `hbm_shared` code pool (85 MiB cap, with eviction hysteresis), so on that path
a plan count *does* fill a device pool ({doc}`evidence/04-scal`, UNKNOWN row 11). The rule above stands for Synapse recipes.

(sec-what-does-grow-measured)=
### What *does* grow, measured

24 distinct recipes, each compiled **and launched**, move free device memory by nothing and grow host
RSS by a few MiB each.

**Measurements:** the device / host-RSS / disk table over 0 and 24 recipes —
{numref}`Evidence %s <ev-what-grows>`.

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
  recipe costs tens of milliseconds in dynamo plus tens in the bridge and Synapse, and each launch
  still pays a program download.

**Measurements:** the per-recipe host growth and the first-execution cost, and what a million of them
implies — {numref}`Evidence %s <ev-what-grows>`.

(sec-the-one-knob-and-why-it-is-not-linear)=
### The one knob, and why it is not linear

`HBM_GLOBAL_MEM_SIZE_MEGAS` scales the global window — but it is **private** and **per-stream**. Read
it as three separate lessons:

1. **Private keys need `ENABLE_EXPERIMENTAL_FLAGS=true`**, and the API cannot set them at all —
   `synConfigurationSet` passes `enableExperimental=false`. Environment only, before start.
2. **The reservation is 3 × the key**, because it is per compute stream and there are three
   (`MaxNumOfComputeStreams = 3`, 1.16 `scal_dev.hpp:58`; the pools are allocated
   `Size × MaxNumOfComputeStreams`, `device_scal.cpp:242-247`).
3. **A size knob here is not linear.** Past a certain size the larger allocation crosses a 4 GB
   address boundary and triggers the allocator's *"not aligned, moving to next 4GB alignment"*
   workaround (`device_scal.cpp:266-290`), which throws away the difference. Budget by differencing
   the **total**, not by arithmetic on the key.

**Measurements:** the four env settings, their logged windows, the device-total deltas, and the
source reads behind lessons 2 and 3 — {numref}`Evidence %s <ev-hbm-window-knob>`.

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

There **is** a genuine device-HBM recipe cache in the tree — on the **Gaudi1 / qman** path:
`GCFG_RECIPE_CACHE_SIZE` (default **500 MiB**) and `GCFG_RECIPE_CACHE_BLOCK_SIZE` (**128 KiB**) size
one device buffer, wrapped in a `RecipeCacheManager` with per-recipe refcounts and an LRU
invalidation policy (`recipe_cache_manager.cpp:40` calls it an *"on-device cache that stores recently
used static part of recipes on pre allocated memory"*). **Device HBM, not disk.**

The SCAL/Gaudi2 path (`DeviceScal`) references it **nowhere** — a grep over
`synapse/src/runtime/scal` for `RecipeCacheManager|RECIPE_CACHE` is empty — and setting
`ENABLE_EXPERIMENTAL_FLAGS=true RECIPE_CACHE_SIZE=262144` on a Gaudi2 box produces **no** cache log
line and changes neither program window.

**Source read and measurement:** {numref}`Evidence %s <ev-device-recipe-cache>`.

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
therefore returns **0 for every file, whatever its size or contents** — the `mmap` and the per-byte
loop are wasted work.

**The env half.** `check_env_fo_hashing()` (`cache_version.cpp:141-172`) decides with `env_var.find(v)`
(`:170`) whether an environment entry is on its list. The needles are **space-padded to a column** so
they line up in the source — `"ENABLE_RAGGED_SOFTMAX_OPT             "` (`:150`) — and the haystack is a
`"NAME=VALUE"` string taken from `environ` (`:208-215`). `"NAME=VALUE"` contains no run of spaces, so
**no needle ever matches**: no environment variable has ever been hashed.

So `libs_env_hash()` (`cache_version.cpp:174-222`) is `at::hash_combine` applied N times to 0. It varies
with the *number* of files it was asked to hash and with nothing else. (That number is 2 or 3 — the
habana device path, the Synapse library, and one `GC_KERNEL_PATH` entry. The multi-path branch at
`:184-198` splits on `:`, but a colon-list `GC_KERNEL_PATH` is **rejected at device init** — `FATAL
ERROR … Path is not a regular file`, exit 134 — so that branch is unreachable in practice.)

**Three arms produce one filename.** One graph (`x * 2.0 + 1.0`, `fullgraph=True`, `dynamic=False`), a
**fresh cache directory per arm**, `PT_HPU_RECIPE_CACHE_CONFIG=<dir>,true,1024,false` — `true` is
`delete_on_init`, which is harmless *here* because each arm starts empty anyway (it is not harmless
for a cross-run test; {numref}`sec-two-more-traps-in-the-same-configuration-string`).

**Measurements:** the three arms — a stock kernel library, the same library with one byte appended, and
a name on the hashed list set in the environment — and the identical filename all three produced —
{numref}`Evidence %s <ev-disk-cache-key>`.

**The consequence is the opposite of the obvious one.** The cache cannot see a kernel edit or a
configuration change, so:

1. **Editing a TPC kernel and rebuilding will be served the stale recipe wherever the cache hits** —
   and it does hit ({numref}`sec-there-is-an-escape-hatch-and-it-is-a-0-d-tensor`). The name is
   unchanged, the file is there, the graph is the same graph. When you iterate on a kernel, **clear
   the cache directory** — or set the config's second field, `delete_on_init`, to `true` — as part of
   the rebuild.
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

**The key is constant, the cache hits, and a rebuilt kernel being served the old bytes is inferred
rather than observed** — {numref}`Evidence %s <ev-disk-cache-key>`.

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
   all). With `true`, **every process wipes the directory at init**, so `.recipe` counts are destroyed
   as evidence and cross-process reuse cannot be measured at all. Per-arm counts taken with `true` are
   fine for *within-process* counting and invalid for anything cross-process. The fourth field, NFS,
   makes the second and third be ignored entirely.
2. **The recipe filename does not determine the bytes.** The same graph compiled into two fresh cache
   directories produces the same filename at the same size and **different md5s**. The name keys graph
   **structure**, not content. Sharing a directory was measured safe for the integer case — the 0-d
   operand is an input *slot* bound at launch
   ({numref}`sec-there-is-an-escape-hatch-and-it-is-a-0-d-tensor`) — but "same filename" is not "same
   recipe", and {numref}`sec-the-disk-cache-s-key-cannot-see-your-build`'s whole hazard is that the
   name is the only thing the cache checks.

**Measurements:** the two md5s behind one filename, and the runs the `delete_on_init=true` instrument
rewrote — {numref}`Evidence %s <ev-cache-config-traps>`.

---

(sec-where-each-constraint-lives)=
## Where each constraint lives

Every rule in this manual is a rule *somewhere* in the stack, and the layers do not have the same
strength. The distinction matters because a policy is a thing you can argue with a flag, a capability
limit is not, and we have never measured the bottom layer at all.

| constraint | layer | what establishes it |
|---|---|---|
| traced frames are guarded; a break splits a frame into graphs | **dynamo** | {numref}`sec-what-torch-compile-actually-produces-frames-graphs-breaks`'s table, and `TORCH_LOGS=graph_code` prints each graph as it is produced |
| each op still compiles to its own one-node recipe in eager mode | **bridge** | `graph::compile()` always calls `synGraphCompile` (`backend/synapse_helpers/graph.cpp:646`), and `eager_mode_` only chooses `synGraphCreateEager` over `synGraphCreate` (`:140-146`) and otherwise touches the recipe name (`:643`) and bookkeeping (`:685`) |
| the default is **static** compilation: a new shape is a new recipe | **bridge** | the recipe-level counts in {numref}`sec-what-torch-compile-actually-produces-frames-graphs-breaks`'s table |
| "`dynamic=True` is turned into static compilation" | **bridge** | the vendor's standard account, not something instrumented here ({numref}`sec-there-are-no-dynamic-shapes`) |
| the bridge **has** a dynamic path — this is a *default*, not a capability limit | **bridge** | `get_dynamic_config_value()` reads dynamo's `assume_static_by_default` (`passes.py:543-556`, the read at `:554`) and the DS/SIF path is gated on `optim_output_sif_ds` (`passes.py:2260,2282`); `force_static_compile` short-circuits both (`:523,2278`). We have never seen it produce a dynamic recipe on the default path |
| a recipe **can** be declared size-parametric, and is exact | **Synapse** | `DATA_TENSOR_DYNAMIC` with a `[min,max]` bound: exact M, N **and K** down to 1, rejects outside the bound with `synStatus 35` |
| a **static** recipe silently ignores the launch size | **Synapse** | compiled for one M and launched at a smaller one, it returns `synSuccess` and writes at the compiled size |
| the recipe is genuinely re-parameterised, not masked | **Synapse** | most of the image is patched for a dynamic recipe against almost nothing for a static one |
| the HPU itself | — | nothing we have run is below Synapse |

**Measurements and source reads:** the numbers, the per-row provenance, and what would establish the
bottom row — {numref}`Evidence %s <ev-constraint-layers>`.

**Read the row, not the headline.** "There are no dynamic shapes" is a **bridge** statement — an
account of the default rather than a count of recipes. It is the right operating rule, because the
bridge will not hand you a dynamic recipe on any path we have seen, so every new shape is a new
program. It is the **wrong** conclusion about the device. The bridge defaults to static compilation;
it is not incapable of anything else, and the rows above show the layer beneath it is size-parametric.
Do not infer a hardware limit from a layer above it — and do not let this section replace the
fixed-shape discipline until the throughput question below is answered.

**What keeps this from being a recommendation.** Exactness is not a schedule. Nothing measured above
says the MME is **re-tiled** for a smaller shape rather than **re-parameterised at the tiling chosen
for the compiled maximum** — a 64×64×64 GEMM run at a 512×512×512 tiling would be exact and slow. So
"dynamic shapes" may be true for correctness and still be "one big bucket" for throughput. That is the
question that decides usability: measure per-size efficiency of a dynamic recipe against
static-per-shape before recommending it. It is listed with the other open questions in
{doc}`evidence/05-synapse`.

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
ERROR=4 CRITICAL=5 OFF=6` (`swtools_sdk/hl_logger/include/hl_logger/hllog_core.hpp:27-33`).
`LOG_LEVEL_ALL=5` is **near-silence**, not maximum verbosity; `LOG_LEVEL_ALL=0` is loudest. This cost
three wasted runs on this project, and it is the single most likely reason a "the log prints nothing"
investigation goes nowhere.

**Source read:** {numref}`Evidence %s <ev-log-levels>`.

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
