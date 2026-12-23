# Evidence — Synapse

This is the evidence file for {doc}`05-synapse`. It carries the measurements, provenance tables,
source reads, experiment narratives, and the UNKNOWN / dead-end registers that the main chapter
cites. Every number in the main chapter has a pointer here.

---

(ev-submission-constructor)=
## The submission constructor, and the lever that does not exist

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

(ev-recipe-boundary-arms)=
## Recipe boundaries: the 24 arms, measured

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

The table above is the construct -> placement -> recipes/step table of {numref}`sec-recipe-boundaries-are-placement-not-op-identity`; its `why` column stays in the main chapter.

---

(ev-placement-namespace)=
## Placement: the namespace short-circuit, measured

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

---

(ev-engineering-recipe)=
## The engineering recipe: provenance and measurements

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

Restating {numref}`sec-the-objects-and-the-one-word-that-matters` because it is load-bearing here. An `eager`-placed node runs **outside** the recipe
and emits **no** `LaunchRecipe`. In the one-custom-op-alone arm the recipe count is **0** while the
op executes every step. **A "recipes/step" figure must always be read as *recipe launches*.**
Likewise a `recipeHandle` **count** is not a recipe count — handles in a one-recipe arm ranged from
1 to 13 across runs as the recipe cache re-missed — while the **per-step recipe count was stable
20/20 identical**. **MEASURED.** Use the launch count; treat the handle count as diagnostic only.

---

(ev-placement-large-model)=
## Placement at model scale: an open inference

### What this means for a large model

**INFERRED, clearly labelled.** The engine's per-region recipe multiplicity is *this* rule. In one
archived trace a region launches **5 recipes per execution** while another launches 1; by this rule
frame 23's region graph must contain **5 clusterable runs** (i.e. 4 eager-placed nodes). **Not
verified** — it needs one engine run with the placement pass registered, which turns "1/2/5 recipes
per region" from a trace count into a structural fact. *(The recipe dump in this manual's source
project, `Archive/by-date/2026-10-11/recipe_boundary/`, is the harness that does this for any
`torch.compile` region.)*

---

(ev-placement-unknown)=
## Placement: what is not established

### What is **UNKNOWN**

* **The exact content of the shared-layer op-support table.** We measured *that* a node's placement
  is decided by `shared_layer_validation`, and we measured the outcome per construct; we did not
  enumerate the table. **UNKNOWN.** What would settle it: read the table out of the backend, or run
  the placement pass over a candidate op set.
* **Whether the eager-run-vs-split accounting holds for more than two eager nodes in a row**, and
  for an eager node adjacent to a region boundary. **UNKNOWN** (tested only for the cases in the
  table).

---

(ev-dump-fields)=
## The dump's fields, measured

Set `DUMP_POST_GRAPHS=<dir>` and the GC writes **one JSON per compiled graph** into
`<dir>/.graph_dumps/`. Each file is
`{graphs:[{name, id, recipe_debug_id, device, nodes, tensors}]}`, and **every node carries a literal
`engine` field** — `"TPC"` / `"MME"` / `"DMA"` / `None`. **MEASURED.**

---

(ev-dump-traps)=
## The dump's traps, measured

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

**Tier: INFERRED.** The mechanism is the one the dump rule already rests on — a warm hit loads a
prebuilt recipe blob and builds nothing — and the direction of the error follows from it by reasoning,
so the rule is sound. What we have **not** done is run the A/B ourselves: we hold no arm that measures
one change against a cold and a warm cache. **So do not attach a size to the inflation from this
manual** — its magnitude is a property of the workload's compile time against its budget, and it is not
a number we have taken.

---

(ev-dump-limits)=
## The dump's cost models and what it cannot give you

The MME cost model is **accurate to 0.5 %**: the engine library carries its own clock constant
(**1650 MHz**, hardcoded, matching the SoC clock `hl-smi` reports) and
`262144 FLOP/cycle × 1.65 GHz = 432.5 TFLOP/s` against a measured **430.0–432.7**. **MEASURED** for
the clock and the agreement; the `262144` constant itself is **INFERRED** (it is not present as an
immediate in the disassembly; it is derived from geometry). *(Artifact for both:
`Archive/by-date/2026-10-11/synapse_cpp/GC_COST_MODEL_CLOCK.md` — §8 for the clock and its
`hl-smi` agreement, §9 for the absent `262144`/`131072` immediates.)*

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

(ev-sram-graph-structure)=
## SRAM placement is graph structure, measured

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

| construction | what the slicer does |
|---|---|
| a single `bmm` | bundles it and **places the tile** — 6 slices, 2 buffers, epoch 13,117,440 (26.3 % of `maxRange`) |
| **6 per-expert GEMMs plus a `cat`** | picks the `5120x1` *activation* as master operand (`numberOfUsesA: 2`, `numberOfUsesB: 1`) and **gives up**: `Cannot slice master operand 15 on dim 2 - too small` → `No slicing dims were found` → `Allocate 0 Tensors in Sram, epoch size: 0` |

**⇒ For a real port that makes this an audit, not a footnote:** if the MoE path expands a batch GEMM
into per-expert GEMMs plus a `cat`, it will **not** get SRAM placement even though the same shapes do
when built as a single `bmm`. **Check the construction, not the shape.** **MEASURED**

---

(ev-sram-direct-routes)=
## SRAM: the two direct routes, measured

The aperture is in the same "driver device map" address space that `synDeviceMalloc` hands out, so
`synMemCopyAsync` reaches it at a raw address. **MEASURED:** with every host buffer from
`synHostMalloc`, it round-trips **byte-exactly** into `SRAM_BASE + 1 MiB`, and at **five** separate
in-window offsets (1 / 2 / 4 / 8 / 16 MiB), **each reading back its own distinct pattern** — so it is
the real aperture, not one shadow page. Pre-existing content at `SRAM+1 MiB` was non-zero and
structured (`0x40000e38, 0x40000dbc`); it was overwritten and **restored exact**.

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

The aux-placement table is in {numref}`sec-using-sram-directly-the-two-routes-that-work`.

---

(ev-sram-graph-tensors)=
## Graph tensors and over-subscription: source reads

`Tensor::setTensorInSram()` sets the tensor's memory section ID to `getSramMemoryID()` and
`memory.location = TENSOR_IN_SRAM`; `SramTensorsEpochAllocator` then allocates every tensor carrying
that ID into the SRAM heap. **source read**

**And that ID is the problem.** `getSramMemoryID()` returns `getMaxMemorySectionID()` — the **maximum**
section ID, a sentinel encoded into the tensor's virtual address. `synSectionCreate` only hands out
ordinary low-numbered IDs, so **no user can produce it**. That is precisely the missing request, and
there is no supported way around it. **source read**

`SramTensorsEpochAllocator::allocateTensorInDram` is `HB_ASSERT(0)`. A graph that asks for more
SRAM-resident tensors than the aperture holds does **not** quietly fall back to DRAM — **it aborts the
process.** Any change that exposes SRAM placement must enforce the capacity itself. **source read**

---

(ev-fp8-dequant-tile)=
## The fp8 dequant tile: the sizes and their provenance

| | gate+up | down | per layer |
|---|---|---|---|
| fp8 tile | **37.50 MB** | **18.75 MB** | **56.25 MB** |

- **Per decode step** (40 MoE layers): **2.20 GB** materialised.
- **Against the ~47.25 MB budget** ({numref}`sec-the-budget-is-the-device-s-size-minus-a-graph-dependent-rese`): gate+up (37.50 MB) **fits**, and down (18.75 MB)
  **fits**. Both together do not, but they are sequential anyway — so **each tile is individually

**MEASURED / source read** — checkpoint safetensors headers plus the op's own output formula. *(The
in-code fastpath guard still tests `(384, 18, 163840)` / `(384, 40, 36864)`, which matches neither
checkpoint. It is a stale guard, not a size oracle.)*

The size table is above; the two premise corrections are in {numref}`sec-what-there-is-to-place-the-fp8-dequant-tile`.

---

(ev-recipe-residency)=
## A recipe is a host-side program: source reads and measurements

A compiled recipe is a **host-side program**. Everything the device will later walk is allocated as
host pages and *mapped* into the device address space, not allocated in HBM (**source read**, 1.16
`src/runtime/common/recipe/recipe_allocator.cpp:15-30` and
`src/runtime/common/memory_utils/memory_allocator_utils.cpp:12-40`):

1. **`synGraphCompile` allocates no device memory.** A compiled, never-launched recipe holds **zero
   HBM**. (**MEASURED**: 8 distinct recipes, each compiled *and launched*, moved free HBM by
   **0.0 MiB** — [notes §2b](../notes/recipe-residency-and-memory-budget.md).)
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

---

(ev-submission-cost)=
## What every submission costs, measured

**Every launch downloads the program again.** `RecipeLauncher::launch()` calls `prepareForDownload()`
then `downloadToDev()` unconditionally — there is no "already resident" branch — and `downloadToDev`
runs `memcpyToMapped` → patch → **`pdmaDownload`** (mapped host → HBM, by CpDma commands) → fence wait →
`scalEnqueue` (**source read**, 1.16 `src/runtime/scal/common/recipe_launcher/recipe_launcher.cpp`,
quoted in [notes §1](../notes/recipe-residency-and-memory-budget.md); that file is one of the 80 the patched
tree modifies, so no clean line number can be quoted for it).

The vendor states the design and its limitation in the header itself (**source read**, 1.16
`arc_hbm_mem_mgr.hpp:9,14`, repeated at `hbm_global_mem_mgr.hpp:8,13` — both headers are unmodified in
the patched tree, so these are clean 1.16 lines):

**What that download costs in time.** The *first* call is size-independent — **103.6 ms at 1 K and at
1 M elements** — and the steady-state call is **~0.5–0.7 ms** (**MEASURED**,
[notes §5](../notes/recipe-residency-and-memory-budget.md)). The per-launch cost is therefore dominated by
the fixed path (ring walk, long-SO wait, enqueue), not by program bytes, until the program gets large.
That is why graph breaks hurt beyond the CPU side: two one-node graphs pay two downloads, two ring
waits and two enqueues where one two-node graph pays one.

**When the ring is full, the launch does not spill — it throws.** A single recipe's program must fit
in one chunk; past the window the launch fails outright (**MEASURED**, notes §2).

---

(ev-memory-budget)=
## The memory budget: the three views, the windows and the chunk count

**All MEASURED** on 1.24.2 / Gaudi2, one card ([notes §2b](../notes/recipe-residency-and-memory-budget.md);
the driver and idle rows re-confirmed for this chapter with `hl-smi` on 2026-11-13). **Three "total HBM"
figures are in circulation and they are three views of one card** — quote the one you measured, with its
instrument:

The driver's total is **928 MiB** larger than Synapse's (firmware and driver reservation, which Synapse
never sees and you can never allocate). Synapse's is **481 MiB** larger than torch's (the program
windows, carved out at device acquire). The **768 MiB** is a *usage* figure, not a fourth total — it is
the idle baseline this manual already publishes ({numref}`sec-memory`, `01-hardware.md:164`: *"an idle
baseline of ~768 MiB"*; the **MEASURED** tag is on the evidence line, `evidence/01-hardware.md:133`) — and it is **not** something to subtract on top of the 481 MiB.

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

The three-total table and the reservation table are in {numref}`sec-the-fixed-reservation-before-your-first-tensor`.

---

(ev-what-grows)=
## What grows with the recipe count, measured

24 distinct recipes, each compiled **and launched** (**MEASURED**,
[notes §2c](../notes/recipe-residency-and-memory-budget.md)):

| resource | 0 recipes | 24 recipes | growth | where the bound comes from |
|---|---|---|---|---|
| device memory (free) | 96889.7 MiB | 96889.7 MiB | **+0.0 MiB** | the 64-chunk ring; constant per stream |
| host RSS | 2104.6 MiB | 2215.2 MiB | **+110.6 MiB** (~4.6 MiB/recipe) | one `recipe_t` + its mmap'd program buffers **per live recipe** |
| disk (`.recipe` files) | 0 | 0.4 MiB / 9 files | grows with distinct recipes | `PT_HPU_RECIPE_CACHE_CONFIG`'s `max_dir_size_mb` (default 1024) |

- **A "recipe count" HBM problem is almost certainly a host-memory problem wearing HBM clothes.** When
  the bridge's LRU evicts under host pressure ({numref}`sec-the-four-caches-and-which-one-people-confuse`), the evicted recipes *recompile* on their next
  launch — which presents as a rising `compileGraph` count and a slower steady state, easily misread as
  device pressure. {numref}`sec-the-specialization-count-is-a-first-class-metric` lists exactly this signature ("count rises and keeps rising
  in the steady state → cache-limit thrash").
- **Executing a million recipes is compile-bound, not memory-bound.** First execution of a distinct
  recipe measured **~50 ms dynamo + ~52 ms bridge/Synapse ≈ 100 ms**; a million of them is **~28 hours**
  of compilation, and each launch still pays a program download. (**MEASURED**, notes §2c.)

The resource table is in {numref}`sec-what-does-grow-measured`.

---

(ev-hbm-window-knob)=
## The HBM window knob, measured

`HBM_GLOBAL_MEM_SIZE_MEGAS` scales the global window — but it is **private** and **per-stream**
(**MEASURED**, notes §2):

| env | logged global window | device total reported | delta vs default |
|---|---|---|---|
| (unset, default 64) | `0xC000000` = 192 MiB | 96895.2 MiB | — |
| `HBM_GLOBAL_MEM_SIZE_MEGAS=32` alone | 192 MiB — **silently ignored** | 96895.2 MiB | 0 |
| `ENABLE_EXPERIMENTAL_FLAGS=true …=256` | `0x30000000` = 768 MiB | 96319.2 MiB | **−576 MiB** = the window delta, exactly |
| `ENABLE_EXPERIMENTAL_FLAGS=true …=1024` | `0xC0000000` = 3072 MiB | 91359.2 MiB | **−5536 MiB** ≠ window delta (2880) |

1. **Private keys need `ENABLE_EXPERIMENTAL_FLAGS=true`**, and the API cannot set them at all —
   `synConfigurationSet` passes `enableExperimental=false`. Environment only, before start.
2. **The reservation is 3 × the key**, because it is per compute stream and there are three
   (`MaxNumOfComputeStreams = 3`, *source read*, 1.16 `scal_dev.hpp:58`; the pools are allocated
   `Size × MaxNumOfComputeStreams`, `device_scal.cpp:242-247`).
3. **A size knob here is not linear.** At 1024 the device lost 5536 MiB rather than 2880: the larger
   allocation crossed a 4 GB address boundary and triggered the allocator's *"not aligned, moving to
   next 4GB alignment"* workaround (**source read**, 1.16 `device_scal.cpp:266-290`), which throws away
   the difference. Budget by differencing the **total**, not by arithmetic on the key.

**Two instrument traps.** `synDeviceGetMemoryInfo()` on this build returns **`free = 0`** (status
`synSuccess`, total correct). Use `torch.hpu.mem_get_info()`. And that call returns **bytes, not MiB** —
`101601996800` is 96895.2 MiB — so reading it as MiB is a **2²⁰×** error. (Re-measured for this chapter:
`free = 101596229504 B`, `total = 101601996800 B` = 96895.21 MiB.) The reported `total` *falls* as you
raise the window — Synapse carves it out of the pool — so measure by differencing `total`.

The env-vs-window table is in {numref}`sec-the-one-knob-and-why-it-is-not-linear`.

---

(ev-device-recipe-cache)=
## The device recipe cache: source read and measurement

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

---

(ev-disk-cache-key)=
## The disk cache's key: source reads and measurements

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

**Three claims, three tags — and the third is the one to run.**

- **The key is constant — MEASURED.** The three arms above, and `_a16fb581eee_` in every filename this
  project has produced.
- **The cache hits — MEASURED.** With `delete_on_init=false`, a second process at an unseen integer
  value created **0 new recipes** and took an 83.7 ms disk hit ({numref}`sec-there-is-an-escape-hatch-and-it-is-a-0-d-tensor`);
  [`recipe-launch-notes.md`](../notes/recipe-launch-notes.md) §4 records the same on a same-config reboot.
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

The three-arm filename table is in {numref}`sec-the-disk-cache-s-key-cannot-see-your-build`.

---

(ev-cache-config-traps)=
## The cache configuration string: two traps, measured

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

(ev-constraint-layers)=
## Where each constraint lives: what establishes each row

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

The constraint -> layer table is in {numref}`sec-where-each-constraint-lives`.

---

(ev-log-levels)=
## hl_logger levels are inverted: source read

**The trap that costs the most time: `hl_logger` levels are inverted.** `TRACE=0 DEBUG=1 INFO=2 WARN=3
ERROR=4 CRITICAL=5 OFF=6` (**source read**, 1.16
`swtools_sdk/hl_logger/include/hl_logger/hllog_core.hpp:27-33`). `LOG_LEVEL_ALL=5` is **near-silence**,
not maximum verbosity; `LOG_LEVEL_ALL=0` is loudest. This cost three wasted runs on this project, and it
is the single most likely reason a "the log prints nothing" investigation goes nowhere.

---

(ev-chain-stages)=
## The chain's stages: source reads

The file:line provenance behind {numref}`sec-the-chain-in-one-page`'s table.

| # | stage | source |
|---|---|---|
| 2 | `hpu_backend` hands the graph to AOT Autograd | `backends.py:52-79` (lines 62, 66-71, 78): `aot_autograd(..., partition_fn=hpu_partition)` |
| 3 | bridge FX passes write the placement | `passes.py:1592-1596` — the pass writes `meta["placement"]`; a mismatch raises |
| 4 | partitioner groups `hpu_cluster` nodes | `partitioner.py:27-38` (membership is `placement == "hpu_cluster"`; `HabanaPartitioner(CapabilityBasedPartitioner)`, `allows_single_node_partition=True`), `cluster_compiler.py:132,142-145,158` (one fused submodule, `subgraph_cnt`, "Number of subgraphs created") |
| 5 | `get_callable_recipe` compiles each submodule | `recipe_compiler.py:361-372` — its docstring: "…or just returns unchanged module to run it eagerly…" |


The tagged table these source reads come from, kept verbatim:

| # | stage | produces | counted as | evidence |
|---|---|---|---|---|
| 1 | **dynamo** traces the Python frame | one FX graph per frame; a graph break splits a frame | **graphs** | {numref}`sec-what-torch-compile-actually-produces-frames-graphs-breaks` (MEASURED) |
| 2 | **`hpu_backend`** hands the graph to AOT Autograd | a joint fwd/bwd graph, then a partitioned forward | — | `backends.py:52-79` (*source read*) |
| 3 | **bridge FX passes** | a graph whose every node carries `meta["placement"]` | — | `passes.py:1596` (*source read*) |
| 4 | **partitioner** groups `hpu_cluster` nodes | one fused submodule per maximal contiguous run | **recipes** | `partitioner.py:27-38`, `cluster_compiler.py:132` (*source read*) |
| 5 | **`get_callable_recipe`** compiles each submodule | one Synapse recipe (host-side program) | **recipes** | `recipe_compiler.py:361-372` (*source read*) |
| 6 | **each execution** | one `synLaunch` that re-downloads the program | **submissions** | {numref}`sec-what-every-submission-costs` (MEASURED + *source read*) |

---

(sec-what-this-chapter-leaves-unknown-3)=
## What this chapter leaves UNKNOWN

Stated rather than omitted, per the manual's convention. Each entry says what would settle it.

| # | UNKNOWN | status | what would settle it |
|---|---|---|---|
| 1 | **Whether `NUM_BUFF` is 64 in 1.24.2** | **INFERRED** — 64 is one method at three settings of `HBM_GLOBAL_MEM_SIZE_MEGAS` on the **global** window (192/3, 768/12, 3072/48 MiB all give 64); 1.16 is `16`; the constant itself was not read in a 1.24.2 source drop | a 1.24.2 source drop, or disassembly of `getChunkSize` |
| 2 | **What sizes the *arc* window (127.5 MiB), and where its 1.5 MiB goes** | **UNKNOWN** — unaffected by `HBM_GLOBAL_MEM_SIZE_MEGAS`; no key found that moves it; 64 × `0x1F8000` = 126 MiB against a 127.5 MiB window, and the 1.16 terms that could explain the shortfall (`round_down(chunkSize, ALIGN)`; `m_size = size - (m_addr - addr)`) are not distinguishable from the log, which prints the *given* size in both fields | a 1.24.2 source drop, or a log line that prints `m_size` |
| 3 | **Whether the per-stream and total split of the logged sizes is exactly `Size × 3`** | **INFERRED** from the source's `Size × MaxNumOfComputeStreams` and the measured 3× scaling of the global window; not measured with a single compute stream | one probe restricted to one compute stream |
| 4 | **`synUpdateMemoryConsumption` (new in 1.24.2)** | **UNKNOWN** — absent from the 1.16 source; could be the missing per-recipe attribution hook | a 1.24.2 header, or a probe that calls it and reads the device total |
| 5 | **Steady-state launch cost for a multi-MB program** | **UNKNOWN** — every measured program is small enough that the fixed path dominates (103.6 ms first call, ~0.5–0.7 ms steady state, size-independent at 1 K vs 1 M elements) | one probe with a program large enough for PDMA bytes to show |
| 6 | **Whether MME descriptors have their own device allocation** | **INFERRED** that they ride the ECB/dynamic-blob path into ARC HBM: the only program-data registrations in 1.16 are TPC kernels, the TPC printf buffer and H2D/static tensors | a 1.24.2 source read, or a launch of an MME-heavy graph with the device total sampled before and after |
| 7 | **Whether `DeviceGaudi::releaseRecipeMemory` is reached at all** | **UNKNOWN** — the 1.16 tree has its definition and no caller; either it is reached through an interface not in that tree, or the Gaudi1 path leaks per-recipe memory until device teardown | a 1.24.2 source read, or a compile/launch/destroy loop watching the device total |
| 8 | **Whether a rebuilt kernel is served the *old* bytes** ({numref}`sec-the-disk-cache-s-key-cannot-see-your-build`) | **INFERRED** — the key is provably constant and the cache provably hits ({numref}`sec-there-is-an-escape-hatch-and-it-is-a-0-d-tensor`), but nobody has rebuilt a kernel and inspected which recipe came back. The earlier "the cache does not hit" reading was an artifact of `delete_on_init=true`, which wipes the directory at every process start ({numref}`sec-two-more-traps-in-the-same-configuration-string`) | rebuild the kernel with `delete_on_init=false`, launch the same graph, and inspect which `.recipe` is used and whether its bytes match the pre-rebuild file |
| 9 | **The bucketing rule for a structural `int`** ({numref}`sec-structural-ints-cannot-be-escaped`) | **UNKNOWN** — `x[:n] * 2` gave 3 recipes for `n = 1,2,3` and 4 for `n = 1…7`, with `n = 4,5,6` reusing `n = 3`; growth is real and not one-per-value | a sweep over a wide contiguous value range, recording which recipe each value lands on |
| 10 | **Whether a dynamic recipe is re-tiled, or only re-parameterised at the compiled maximum** ({numref}`sec-where-each-constraint-lives`) | **UNKNOWN** — and it is the question that decides usability: a 64×64×64 GEMM run at a 512×512×512 tiling would be exact and slow | per-size efficiency of a dynamic recipe against static-per-shape |
| 11 | **Whether an *unbounded* dynamic maximum is possible** | **expected no** — the compiler must size descriptors, the index space, data chunks and the workspace for the largest shape (8448 B dynamic against 256 B static) | a source read of the descriptor sizing, or a probe that omits `max` |

---

## Provenance of every figure

Every number in this chapter, with its source. "notes §n" is
[`notes/recipe-residency-and-memory-budget.md`](../notes/recipe-residency-and-memory-budget.md), whose
numbering this table tracks; "notes *Provenance*" is that file's unnumbered preamble. `file:line` is a
source read of the bridge source tree at 1.24.2 — the version the running process loads; Python paths
are the installed `python_packages/habana_frameworks`, C++ paths are relative to the bridge source root
— or of the clean 1.16 Synapse extraction (base `6de1f66`), flagged as 1.16 where it matters. Rows
whose source is another chapter are cross-references, not restatements.

| figure | source |
|---|---|
| A–D table: graphs / breaks / ops / recipes — A 1/0/1/1, B 1/0/3/1, C 2/1/3/2, D 1/0/3/1 | MEASURED — notes §7 |
| recipe filename `<graph hash>_<libs_env_hash>_syn1.24.2.79e284b`; middle field the constant `_a16fb581eee_` | MEASURED — notes §8.1; the three arms below |
| `hash64_file_content()` returns 0 for every file (shadowed `hashRes`) | source read — `cache_version.cpp:107,123,126-127,138` |
| `check_env_fo_hashing()` never matches (space-padded needles vs `NAME=VALUE`) | source read — `cache_version.cpp:141-172,150,165,170,208-215` |
| `libs_env_hash()` is `hash_combine` over 0; colon-list branch unreachable (exit 134) | source read — `cache_version.cpp:174-222`, `:184-198` |
| filename is the cache key; `PT_RECIPE_CACHE_IGNORE_VERSION` drops the suffix | source read — `hpu_recipe_cache.cpp:294-308,317,299-301` |
| three arms (stock lib / one byte appended / `DISABLE_TENSORS_PINNING=true`) → one identical filename | MEASURED — notes §8.1 |
| same filename and size (26,270 B), different md5 (`1ca32f92…` vs `a76dd872…`) | MEASURED — `md5sum` over two fresh runs' `.recipe` files (2026-11-13) |
| 8 recipes compiled+launched → 0.0 MiB device change | MEASURED — notes §2b |
| 24 recipes: device 96889.7 → 96889.7 MiB; host RSS 2104.6 → 2215.2 MiB (+110.6); ~4.6 MiB/recipe | MEASURED — notes §2c |
| disk 0 → 0.4 MiB / 9 files | MEASURED — notes §2c |
| `PT_HPU_RECIPE_CACHE_CONFIG` fields `path, delete_on_init, max_size_MB, allow_NFS`; default `",false,1024,false"` — an empty path, so the disk cache is **off** until you name a directory | source read — `bridge_config.py:71-86` (the four fields); `scripts/env_flags.yaml:96-97` (the default; `1024` at `:114` is a doc-comment example, not the default) |
| card HBM 98304 MiB (driver) / 97376 MiB = 95.09 GiB (Synapse) / 96895.2 MiB = 94.62 GiB (torch) / 768 MiB used at idle | MEASURED — notes §2b, re-run for this chapter with `hl-smi` and `torch.hpu.mem_get_info()` on 2026-11-13 |
| `torch.hpu.mem_get_info()` returns **bytes** (101601996800 = 96895.2 MiB) | MEASURED — re-run for this chapter |
| idle baseline ~768 MiB | MEASURED — `01-hardware.md:164` |
| global window 192 MiB = 3 × 64; arc window 127.5 MiB (`0x7F80000`); ~161 MiB remainder; ~481 MiB total | MEASURED — notes §2b |
| chunk sizes `0x1F8000`, `0x300000`; **64** chunks, **global window only** | MEASURED + INFERRED — notes §2, §2a |
| 64 × `0x1F8000` = `0x7E00000` = 126 MiB against `0x7F80000`; 1.5 MiB never handed out | MEASURED arithmetic — notes §2a |
| `round_down(chunkSize, ALIGN = 128)`; `m_size = size - (m_addr - addr)` | source read, 1.16 — `arc_hbm_mem_mgr.cpp:44-48`, `arc_hbm_mem_mgr.hpp:36`, `hbm_global_mem_mgr.cpp:24-27` |
| `NUM_BUFF = 16` (1.16) | source read, 1.16 — `nbuff_allocator.hpp:28`; chunk `size / NUM_BUFF` at `hbm_global_mem_mgr.cpp:39-43` |
| `HBM_GLOBAL_MEM_SIZE_MEGAS` default 64 | source read, 1.16 — `habana_global_conf.cpp:594-598` |
| key ignored without `ENABLE_EXPERIMENTAL_FLAGS`; 256→768 MiB, total 96319.2 (−576); 1024→3072 MiB, total 91359.2 (−5536 ≠ 2880) | MEASURED — notes §2 |
| 4 GB-alignment workaround | source read, 1.16 — `device_scal.cpp:266-290` |
| `MaxNumOfComputeStreams = 3`; pools allocated `Size × 3` | source read, 1.16 — `scal_dev.hpp:58`, `device_scal.cpp:242-247` |
| `hbmSharedSize = 32 MiB` (1.16) | source read, 1.16 — `device_scal.hpp:126` |
| 103.6 ms first call (size-independent at 1 K and 1 M elements); ~0.5–0.7 ms steady state | MEASURED — notes §5 |
| ~50 ms dynamo + ~52 ms bridge ≈ 100 ms per new recipe; ~28 hours for a million | MEASURED — notes §2c |
| eager 29 ms vs compiled 0.356 ms = **81×** | MEASURED — {numref}`sec-the-gate-must-run-the-region-the-engine-runs` |
| one eager `y.copy_(x)` → 768 TPC kernel events, zero DMA events | MEASURED — {numref}`sec-recipe-boundaries-are-placement-not-op-identity` |
| eager mode still compiles each op: `synGraphCompile` is unconditional; `eager_mode_` only picks `synGraphCreateEager` and the recipe name | source read — `backend/synapse_helpers/graph.cpp:140-146,643,646,685` |
| `HABANA_PGM_LRU_MAX` 100 000 eager / 30 000 lazy | source read — notes §1 (bridge) |
| host threshold: gcfg default 0 disables the check; the bridge substitutes 90 at the first dynamic bucket | source read — `scripts/env_flags.yaml:428-430`, `misc_utils.cpp:32-34`, `hpu_recipe_cache.h:130` |
| eviction in 512 MiB chunks (`512LL * 1024 * 1024`) | source read — `hpu_habana_launch_op_pt.cpp:4211` |
| `RECIPE_CACHE_SIZE` 500 MiB / `RECIPE_CACHE_BLOCK_SIZE` 128 KiB; device HBM; Gaudi1 only | source read, 1.16 — `habana_global_conf.cpp:1121-1133`, `device_recipe_addresses_generator.cpp:139-160,219-260`, `recipe_cache_manager.cpp:40` |
| SCAL/Gaudi2 references the recipe cache nowhere; `RECIPE_CACHE_SIZE=262144` changes nothing | source read + MEASURED — notes §4 |
| `synGraphCompile` allocates no device memory; `madvise(MADV_DONTFORK)` rationale | source read, 1.16 — `recipe_allocator.cpp:15-30`, `memory_allocator_utils.cpp:12-40` |
| `synRecipeDestroy` frees host memory only | source read, 1.16 — `recipe_handle_impl.cpp:18-24` |
| workspace is a caller argument (`pWorkspace`) | source read, 1.16 — `include/synapse_api.h:612-617` |
| `synRecipeGetAttribute` attribute set; `synRecipeSectionGetProp` const-only, host pointer | source read, 1.16 — `device_agnostic_recipe_processor.cpp:252-338`, `syn_singleton_section.cpp:206-270` |
| vendor "assuming no caching … to avoid the pdma" | source read, 1.16 — `arc_hbm_mem_mgr.hpp`, `hbm_global_mem_mgr.hpp` |
| `hpu_backend` → `aot_autograd(..., partition_fn=hpu_partition)` | source read — `backends.py:52-79` (lines 62, 66-71, 78) |
| `hpu_compiler_inner` four phases in order | source read — `compilers.py:132-181` (168, 171, 174, 177) |
| `hpu_inference_compiler` passthrough / freezing branch | source read — `compilers.py:205-214` |
| `hpu_partition` → `default_partition`, fallback `min_cut_rematerialization_partition` | source read — `partition_fn.py:253-291` (282, 291) |
| cluster membership = `placement == "hpu_cluster"` | source read — `partitioner.py:27-29` |
| `HabanaPartitioner(CapabilityBasedPartitioner)`, `allows_single_node_partition=True` | source read — `partitioner.py:32-38` |
| placement written by the pass; mismatch raises | source read — `passes.py:1592-1596` |
| one fused submodule → `get_callable_recipe`; `subgraph_cnt`; "Number of subgraphs created" | source read — `cluster_compiler.py:132,142-145,158` |
| `get_callable_recipe` docstring: "…or just returns unchanged module to run it eagerly…" | source read — `recipe_compiler.py:361-372` |
| the bridge's dynamic path: `get_dynamic_config_value()` reads `assume_static_by_default`; the DS/SIF gate; `force_static_compile` short-circuits both | source read — `passes.py:543-556` (read at `:554`), `:2260,2282`, `:523,2278` |
| `hl_logger` levels inverted `TRACE=0 … OFF=6` | source read, 1.16 — `hllog_core.hpp:27-33` |
| patched tree's `synNativeComputeGraph*`: 210 occurrences in 14 files, 29 identifiers; absent from the clean tree and from 1.24.2 symbols | MEASURED — notes *Provenance*, trap 1 |
| patched tree: 80 modified files (+4211/−863), 17 untracked | MEASURED — notes *Provenance* |
| `synDeviceGetMemoryInfo()` returns `free = 0`; measure the total | MEASURED — notes §2b |
| 145 public entry points in `synapse/include/synapse_api.h` / 155 exported `syn*` symbols; no residency API | source read + MEASURED — notes §3 |
| DSD: exact M, N **and K** down to 1; `synStatus 35` outside `[min,max]`; static control wrote 262,144 elements at M=64 | MEASURED — notes §9.1 |
| `m_mappedSizePatch` 263,264 B (87 %) dynamic vs 208 B (0.07 %) static; 10/112 blobs patched | MEASURED — notes §9.1 |
| DSD is a kernel-library declaration: `supportsDynamicShapes`, non-zero `nameHash`, real `GetShapeInference` | MEASURED — notes §9.4 |
| `ENABLE_WIDE_BUCKET` + experimental flags writes 138 elements at N=1 | MEASURED — notes §9.4 |
| workspace 8448 B dynamic vs 256 B static | MEASURED — notes §9.4 |
| a user-section intermediate → `Failed to perform DSD SIF patching` / status 35 | MEASURED — notes §9.3 |
| 0-d `int64` tensor, `n = 1…10`: 1 graph, 1 recipe; signature `L_k_: "i64[][]hpu:0"`; 142 ms first, 0.3–0.5 ms after | MEASURED — the `ints.py` listing in {numref}`sec-examples-2` |
| 0-d tensor across processes: 151.3 ms / 1 recipe, then 83.7 ms / **0 new recipes** at `n = 42` | MEASURED — the `ints.py` listing in {numref}`sec-examples-2` |
| Python int: 2 recipes at `dynamic=None` (flat to 10 values) and at `dynamic=True`; 3 for `dynamic=False` and for `specialize_int=True` | MEASURED — the `ints.py` listing in {numref}`sec-examples-2` |
| Python-int mechanism: first graph `add = l_x_ + 1`, second `L_k_: "Sym(s16)"` | MEASURED — `TORCH_LOGS=graph_code` |
| cold process at `n = 42` after a Python int: 186 ms, 2 recipes | MEASURED — the `ints.py` listing in {numref}`sec-examples-2` |
| structural int `x[:n] * 2`: 3 recipes for `n = 1,2,3`, 4 for `n = 1…7` | MEASURED — the `ints.py` listing in {numref}`sec-examples-2` |
| "one recipe per maximal contiguous run of `hpu_cluster` nodes"; 24/24 arms | MEASURED — {numref}`sec-recipe-boundaries-are-placement-not-op-identity` (cross-referenced, not restated) |
| specialisation count as a first-class metric; thrash signature | {numref}`sec-the-specialization-count-is-a-first-class-metric` (cross-referenced) |
| O(layers × constants × buckets) is expected | {numref}`sec-the-graph-count-multiplies-layer-constant-shape` (cross-referenced) |
| "`dynamic=True` is forced to static compilation" (ASSUMED, vendor) | {numref}`sec-there-are-no-dynamic-shapes` (cross-referenced) |
| `DUMP_POST_GRAPHS` reading; the dot-directory trap | {numref}`sec-the-instrument-dumppostgraphs` (cross-referenced) |
