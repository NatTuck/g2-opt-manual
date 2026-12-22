# PyTorch

**Kind: reference.** PyTorch on HPU: the compilation model (static shapes, specialized integers),
what `@torch.compile` produces, why a new shape or a new `int` is a new program, and lazy / eager /
compiled as three different things.

**Evidence:** {doc}`evidence/06-pytorch` carries the measurements and provenance this chapter
cites.

(sec-the-compilation-model-static-shapes-specialized-integers)=
## The compilation model — static shapes, specialized integers

> **This section develops {doc}`00-tldr`.** The TLDR states them in one
> line each; here is the mechanism. Read it **before {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at` (bandwidth)** and **{numref}`sec-the-cost-models-and-their-error-signs` (cost models)**
> — both assume a compiled graph, and both are easy to misread without this.

Everything that runs on the device runs as a **compiled graph**, and **the graph is compiled for
the exact values it saw**. There is no runtime interpretation step and no dynamic dispatch.

(sec-there-are-no-dynamic-shapes)=
### There are no dynamic shapes

Every tensor shape is **baked into the compiled graph**. Asking for dynamic shapes does **not**
produce a shape-polymorphic graph — the request is **turned into static compilation**. So you
cannot pass a dynamic slice bound or a dynamic shape and have one graph serve several cases.

> **This is the *bridge's* behaviour, not the device's.** Measured below the bridge, Synapse compiles a
> **size-parametric** recipe when the tensors are declared dynamic with a declared bound, and one such
> recipe serves every size inside it (MME `M`, `N` and `K` all patchable). The constraint above is a
> **policy** of the layer we ship, and the hardware is not implicated either way — nothing we have run
> is below Synapse. {doc}`06-pytorch` develops this;
> [the residency note](notes/recipe-residency-and-memory-budget.md) §9 carries the measurements.

**ASSUMED (vendor).** Stated here as the toolchain's behaviour; it is consistent with everything in
{numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`–{numref}`sec-profiling-setup`, and it is the standard account of this class of accelerator. *(This tag qualifies the
paragraphs **above**, not the blockquote in between them.)*

**Read it as a design constraint, not a limitation.** The consequence is that you work with a
**shape set**: you decide which shapes the program must serve, and you accept that **each new shape
is a new program**. That is a decision you make once, deliberately — and it is *why* padding and
bucketing are normal engineering techniques here rather than hacks.

(sec-integers-are-specialized-exactly-like-shapes)=
### Integers are specialized exactly like shapes

**This is the fact that surprises people, and it is the most consequential one in this chapter.**

A Python `int` used inside traced code — a **layer index**, a **per-layer byte offset**, any
constant — becomes part of the compiled graph's **guard set**. Change the value, the guard fails,
and **a new graph is compiled** — exactly as a new shape would.

> **There is an escape hatch, and it is not the spelling people reach for: carry the int as a tensor.**
> An `int` in traced code is a compile-time constant in the same sense a shape is — but a **0-d tensor**
> input is *data*, so the program count does not depend on the value at all: one recipe across values
> **and across processes** (measured). What a Python int actually costs is **two** recipes per process,
> not one per value: the first value is baked as a constant, the second recompiles to a graph that takes
> the int as a symbolic input and serves every later value — unless you force `dynamic=False`, which
> makes it one per value again. Structural uses (`x[:n]`, `x.reshape(n)`) cannot be escaped at all.
> {numref}`sec-why-a-new-shape-or-a-new-int-is-a-new-program-and-where-that` develops this and carries the measurements.

**The consequence, stated as a rule:**

> **Code that computes an offset from a loop index has written one program per iteration.**

*(That is a **structural** use — the value decides the graph, so no tensor can carry it. The escape
hatch above applies only when the int reaches the arithmetic.)*

A loop that walks layers and computes `offset = layer * stride` *inside* the traced region does
not produce one graph with a runtime offset. It produces **one graph per layer**, each with its own
baked-in offset. The loop is unrolled **into the compilation**, whether or not it was unrolled in
the Python.

**INFERRED** — this follows directly from the guard-set mechanism above. *(We have not, in this
chapter's sources, isolated a single integer and counted the graphs it produces; that is recorded
in {numref}`sec-what-this-chapter-leaves-unknown`.)*

(sec-the-graph-count-multiplies-layer-constant-shape)=
### The graph count multiplies: layer × constant × shape

Put the two facts together and the arithmetic follows immediately:

```
graphs  ≈  (number of distinct shapes)  ×  (number of distinct int constants in guards)
```

and the int term is usually **the layer count**, because layer-indexed code is the normal shape of a
transformer.

> **An N-layer model is an O(N × buckets) specialization case BY CONSTRUCTION, not by bug.**
> **A 43-layer model is an O(10²)-graph model before anything is done wrong.**

**This is the practical value of the section.** A large graph count is **normal**, and it is **not
evidence of a mistake** until it has been checked against this arithmetic. The two questions worth
asking:

- **Is the count near the prediction, or far above it?** Far above means something is specializing
  on a value you did not intend — a data-dependent constant, or a shape that varies when you
  believed it was fixed.
- **Did a change meant to coalesce actually reduce the count?** Coalescing regions is a lever
  ({doc}`07-overlap`) — but a coalesced region spanning G layers **still needs G graphs** if it guards on
  each layer's constants. **Check the count; do not assume it fell.**

**INFERRED** from {numref}`sec-there-are-no-dynamic-shapes`–{numref}`sec-integers-are-specialized-exactly-like-shapes`. *(The 43-layer figure is this manual's reference workload, not a
general law.)*

> **Two different counts — do not conflate them.** {numref}`sec-the-op-engine-map`'s rule (*one recipe per maximal contiguous
> run of clusterable nodes*) is about **placement**: how many recipes a region splits into. This
> section is about **specialization**: how many compiled *variants* exist. They are independent
> axes, and they multiply. A region that splits into 3 recipes and guards on 43 layer constants
> does not have "3 graphs" — and a *recipe count* is not a *graph count*.

(sec-where-this-bites-in-practice)=
### Where this bites in practice

Two mechanisms, and they compound:

1. **Regional compilation.** A compiler may compile **each decoder layer as its own function**
   rather than one function for the whole stack. That is a reasonable trade for compile time and
   locality — but it makes the per-layer specialization **structural**: the layer boundary *is* the
   graph boundary.
2. **Per-layer constants computed in-graph.** When a layer computes something from **its own
   index** inside the traced region — an address, a page offset, a rotation angle — that value
   enters the guard set and **specializes that layer's graph to that layer**. Two layers running
   *identical* code with different constants do **not** share a graph.

**Together, these mean the O(N × buckets) count is not something you can compile away by writing
the Python differently.** It is the natural consequence of per-layer constants in a
statically-compiled system. The available levers are to **reduce the number of distinct constants**
(make a value uniform across layers where you legitimately can) and to **reduce the number of
distinct shapes** (bucket deliberately) — not to hope the compiler finds the sharing.

**ASSUMED (vendor) / INFERRED.** Stated at the level of *what the compiler does*; deliberately not
tied to any particular implementation.

> **A caution about measuring it.** Count **distinct compiled graphs actually executed**, and do
> not identify a graph by a **per-run handle**: handles are per-process and are not stable across
> runs or ranks, so comparing two runs by handle identity shows you differences that are not
> specialization. Compare **counts and stable graph identities** instead.

---

(sec-specialization-and-graph-count-what-it-means-for-a-deep-mode)=
## Specialization and graph count — what it means for a deep model

**This section is deliberately short, and it is not where the mechanism lives.**

- The **mechanism** — no dynamic shapes, integer specialization, and the graph-count arithmetic — is a
  **basics** fact that bites someone optimising a 20-line region. It is in **{numref}`sec-the-compilation-model-static-shapes-specialized-integers`**
  ({numref}`sec-there-are-no-dynamic-shapes`–{numref}`sec-integers-are-specialized-exactly-like-shapes` for the two rules, {numref}`sec-the-graph-count-multiplies-layer-constant-shape` for the count, {numref}`sec-where-this-bites-in-practice` for where it bites).
- The **region strategy** — graph breaks cost twice, prefer fewer and larger regions, and the
  coalescing trap (coalescing does *not* reduce the count if the region still guards on the same
  parameters) — is in **{numref}`sec-recipe-boundaries-are-placement-not-op-identity`** and **{numref}`sec-the-graph-count-multiplies-layer-constant-shape`**.

Those two are cross-referenced here rather than restated. What is **porting-specific** is the
*consequence of that arithmetic for a model with many layers*, and that is all this section covers.

(sec-why-a-deep-model-lands-at-o-nlayers-compiled-programs)=
### Why a deep model lands at O(n_layers) compiled programs

*(Mechanism: **{numref}`sec-there-are-no-dynamic-shapes`–{numref}`sec-integers-are-specialized-exactly-like-shapes`**. The graph-count arithmetic: **{numref}`sec-the-graph-count-multiplies-layer-constant-shape`**. Region
strategy and the coalescing trap: **{numref}`sec-recipe-boundaries-are-placement-not-op-identity`** and **{numref}`sec-the-graph-count-multiplies-layer-constant-shape`**.)*

- **Regional compilation compiles each decoder layer as its own compiled function.** So the number of
  compiled programs is **not** "one per region kind" — it is **per layer**.
- **Per-layer constants are computed *inside* the graph.** A layer index, a per-layer byte offset, a
  per-layer buffer slice: any of these is an integer in traced code, and therefore a specialization
  key ({numref}`sec-integers-are-specialized-exactly-like-shapes`).
- **⇒ The compiled-program count is `O(n_layers × region-kinds × buckets)`**, not
  `O(region-kinds × buckets)`. For a 43-layer model that is a factor of **43** on the layer axis alone,
  before any region-kind or bucket multiplier.

**This is structural, not a bug.** It follows directly from the compiler's static-shape model applied
to a model that genuinely has 43 *distinct* layers. **Do not treat a high count as a defect to
chase** — treat it as the price of the design, and decide deliberately whether any part of it is worth
removing ({doc}`07-overlap` carries the tradeoff, and it is not one-sided).

(sec-the-worked-example-and-a-warning-about-its-numbers-dsv4f)=
### The worked example — and a warning about its numbers [DSv4F]

**An illustration of the arithmetic above, not a law.** A 43-layer model on our port has been reported
at **~194 distinct compiled recipes per decode step, of which 160 were used by exactly one layer** —
i.e. almost all of the specialization is per-layer, and the instance count scales with `n_layers`
rather than with the number of region kinds.

> **⚠ Those two numbers are NOT current, and a port should not quote them as a measurement.**
>
> - **Source (so you can check it):** the figure is recorded in the project's
>   `notes/specialization-and-compile.md` §B1, and in its archived twin
>   `Archive/by-date/2026-10-04/old-notes/intentional-specialization-params.md`. **It comes from a
>   single `with_stack=True` trace taken 2026-09-20**, on a code state ~3× slower than the current one.
> - **The project's own corrections note says so.** `notes/wall-bound.md` §9 lists it explicitly as a
>   stale figure, and gives the current values: **123 distinct recipe handles per 4 steps** for one
>   code family and **70–73** for another; and separately **246 compile ids over 25 regions, with a
>   per-region maximum of 43** — that per-region 43 is the one number here that directly supports the
>   per-layer claim, because 43 *is* `n_layers`.
> - **A later archived census** (`Archive/by-date/2026-10-11/node_law/out/*.json`) counts **83–130
>   distinct recipes per 4-step trace** across that archive's runs — again well below 194.
> - **The units are also not the same object.** "Recipe", "compile id" and "recipe handle" are three
>   different things and are counted on different clips (see **{numref}`sec-the-objects-and-the-one-word-that-matters`** for the four nouns,
>   and **{numref}`sec-one-worked-example-and-the-shape-of-the-number`** for how the three counts differ). A count quoted without its unit and
>   its clip is not a count.

**What survives, and what is the point of the example:** the *scaling* — the count is per-layer, and
most instances serve exactly one layer. That is what a port of a deep model must budget for. **The
exact number is code-state-, unit- and clip-dependent, so measure your own** rather than importing
ours.

(sec-the-practical-consequences-for-a-port-of-a-deep-model)=
### The practical consequences for a port of a deep model

- **Budget device memory for the compiled programs, not only for weights and KV.** Each compiled
  program holds its own graph buffers. On our port the retained post-warmup footprint was **~11 GiB**
  above the post-build figure, with a transient of **~30 GiB** during the first decode's compilation
  — both **[DSv4F]**. The derived **~55 MB per compiled program** is an **INFERRED hypothesis**, not a
  measurement: if the footprint does *not* fall when the instance count falls, the memory is
  somewhere else and the arithmetic is void.
- **Budget warmup time and cache size.** The count is large enough to matter for both, and a cache
  limit that is exceeded causes recompile thrash.
- **Watch for compilation during steady state.** If the count grows while the workload runs, then some
  shape or some integer is **not covered by warmup** — and **any timing measured over that window is
  invalid.** This is a hard gate in the porting checklist ({numref}`sec-the-porting-checklist`), and
  [`examples/03-porting/specialization_probe.py`](examples/03-porting/specialization_probe.py)
  measures it at both compile levels.
- **The per-layer structure is where the count comes from, so that is where to look** if you want to
  reduce it — and {doc}`07-overlap` explains why reducing it is not automatically a win.
- **A deep model is not a special case of a shallow one.** A 2-layer test model will not show this
  behaviour at all. If you prototype on a truncated model, you will not see the specialization
  pressure your real port will have.

---

(sec-what-torch-compile-actually-produces-frames-graphs-breaks)=
## What `@torch.compile` actually produces: frames, graphs, breaks

**A decorated function does not create one graph.** Dynamo traces *frames*, and a graph break splits
one frame into several graphs. Measured with a cold recipe cache per case, so the `.recipe` count is
unambiguous (**MEASURED**, [notes §7](notes/recipe-residency-and-memory-budget.md)):

| case | body | dynamo graphs | breaks | ops | **recipes** |
|---|---|---|---|---|---|
| A | `t + 1` | 1 | 0 | 1 | **1** |
| B | `(t + 1) * 2 - 3` | 1 | 0 | 3 | **1** |
| C | `y = t+1; s = y.sum().item(); return y + s` | **2** | **1** | 3 | **2** |
| D | `y = t+1; return y[:t.shape[0]//2] * 2` | 1 | 0 | 3 | **1** |

The `ops` column counts **every** op in the function **across all its graphs** — case C is `add`,
`sum`, `add`, and the `.item()` that causes the break is a transfer, not an op. That is why B, C and D
are all three and only C needs two recipes: the column exists to show that op count is not what moves
the recipe count.

Three readings, each of which changes how you write code:

1. **Case C is the minimal demonstration that a decorated function is not a program.** One function,
   two graphs, **two recipes** — because `y.sum().item()` is a host read, which is a graph break. A
   region that breaks is *two regions* for every purpose the rest of this manual cares about: two
   compilations, two sets of launches, two cache entries.
2. **Ops do not multiply recipes.** B and D are three ops each and still one recipe. A recipe is one
   per maximal contiguous run of *clusterable* nodes, so the count tracks **boundaries**, not op count
   ({numref}`sec-recipe-boundaries-are-placement-not-op-identity`).
3. **The recipe filename does *not* carry the environment, and that is a hazard.** The generated names
   are `<graph hash>_<libs_env_hash>_syn1.24.2.79e284b.recipe`. The **trailing** field is the *driver*
   version string, so a Synapse or driver upgrade does change every filename. The **middle** field looks
   like an environment hash and is a **constant** — `_a16fb581eee_` in every filename this project has
   ever produced — because both of its inputs are dead code ({numref}`sec-the-disk-cache-s-key-cannot-see-your-build`). **Rebuilding a TPC kernel or
   changing a compiler flag does not change the key.** What that costs you, and what to do about it, is
   {numref}`sec-the-disk-cache-s-key-cannot-see-your-build`; the file's contents are hashed to zero at `cache_version.cpp:107,123,138`. (**MEASURED**,
   notes §8.1.)

**What a graph break costs is not this chapter's subject.** It costs in two currencies — overlap and
host launch traffic — and {numref}`sec-a-graph-break-costs-in-two-currencies-and-only-one-of-them-i` prices both. Here the point is narrower: the break
also changes the *unit of compilation*, and everything downstream is counted per unit.

---

(sec-the-backend-is-aot-autograd-with-a-partitioner)=
## The backend is AOT Autograd with a partitioner

`hpu_backend` is registered as a dynamo backend and is a thin wrapper around `aot_autograd`
(**source read**, `habana_frameworks/torch/dynamo/compile_backend/backends.py:52-79`):

```python
@register_backend
def hpu_backend(graph_module, example_inputs, **kwargs):          # :52-53
    ...
    inference_compiler = partial(hpu_inference_compiler, dyn_graph_module=graph_module)   # :62
    ...
    return aot_autograd(
        fw_compiler=hpu_backend_config.patch(options)(hpu_training_compiler_fw),
        bw_compiler=hpu_backend_config.patch(options)(hpu_training_compiler_bw),
        inference_compiler=hpu_backend_config.patch(options)(inference_compiler),
        decompositions=get_hpu_decompositions(),
        keep_inference_input_mutations=hpu_backend_config.keep_input_mutations,
        partition_fn=hpu_partition,                               # :78
    )(graph_module, example_inputs)                               # :79
```

Two things follow, and they are the reason this chapter exists:

- **The partitioner is a first-class stage, not a detail.** `partition_fn=hpu_partition` (`:78`) is
  the hook that decides how many recipes a region becomes.
- **`hpu_backend_config.inference is False`** swaps the inference compiler for the training
  backward compiler (`:66-71`) — i.e. training and inference are the *same* pipeline with a different
  compiler slot.

(sec-the-partitioner-and-what-maximal-contiguous-run-means-mechan)=
### The partitioner, and what "maximal contiguous run" means mechanically

`hpu_partition` (**source read**, `partition_fn.py:253-291`) runs joint-graph passes and then the
default partitioner:

```python
def hpu_partition(joint_module, _joint_inputs, *, num_fwd_outputs, static_lifetime_input_indices=None):  # :253
    ...
    fw_module, bw_module = default_partition(joint_module, _joint_inputs, num_fwd_outputs=num_fwd_outputs)  # :282
    ...
    except AssertionError:
        return min_cut_rematerialization_partition(...)           # :291
```

The *recipe* partitioner — the one that produces clusterable runs — is a capability-based partitioner
over the forward module, and its capability test is the placement metadata (**source read**,
`partitioner.py:27-38`):

```python
class HabanaClusterOperatorSupport(OperatorSupport):              # :27
    def is_node_supported(self, submodules, node):
        return node.meta["placement"] == "hpu_cluster" and "partition_assigned" not in node.meta   # :29

class HabanaPartitioner(CapabilityBasedPartitioner):              # :32
    def __init__(self, graph_module, sup_op=HabanaClusterOperatorSupport):
        super().__init__(graph_module, sup_op(), allows_single_node_partition=True)   # :34-38
```

**A node is clusterable exactly when its `placement` is `hpu_cluster`.** That is the whole rule; what
sets placement is {numref}`sec-recipe-boundaries-are-placement-not-op-identity`'s subject and the validator's, not this chapter's. The
placement field itself is written by the bridge's passes (**source read**, `passes.py:1592-1596`), and
the pass is strict about it:

```python
if "placement" in node.meta:
    logger.debug(f"Node {node} ... has had it's placement already set")
    if not node.meta["placement"] == placement:
        raise AssertionError("Placement mismatch")                # :1595
node.meta["placement"] = placement                                # :1596
```

`allows_single_node_partition=True` (`:37`) is why a **lone** clusterable node between two eager nodes
still becomes a recipe of its own — which is what makes the recipe count behave the way
{numref}`sec-recipe-boundaries-are-placement-not-op-identity`'s table reports.

(sec-from-fused-submodule-to-compiled-recipe)=
### From fused submodule to compiled recipe

After partitioning, each fused submodule is replaced by a compiled callable (**source read**,
`cluster_compiler.py:132-145`):

```python
syngraph_module = get_callable_recipe(jit_ir, submod, self.ctx.graph_name, ...)   # :132
self.ctx.graph_module.delete_submodule(target)                                    # :142
self.ctx.graph_module.add_submodule(target, syngraph_module)                      # :143
self.subgraph_cnt += 1                                                            # :145
```

and `get_callable_recipe`'s own docstring states the fallback honestly (**source read**,
`recipe_compiler.py:361-372`):

> *Calls backend to create compiled recipe or just returns unchanged module to run it eagerly depending
> on config.*

That docstring is the whole eager/compiled story in one line ({numref}`sec-lazy-eager-compiled-what-each-is-and-which-one-is-a-target`): eager is not a mode you choose
for speed, it is the path taken when a node is not compiled.

The bridge reports the count it produced — `Number of subgraphs created: %s` (`cluster_compiler.py:158`)
— which is a directly observable proxy for **recipes**, and the cheapest instrument in this chapter
({numref}`sec-how-to-see-it-yourself`).

(sec-the-four-compiler-phases-in-order)=
### The four compiler phases, in order

`hpu_compiler_inner` (**source read**, `compilers.py:132-181`) is the per-graph entry point, and its
order is the pipeline:

```python
optimize_pre_placement(graph_module, ...)          # :168
optimize_pre_partitioner(graph_module, ...)        # :171
partition_module(graph_module, ...)                # :174   <- the placement-aware split
optimize_post_partitioner(graph_module, ...)       # :177
```

with `hpu_inference_compiler` (`:205-214`) a passthrough that selects the freezing compiler when
`torch._inductor.config.freezing` is set, and otherwise calls `hpu_compiler_inner(..., is_training=False,
is_backward=False)`. The four phase names are the useful part: **placement is decided before the
partitioner runs** (`optimize_pre_placement` → `optimize_pre_partitioner` → `partition_module`), so a
pass that changes placement changes the recipe count, and a pass that runs after the partitioner
cannot.

---

(sec-why-a-new-shape-or-a-new-int-is-a-new-program-and-where-that)=
## Why a new shape or a new `int` is a new program — and where that stops

The specialisation rule is stated once in {numref}`sec-the-compilation-model-static-shapes-specialized-integers` (static shapes, specialised integers)
and its counting consequence in {numref}`sec-the-specialization-count-is-a-first-class-metric` (the specialisation count as a first-class
metric). At the recipe level there are two edges that are easy to get backwards, and the second is where
the manual's own summary has been wrong twice.

(sec-a-guard-is-not-a-node)=
### A guard is not a node

- **A Python `int` in traced code joins the guard set.** It can produce a new compiled graph, but it
  does **not** split one compilation into more recipes, because the partitioner never sees it
  ({numref}`sec-recipe-boundaries-are-placement-not-op-identity`'s warning, explicitly).
- So the two counts move for different reasons: **recipes within one graph** are set by placement
  boundaries; **graphs per region** are set by the guard set (shape, dtype, int, and the container
  structure of the inputs).
- The same function called at a new shape or with a new traced `int` is a **new frame** → new graphs →
  new recipes, and each new recipe is a new program image on the host and a new ring slot to wait for
  ({numref}`sec-what-every-submission-costs`).

(sec-there-is-an-escape-hatch-and-it-is-a-0-d-tensor)=
### There *is* an escape hatch, and it is a 0-d tensor

Pass the varying integer as a **0-d tensor** and the value stops being part of the program. Measured —
one compiled function, `f(t, k) = t + k`, `k` a 0-d `int64` tensor on the device, `n = 1…10`
(**MEASURED**, the integer probe in {numref}`sec-examples-2`):

| arm | dynamo graphs | recipes |
|---|---|---|
| `k` a 0-d `int64` tensor, `n = 1…10` | **1** | **1** |

The graph signature is `forward(self, L_x_, L_k_: "i64[][]hpu:0")` and the body is `add = l_x_ + l_k_` —
**the value is an operand, not a literal**. The recipe is written once and never rewritten; the first
call is 142 ms and every later value costs 0.3–0.5 ms.

**It crosses a process boundary as data.** With `delete_on_init=false` and a warm cache directory
(**MEASURED**):

| process | call | recipes after |
|---|---|---|
| 1: `n = 1` | 151.3 ms | **1** |
| 2 (cold process): `n = 42`, a value never seen | **83.7 ms** | **1** — **0 new recipes** |

That 83.7 ms is a real disk hit at an unseen value: nothing was compiled, the recipe was deserialised.
A Python int at the same point does not behave this way ({numref}`sec-a-python-int-costs-two-recipes-on-the-default-path-or-one-pe`).

**What it costs.** The graph takes an `i64` operand and produces an `f32` result, so the recipe carries a
cast — on the device, not a host sync, and not a second graph. Both `shape ()` and `shape (1,)` are
accepted; there is no rank-≥1 requirement.

(sec-a-python-int-costs-two-recipes-on-the-default-path-or-one-pe)=
### A Python `int` costs **two** recipes on the default path — or one per value if you force static

This is the part the manual's summary gets wrong twice, so both halves are measured (**MEASURED**,
the integer probe in {numref}`sec-examples-2`; torch 2.13 / bridge 1.24.2):

| arm | values | recipes |
|---|---|---|
| `k` a Python int, default (`dynamic=None`) | 1, 2, 3 | **2** |
| `k` a Python int, default (`dynamic=None`) | 1…10 | **2** — flat |
| `k` a Python int, `dynamic=True` | 1, 2, 3 | **2** |
| `k` a Python int, **`dynamic=False`** | 1, 2, 3 | **3** — one per value |
| `k` a Python int, `specialize_int=True` | 1, 2, 3 | **3** — one per value |

**The mechanism, from the graph dump.** The **first** value is baked as a constant —
`def forward(self, L_x_)` with `add = l_x_ + 1`. The **second** distinct value fails the guard and
recompiles to a graph that takes the int as a **symbolic input**:

```
def forward(self, L_x_: "f32[1024][1]hpu:0", L_k_: "Sym(s16)")
    add: "f32[1024][1]hpu:0" = l_x_ + l_k_
```

That second graph then serves every later value, which is why the count is **flat at two** from the
second value onward. Within a process a Python int is therefore bounded at two recipes — **not** one per
value.

**But forcing static compilation restores one-per-value.** With `dynamic=False` — which is what this
manual tells you to use for a reproducible measurement — `assume_static_by_default` is set, every
distinct int is specialised, and three values give three recipes (`specialize_int=True` is the same arm).
**If you benchmark with `dynamic=False`, budget one program per distinct integer.**

**The unbounded case is a cold process.** The two-recipe bound is *per process*. Process 1 at `n=1`
produces one recipe; a process 2 that meets `n=42` produces a **new** one and pays a full 186 ms
compile, because a cold process re-bakes whatever value it meets first (measured, same cache directory
as {numref}`sec-there-is-an-escape-hatch-and-it-is-a-0-d-tensor`'s table). So *value-per-process* — a server that restarts, a harness that forks per case —
grows the cache without bound. That, and not the in-process count, is the scaling problem.

(sec-structural-ints-cannot-be-escaped)=
### Structural ints cannot be escaped

Where the integer decides the **shape**, a tensor cannot help — the value *is* the graph. `x[:n] * 2`
with a Python int (**MEASURED**, the integer probe in {numref}`sec-examples-2`):

| values | dynamo graphs | recipes |
|---|---|---|
| `n = 1, 2, 3` | 2 | **3** |
| `n = 1…7` | 2 | **4** |

Growth with distinct values is real, and it is **not** one-per-value — in this run `n = 4, 5, 6` reused
`n = 3`'s recipe and only `n = 7` added one. That is shape **bucketing** on the sliced extent, and the
bucketing rule is **UNKNOWN** (UNKNOWN #9). `x.reshape(n, -1)` behaves the same way. The practical
reading: for a *data* integer — an offset or a count that changes no shape — a 0-d tensor removes the
program count entirely; for a *structural* integer it does not, and the only lever left is to make the
value set small and explicit.

(sec-what-the-counts-cost)=
### What the counts cost

The arithmetic that makes a large count *expected* rather than a bug — O(layers × constants × buckets)
— is {numref}`sec-the-graph-count-multiplies-layer-constant-shape`. This chapter adds only what the count costs: **host memory and disk per
live recipe, nothing per recipe on the device** ({numref}`sec-what-does-grow-measured`).

---

(sec-lazy-eager-compiled-what-each-is-and-which-one-is-a-target)=
## Lazy, eager, compiled: what each is, and which one is a target

| mode | what it is | status |
|---|---|---|
| **compiled** | `torch.compile(fn, backend="hpu_backend")` — the only supported target | **the target** |
| **eager mode** | `PT_HPU_LAZY_MODE=0` — ops execute as issued; **each op still compiles to its own one-node recipe** (there is no region recipe) | a **reference point**, never an option |
| **lazy mode** | `PT_HPU_LAZY_MODE=1` — ops accumulate into an implicit graph closed at a mark-step | **legacy; not the default; not a viable target** |
| **eager placement** | a *node* property: the partitioner will not cluster it; it runs outside every recipe | a property of a compiled region, not a mode |

**Why eager is a reference point and not an option:** the project has measured the gap at **81×** — an
expert kernel at **29 ms eager against 0.356 ms compiled** ({numref}`sec-the-gate-must-run-the-region-the-engine-runs`). An eager
number is not a lower bound on the compiled number and cannot stand in for it. **And eager is not
cheaper for anything this chapter measures:** one eager op is one one-node recipe, so N ops is N
recipes, N submissions and N program downloads ({numref}`sec-what-every-submission-costs`) — the limit case of the residency story, not an
escape from it. **Dynamo is not involved: in eager mode there is no traced frame to group, so the
compilation is the bridge's** — `graph::compile()` always calls `synGraphCompile`
(`backend/synapse_helpers/graph.cpp:646`), and `eager_mode_` only swaps `synGraphCreateEager` for
`synGraphCreate` (`:140-146`) (**source read**) — and the count bears it out: one eager `y.copy_(x)`
produced **768** TPC kernel events and zero DMA events (**MEASURED**, {numref}`sec-recipe-boundaries-are-placement-not-op-identity`).

**Why lazy is legacy rather than deprecated:** the evidence proves **not the default**, not a vendor
deprecation. `PT_HPU_LAZY_MODE` is declared `default: 0` (**source read**,
`scripts/env_flags.yaml:125-127`), and the shipped autoload reads `os.getenv("PT_HPU_LAZY_MODE", "0")`
(**source read**, `python_packages/habana_frameworks/autoload/__init__.py:30`). Modern vLLM Gaudi is
`torch.compile`-only, so lazy is not a viable target — but do not call it deprecated without a vendor
statement saying so. Meanwhile the comment in
`python_packages/habana_frameworks/torch/internal/bridge_config.py:529` still claims "the default mode
is lazy" (**source read**). That comment is a **stale claim**, and it is worth keeping as a specimen
because it is the same failure mode {doc}`00-tldr` already documents: a vendor comment that was
true two releases ago, read as documentation today.

**The fourth row is the one that trips people.** *Eager placement* and *eager mode* are unrelated: the
first is a node that splits a recipe inside a compiled region; the second is an execution model.
{numref}`sec-recipe-boundaries-are-placement-not-op-identity` measures the first; this section separates it from the second.

**One trap worth naming here, because it lives in the same files.** A patched working tree in this
workspace — the 1.16 base plus **80 modified files (+4211/−863) and 17 untracked**, a heavily patched
research tree — carried a `synNativeComputeGraph*` "research API" whose comment claims it "skips recipe
preparation, address patching, PDMA download and per-recipe synLaunch", plus a `NativeRecipeMemory`
device-resident-program path. Count it by `grep -rho 'synNative[A-Za-z0-9_]*' synapse/include
synapse/src`: **210 occurrences in 14 files, 29 distinct identifiers** (21 `synNativeComputeGraph*`
entry points and types, 8 `synNativeGraph*` state enums). **None of it exists in vendor Synapse**: zero
occurrences in a clean `6de1f66` extraction, and zero `nativeCompute`/`NativeRecipeMemory` symbols in
the installed 1.24.2 `libSynapse.so` (**MEASURED**, notes *Provenance*, trap 1). Two residency models
live in this workspace; do not mix them, and do not cite the patched tree.
