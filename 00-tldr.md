# TL;DR

**Read this first, before writing or judging any HPU code.** A rulebook, not a summary — each rule
points at the chapter that develops it. **If this file disagrees with a chapter, the chapter wins; fix
this file.** No figure that needs provenance lives here: where a decision depends on a number, follow
the pointer and read the conditions it was measured under. Workload-specific figures are **[DSv4F]**
(DeepSeek V4 Flash, TP4, one box) and stay in the chapters.

**Tags**: **MEASURED** / **source read** / **ASSUMED** / **INFERRED** / **UNKNOWN** — see
[README](README.md). UNKNOWN means *we looked and did not find*; never fill it from general knowledge.

---

## Terms — the ones you cannot fudge

| term | what it is |
|---|---|
| **region** | one dynamo-traced FX graph from a `torch.compile` region |
| **node** | one op in that graph, carrying a **placement** (`hpu_cluster` or `eager`) |
| **eager placement** | an op the partitioner will not cluster; it runs outside every recipe. **Not** the same thing as eager *mode*. |
| **lazy mode** | `PT_HPU_LAZY_MODE=1` — the legacy execution model: ops accumulate into an implicit graph closed at a mark-step. **Legacy; not the default; not a viable target.** |
| **eager mode** | `PT_HPU_LAZY_MODE=0` — ops execute as issued; **each op still compiles to its own one-node recipe** (there is no region recipe). A reference point, never an option: N one-node recipes is N submissions and N program downloads. → *{doc}`09-iteration`* |
| **compiled mode** | `torch.compile(fn, backend="hpu_backend")` — **the only supported target.** Modern vLLM Gaudi is `torch.compile`-only. |
| **recipe** | one compiled binary — **one per maximal contiguous run of clusterable nodes**. The region is partitioned *before* it becomes a recipe, so a `torch.compile` boundary is **not** a recipe boundary. → *{numref}`sec-the-op-engine-map`, {numref}`sec-the-four-condition-overlap-law`* |
| **submission** | one Synapse `Launch` — the only unit the scheduler co-schedules *within* |
| **engine** | TPC · MME · DMA — three engine families with their own queues; read the dump's `engine` field, **never infer from an op name** → *{doc}`01-hardware`* |
| **bundle** | a VLIW issue group inside one TPC — **the TPC cost unit**; unrelated to a dump's `bundle_index` |
| **`merged`** | union of all device-busy intervals in a step — the quantity the wall tracks |
| **union / LOO** | a merged-interval duration (never a sum of events) / how much `merged` falls when a family's intervals vanish |

An `eager`-placed node runs **outside** every recipe, splits the recipe run, and emits no
`LaunchRecipe` — a recipe/handle count is not a submission count.

**The default is non-lazy.** The shipped bridge disables autoload only when `PT_HPU_LAZY_MODE=1`, and
the vendor comment claiming "the default mode is lazy" is **stale** — an instance of the "stale claim
to watch for" pattern below. The citations and the layer analysis are in *{doc}`05-synapse`*.

---

## The five facts that change how you write code

1. **Everything you can ship is statically compiled — there are no dynamic shapes.** A `dynamic=True`
   request is forced to static compilation; every new shape is a new program. Design a fixed shape set.
   → *{numref}`sec-the-compilation-model-static-shapes-specialized-integers`* — and read the layer: a **bridge** policy, not a device limit. At the **Synapse**
   level a recipe can be declared size-parametric (`DATA_TENSOR_DYNAMIC` with a declared bound: exact
   inside it, rejected outside); nothing below Synapse is known — **hardware UNKNOWN**.
   → *{numref}`sec-where-each-constraint-lives`*.
   [Residency note](notes/recipe-residency-and-memory-budget.md) §9.
2. **Integers: a Python `int` joins the guard set — and an escape hatch exists.** The first value is
   baked as a constant; the second distinct value recompiles to a graph that takes the int as a symbolic
   input and serves every later value, so the count stops growing there. Force `dynamic=False` (which
   our own benchmarking advice does) and every value is specialised again, so budget a program per
   distinct integer. The unbounded case is a **cold process**, which re-bakes whatever value it meets
   first. A **0-d tensor** removes the program count entirely: the value becomes an input, not a
   literal, across processes too. Structural ints (`x[:n]`) cannot be escaped and grow with distinct
   values. → *{numref}`sec-the-compilation-model-static-shapes-specialized-integers`, {numref}`sec-why-a-new-shape-or-a-new-int-is-a-new-program-and-where-that`*
3. **The graph count multiplies: O(layers × constants × buckets) by construction, not by bug.** Check a
   large count against this arithmetic before treating it as a defect; a coalesced region spanning G
   layers still needs G graphs if it guards on per-layer ints. → *{numref}`sec-the-compilation-model-static-shapes-specialized-integers`, {numref}`sec-region-strategy-breaks-coalescing-and-the-specialization-cou`*
4. **A graph break costs twice** — it destroys in-submission overlap *and* adds host launch/sync traffic.
   The overlap loss is the big charge; the host charge is a fraction of the host tail, not the lever.
   → *{numref}`sec-region-strategy-breaks-coalescing-and-the-specialization-cou`*
5. **Prefer fewer, larger regions — necessary, not sufficient.** Verify after any coalescing change:
   **submissions** (a region still compiles to several recipes if any node is not clusterable) and the
   **specialization count** (it does not fall while the int guards remain). Coalescing alone has measured
   *moved no operational count*. → *{numref}`sec-region-strategy-breaks-coalescing-and-the-specialization-cou`*

---

## The one measurement rule that changes what you optimise

**Price in device occupancy — the union — not in summed work.** The wall tracks `merged`; summed
device work exceeds `merged` by a wide margin on a decode step. Two levels: **union within a recipe,
sum across recipes** — recipes are serial, so per-recipe unions partition the step exactly. A union is
an occupancy, not a removal price: **removing work frees its leave-one-out, routinely far smaller than
the removed family's own union.** → *{numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 1, {numref}`sec-what-actually-bounds-a-decode-step`*

## The one stale claim to watch for

**"A decode step is launch/serialization-bound" is stale on our measurements; the step is
device-occupancy-bound and the lever is the union.** The occupancy model fits far better than the
launch model, and the launch model's per-run coefficient is unstable across runs. Removing a large
share of kernel time once left the wall flat. If you inherit a launch-bound claim, test it: hold
launches, op counts and recipes fixed and change only device time.
→ *{numref}`sec-the-launch-vs-occupancy-question-resolved-and-why-the-host-c`*

---

## Non-negotiables — the obvious slowdowns

- **All device work must be graph-compiled** (on the PyTorch path — {doc}`04-scal` is the direct
  alternative: pre-built command buffers submitted below the graph compiler), warmed at the exact
  shapes it will see, with **zero
  compiles after warmup** (count `compileGraph` events — the Synapse level, not dynamo's). A rising
  specialization count in steady state is cache-limit thrash; a count growing with steps is a per-call
  recompile. Track standing metrics on every change: specialization count, submissions, syncs, wall,
  `merged`. → *{numref}`sec-region-strategy-breaks-coalescing-and-the-specialization-cou`, {numref}`sec-specialization-and-graph-count-what-it-means-for-a-deep-mode`/{numref}`sec-the-porting-checklist`*
- **Tensor data stays on the device — no D2H/H2D mid-computation, not even a little.** A `.item()` is a
  graph break; `x.cpu().to('hpu')` round-trips bytes *and* splits the recipe. An arm allocating fresh
  outputs every step is paced by the host allocator and looks host-bound — reuse buffers.
  → *{numref}`sec-the-compilation-model-static-shapes-specialized-integers`, {numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 7*
- **Graph breaks and extra syncs are the structural cost to avoid** — but price them in `merged`, and
  weigh a break first against the overlap it destroys.

---

## The overlap law → *{numref}`sec-the-four-condition-overlap-law`*

Cross-engine overlap exists **iff all four hold** (missing any of the first three gives exactly
`CROSS = 0`): **(1)** the whole group in **one submission** (`Launch`/step == 1, same `recipeHandle`)
— **(2)** on **different engines** — **(3)** with **no dataflow edge** (cross-engine → monitor wait;
same-engine elementwise → fused, usually a win) — **(4)** at **comparable durations** (groups differing
by a large factor show nothing either way).

- **Recipe boundaries are placement, not op identity.** Any node the shared-layer validator rejects is
  placed `eager` and splits the run. Ops in the **`custom_op` namespace short-circuit** the validator
  and cluster regardless; to co-schedule a hand-written TPC kernel, register it in the *existing*
  `custom_op` library, keep its body edge-free to the other branches, duration-match, and **verify
  placement** (`PRE_PARTITIONER` pass + trace) — never infer from the namespace.
  → *{numref}`sec-customness-is-not-the-discriminator-and-this-trap-is-worth-a`, {numref}`sec-recipe-boundaries-are-placement-not-op-identity`*
- **Two HPU streams buy exactly zero overlap** — measured device-bound. Do not design around streams.
  → *{numref}`Evidence %s <sec-what-this-chapter-does-not-establish>`, {numref}`Evidence %s <sec-the-dead-end-register>`*
- **MME ∥ TPC overlaps well; TPC ∥ DMA barely at all** — a shared-bottleneck effect, not dispatch order.
  → *{numref}`sec-the-max-rule-and-the-precondition-that-makes-it-true`*
- **Control the co-tenant.** A rate measured with an uncontrolled co-resident engine is a property of
  that recipe context, not the hardware; the inflation is large and routine. Measure solo, then in
  context. → *{numref}`sec-the-co-residency-effect-the-most-useful-worked-example-in-th`*

---

## Hardware pocket card → *{doc}`01-hardware`*

- **Engines:** TPC (elementwise / reduce / gather / casts / softmax / custom kernels) · MME (matmul
  only) · DMA (the HBM↔SRAM lanes) — **one transfer at a time per lane, lanes chosen per-transfer
  round-robin; you cannot steer a copy**.
- **Memory:** HBM · a shared on-die SRAM pool the compiler manages · **no L1/L2 data cache between HBM
  and SRAM** — reuse must be engineered, it does not happen automatically. Exact sizes and the address
  map are in the chapter; read them there, not here.
- **Bandwidth is size- and engine-dependent; a figure without its size is not a figure.** The TPC
  stream and the DMA engine have different envelopes, the DMA curve has two regimes, and below the
  small-tile point GEMV work loses bandwidth sharply — a **TPC** cliff, **not** a DMA curve.
  → *{numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`*
- **Eager `torch.copy_` is a TPC kernel, not the DMA engine** — compiled, the same op does use DMA.
  Check `args["HW event name"]`, not the op you called.
- **Cost models have different error signs**: the MME model is accurate, the DMA model is an optimistic
  lower bound and worse at small sizes, and the TPC model's clock and its bandwidth terms disagree — so
  the sign of its error depends on which term dominates. `dma_expected_duration` in a dump is a model,
  not a measurement. Neither is a neutral reference.
  → *{numref}`sec-the-cost-models-and-their-error-signs`*
- **Markers are not execution windows.** Only the TPC marker is a true start→halt span; MME and DMA
  markers self-overlap heavily — build every duration as a per-node merged union, labelled with Synapse's
  own `args["HW event name"]`, never a name heuristic.
  → *{numref}`sec-markers-and-what-a-duration-actually-means`, {numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rules 2–3*

---

## Writing a TPC kernel → *{doc}`02-tpc`*

- **The cost currency is the VLIW bundle, not the instruction** — the device retires about one bundle
  per cycle; one vector slot per bundle, so the floor is the vector-op count. Count bundles
  (`--tpc-asm-format=2`), never lines or mnemonics.
- **The shipping scheduler packs poorly.** `-mllvm --pre-RA-sched=vliw-td` on the `tpc-clang` line in
  the kernel's `build.sh` cuts bundle counts substantially at equal or higher instruction counts,
  bit-exact at kernel level — **model-level safety is NOT established**, and the flag reaches only the
  kernels we compile. → *{numref}`sec-the-shipping-scheduler-leaves-most-of-the-bundle-count-on-th`*
- **One vector register holds a fixed number of lanes, so cost is per register.** Per-element
  throughput scales with element width the other way. fp8 is native for logic/select/max, but an fp8
  **add** is several instructions — price fp8 arithmetic.
  → *{numref}`sec-vector-registers-and-dtype-rules`*
- **No wave, no warp, no occupancy: a TPC is single-context.** Only the asynchronous memory drain hides
  latency, so intra-TPC time is `MAX(ALU, memory)`, not a sum. Expose independent work **inside the loop
  body** (independent accumulators); a bigger `#pragma unroll` is *not* the lever and can be a loss.
  → *{numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`*
- **Read the listing, including operands** — a clean compile can emit the wrong access (`ld_l`/`st_l`
  local instead of `ld_g`/`st_g` global), and an instruction count cannot tell a live op from a
  dead-code-eliminated one. Compare `.text`, never `.o` md5. Per-launch overhead grows sublinearly with
  bundle count, so small-shape microbenchmarks mostly measure the residue, not the kernel.
- **Shipping a kernel: two artifacts, and the error message is the least informative part.** The device
  ELF is embedded as bytes by `objcopy -I binary`, so the glue's `extern` symbol is derived from the
  *input filename* — get it wrong and the link still **succeeds**, failing only at run time.
  `GC_KERNEL_PATH` is a colon list and **both** entries are load-bearing: the stock
  `libtpc_kernels.so` is needed for **any** `torch.compile` region, including one with no custom op in
  it. An **enabled** disk recipe cache cannot coexist with that list — the bridge's own env-flag
  validation rejects it — and that cache's key is a **constant**, so a rebuilt kernel is served the
  *stale* recipe. Gate bit-exactly on a value that is not 0 or 1, and prove the gate fails.
  → *{doc}`02-tpc`*

---

## Quantization landmines → *{numref}`sec-quantization-formats-and-their-hazards`*

- **Device fp8 is a finite subset of the encoding, and some byte patterns decode to ±inf/NaN — poison,
  created at decode, unrecoverable.** **CPU torch disagrees** about which patterns those are (it reads
  them as finite): fp8 reasoning from CPU behaviour computes the wrong poison set. Saturate at the
  device's own max finite, not the CPU torch reading.
  → *{numref}`sec-what-the-device-s-fp8-actually-is-settled`*
- **The standard fix — fp8 weights ×0.5, fp32 scales ×2.0 — is safe only on host/checkpoint tensors**,
  asserted structurally at load. On an HPU tensor the same expression is a no-op that preserves the
  poison (`inf × 0.5 = inf`).
- **The e8m0 NaN scale byte is not a value** — raise at load, never substitute a value. Checkpoints
  store scales as raw `uint8` exponent bytes more often than you expect; the loader must be
  dtype-aware.
- **fp4 (MXFP4): fold the per-block e8m0 scale into the fp8 exponent inside the dequant kernel** —
  `fp8_gemm_v2` has no block-scale input and is **2-D only**, so a batched expert GEMM is G calls. The
  fold is exact only within a bounded exponent range: guard at load with an assertion (zero runtime
  cost) and know the kernel's exactness boundary. The vendor `mxfp4_fused_weights` op is a drop-in only
  for a bf16-input, SILU-no-clamp, provably-in-range-scale model — **one out-of-range scale NaNs the
  whole layer**, and `block_size` is inert. Histogram your scales before choosing either path.
  → *{numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free`*
- **A green test is not evidence about the thing you think it tests**: a gate that cannot fail on the
  unfixed code, or whose oracle is produced by the code under test, is decoration. Require RED on the
  unfixed code first.

---

## Porting doctrine → *{doc}`10-porting`*

- **Prefill and decode bind on different resources, and the doctrine inverts.** Decode at bs=1 is
  **weight-read bound**: compute the byte floor from the config and checkpoint headers — *not* from a
  trace — and check the largest term before optimising (in our port attention projections, not the MoE,
  are largest). → *{numref}`sec-prefill-and-decode-bind-on-different-resources`*
- **Rank spans by removable bytes, not milliseconds.** `traffic amplification = port bytes ÷ model
  bytes`; a span already at the bandwidth envelope has only traffic headroom, and a milliseconds-ranked
  list hides exactly those spans. → *{numref}`sec-the-traffic-amplification-ratio-rank-spans-by-removable-byte`*
- **Replace spans, not kernels** — pull the slow contiguous span out and write different code computing
  the same result; validate per step by ulp histogram (there is **no ulp-based criterion across an
  accumulation** — unfalsifiable; use paired-differential fidelity). A signature mismatch is evidence
  about where you drew the boundary: widen the span. → *{numref}`sec-the-method-replace-spans-not-kernels`*
- **The MoE path is six materialising stages**, not four — the easy ones to miss are the scale gather and
  the `repeat_interleave` expand (a broadcast; even a stride-0 view materialises it).
  → *{numref}`sec-the-moe-path-is-six-materialising-stages-not-four`*
- **Batching a sparse model is a step function of the compiled bucket, ~flat in rows inside a bucket**
  (the routed-expert-union mechanism is refuted by direct test). Crossing a bucket is what costs.
  → *{numref}`sec-batch-size-1-on-a-sparse-model-does-not-amortise-the-way-a-d`*
- **Do not hide a mutation from the functionaliser.** A view-level ATen in-place write has a cheap
  compiled path; the same write inside an opaque op declaring `Tensor(a!)` on a large buffer materialises
  whole-buffer copies under `torch.compile`.
  → *{numref}`sec-an-in-place-write-costs-what-the-functionaliser-can-see-a-vi`*
- **Read a harness's environment before quoting its numbers** — a harness that sets env flags measures a
  configuration, not the product. → *{numref}`sec-the-porting-checklist`*

---

## Profiling: identity is a run-time decision → *{doc}`08-profiling`*

- **Set `TORCH_TRACE` and `DUMP_POST_GRAPHS` before the run** (plus a cold recipe cache — a warm cache
  yields an empty dump; `mkdir -p` the directory; per-rank directories under TP). A trace without them
  can never be attributed to code and no analysis repairs it: **discard and re-run**.
- **Collect CPU+HPU whenever you want attribution** — compile ids live in a CPU-side annotation; HPU-only
  drops every region span. Device durations are unaffected by CPU collection; what it corrupts is the
  host span and queue depth — the metrics that make a device-bound arm look host-bound.
- **Attribute launches (`launch_recipe`), never device events, to regions** — device events are
  asynchronous and mostly fall outside every host span. Key recipes by `recipeId`: `recipeName` is empty
  on almost every device event. On a stock bridge, region→recipe has no key at all (our fork adds one).
- **Pre-flight every trace**: a stale `HABANA_PLUGINS_LIB_PATH` makes the profiler start fail *silently*,
  yielding a trace with no device events that parses fine. Require `kernel` + `hpu_op` categories (and
  `Torch-Compiled Region` spans for attribution) before reading anything.
- **Declare the clip** for every per-step figure, and **gate the arm before quoting it** (enough ops
  outstanding, high enough device busy — otherwise INCONCLUSIVE, never a negative). **A zero count in a
  log is a claim about the instrument first** — check whether the emitter is env-gated before reading
  "never happened". → *{numref}`sec-four-traps-that-cost-runs`*

## The iteration workflow → *{doc}`09-iteration`*

A full model run costs minutes; a span harness costs seconds. **One attributed profile → pick a span
at a recipe boundary → compute the floor and its binding regime first (bytes / FLOPs / launches),
declared in writing → capture the span's bytes (inputs *and* state — KV cache, block tables, routing;
audit against the recipe's own tensor table) → gate on correctness *running the compiled region* →
check the harness is a proxy (recipe count, node mix, op counts, union vs. the profile) → iterate
reading time, union, op count, launch count and busy fraction together → confirm in situ once per
span.**

- A span smaller than the harness's own overhead measures the harness; a whole decode step is a valid
  span for *integration*, not exploration. Choose by share of the step, not by how cleanly a span
  extracts.
- **No tensor caches and no identity keys inside traced code** — a cache hit inside a traced region is a
  baked constant (the input is silently ignored), and `id(tensor)` / `tensor is x` is either a crash or
  *arbitrary* under dynamo. Thread tensors as graph arguments. A bit-exact gate on self-consistent
  inputs cannot detect this: the required case class is **same shape, different data**. The negative
  control must fail on the pre-fix code.
- Eager is not a cheaper version of the compiled program — it is a different one ({doc}`09-iteration`);
  a gate that never executes the compiled path cannot see that the compiled path exists. A confirmation
  that comes back flat is a result: the span was not on the critical path, or the change moved cost into
  the host term.

---

## The SRAM → *{doc}`01-hardware`*

**You cannot place a tensor in SRAM from your own code — placement is the graph compiler's decision.**
`synDeviceMalloc` at an SRAM address returns `synSuccess` and hands back DRAM; a TPC kernel has 32-bit
pointers, so a hardcoded 64-bit address compiles to a *local-memory* access that appears to work and can
fault the card asynchronously; `AuxTensor.sramAlloc` is a dead field. **The claim is scoped to the
Synapse graph API.** At the SCAL/descriptor level SRAM is just an address: a direct-SCAL plan passes
`rt_.sram_base()` as an MME operand or TPC tensor base ({doc}`04-scal`). A third route, not a
refutation of the graph-API rule.

- **Eligibility is graph structure, not requests**: a tensor needs a *real compute producer* (a view does
  not qualify; one elementwise pass does), and construction decides — a single `bmm` gets its tile sliced
  into SRAM while per-expert GEMMs plus a `cat` silently get nothing, same shapes.
- **Populate or observe**: host DMA into the aperture works if the staging buffer comes from
  `synHostMalloc` (a plain heap buffer returns a distinct error code — a statement about the host side,
  not the device); a TPC can read/write a data-free **aux tensor** placed in SRAM under the scratchpad
  knob.
- **Observe, do not request**: gate on the placement line for the *specific operand*, on `maxRange.size`,
  and on `workspace_size` (a small constant = nothing materialised; more = a DRAM copy). The GC log is
  asynchronous and truncated at process start — poll a completed log delta or trust nothing.
- **What the pool is worth is measured on the TPC path, and the gain is small** — both arms land in the
  same per-core band, which points at the **engines**, not the memory, as the binding constraint
  (**INFERRED** — one SRAM point cannot settle it). The MME path — the only engine with the appetite to
  reach the pool's bandwidth — is unmeasured, and the compiler cannot yet feed it from SRAM without a
  staging copy. Read the numbers and their conditions in the chapter; do not anchor future investigation
  on any point figure. → *{numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`*
- **Safety: `synMemCopyAsync` does not validate addresses — copying past the SRAM aperture faults the
  card** (measured, DFA, hard reset required). Bound every sweep by `SRAM_BASE + SRAM_SIZE` read at
  runtime; check uncorrected-error counters before and after.
  → *{numref}`sec-safety-how-to-brick-a-card-and-how-not-to`*

---

## Devices, pinning, processes → *{numref}`sec-multi-device-pinning-and-concurrent-processes`*

- **One card has four disagreeing numberings** (module id, `hl-smi` index, local torch index, display
  row). Reason and pin in **module ids**; a module is acquired **exclusively** — a pin set must be a
  partition, and a second requester of a held module fails loudly. `HLS_MODULE_ID` is the pin (read
  lazily at acquire; settable after import but before the first HPU tensor); `torch.hpu.set_device(i)` as
  the first HPU call writes it. **`HABANA_VISIBLE_DEVICES` set inside a container is inert** — the
  container's device flags already chose the cards.
- That previous point is important. Module id, module index, and the naming of the /dev nodes are not
  necessarily related at all. Seeing /dev/accel5 tells you *nothing* about module IDs or indices.
- **No self-report API is reliable** (`current_device`, `tensor.device` all report 0); read the module-id
  env var. Unset = unpinned, not module 0.
- Concurrency between HPU jobs perturbs timing little, but **stagger launches** (simultaneous starts can
  lose a worker to the acquire race) and **never sample `hl-smi` during startup/teardown** (transient
  full-memory readings).
- `synStatus=8` and `synStatus 26` are **not diagnostic** — each arises from several causes. Retry, raise
  the GC log level, and bisect with `synchronize()` markers behind a default-off flag (swept before
  commit). Never `pkill -f` on a shared box.

---

## Dead ends — do not re-walk these → *{numref}`Evidence %s <sec-the-dead-end-register>`*

Two HPU streams for overlap · region coalescing alone · launch/sync/recipe counts as the lever ·
"remove the `cat`" · pre-dequantizing experts at load (HBM-blocked) · re-expressing a fused kernel in
native torch ops · "avoid custom ops" as a heuristic · a node-count census as a cost model (metadata
nodes are free on the device; small integer nodes can dominate — rank by engine × count × mean
duration) · `torch.stack([a, a], dim=-1)` in a benchmark (the same tensor twice) · profiling with CPU
activity when you need host/queue metrics · `**`-globbing `.graph_dumps` (hidden directory) · reaching
SRAM from user code · treating a `dynamic=True` request as a fix · a detector whose allow-list excludes
the default it must see.

---

## Measurement discipline — the short list → *{numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that`*

1. **Durations are unions; never sum event durations.** Recipe unions may be summed (recipes are serial);
   event durations may not. Sum per device, never across TP ranks.
2. **A marker duration is not an execution window** — merge per node per tid first.
3. **Never infer a mechanism from an identifier** — a name, guid, filename, or single record names
   nothing. Parse structured strings by field; cross-tabulate your filters.
4. **A result is overturned by adding a control, not a measurement** — a collinear corpus cannot be
   separated by more fits. Prefer the arm that differs in exactly one dimension. Pre-commit a falsifier
   for the claim the arm is about — and make sure the arm actually varies the quantity it is about.
5. **A precondition failure is INCONCLUSIVE, never a negative** — the achieved rate tracks device busy.
6. **Collect only the profiler activity you need** — CPU collection inflates host span; a host blocking
   in the allocator looks host-bound.
7. **Two counts differing by exactly the step / rank / layer count are one measurement at two
   normalisations** — compare the moments, not the counts.
8. **Two views of the same quantity are not two instruments** — name what each reading is a view of; an
   instrument that overwrites its own evidence is not an instrument (artifact paths carry run identity).
9. **State a number's derivation, not just the number** — a derivable figure can be re-checked in a
   minute.

---

**Tagging convention** as throughout: **MEASURED** / **source read** / **ASSUMED** / **INFERRED** /
**UNKNOWN** — see [README](README.md). The facts above are general to Gaudi 2 in *shape*; the figures
are in the chapters, with the conditions they were measured under. Where a number matters to your
decision, read the chapter and the conditions — not this file.
