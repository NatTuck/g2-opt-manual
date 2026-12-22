# Profiling

**Kind: method.** Profiling: the identity chain from a trace event to a source line, the identity
knobs that must be set before the run, the activity mode, the clip, how to collect, the traps that
cost runs, and the worked example.

**Read this before you take a profile you intend to act on.** A trace that cannot be joined to
recipes and then to code is a *timing* instrument, not a *diagnostic* one — and the join is decided
**before the run**, not during analysis.

**Evidence:** {doc}`evidence/08-profiling` carries the measurements, provenance tables, source
reads and the register of what this chapter does not establish.

Example code for this chapter lives in [`examples/08-profiling/`](examples/08-profiling/README.md).

---

(sec-markers-and-what-a-duration-actually-means)=
## Markers, and what a duration actually means

Every device event carries `args["HW event name"]` — Synapse's **own** per-event label. Use it.

**But the `dur` field on an event is not automatically an execution window.** The markers are not
all the same kind of thing:

| engine | marker | is `dur` an execution span? |
|---|---|---|
| **TPC** | `TPC_SPU_START_TO_SPU_HALT` | **YES** — a real start→halt span |
| **MME** | `MMEH_WB*_MON_TS_BIT1` | **NOT directly** — a *monitor timestamp* |
| **DMA** | `DBG_DMA_TRC_WR_DATA_LAST` | **NOT directly** — a *debug trace* beat |

⇒ **every MME or DMA `ms` figure taken from raw marker durations is a *marker* figure, not an
occupancy figure.**

**Measurements:** the self-overlap factors, the per-tid seriality numbers, the validity-gate
table, and the gap decomposition — {numref}`Evidence %s <ev-marker-duration>`.

### The MME's inflation is entirely *cross*-tid

The MME caveat is **weaker than it first looks**: the overlap is **between** the four MME tids, not
within one, so **the MME global union IS a defensible duration** — the marker route is a usable
rate measurement. What it measures is the **achieved rate in a given recipe context**, not a
hardware constant. The DMA caveat stands unchanged.

### The correct per-queue seriality statistic

If you want to know whether a queue's record is a serial execution record, **merge per node
first**:

```
seriality  =  Σ_nodes | merge(node's events on this tid) |  ÷  | union(all events on this tid) |
              1.0  =  a serial execution record
```

> **Marker-beat packing is NOT engine seriality.** The naive statistic (summed durations ÷ union)
> measures how densely a node's marker *beats* pack inside its own window — a property of the
> **recording**, not the engine. Also note the converse trap: a **queue-occupancy span is serial per
> queue too**, so passing a seriality test does not prove you are looking at an execution window.

### The validity gate: never quote a rate from a starved arm

The achieved MME rate **tracks device busy**; the collapse is **queue starvation**, not a hardware
property. ⇒ **an arm whose queue was empty cannot produce a negative result — it produces
INCONCLUSIVE.** Assert `pending ≥ 2` **and** `device_busy ≥ 80 %` in every timing arm, and
self-test the assertion.

### The union leaves a gap — decompose it by hole width before you call it communication

`merged` is an occupancy, so it is always **less** than the step period, and the difference is the
part of the step in which **no engine was executing**. The first inference a reader makes — "the gap
is communication" — is the one to test, and testing it costs no device: merge the device intervals,
take the complement, and histogram the holes **by width**.

| hole width | what it is | scales with |
|---|---|---|
| **< 50 µs**, tens of thousands per step | inter-descriptor turnaround | **op count** — launch granularity, not communication |
| **50 µs – 1 ms**, tens to a few hundred | host-side stalls between submissions | submission structure |
| **> 1 ms**, a handful | dependency, host or collective stalls — the only bucket where "communication" can hide | — |

**The alignment test is what decides the last row, and it needs a null.** A per-layer collective on
the critical path shows **~one aligned hole per layer**, where "aligned" must mean aligned in **both
start and width** across the ranks that take part. With ~20,000 holes per step a ±50 µs start
tolerance matches almost anything by chance, so an observed alignment rate means nothing without the
rate obtained from holes drawn at the same density.

**And a capture with no NIC engine rows cannot see communication at all.** "No engine in flight"
must never be read as "waiting on the network": it is the absence of an event, not the absence of
work.

[`gap_histogram.py`](examples/01-hardware/gap_histogram.py) does all of this from a trace you already
have, CPU-only. Its `--selftest` proves the alignment test can see alignment when it is there, and
a control on it earned its place: the first version double-subtracted the start from the width and
reported 0 % aligned on both populations.

---

(sec-profiling-setup)=
## Profiling setup

**Device events require a host-profiler shim.** Without it, `synProfilerStart` fails *silently*
and your trace contains only `cpu_op` / `privateuse1_runtime` events — **no `kernel`, no
`hpu_op`** — which looks like "the device did nothing" rather than like an error.

- The shim is loaded from the path in **`HABANA_PLUGINS_LIB_PATH`**.
- Point it at the path the image actually ships (commonly
  **`/opt/habanalabs/habana_plugins`**, also set in `/etc/profile.d/habanalabs.sh`).
- **The failure mode is a stale path.** A path that no longer exists makes the profiler start fail
  silently — you get a trace, it parses, and it is missing every device event.

**Pre-flight every trace.** Before trusting any trace, run a ~20-line probe that does a known
small matmul under the profiler and prints a histogram of event categories. If you do not see
`kernel` and `hpu_op` in the histogram, the shim is wrong and nothing downstream is worth
reading. See [`examples/01-hardware/devprobe.py`](examples/01-hardware/devprobe.py) — it is short
enough to read in full.

**One more trap, same family:** collecting **CPU** activity alongside HPU activity inflates the
trace's host span, which makes a device-bound arm look host-bound.

**But "profile HPU-only" is not the whole rule, and read literally it costs you the profile's
usefulness.** Device durations are unaffected by CPU collection. What CPU collection corrupts is the
**host span and queue depth**. And HPU-only collection **drops every compile id**, because
`Torch-Compiled Region` is a CPU-side dynamo annotation — so an HPU-only trace cannot be joined to
the code that produced it at all.

**Measurements:** the stale-path incident, the host-span inflation, and the activity-mode table —
{numref}`Evidence %s <ev-profiling-setup>`.

⇒ **Three cases, not one rule:**

| question | activity | why |
|---|---|---|
| device **durations / unions** | either — they agree | measured in the table above |
| **host span, queue depth, overlap** | **HPU-only** | CPU collection inflates these |
| **attribution to code** | **CPU + HPU, always** | the compile id lives in a CPU annotation |

**{doc}`08-profiling` is about the third row** — the identity chain from a trace event to a source
line, the knobs that must be set *before* the run, and the traps that silently break the join.
**Read it before taking a profile you intend to act on.**

---

(sec-the-failure-measured)=
## The failure, measured

**⇒ The rule this chapter exists to state: identity is a run-time decision. A profile taken without
the identity knobs cannot be repaired by any amount of analysis.**

The map from compile id to source line is *not* in the trace and is **unrecoverable afterwards** —
it is written by dynamo during the run, as a side effect. A run without `TORCH_TRACE` produces a
trace full of region spans and compile ids that can never be named.

**Measurements:** the two archived traces (E4 and W0) that show the difference —
{numref}`Evidence %s <ev-identity-failure>`.

---

(sec-the-chain-and-which-legs-are-keys)=
## The chain, and which legs are keys

```
device event --(recipeId)--> recipe --(recipeName)--> post-graph dump --> node types / engines
     ^
     |
 launch_recipe (inside the region span) --(pairing)--> enqueueWithExternalEventsExt
     |
     +--(containment)--> compile id --(TORCH_TRACE)--> file:line:function
```

| # | leg | key | availability |
|---|---|---|---|
| 1 | device event → **recipe** | `args["recipeId"]` / `recipeHandle` | **always present** on engine-labelled events |
| 2 | device event → **node** | event `name` = dump node `name` | **always present**; joins exactly, but only within one run (names embed per-run ids) |
| 3 | recipe → **dump** | `args["recipeName"]` = the dump's `graph_name`; or `recipeId` = the dump header's `recipe_debug_id` | present — but `recipeName` is usually empty, so key on the id, not the name |
| 4 | launch → **region** | **containment** in a `Torch-Compiled Region` span | computable from the trace alone — **but only for the launch, never the device event** ({numref}`sec-attribute-the-launch-never-the-device-event`) |
| 5 | region → **code** | `Torch-Compiled Region: <compile_id>` → `TORCH_TRACE` `compilation_metrics` → `co_filename:co_firstlineno:co_name` | **only if `TORCH_TRACE` was set before the run** |

Legs 1–3 are **keys**. Leg 4 is containment. Leg 5 is a key that only exists if you paid for it.
**The leg that breaks in practice is 5**, and it breaks before the profile is taken.

**Measurements:** the coverage counts behind each leg's availability column —
{numref}`Evidence %s <ev-identity-chain>`.

(sec-attribute-the-launch-never-the-device-event)=
### Attribute the LAUNCH, never the device event

A device event is **asynchronous**: it does not execute inside the host span that enqueued it.
Attributing device events to regions by timestamp containment therefore fails. The object to
attribute is the launch (`launch_recipe`), which runs on the same thread as the region annotation.

**And a host-side annotation can be silently dead on this profiler.** `torch.autograd._profiler_enabled()`
stays **`False`** when the profiler is the HPU light activity profiler
(`register_habana_light_activity_profiler`, `PT_PYTORCH_PROFILER_USE_KINETO=1`), so a span helper
**gated on it returns a no-op and appears in no trace** — while unconditional
`torch.profiler.record_function` spans around it appear normally. **Use the engine's own
"annotations enabled" flag, not the torch predicate — and always assert the span actually appears
in the trace before you rely on it.** An annotation you never checked is an instrument you do not
have.

(sec-the-one-leg-with-no-key-at-all-region-recipe)=
### The one leg with no key at all: region → recipe

`launch_recipe` carries **no args** — no handle, no id. `LaunchRecipe` (the runtime-thread
submission) also carries no args. So region → recipe has to be **paired**, and the pairing is only
sound when the two host streams are 1:1.

**So on a real model this leg is currently unavailable, and a tool that produces a confident table
anyway is lying to you.** Emit `<ambiguous>`. Until the join exists, `attribute_chain.py` verifies
the 1:1 property and refuses when it does not hold.

**The identity is already in the process — it is being filtered out.** The bridge annotates the FX
graph name on the Python thread, inside the region span (`GraphExec::launch`,
`habana_eager/graph_exec.cpp:794`), and the profiler drops it because its `mandatory_events` list is
a regex set that no graph name matches (`backend/profiling/kineto_activity_profiler.cpp:517`). The
name in the post-graph dump is that same FX name with **one substitution** — `jit` → `syn`
(`backend/kernel/hpu_habana_launch_op_pt.cpp:247-248`) — plus a compile-time suffix
(`get_unique_recipe_name`, `backend/synapse_helpers/graph.cpp:643`). So the join is reachable with
two small edits and no new plumbing: let the annotation through the filter, and emit the
substituted name.

**Our fork closes it, and it is verified.** <https://github.com/NatTuck/gaudi-pytorch-bridge>,
branch `gaudi2-profiling-identity` (off upstream `v1.24.2`). Two changes: let the graph-name
annotation through the filter, and emit the `jit`→`syn` form at `GraphExec::launch`. With those,
the leg becomes a **key join** — measured on a three-block program here, and on a 40-layer
MoE at 89.4 % coverage in {numref}`sec-the-real-model-40-layers-256-experts-89-4-attributed`:

**Measurements and the join's output:** {numref}`Evidence %s <ev-region-recipe>`.

The same branch also carries a **build fix** the profiler work depends on: `cmake/Targets.cmake`
applied `-pie` to every target including shared libraries, which makes `ld` link a PIE *executable*
(`Scrt1.o: undefined reference to 'main'`, then every legitimately-undefined symbol becomes a hard
error). Guarding it on target type is what makes the backend link at all here. **The earlier belief
that this needed cmake 3.31.6 was wrong** — the flag was the cause, and 4.4.x builds it fine.

**On a stock, unpatched installation this leg is still unavailable**, so `attribute_chain.py` keeps
its fallbacks and still refuses (`AMBIGUOUS`) rather than guessing.

---

(sec-the-device-event-s-own-name-may-be-an-ordinal-not-a-name)=
### The device event's own name may be an ORDINAL, not a name

The chain above resolves a *launch* to a region. There is a second question — **which graph node is
this device interval?** — and on a real model the obvious answer fails for most intervals: generic TPC
kernels appear in the trace only as **`TPC_SPU_START_TO_SPU_HALT <N>`**. A name lookup on that finds
nothing, and the conclusion *"99 % of device time is in unnamed kernels"* is then an **artifact of the
lookup, not a property of the step.**

**`<N>` is resolvable.** It is the index of the node within **that recipe's own TPC node list ordered
by `exec_order_idx`** — and the `.post.json` dump carries everything needed, per node: `engine`,
`guid`, `exec_order_idx`, `num_of_ROIs`, `tpc_working_engines`.

**The validity test is what makes it a check rather than a guess:**

```
num_of_ROIs × len(tpc_working_engines)  ==  the interval count observed in the trace
```

**Measurements:** the two independently verified mappings and their cross-checks —
{numref}`Evidence %s <ev-ordinal-name>`.

> **⇒ Any profiling recipe that reports a large "unattributed" share should be suspected of this
> lookup failure first**, before it is read as a property of the workload. The 89.4 % attribution in
> {numref}`sec-the-real-model-40-layers-256-experts-89-4-attributed` is a *Qwen* figure on a *1:1* mapping; it does not transfer to a model whose TPC work is
> dominated by generic kernels.

---

(sec-the-identity-knobs-set-before-the-run)=
## The identity knobs — set before the run

```python
# BEFORE `import torch`. Both are read early and neither can be set afterwards.
os.environ["TORCH_TRACE"] = spec_dir          # compile id -> file:line:function
os.environ["DUMP_POST_GRAPHS"] = dump_dir     # one JSON per compiled graph, per-node engine field
os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = f"{cache_dir},false,8192,false"   # cold => graphs get built
```

- **`TORCH_TRACE` is the one people omit**, and its absence is the difference between the two rows in
  {numref}`sec-the-failure-measured`. It costs **disk, not time**: ~450 MB per arm measured (5.89 GB
  across 13 arms), so it is a data-management decision as well as a profiling one.
- **A cold recipe cache is a precondition, not a nicety.** A recipe deserialised from the cache is
  never re-dumped, so a warm cache gives an **empty dump** that reads as "nothing compiled".
- **`mkdir -p` the dump directory.** If it does not exist the compiler treats the path as a **file**
  — one run here turned it into an 18,114-byte file and the *next* run died on `makedirs`.
- **Per rank.** With TP > 1, rewrite `DUMP_POST_GRAPHS` per rank before the first compile; a shared
  directory reproduces the compiler's own race (`synStatus 26`).

**A run without `TORCH_TRACE` is discarded and re-run, not analysed.** That is a gate, not advice:
an unattributable trace costs more in wasted analysis than the run costs to repeat.

---

(sec-the-activity-mode-is-a-decision-with-three-answers)=
## The activity mode is a decision with three answers

`ProfilerActivity.HPU` alone **drops every compile id**, because `Torch-Compiled Region` is a
CPU-side dynamo annotation. The trace still times the device perfectly — it simply cannot be
attributed.

**Device durations are unaffected** by including CPU. What CPU collection *does* corrupt is the
**host span and queue depth**, which is what makes a device-bound arm look host-bound.

**Measurements:** the identical-run comparison and the per-engine table — {numref}`Evidence %s <ev-activity-mode>`.

⇒ **Split the old rule into three:**

| question | activity | why |
|---|---|---|
| device **durations / unions** | either — they agree | measured above |
| **host span, queue depth, overlap / concurrency** | **HPU-only** | CPU collection inflates these |
| **attribution to code** | **CPU+HPU, always** | the compile id is a CPU annotation |

For most work the answer is therefore **CPU+HPU**, and the "profile HPU-only" rule should be read as
"do not quote host-side numbers from a CPU+HPU trace", not "never collect CPU".

---

(sec-the-clip-you-must-declare)=
## The clip you must declare

Every per-step figure in this manual depends on a **clip**, and the manual has never defined one.
State it in the artifact, because two counts of the same thing that differ by the step count are one
measurement, not two ({numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 8).

The convention used here:

```text
steps = count of `python_function` events whose name ends in "_execute_model_generic"   # or 1
```

and then every per-step figure is `total / steps` over an explicitly named window (steady state only
— exclude warm-up and compilation). **A per-step number without its clip is not a number.**

---

(sec-collect)=
## Collect

**Which API you use depends on whether the model runs in-process or under an engine that owns the
device.** Getting this wrong costs a full model load before it fails.

(sec-a-standalone-program-you-own-the-device)=
### A standalone program (you own the device)

```python
from torch.profiler import ProfilerActivity, profile

acts = [ProfilerActivity.HPU, ProfilerActivity.CPU]      # CPU included => compile ids survive
prof = profile(activities=acts, record_shapes=False)
prof.start()
...                                                       # steady-state window only
torch.hpu.synchronize()
prof.stop()

# ONE workaround, required on torch 2.13 / Habana 1.24.2 (see the export-bug section):
prof.profiler.export_chrome_trace(path)                   # torch's own export passes 3 args; the shim takes 2
```

(sec-a-vllm-run-the-engine-owns-the-device-the-common-case)=
### A vLLM run (the engine owns the device — the common case)

**Do not use the block above.** With vLLM's multiprocess engine the device is owned by the
`EngineCore` child, and any HPU-side call from the parent process dies:

```
RuntimeError: synStatus=8 [Device not found] Device acquire failed.
```

That is not specific to the profiler. It fires for `prof.start()`, for
`torch.hpu.mem_get_info()`, for `torch.hpu.synchronize()` — for anything that tries to acquire the
device in the parent. **Nothing HPU-side may run in the parent process.** Drive the profiler through
vLLM, which runs it in the worker that holds the device:

```python
import os
os.environ["VLLM_TORCH_PROFILER_DIR"] = prof_dir   # where the worker writes the trace
os.environ["VLLM_HPU_PROFILER_ACTIVITY"] = "1"     # device events; both names read by hpu_worker.py
...
llm = LLM(model=..., max_model_len=...)
llm.generate([prompt], sp)                          # warm-up: this is where compilation happens
llm.start_profile("identity")                       # runs in the worker
llm.generate([prompt], sp)                          # steady-state window
llm.stop_profile()
```

Two consequences worth stating:

- **`Torch-Compiled Region` spans still arrive**, because the worker collects CPU activity — so the
  attribution chain is intact. This is the same requirement as {numref}`sec-the-activity-mode-is-a-decision-with-three-answers`, satisfied by the worker's own
  activity configuration rather than by your `ProfilerActivity` list.
- **The warm-up generate must be outside the window.** With a cold recipe cache the first generate
  compiles the model; profiling it measures compilation.

**Pre-flight every trace** with `devprobe.py` ({numref}`sec-profiling-setup`): require `kernel` and `hpu_op` in the category
histogram, and — for an attribution trace — require **`Torch-Compiled Region` spans**. A trace that
has device events and no region spans is unattributable; say so and stop.

**And gate the arm before quoting it** (`pending ≥ 2`, `device_busy ≥ 80 %`, {numref}`sec-markers-and-what-a-duration-actually-means`).

---

(sec-four-traps-that-cost-runs)=
## Four traps that cost runs

(sec-an-export-bug-on-this-build-and-a-second-one-that-we-suspect)=
### An export bug on this build, and a second one that we suspected and then RETRACTED.

(a) `tensorboard_trace_handler` raises `TypeError: takes 2 positional arguments but 3 were given` —
torch 2.13 calls `export_chrome_trace(path, metadata)` while the Habana shim at
`activity_profiler.py:63` and `:195` defines `(self, path)`. It fires **at profiler exit**, after the
window has completed, so the run is lost. Call the wrapped profiler's method directly:
`prof.profiler.export_chrome_trace(path)`.

**This is not a convenience-handler problem — it blocks profiling a vLLM run outright.** vLLM's own
`start_profile()` path calls the same method in the worker, so a `vllm` profiling run dies with the
same `TypeError` *after* a full model load. Two ways out: install the fix in the environment (our
fork carries it, {numref}`sec-the-one-leg-with-no-key-at-all-region-recipe`), or drive the profiler
yourself in a standalone process ({numref}`sec-a-standalone-program-you-own-the-device`). **The fix
has to be in the interpreter that runs the worker**, not only in a fork you have checked out — a
fork does not change what `import` resolves to.

(b) **RETRACTED.** An earlier version of this section claimed a second defect: that the exporter
needs the output file to pre-exist. **We could not reproduce it.** **Do not add a
pre-create-the-file step on the strength of it.** *The claim is kept here, marked, rather than
deleted: a retracted incantation is worse than no incantation, because the next reader cannot tell
whether it is load-bearing.*

If you *do* see `output_json.cpp: Failed to open … No such file or directory` followed by a
`json.exception.parse_error … empty input`, check first that the output **directory** still exists —
that is the cause we could reproduce, and it is a property of the environment, not the library.

**Measurements:** the incident details, the retraction's evidence, and the other three traps —
{numref}`Evidence %s <ev-traps>`.

(sec-the-dumps-land-in-a-dot-directory)=
### The dumps land in a dot-directory.
`DUMP_POST_GRAPHS=<dir>` writes to
`<dir>/.graph_dumps/`, so a non-recursive `listdir` reports **0 files** while the dumps sit one level
down, and `glob("**")` **skips hidden directories entirely**. Use `os.walk`.

(sec-sum-versus-union-flips-the-answer)=
### Sum versus union flips the answer.
Summing per-engine durations over-counts a replicated engine; the **union** is the right reduction.
{numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 1.

**And the same rule bites the arithmetic that *reports* coverage.** The unexplained residual must
not be computed by **subtraction**: `union(A) + union(B) ≥ union(A ∪ B)`, because two disjoint
*event sets* still overlap in *time* — so subtracting sub-unions from a total is the
sum-versus-union error wearing a different hat. The unexplained bucket has to be **its own union**,
computed over the events that belong to it, and the coverage line must state that its buckets do
not sum to 100 % because they are unions.

**A coverage figure is the one number that makes an attribution table self-auditing** — it is what
tells you a table is missing a third of the step. So it has to be right, and it has to be reported
rather than implied.

(sec-with-a-multiprocess-engine-nothing-hpu-side-may-run-in-the-p)=
### With a multiprocess engine, nothing HPU-side may run in the parent.
Three instances, all the same root cause — the `EngineCore` child owns the device and the parent has
no HPU context: `torch.hpu.mem_get_info()`, `torch.hpu.synchronize()`, and `prof.start()` each die
with `RuntimeError: synStatus=8 [Device not found] Device acquire failed.`

So a profiling harness for a vLLM run cannot be "wrap `llm.generate()` in a `torch.profiler` block".
It must go through `llm.start_profile()` / `llm.stop_profile()` ({numref}`sec-a-vllm-run-the-engine-owns-the-device-the-common-case`), and any device statistics
you want must come from the worker's own reporting (or from `hl-smi` outside the process), never from
the parent. This is the same constraint the worker's own `mem_stats` documents: *the parent has no HPU
context, and initialising one there reserves the device and breaks worker init.*

---

(sec-the-worked-example)=
## The worked example

`examples/08-profiling/` carries a program built so the answer is known in advance — three blocks,
one engine each, each its own `torch.compile` region, called from an **uncompiled** driver.
`attribute_chain.py` prints the attribution table and then **verifies it**: each block's dominant
engine, measured, is compared against the engine the code was written to use.

The node types are the independent confirmation: the two GEMMs appear as two `GEMM` nodes, the four
elementwise ops **fuse to one** TPC kernel, and the copy block is one `DmaMemcpy` plus the `add`
broadcast. **Read the dump, not just the engine mix** — a fused kernel and four kernels are the same
engine and a different cost.

**Measurements:** the three-block table, and the 40-layer MoE run — {numref}`Evidence %s <ev-worked-example>`.

(sec-the-real-model-40-layers-256-experts-89-4-attributed)=
### The real model — 40 layers, 256 experts, 89.4 % attributed

The toy proves the mechanism. This proves it at scale, and it is the run that makes the chain worth
having. **`Qwen/Qwen3.6-35B-A3B-FP8`** on one Gaudi 2: 35 GB of weights, 40 layers, 256 experts with
8 active, profiled through `llm.start_profile()` ({numref}`sec-a-vllm-run-the-engine-owns-the-device-the-common-case`) with `TORCH_TRACE` and
`DUMP_POST_GRAPHS` set and a cold recipe cache.

**Read those rows and check them against what the model is.** A 256-expert decode should spend most
of its time in the fused MoE, then in the decoder layer, then in the gated-delta-net chunk kernel —
and it does. That agreement is the validation; a join that mis-attributed would not produce it.

**Three honest caveats, because this is one run:**

- **The mapping was 1:1 in this window.** The tool handles the one-to-many case (it carries
  `{compile id → set of recipes}`, and prints the shape of the mapping precisely so a 1:1 run is
  distinguishable from a hidden many-to-many), but **this run did not exercise it**.
- **33 compile ids but only 23 mapped.** The other 10 launched no recipe the tool could match — worth
  understanding before the numbers are quoted as complete.
- **Timing is not comparable to anything.** Cold cache, graph dumping and CPU collection all distort
  it. This run is for identity.

(sec-two-more-keys-available-from-the-backend-metrics)=
### Two more keys available from the backend metrics

With `PT_HPU_METRICS_GC_DETAILS=1` and `PT_HPU_ENABLE_CACHE_METRICS=1` (set before the metrics module
is imported), `habana_frameworks.torch.hpu.metrics.metric_global(name).stats()` returns, per compile:

```
graph_compilation.recipe = [('.graph_dumps/graph_0000_…_3', 9083), ('.graph_dumps/graph_0001_…_4', 161102)]
recipe_cache  = RecipeHit {cache_hash: n}, RecipeMiss {cache_hash: n}
```

`graph_compilation.recipe` carries the **`graph_name`** — the same string as the trace's `recipeName`
— plus that graph's **compile duration in µs**, so "which recipe is expensive to compile" is a
lookup. `recipe_cache` keys on the **cache hash** (the `.recipe` filename in the cache directory),
which is a third identifier space. `stats()` returns a **list of pairs**, not a dict.

> **⚠ A recipe's identity is NOT its graph name, and the difference bites on a cache hit.**
> `GraphExec::m_graph_name` is the **lowering's** name — `parent_graph_name` with `_fx`→`_jit` plus
> `"_" + recipe_id` — and **on a recipe-cache hit the recipe keeps the name it was first compiled
> under.** So the name in the trace and the name a fresh compile would produce **diverge**, and a
> join built on dump names **resolves only the recipes that were compiled fresh in that run**. **The
> only object that knows a recipe's real identity is its `recipe_handle`** — so if a join goes
> missing on a warm cache and works cold, this is why.

**Source read and measurements:** {numref}`Evidence %s <ev-backend-metrics>`.

---

**Tagging convention** as throughout: MEASURED / source read / ASSUMED / INFERRED / UNKNOWN, see
`README.md`. The figures behind this chapter are from one 4-AIP Gaudi 2 container, torch 2.13.0 /
Habana 1.24.2, driver 1.24.2 — and the export bug in {numref}`sec-an-export-bug-on-this-build-and-a-second-one-that-we-suspect` is **version-specific** (reported
upstream as `HabanaAI/gaudi-pytorch-bridge` issue 23); check it before assuming the workaround is
still needed. {numref}`sec-an-export-bug-on-this-build-and-a-second-one-that-we-suspect` also records a **retracted** claim, deliberately kept visible.

**What this chapter does not establish:** {numref}`Evidence %s <sec-what-this-chapter-does-not-establish-2>`.
