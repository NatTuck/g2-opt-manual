# Overlap and submission structure

**Kind: method.** Overlap and submission structure: the four-condition overlap law, why "customness"
is not the discriminator, region strategy, the `MAX` rule, the co-residency effect, the validity
gate, measurement discipline, and the checklist.

**This chapter assumes {doc}`01-hardware`** — the engines and their tid windows, the DMA queues,
memory, bandwidth-with-its-size, the cost models and their error signs, markers, and device
pinning. Where this chapter needs one of those facts it restates only what the argument requires
and points at {doc}`01-hardware` for the full treatment.

**The short version:** **overlap on Gaudi 2 is not a hardware property you get for free, and it is
not a property of the *ops*. It is a property of the *submission structure* your compiler
produced.** Most "it didn't overlap" outcomes are structural and fixable; most "it overlapped"
claims are measurement artefacts until proven otherwise.

**Evidence:** {doc}`evidence/07-overlap` carries the measurements, provenance tables, source
reads and the register of what this chapter does not establish.

Example code for this chapter lives in [`examples/07-overlap/`](examples/07-overlap/README.md).

(sec-the-four-condition-overlap-law)=
## The four-condition overlap law

Define the measurement first, because the law is stated in terms of it:

```
CROSS = Σ(unions of each engine family) − union(all families)      [ms/step]
```

`CROSS` is the literal time the engine families' execution windows intersect. `CROSS = 0` means
disjoint; `CROSS > 0` is real concurrency. Build each `union` by **merging intervals**, never by
summing durations ({numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that`, rule 1). Family membership is by device kernel name: MME = `GEMM`/`gemm`,
DMA = `DmaTranspose`/`DmaMemcpy`/`transpose_dma`/…, TPC = everything else.

> ### The law
> **`CROSS > 0` iff ALL FOUR hold:**
> 1. **ONE Synapse submission** for the whole group (`Launch`/step == 1);
> 2. the groups are on **different engines**;
> 3. there is **no dataflow edge** between the groups — **and, for a same-engine elementwise
>    edge, no fusion** (see the split below);
> 4. the groups' **durations are comparable**.
>
> **Miss any one and `CROSS` is exactly `0.0000`.**

| edge | what it lowers to | how to see it | what it costs |
|---|---|---|---|
| **cross-engine** | a **monitor on the producer engine's sync object** — the consumer's queue entry waits until that engine's counter reaches a threshold | the compiler's sync-scheme log prints, on the consumer, `Dependencies (monitors): Wait on type: <ENGINE> to reach (>=) sig-val: N`; an independent node prints `Dependencies (monitors): none` | **a runtime dependency** |
| **same-engine, fusable elementwise** | **fusion into ONE kernel** | the graph dump shows a single `fused_kernel_<hash>_<n>_<dtype>` node where the unfused body had two | **not a wait at all** — the win is a saved memory pass |

**Why the split matters for a port.** A cross-engine edge is fixed by removing the dependency or by
accepting a wait. A same-engine elementwise edge is fixed by *code generation*: it is usually a
**win**, and "avoid the edge" is the wrong move.

**One refinement, because it changes how you use the list.** Conditions 1–3 have a **total**
failure mode: violating any of them gives exactly `0.0000`, not a reduced value. Condition 4 is
**different in kind** — it is a **detectability** condition on `CROSS`, not an existence condition: a
small group does hide, but the `CROSS` it produces is small enough to be indistinguishable from a
violation of 1–3, so it reads as **small and non-discriminating rather than zero**. Read 1–3 as "if
violated, there is no overlap"; read 4 as "if violated, you have not measured anything either way".
Condition 4 is therefore a requirement on the *experiment* as well as on the code.

**Label the observable, though, because condition 4 is dual.** For **wall-clock absorption** it is an
**existence** condition: a badly mismatched pair saves nothing measurable, indistinguishable from a
violation of 1–3, and absorption only plateaus once the TPC is about a third of the MME. Both
readings hold at once (a pair can have intersecting windows and still save nothing, if both legs are
HBM-bound), which is exactly why they need separate labels.

**Measurements:** the matched pairs behind the refinement, and the ratio-versus-absorption table —
{numref}`Evidence %s <ev-condition-4-absorption>`.

### The evidence

**Measurements:** every arm whose `CROSS` rises above the harness noise floor, the pooled tally of
single- versus multi-submission arms, the per-arm `CROSS`/`Launch` table, the cross-engine and
same-engine forms of condition 3, and the 2026-10-12 re-measurement with its tested nulls —
{numref}`Evidence %s <ev-overlap-law-arms>`.

### Condition 4 is not decoration — it is what makes the experiment a test

An overlap experiment in which one group is a small fraction of the other's duration cannot detect
anything: even perfect overlap saves only that fraction. This is the single most common way to run a
*correct-looking* experiment and get a **false zero**. Size-match your groups before you conclude
anything.

**Measurements:** the two matched pairs — one discriminating, one not — {numref}`Evidence %s <ev-condition-4-absorption>`.

### Condition 3, isolated

The cleanest evidence for the dataflow condition is a pair in which exactly one recipe is ever in
flight (`torch.hpu.synchronize()` before **every** call), so cross-step pipelining is impossible:
same ops, same shapes, same submission count, one edge. Independent body: the TPC is *entirely*
hidden. Dependent body: the union equals the sum of the families.

**Measurements:** both bodies, normalised per call — {numref}`Evidence %s <ev-condition-4-absorption>`.

### What a dependency is enforced *on* — a byte range, not a node

Condition 3 says "no dataflow edge". It is worth knowing exactly what the compiler does when there
*is* one, because the granularity is **finer than the graph**.

**The dependency is computed from byte ranges, so it is per (consumer, *overlapping byte-range*) and
resolved to a producer activation** — not per node, and not per tensor. The consequence to carry is
that **partial consumption is real, and the compiler arranges it**: one producer node can be waited on
at two different granularities by two consumers, chosen by the ROI overlap.

**The practical rule: do not price a dependency in wall clock; price it in execution windows**
(`CROSS`, above). The per-edge handoff is below the resolution of a wall-clock timer, and an
independent pair can already measure *more* than the sum of its two solo times.

**Measurements and source read:** the sync-scheme log, the semaphore encoding, the counter width and
its wrap, the two-granularity example, and the wall-clock bound —
{numref}`Evidence %s <ev-dependency-enforcement>`.

### How to check each condition

| condition | check |
|---|---|
| 1. one submission | `Launch`/step == 1 **and** all your ops carry the **same** `recipeHandle`. `LaunchRecipe` alone is not enough ({numref}`sec-the-objects-and-the-one-word-that-matters`). |
| 2. cross-engine | read the per-node `engine` field in the graph dump ({numref}`sec-the-instrument-dumppostgraphs`). Do **not** infer the engine from an op name. |
| 3. no dataflow edge (and, same-engine, no fusion) | read the FX graph / JIT IR and confirm the nodes' operand sets are disjoint. Note that an edge can exist *only* through buffer reuse or aliasing — check for that too. Then read the compiler's **sync-scheme log** (`LOG_LEVEL_ALL=1`, category `SYNC_SCHEME`): a cross-engine edge shows up as `Dependencies (monitors): Wait on type: <ENGINE> to reach (>=) sig-val: N` on the consumer, and an independent node shows `none`. This is the structural check — it needs no profiler. Same-engine, look for a single `fused_kernel_*` node instead. |
| 4. comparable durations | measure each group **solo** in the same context ({numref}`sec-the-co-residency-effect-the-most-useful-worked-example-in-th`) and confirm the ratio is within ~2×. |

### A caution about "`union(all) == union(TPC)`"

That equality is *also* consistent with cross-step pipelining (step *k*'s MME hiding under step
*k+1*'s TPC). The interval structure rules it out: in the overlapping arm **each MME block nests
inside the TPC block of the same index**, with zero straddles — under cross-step pipelining an MME
block would straddle two TPC blocks. **Any future claim of intra-graph overlap should carry either the
interval nesting or an isolated single-shot run.**

**Measurements:** the nesting check, and the 2026-10-13 ratio table with its unresolved residual —
{numref}`Evidence %s <ev-condition-4-absorption>`.

---

(sec-customness-is-not-the-discriminator-and-this-trap-is-worth-a)=
## "Customness" is **not** the discriminator — and this trap is worth a whole section

A rule that circulated in our own project was: *"a custom op on either side of the pair forces
`CROSS = 0`."* It is **false**, and it is false in the most instructive way.

The discriminator is the **submission count**, not the op's namespace. If you find yourself writing a
rule of the form "op X behaves differently", you have probably found a proxy. Find the mechanism.

**Measurements:** the three arms that hold customness fixed and vary only the submission count, the
recipe artifacts that show the mechanism, and the corpus that suggested the trap —
{numref}`Evidence %s <ev-customness-arms>`.

---

(sec-region-strategy-breaks-coalescing-and-the-specialization-cou)=
## Region strategy: breaks, coalescing, and the specialization count

**Where this comes from.** {doc}`00-tldr` states two of its facts about *region strategy*: a
graph break costs twice, and fewer/larger regions is the direction — but verify the specialization
count actually fell. This section develops both, adds the metric you verify with, and says plainly
where the evidence runs out.

**Hold one thing from {numref}`sec-the-four-condition-overlap-law` before reading on.** The currency is the **submission**, not the region. A
change that reduces the region count without reducing the submission count has bought host work and
nothing else ({numref}`sec-the-objects-and-the-one-word-that-matters`).

(sec-a-graph-break-costs-in-two-currencies-and-only-one-of-them-i)=
### A graph break costs in two currencies — and only one of them is reliable

A graph break — an explicit `torch._dynamo.graph_break()`, a host read of a device value, or anything
else that forces one — splits the compiled program into **more regions**. Two consequences follow.

**(a) It can destroy overlap you already had.** This is the large, reliable cost, and it follows
directly from {numref}`sec-the-four-condition-overlap-law`. Co-scheduling happens *inside one
submission*: ops that were independent and co-resident in one region are now in two regions, hence
two submissions, and the scheduler does not co-schedule across submissions at all.

**(b) It adds host-side launch and synchronization traffic.** Each region is submitted separately,
each submission is a blocking host-side handshake, and each region also brings its own guard
evaluation. Structurally this is certain: a break takes a body from 1 region / 1 recipe / 1 launch to
2 regions / 2 recipes / 2 launches. **How much that second charge is worth is a separate question,
and the answer is "less than you would guess"**: the charge is real and host-side, but it is a
fraction of the host tail, not a multiple of it — and
{numref}`sec-the-launch-vs-occupancy-question-resolved-and-why-the-host-c` shows it is **not the
lever**.

> **Read (a) first, (b) second.** When you are deciding about a break, the question that changes the
> answer is *"what overlap does this cost me?"* — not *"how many launches does this add?"*. {numref}`sec-the-launch-vs-occupancy-question-resolved-and-why-the-host-c`
> settles the second question: the launch count is not what the wall tracks.

**Measurements:** the break arm's submission count and the launch-handshake cost —
{numref}`Evidence %s <ev-region-strategy-specialization>`.

(sec-coalescing-is-the-direction-and-the-trap-that-makes-it-silen)=
### Coalescing is the direction — and the trap that makes it silently fail

The direction is **fewer, larger regions**. Two reasons, and they are worth keeping separate:

* **Host-side:** one region means one guard evaluation and one launch/sync set instead of G of each
  ({numref}`sec-a-graph-break-costs-in-two-currencies-and-only-one-of-them-i` (b)).
* **Structural:** a region is the *unit inside which* one submission is possible. You cannot get
  independent cross-engine ops into one submission if they are in different regions to begin with.

**"Fewer, larger regions" is two different changes, and only one of them is what the *structural*
reason covers.** Merging **across independent instances** — N same-shaped bodies, independent of each
other, folded into one recipe — is what the structural reason is about: they were independent, so they
can now share a submission, and that overlap is new. Merging **across sequential stages** is a
different change: those stages were already dependent, so nothing new can overlap, and all the merge
buys is the host-side charge of
{numref}`sec-a-graph-break-costs-in-two-currencies-and-only-one-of-them-i` (b) — while a larger recipe
still pays its own compile and memory cost. **So "we merged" is not one result: say which kind of
merging you did before reading a coalescing change as a win.**

**But "fewer regions" is necessary, not sufficient.** {numref}`sec-recipe-boundaries-are-placement-not-op-identity` showed that a single region can compile to
several recipes — and therefore several submissions — whenever a node inside it is not clusterable. So
coalescing regions removes the *region-level* overhead; it does not by itself produce the submission
count that {numref}`sec-the-four-condition-overlap-law`'s law is about. **Do not report "we coalesced" as "we fixed the overlap".**

> ### The trap
> **Integers specialize exactly like shapes** ({doc}`00-tldr`, fact 2). A Python `int` used in
> traced code becomes part of the guard set and produces **a separate compiled graph per distinct
> value**. So a coalesced region that spans G layers **still compiles to G graphs** if it guards on
> each layer's int constant — you have merged the regions, paid the compile, and kept every
> specialization.

**The verification step — stated as a step, not as a caveat:**

> **After any coalescing change, measure the specialization count and confirm it actually fell.** If it
> did not fall, the change bought host-side overhead only, and the int causing the per-layer split is
> still in the graph. Fix the int, or revert.

**Measurements:** the layer-coalescing negative result, and the specialization that survived the
break's removal — {numref}`Evidence %s <ev-region-strategy-specialization>`.

**Another trap sits in the same place, and it is about what a *write* costs rather than what a region
costs.** A view-level in-place write forces no second whole-buffer allocation; the *same* write hidden
inside an opaque op that declares `Tensor(a!)` materialises whole copies of the mutated buffer. (It does
not follow that the view-level spelling is cheap overall — {doc}`10-porting` {numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate` measures it
paying a 158.7 MB-per-launch page staging, which is a *different* cost of the same write.) If you are
moving work into a region, check which spelling of the write you are moving with it —
{doc}`10-porting` {numref}`sec-an-in-place-write-costs-what-the-functionaliser-can-see-a-vi`.

(sec-the-specialization-count-is-a-first-class-metric)=
### The specialization count is a first-class metric

**Track it on every change to regions, kernels or graphs**, alongside launches, syncs and wall time.
Three reasons it earns a column of its own:

1. It is the quantity a coalescing change is *supposed* to move ({numref}`sec-coalescing-is-the-direction-and-the-trap-that-makes-it-silen`) — without it you cannot tell
   whether the change did anything.
2. It is the quantity that costs compile time and device memory; each compiled graph holds its own
   buffers.
3. It is the cheapest early warning that something structural changed when you only meant to change a
   kernel.

**How to read it.** The count multiplying by **layer × constant × shape** is *expected*
({doc}`00-tldr`, fact 3): an N-layer model is an O(N × buckets) specialization case by
construction, not by bug. **So the metric's job is to catch the unexpected, not to be small.**

| what you see | what it means |
|---|---|
| count ≈ (layers × per-layer constants) + a shared set | **expected.** Do not "fix" it. |
| count **grows with steps** rather than with layers | a region is **recompiling per call** — a guard or a shape that changes every iteration |
| count rises and keeps rising in the steady state | **cache-limit thrash** — the compiled set no longer fits, old entries are evicted and recompiled |
| count **unchanged** after a change meant to reduce it | the change did not address the guard — see {numref}`sec-coalescing-is-the-direction-and-the-trap-that-makes-it-silen` |

**How to tell "expected large" from "thrash": look at the steady-state recompile total, not the
count.** The baseline to hold is *"zero recompiles after warmup, at whatever count that implies"*; a
rising count in the steady state is the signal.

**Three counting traps:** a `recipeHandle` count is not a recipe count — count per-step **launches**
and treat the handle count as diagnostic only; a per-region "variants" figure can be inflated by the
rank count — never quote a rank-multiplied number as a specialization count; and region executions
per step is the cheap proxy, because it equals the per-step count of the dynamo cache-lookup events
exactly, so it can be read from a trace without a graph dump.

**Measurements:** the recompile baseline and all three counting traps —
{numref}`Evidence %s <ev-region-strategy-specialization>`.

(sec-one-worked-example-and-the-shape-of-the-number)=
### One worked example, and the shape of the number

`[DSv4F]` — one workload, one box. Not a general law.

The recorded scale of the port's decode step is **almost entirely per-layer**: nearly every distinct
recipe is used by exactly one layer, so the count scales with the number of layers rather than with
the number of region kinds. That is {doc}`00-tldr`'s fact 3 made concrete: an N-layer model pays
roughly N per-layer graphs before anything is done wrong.

> **Use the *shape* of the number — "almost all of it is per-layer, so it scales with the layer
> count" — not the number itself.** The absolute figures are code-state-specific and one of them is
> explicitly flagged stale in the record.

**Measurements:** the worked example's figures and their staleness flag —
{numref}`Evidence %s <ev-region-strategy-specialization>`.

The arithmetic, generically:

```
distinct graphs  ≈  (layers × per-layer constants)  +  (shared graphs)
```

The per-layer term dominates. That is why a change touching one shared region moves the count very
little, and why removing a per-layer int can move it a lot.

(sec-the-launch-vs-occupancy-question-resolved-and-why-the-host-c)=
### The launch-vs-occupancy question, resolved — and why the host charge is not the lever

**This section once said the question was contested and that neither reading was promoted. That was the
right thing to write at the time and it is the wrong thing to leave standing, because the question has
since been settled.** The sequence is worth keeping visible, because it is this manual's own rule in
action: an unresolved question gets **written down**, and then gets **settled** — it does not get
smoothed over in either direction.

The occupancy model wins by two orders of magnitude in residual, and the launch model has **no usable
coefficient**: its per-run coefficient moves by more than a factor of 3 between runs at comparable
node counts, so there is no stable microseconds-per-node to design against. **The step is
device-occupancy-bound, and the lever is the union, not the launch count.** The fitted occupancy form
is

```
wall  =  a  +  b × merged          (merged = |union(device-busy intervals)|, ms/step)
```

with slope ≈ 1 and a constant that **is** the ~20 ms host tail of
{numref}`sec-a-graph-break-costs-in-two-currencies-and-only-one-of-them-i` (b) — the intercept and the
host-side charge are the same quantity, which is why the host charge can be real and still not be the
lever. It is the same law
{numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 1 states.

> **⚠ Read a fitted `a + b·X` as a description of its run set, not as a law.** A two-parameter linear
> form is only as identifiable as the corpus it was fitted on: a 1-D sweep of the same physical
> quantity can give two different slopes depending on which knob you turned
> ({numref}`sec-the-co-residency-effect-the-most-useful-worked-example-in-th`), and the resulting
> 2-point fit can miss an intermediate point. Before you extrapolate one, check that the corpus
> **varied more than one dimension**, or that the dimension you are extrapolating along is the one
> that was swept — {numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 4
> applied to the *form* of the fit rather than to the choice between two of them.

**Measurements:** both models' fits, the launch model's unstable coefficient, the 2-D sweep behind the
caveat, and the robustness check without the two outlier runs —
{numref}`Evidence %s <ev-launch-vs-occupancy-fit>`.

#### What this does to {numref}`sec-a-graph-break-costs-in-two-currencies-and-only-one-of-them-i` (b)

> **The second charge is real, bounded, and NOT the lever.** The measured magnitude — ~6 ms of a
> 46.6 ms host self-time budget, ~13 µs marginal per launch, against a ~20 ms host tail — is
> *consistent* with this resolution rather than in tension with it. "A graph break costs twice" is
> **true**: the second charge exists and it is host-side. But it is a **fraction of the host tail**,
> and the host tail is a **fraction of the step**. The lever is the **union**.

That is the correct reading, not a hedge. It is also why {numref}`sec-a-graph-break-costs-in-two-currencies-and-only-one-of-them-i` (a) — the overlap a break destroys — is
the charge to weigh first: it is a `MAX`-to-`SUM` change in the quantity the wall actually tracks.

#### The clinching intuition

**The port once removed 34 % of a step's summed kernel time and the wall was flat.** Under the launch
model that is a puzzle: less work should be faster. Under the occupancy model it is exactly what you
would expect — **removing summed work does not reduce the union**, and the wall tracks the union.
The removed kernels were overlapped, so the union barely moved. That is the same fact as {numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 1's
**925 ms of summed device work inside a 70.5 ms wall**; the two observations are one observation.

#### A prospective test, for a reader on a different code state

The fit above is **cross-sectional** — it compares runs to each other. If you are on a different code
state, or you simply do not trust a fit, the test below measures the same thing **within** one code
state. It is now a **confirmation test rather than a tiebreaker**: the conclusion above says which way
it will come out, and the experiment is how you check that on your own machine.

Take one kernel family and remove its **device time only**: make the kernel return immediately, or run
its loop twice. Keep its **launch, op count, region structure and recipe count byte-identical**, so the
only thing that changes is how long the kernel occupies the device.

| hypothesis | predicted effect on the wall |
|---|---|
| device-occupancy-bound (**the resolved answer**) | the wall moves by that family's **measured union contribution** |
| launch/serialization-bound (**the stale framing**) | the wall is **flat** |

The two predictions are **~20 ms apart on a ~90 ms step** — a 20 %+ effect, far above the run-to-run
spread — so one run decides it. If you inherit a launch-bound claim, this is how you refute it on your
own evidence.

#### What is still not measured

**How much of the ~20 ms host tail is sync *waiting* versus host *computing*.** That sub-question is
still open ({numref}`Evidence %s <sec-what-this-chapter-does-not-establish>`, item 8) — the sync events carry a runtime stream id rather than an OS thread id, so
they cannot be intersected with the runner-thread frames. It is a **different question** from which
side of the ledger the step's wall is on, and the answer above does not depend on it.

---

(sec-the-max-rule-and-the-precondition-that-makes-it-true)=
## The `MAX` rule, and the precondition that makes it true

The composition rule people want to write down is a `MAX`:

```
per recipe r:  T_r = MAX over independent cross-engine groups in r ( SUM within each group )
T_step      = SUM over recipes r of T_r  +  n_ops × per_op_cost
```

`MAX` applies **only** between groups that are independent **and** cross-engine **and** share one
recipe. Everything else is a `SUM`.

> **The `MAX` holds only when the groups do NOT share a bottleneck — engine OR memory.**
> Where they do share one, `T` moves toward the sum of the **shared-resource** demands.

**Practical reading: MME × TPC overlaps well; TPC × DMA barely at all.** The composition interaction
measured independently (adding TPC at fixed DMA work inflates the DMA window,
{numref}`sec-the-co-residency-effect-the-most-useful-worked-example-in-th`) lands on the same
conclusion as the table's TPC+DMA row.

**Measurements:** the absorbed fractions for the four pairs and the bandwidth-sharing cross-check —
{numref}`Evidence %s <ev-max-rule-absorption>`.

### Scope qualifiers — all of them explicit

* **The percentages do NOT transfer to your model.** They come from synthetic C-API recipes with
  identical dispatch structure. Use them as *ordering*, not as arithmetic.
* **A pure bandwidth-sharing model does not hold across sizes.** The match holds at **one** size; the
  sweep gives a fixed component plus a per-byte component
  ({numref}`sec-the-co-residency-effect-the-most-useful-worked-example-in-th`).
* **Not characterised:** how the scheduler shares time when the cross-engine groups are *unequal*
  ({numref}`Evidence %s <sec-what-this-chapter-does-not-establish>` item 3). More than two engines in one recipe is
  now measured for the independent case — see the closure of item 4 in the same register.
* **`MAX` is not bounded by anything other than the longer group** — the answer to "is it bounded by
  something else" is **no**, in general.

**Measurements:** the absorption table, the bandwidth-sharing cross-check, and the evidence behind
each qualifier — {numref}`Evidence %s <ev-max-rule-absorption>`.

---

(sec-the-co-residency-effect-the-most-useful-worked-example-in-th)=
## The co-residency effect — the most useful worked example in this chapter

This is the section to read if you read only one.

### The observation that started it

Measuring an engine's throughput "in the model" gave inconsistent numbers — apparently
**shape-dependent**. It is not: a solo-vs-solo comparison shows the rate is flat across shapes, and
the spread appears **only** when another engine shares the recipe. So the apparent shape dependence
was a **recipe-context (co-tenant) effect, not a shape effect** — and normalising by the slice factor
would have been **wrong**, because the factor is identical within each pair and so cannot separate
them.

### The controlled experiment: vary the co-tenant, hold everything else

A DMA-bound group measured at fixed DMA work, with the co-resident TPC load as the only variable and
byte-identical DMA nodes across arms: identical DMA work, a large multiple of measured DMA busy,
caused only by adding TPC ops. Two things follow — per-transfer variation is **not** intrinsic to the
DMA engine, and "a TPC op cannot occupy a DMA queue, so a TPC op cannot affect the DMA record" is
**false**. The DMA node count is equal in both arms, so this is not queue load either.

### The size sweep, and the falsifier that fired against its own author

A fixed TPC load across four matmul sizes shows the ratio of measured DMA union to modelled work is
size-dependent — a narrowing of the finding, recorded as one, and the point at which a
pre-committed falsifier fired against its own author.

**The usable form is a ratio curve, not a line.** A two-parameter linear form `W = a + b·M` is **not
identifiable from a 1-D sweep** — the same physical quantity gets two different slopes depending on
which knob you turn, and a two-point fit then misses an intermediate point. What the sweep supports:
the inflation is a **step at the first co-tenant**, then a rise through a transition band, then a
plateau at high TPC:DMA ratio; and at *fixed* DMA the window is flat across TPC load.

**Measurements:** the solo-vs-solo pair, the co-tenant arms, the size sweep and its falsifier, the
2-D sweep's regime table, and the source artifacts —
{numref}`Evidence %s <ev-co-residency>`.

### The rule

> **Always control the co-tenant.** A rate, a duration or an overlap fraction measured with an
> uncontrolled co-tenant is a measurement of *that recipe context*, not of the hardware.

This applies to your own code too: if you are trying to decide whether an op is "slow", measure it
**solo** in a region that contains nothing else, and then measure it again in the region you
actually ship. The difference is the co-tenant cost, and on Gaudi 2 it is routinely 2–4×.

---

(sec-the-validity-gate-precondition-or-inconclusive-never-negativ)=
## The validity gate: precondition, or `INCONCLUSIVE` — never "negative"

An arm whose device queue is **empty** at the moment the host stops issuing cannot test overlap. It
is **INCONCLUSIVE**, never a negative result. This is not a stylistic preference; it is how the
project reached a wrong conclusion once, and the correction cost a full re-run.

**The precondition to assert, per arm:**

```
precondition_ok  =  (ops_available_at_H_end >= 2)  AND  (device_busy_frac >= 0.80)
```

where `ops_available_at_H_end = (D_end − H_end) / per_op` is the already-issued, unexecuted device
work in declared-op units, and `device_busy_frac = union(all) / (device span per step)`.

### Why: the achieved rate tracks `device_busy`, and the collapse is starvation

**Measurements:** the `device_busy`-versus-rate table — {numref}`Evidence %s <ev-validity-gate>`.

The rate collapses as the queue drains. **The collapse is queue starvation, not a hardware
property.** Two consequences:

* **Never quote a rate from an arm that failed its precondition.** Rates from arms whose queue drained
  are INCONCLUSIVE, not negatives. A naive reading of the lowest point would have scored a false
  *"the hardware is slow at small shapes"*.
* **A "no overlap" result with an empty queue is not evidence of no overlap.** Check the measurement
  bugs of {numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rules 6–7 before
  believing a null.

### The gate is a claim about the *arm*, not about the code

Write the assertion into the arm. Report `INCONCLUSIVE` and the reason. A number that passes the
gate and a number that fails it must never appear in the same column.

---

(sec-measurement-discipline-ten-rules-each-with-the-instance-that)=
## Measurement discipline — ten rules, each with the instance that produced it

These are stated as rules because each one cost us a wrong number.

### Rule 1 — Build durations from **unions**, never from sums

*({numref}`sec-the-cost-models-and-their-error-signs` covers the marker and duration statistics in full; the rules are repeated here
because the overlap measurement is stated in terms of them.)*

A duration is `|merge(intervals)|` over the relevant device events, replication-corrected. Summing
event durations measures *work issued*, not *time spent*, and on this hardware the two differ by an
order of magnitude. Only the **un-overlapped** part of a reduction counts. A useful corollary for
optimisation: *reducing summed work is not the lever; reducing occupancy is.*

> ### The rule has two levels — and read only as "never sum", it is wrong
>
> **Union within a recipe. Sum across recipes.**
>
> The prohibition is on summing **event** durations, which double-count because one op emits many
> overlapping events (per-TPC replication, MME marker self-overlap, DMA marker self-overlap). It is
> **not** a prohibition on summing *recipe* unions — that is the correct model, because **recipes
> execute sequentially**.
>
> **Three qualifications:**
>
> - **It is valid only where cross-recipe overlap has been checked to be zero.** The partition *is*
>   the evidence for that seriality, and the seriality is the *reason* the sum is legal — quote them
>   together, and do not apply the sum to a stack where seriality has not been checked.
> - **Eager-placed nodes have no recipe**, so they sit outside the partition. Where the partition is
>   exact, no eager work contributed; where it is not, the shortfall **is** the eager work and must be
>   reported as its own bucket rather than smeared into a recipe.
> - **Sum per device, never across devices.** In TP every rank runs the same workload in lockstep, so
>   per-rank sums are **replicas** — adding them multiplies the work by the TP degree for no gain. The
>   step wall is the **slowest rank** plus the host term. Per-device sums become independent only when
>   the devices are genuinely unsynchronised, and even then they add for *aggregate throughput*, never
>   for latency.
>
> **And the host term is outside the sum**: the sum predicts the wall through the occupancy fit
> ({numref}`sec-the-launch-vs-occupancy-question-resolved-and-why-the-host-c`); it is not the wall.

**A union is an occupancy, not a removal price — and this is the second half of rule 1.** Once you
have a union, the natural next step is to read it as *"what this family costs me"*. It is not. The
most a change that **removes** a family can free is that family's **leave-one-out** (LOO) — how much
the merged union actually falls when its intervals vanish — and **the LOO is smaller than the family's
own union, because families overlap.** **So quote the LOO when you are pricing and the union when you
are describing occupancy — and never substitute one for the other.** The limit case is instructive: a
cut **inside** a recipe can have an LOO of **exactly zero**, because the rest of the recipe still
occupies that time.

**Deleting work from a multi-engine union frees the *work*, not the *time***; the time freed is only
the part that was on the **critical path**. Removing summed work does not reduce the union, and the
wall tracks the union.

**Measurements:** the summed-work-versus-wall ratio, the two-level rule's partition identity, the
leave-one-out table, and the duplicate engine record —
{numref}`Evidence %s <ev-union-vs-sum>`.

**A span table should also report, per span, how many recipe LAUNCHES it contains** — a span's
headline cost can be dominated by **one staging node that its boundary happens to enclose**
({numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`).

### Rule 2 — A marker's duration is **not** an execution window

A node execution emits many overlapping marker sub-events; their **union** is the window. But the
MME's inflation is **entirely cross-tid** — *within* each MME tid the markers are serial — so the
MME's **global union is a defensible duration**, and the marker route is a usable rate measurement
*in a given recipe context*. The DMA marker caveat is unchanged: every DMA `ms` figure that comes from
markers is a *marker* figure and should be labelled as one.

**Measurements:** the self-overlap factors and the per-tid seriality numbers —
{numref}`Evidence %s <ev-rule-instances>`.

### Rule 3 — Never infer a mechanism from an identifier

**A name, filename, comment or single record cannot be *wrong*, so it cannot be *evidence*.** Four
instances in one day, all from the project lead, two of them on his own paraphrase of an argument.
Concrete instances worth remembering:

* A **clock constant** was asserted for weeks on the basis of a string in a summary; the string
  appears in neither relevant binary.
* An **engine label** on a benchmark row was wrong: a "DMA engine" row was actually a TPC kernel —
  eager `y.copy_(x)` never touches the DMA engine (768 TPC kernel events, zero DMA events); under
  `torch.compile` the same op does go to the engine. The row had propagated into two notes.
* A **throughput label** ("215 TFLOPS") conflicted with the value the same artifact's slope implied.

**Parse structured strings by field, never by substring.** A retracted figure in our own work came
from `'Height=1' in s` — which is `True` for `'Height=128'`. The same class of bug appeared again as
a column mix-up: a derived "row dimension" was actually read from the *feature* column
(`out[0]` instead of `out[1]`), and the resulting claim survived two review rounds because nobody
cross-tabulated. **Cross-tabulate your filters: check that "M is present" and "the shape is 2-D" are
the same set.** If they are not, your filter is not testing what it claims.

### Rule 4 — A result is overturned by adding a **control**, not by adding a measurement

A **collinear corpus cannot be rescued by more measurements.** If every arm moves several variables
at once, the answer is a new **arm**, not more rows. Our clearest instance: the 2-op overlap question
was answered the day the harness stopped changing shape, ops, size *and* orchestration together and
instead held all but one fixed.

Two corollaries:

* **Check whether your corpus can separate the things you are comparing.** In one fit, launch count
  and sync count correlate at r ≈ 0.99 across the runs available — the data **cannot** separate them,
  and any claim to have done so is an artefact of the fit. (That is a *fit* statement: it says the two
  counts are collinear, not that either predicts the wall —
  {numref}`sec-the-launch-vs-occupancy-question-resolved-and-why-the-host-c` answers the second
  question, and the answer is that **neither** count is what the wall tracks.)
* **Prefer a pair that differs in exactly one dimension.** The cleanest results in this chapter are
  pairs whose cells differ in exactly one thing.

**Measurements:** the collinear fit — {numref}`Evidence %s <ev-rule-instances>`.

### Rule 5 — A pre-committed falsifier is only usable if the arm **varies** the quantity it is about

An arm that holds the variable fixed renders its own falsifier **unevaluable by construction**. This
is a **design flaw, not a null result** — and it must be reported as a design flaw, not quietly as an
arm that "passed". The rule is about the **arm**, not about the answer: a question one arm leaves
unmeasured can still be settled by the next
({numref}`sec-the-co-residency-effect-the-most-useful-worked-example-in-th`).

**Measurements:** the unevaluable arm — {numref}`Evidence %s <ev-rule-instances>`.

### Rule 6 — Collect the profiler activity you need, and no more

Collecting CPU activity alongside device activity **inflates the trace's host span**, which collapses
the queue-depth metric and can turn a device-bound arm into a **false INCONCLUSIVE**. If your analysis
reads only device events, collect only device events.

### Rule 7 — A host that blocks in the allocator looks host-bound

Before concluding "the step is host-bound", check that your arm is not simply allocating: an arm that
allocates fresh output buffers every step is paced by the host at the device rate. Reuse a
preallocated output buffer; the enqueue cost on its own is small.

### Rule 8 — A factor that is exactly the step count is a **normalisation**, not a contradiction

**Two counts of the same thing that agree on the moments but differ by exactly the number of steps are
one measurement, not two.** Agreeing to four digits on the median *and* the total is the tell — a
genuinely second mechanism would not reproduce both.

**Measurements:** the instance (one window population at two normalisations), its histogram, and the
three non-explanations — {numref}`Evidence %s <ev-normalisation-instance>`.

**The general habit this gives you.** Before treating two counts of "the same thing" as a
contradiction, divide them. If the ratio is the step count, the run count, the rank count or the layer
count, you are almost certainly looking at a **normalisation** — and the moments (median, mean, total,
max) agreeing is the evidence that it is one object. Compare the **moments**, not just the counts.

### Rule 9 — Two views of the same quantity are not two instruments

**"Two instruments agree" is a claim about independence, and it is false whenever both readings are
computed from the same measurement.** The test is not whether the numbers match — matching is exactly
what a shared definition produces. The test is: *would a change in the quantity being measured move one
reading and not the other?*

**The instance.** A graph-dump node census and an allocator peak that "agree exactly" are not two
instruments: the dump carries **no byte field on a node or in its `tensors` table**, so it could not
have been an instrument for *data movement* at all, and it double-counted besides. The genuinely
independent instrument in that dataset was **wall time**.

**The habit.** Name what each instrument is a *view of*, and say which one is independent. If two
readings are two views of one quantity, report them as one number plus one cross-check — not as two
instruments agreeing. And when a dump is involved, check that the field you are summing is a size at
all.

**Measurements:** the four instrument instances (rules 6, 7, 9 and 10) —
{numref}`Evidence %s <ev-rule-instrument-instances>`.

### Rule 10 — An instrument that overwrites its own evidence is not an instrument

**If a re-run can destroy the previous run's record, then any one-off observation is unrecoverable and
any claimed replication is unverifiable.** Artifact paths must carry the run's identity — arm, mode,
device, timestamp, attempt — so a repeat shows up as a repeat instead of being averaged away or
silently replacing the thing it was meant to check.

**The instance:** a probe harness wrote every run of an arm to the same output path and the same dump
directory, so re-running an arm deleted the earlier record. The honest status of a one-off sighting
that vanished that way is **"the observation was never recorded"**, which is a *different statement*
from "it did not reproduce".

**The habit.** Before running an arm a second time, check that the second run cannot overwrite the
first. Then a non-reproduction is evidence rather than an absence of it.

**Measurements:** the overwriting harness, the activity inflation, the allocator-paced arm, and the
two-views-of-one-quantity case — {numref}`Evidence %s <ev-rule-instrument-instances>`.

---

(sec-a-checklist-you-can-apply)=
## A checklist you can apply

Working through this list on a region that "does not overlap" finds the cause in most cases.

**The four conditions of {numref}`sec-the-four-condition-overlap-law`, in order:**

1. **Is it one submission?** Count `Launch`/step. If > 1, stop — nothing else matters until it is 1.
   Then confirm structurally: do your ops share one recipe (graph dump) and one `recipeHandle`?
2. **Are the groups on different engines?** Read the `engine` field. Do not guess from names.
3. **Is there a dataflow edge?** Read the IR. Check for buffer reuse/aliasing, not just obvious
   operand sharing.
4. **Are the durations comparable?** Measure each group solo, in the same region context. If the
   ratio is worse than ~2:1, you cannot detect overlap — fix the experiment first.

**Then, whatever you changed:**

5. **Did the specialization count fall?** If you coalesced regions, kernels or graphs, measure it
   ({numref}`sec-coalescing-is-the-direction-and-the-trap-that-makes-it-silen`). A coalescing change that left the count unchanged bought host overhead only.

**And the arm's own hygiene:**

6. **Did the arm pass its precondition?** `ops@H_end >= 2` and `device_busy >= 80 %`. If not, report
   INCONCLUSIVE and change the arm.
7. **Did you control the co-tenant?** Measure solo *and* in-context; the difference is the
   co-residency cost, and it is routinely 2–4×.

**And the two rules about how you are reasoning:**

8. **Is anything you concluded resting on an identifier?** A name, a filename, a comment, a single
   record. If so, find a measurement or mark it as an unknown.
9. **Are two counts you are treating as a contradiction actually the same object at two
   normalisations?** Divide them. If the ratio is the step count, the rank count or the layer count,
   it is a unit, not a mechanism ({numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that`, rule 8).
10. **If you are adding a measurement to resolve a disagreement, stop and add a control instead.**

---

(sec-examples)=
## Examples

Runnable code for this chapter is in [`examples/07-overlap/`](examples/07-overlap/README.md). Each file is
self-contained and annotated with **what to look for**:

| file | what it demonstrates |
|---|---|
| [`01_two_engine_recipe.py`](examples/07-overlap/01_two_engine_recipe.py) | the minimal two-engine recipe: an independent TPC op and MME op in **one** `torch.compile` region. Read this first — it is the smallest thing that overlaps. |
| [`02_region_that_overlaps_and_one_that_does_not.py`](examples/07-overlap/02_region_that_overlaps_and_one_that_does_not.py) | the same two ops, twice: once independent (overlaps) and once with a single dataflow edge (does not). The one-line difference is {numref}`sec-the-four-condition-overlap-law` condition 3. |
| [`03_inspect_graph_dumps.py`](examples/07-overlap/03_inspect_graph_dumps.py) | how to read a `DUMP_POST_GRAPHS` directory: per-node `engine`, recipe membership, modelled cost. Uses `os.walk` (the `**` trap) and parses `mme_node_strategy` by field (the substring trap). |

See also [`examples/07-overlap/README.md`](examples/07-overlap/README.md) for the environment these
were run in and the traps that bite first.

---

**Tagging convention** as throughout: MEASURED / source read / ASSUMED / INFERRED / UNKNOWN, see
`README.md`. The figures behind this chapter come from synthetic single-recipe harness arms plus one
port's decode trace, and every one of them is cited in the evidence file.

**What this chapter does not establish:** {numref}`Evidence %s <sec-what-this-chapter-does-not-establish>`.
