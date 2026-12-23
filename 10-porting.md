# Porting

**Kind: method.** Porting a large language model to HPU: the porting order, prefill and decode
binding on different resources, the M = 1 GEMV ceiling, the MoE path, what actually bounds a decode
step, and the porting checklist.

**What this chapter is.** A porting guide: what to do, in what order, and what will bite you. It is
written for someone who has a model that runs on another accelerator and wants it to run *fast* on
Gaudi 2.

**What it is not.** It is **not general Gaudi 2 expertise.** Almost every number below was measured
on **one workload on one box**: DeepSeek V4 Flash, TP4, a single 4-AIP Gaudi 2 container. Numbers
that are workload-specific are labelled **[DSv4F]** every time. The *shapes* of the arguments are
general; the *values* are not.

**The one-line thesis.** **Prefill and decode bind on different resources, and the doctrine inverts
between them.** A port that is tuned for one will be mistuned for the other. Get the binding
resource right for each phase before optimising anything inside it.

**Evidence:** {doc}`evidence/10-porting` carries the measurements, provenance tables, source
reads, the dead-end register, the open-questions register, and what this chapter deliberately does not
claim.

Example code for this chapter lives in [`examples/10-porting/`](examples/10-porting/README.md).

(sec-the-porting-order)=
## The porting order

Do these in this order. Each step's output is the next step's precondition, and doing them out of
order is how you end up optimising a term that is not the largest one.

| # | step | why it is here | section |
|---|---|---|---|
| 1 | **Pin devices and get a reproducible single-rank baseline.** | Everything downstream is a comparison. A mis-pinned run invalidates it, and a pin set must be a **partition** — a module is acquired exclusively, so two jobs cannot share one ({numref}`sec-multi-device-pinning-and-concurrent-processes`). | {numref}`sec-multi-device-pinning-and-concurrent-processes` |
| 2 | **Establish the *floor* for your model at your shapes.** Compute it from the config and the checkpoint headers, not from a trace. | It tells you which term is largest *before* you write any code. | {numref}`sec-prefill-and-decode-bind-on-different-resources` |
| 3 | **Classify each phase: compute-bound or weight-read-bound.** Prefill is M ≫ 1; decode at bs=1 is weight-read. | The doctrine inverts; the wrong choice optimises nothing. | {numref}`sec-prefill-and-decode-bind-on-different-resources` |
| 4 | **Get the quantization formats right at load time.** | Format bugs are silent, and one class of them is unrecoverable. | {numref}`sec-quantization-formats-and-their-hazards` |
| 5 | **Get the graph structure right: few regions, no dataflow-edge surprises, watch the specialization count.** | Graph breaks and specialization both cost, and they are hard to retrofit. | {numref}`sec-specialization-and-graph-count-what-it-means-for-a-deep-mode` |
| 6 | **Only then price optimisations, in `merged` (device occupancy).** | Summed kernel time is not the quantity that moves the wall. | {numref}`sec-what-actually-bounds-a-decode-step` |
| 7 | **Keep a dead-end register** so nobody re-walks a closed path. | {numref}`Evidence %s <sec-the-dead-end-register>` — ours is 15 entries long. | {numref}`Evidence %s <sec-the-dead-end-register>` |

(sec-the-method-replace-spans-not-kernels)=
### The method: replace SPANS, not kernels

**This is the most reusable thing in this chapter, and it is the method the order above assumes at
steps 5 and 6.** It is a *strategy for choosing what to rewrite* — stated separately from any fact
about one model, because it is the part that transfers.

> **Replace spans, not kernels.**

1. **Decompose the task into a sequence of steps.** Number them. A step is a named stage with a
   checkable output — the granularity our own gates already use (`src/gates/step*.py`), and that is
   not a coincidence: **a step you can validate in isolation is a step you can replace in isolation.**
2. **Rank sub-sequences by marginal.** Find the slow **contiguous span** — steps 3, 4, 5 of a 1..10
   task — and rank candidate spans by what replacing each would buy. **Price the marginal the way {numref}`sec-what-actually-bounds-a-decode-step`
   prices everything: in `merged` (device occupancy), not in summed step cost.** The premise of a span
   is that its cost is not the sum of its parts, so a ranking built from per-step costs will mis-rank —
   and a span's own marginal is **not** simply its summed time either, because removing a span changes
   the union non-additively. **Measuring a span's marginal properly needs an arm, not arithmetic.**
3. **Pull the span out and write entirely different code that computes the same result.** **Not a
   kernel swap — a rewrite.** If the replacement is the same algorithm with a faster inner loop, this
   method has not been applied.
4. **Validate by ulp histogram over the span's output** (`src/gates/ulpval.py`). See the precision
   rule and the span-combination rule below.
5. **If the signature does not fit, WIDEN THE SPAN.** Replace steps 2, 3, 4 and 5 rather than 3, 4 and
   5 — so that step 2 emits exactly what the new code wants to consume.

#### Step 5 is the load-bearing one: a signature belongs to the *boundary*, and the boundary is a design variable

**This is the part that took us longest to see, and the part most likely to cost you a candidate for
the wrong reason.**

**A signature — an op's input/output contract: arity, dtypes, shapes, layout ({numref}`sec-the-operand-contract-this-is-what-a-fused-producer-must-sati` is our worked
instance of one) — is not a property of the kernel being replaced. It is a property of the boundary you
chose to replace at** — and that boundary is *yours to move*. A hard-coded input count in a glue layer
reads like a property of the hardware. It is not. **It is a property of replacing exactly one node**,
which is a decision you made, not a constraint you were given.

**The shape of it.** Suppose the code you want to write needs **three** inputs and the step you are
replacing takes **two**. The naive reading is *"the op does not fit — drop it"*. The correct reading
is: that third input is produced by an earlier step, so **absorb that step into the span**. Now the
boundary takes two inputs and emits the new code's output, and the glue layer you were fighting is
*inside* the span — where you are allowed to delete it.

**Why we are writing this down.** We spent a long time treating a signature mismatch as a wall, and it
**closed a candidate for the wrong reason**. The mismatch was evidence about **where we had drawn the
line**; we read it as evidence about the hardware. **When a candidate dies of a signature mismatch,
check whether the span is the reason before you write it off.**

#### The precision rule: establish what the precision **was**

**Find out what precision the span actually had — which is not necessarily what its dtype was — then
either match it or justify a looser bound.**

- **What dtype is the tensor *stored* as?** Readable off the checkpoint and the graph.
- **What precision was it *computed* in?** A tensor stored bf16 but computed in fp32 has a different
  effective precision from one computed in bf16. **The span's precision is the second thing, and it is
  the one that decides whether a looser bound is available.**

**For these DeepSeek models a great deal was presumptively designed for native NVIDIA fp4**, so an
argument that *fp32 can drop to bf16*, or *bf16 to fp8*, is **usually available**. It still has to be
**made**: the argument is that the reference's own effective precision is already at or below the
format you propose to use, and that has to be shown for the span at hand. The design intent behind
the checkpoint is our reading of it, not a measurement — the effective precision is measurable, and
that is what the argument must rest on.

#### The span-combination rule — the subtle part, and the rejection is *measured*

**The ulp histogram is admissible PER STEP. It cannot simply be expanded to a whole sequence**, and that
is not a caution — it is a **decision we took and quantified**: `notes/numeric-acceptance.md`
(2026-10-07) admits criterion N for a **single op**, and for an **op pair** *only where nothing
accumulates between them* (the pair's budget then comes from **its own measured amplification**,
declared before the run), and **explicitly rejects it for anything spanning a residual add or any
accumulation** — whole layer, layer stack, whole process. **The rejection is measured, not argued.**
**Do not re-derive it in the optimistic direction.**

**The precisions do not compose by any fast rule.** There is **no `± 2 ulp` shortcut for a two-step
span** — the pair's budget has to come from the pair's own amplification. And the reason a general rule
fails is concrete rather than formal: **an fp4 ulp and a bf16 ulp are wildly different quantities.** Our
own metric makes that structural — `src/gates/ulpval.py` carries a **separate ordered-int key per
format** (`ulp_bf16`, `ulp_fp32`, `ulp_fp8`) precisely because a ulp count is only meaningful against
the format it was measured in. Summing or bounding error bars **across a format change** is therefore
not a conservative approximation; it is a **category error**.

**And the composition that does work is not a sum.** The path error is the per-step residuals
**weighted by a product of downstream Jacobians** (`E ≈ Σ_i J_{i+1:n} · δ_i`), and that weighting is what
makes a composed bound useless as an acceptance test: propagated coherently through a deep stack it
lands at a tolerance that is *satisfiable* and **not falsifiable** — no width is simultaneously
passable by a correct implementation **and** sensitive to a defect that matters. **A criterion a
correct implementation cannot fail, and that a wrong one cannot fail either, is not a measurement.**

**Measurements:** the amplification that makes a composed bound unusable, the rejection that is a
decision rather than an argument, and the `ulpval.py` read — {numref}`Evidence %s <ev-span-precision>`.

**So the method is: run the histogram, then reason about the result in light of how many steps are in
the span.**

1. **Run the histogram** over the span's output, in the format the span actually emits — and only where
   the span is admissible at all (a single op, or an op pair with nothing accumulating between them).
2. **Read the number against the span's step count.** The more steps you absorbed, the more room a
   large number has to be legitimate — and the more you owe an account of **which step** the error came
   from.
3. **Do not accept a bound no tighter than the naive sum of the constituents' bars.** A span whose bound
   is no better than the sum of its parts **has told you nothing**: that is the null result of a span
   replacement, and it should be read as *"this span bought no precision back"*, not as *"this span is
   correct"*.

> ⚠ **What is missing here, stated rather than smoothed over: for a span that crosses an accumulation we
> have no ulp-based acceptance criterion at all — by decision, not by omission.** The instrument adopted
> for that case is a **paired-differential** fidelity measure plus a **decision-level** one, rather than a
> tighter local histogram (`notes/numeric-acceptance.md` {numref}`sec-prefill-and-decode-bind-on-different-resources`–§4). **For an admissible span the method is
> the histogram plus the step count plus a per-step attribution; the acceptance bound is a judgement made
> against those three, not a number that falls out of them.** Treat any span bound presented without that
> reasoning as unverified.

---

(sec-prefill-and-decode-bind-on-different-resources)=
## Prefill and decode bind on different resources

(sec-decode-at-bs-1-is-weight-read-bound-the-floor)=
### Decode at bs=1 is weight-read bound — the floor

At batch size 1, every GEMM in the step has **M = 1**. A GEMV reuses each weight element exactly
once, so its arithmetic intensity is `2 / bytes_per_element` — 2.0 FLOP/B for fp8, 4.0 for fp4, 1.0
for bf16. **The operation is weight-bandwidth-bound by construction**; the measured confirmation is
{numref}`sec-the-m-1-gemv-ceiling-is-hbm-and-it-has-a-cliff`.

So the useful pre-code exercise is: *how many bytes must cross HBM to advance one decode step, and
how long is that at the achievable bandwidth?*

**Compute the floor from the config and the checkpoint headers — not from a trace.** `bytes/step` for
the whole device, `ms/card` = `bytes / n_cards / BW`, and a share for every term.

**Label every term by share, and check that the largest term is the one you were about to optimise.**
On our own port it was not: **the attention projections are a larger share of the floor than the
routed experts**, so a MoE-only optimisation targets the *second*-largest term. A floor that reads
"the weights" as "the expert weights" cannot see the attention projections, the shared expert or the
lm_head at all.

**Two things that move the floor, both of which you should carry:**

- **Cost every byte at the right engine and the right size.** A byte carried by the **DMA engine in
  the small-transfer band** is slower than the TPC *stream* envelope
  ({numref}`sec-the-cliff-is-a-tpc-gemv-phenomenon-the-dma-engine-does-not-h`).
- **The floor is per card, and an unbalanced dispatch can cost you a fifth of it before you optimise
  anything.** With plain expert-parallel dispatch the routed experts land on the cards binomially
  and the **busiest** card sets the wall.

**Measurements:** the byte floor term by term, the headline correction with its corroboration, the
context dependence, and both caveats — {numref}`Evidence %s <ev-decode-floor>`.

(sec-the-flops-term-check-whether-it-binds-before-you-optimise-it)=
### The FLOPs term — check whether it binds before you optimise it

For each stage compute `AI = flops / bytes`. The FLOPs term binds only if the MME rate
`R < BW × AI`.

**Carry the FLOPs column anyway, so the claim is auditable rather than asserted.** That is the whole
value of doing this arithmetic: it converts "we think it's bandwidth-bound" into a number you can be
wrong about.

**Measurements:** the rate below which the FLOPs term binds, for the decode step and for its stages —
{numref}`Evidence %s <ev-flops-term>`.

(sec-prefill-is-the-opposite)=
### Prefill is the opposite

Prefill runs at **M ≫ 1**, so GEMMs have real arithmetic intensity and the FLOPs term is live.

**The structural prefill moves follow from the `MAX` rule — **{numref}`sec-the-max-rule-and-the-precondition-that-makes-it-true`** — whose precondition is
the four-condition overlap law (**{numref}`sec-the-four-condition-overlap-law`**):**

1. **Co-schedule MME with TPC in one recipe** — they share only HBM, which the MME barely touches,
   so they absorb most of each other. This is the highest-value prefill scheduling move.
2. **Budget DMA for the MME** — MME operands stage via `memcpy_dma`, so **the MME is DMA-dependent by
   construction**, and those staging nodes ride the same queues as your explicit copies.
3. **Keep ops clusterable** or you fragment recipes and lose the `MAX`. *(The absorption percentages
   are from synthetic C-API recipes and do **not** transfer to a real model.)*

**Measurements:** the achieved prefill rate, the MME throughput rate and its clock cross-check, and
the per-engine absorption percentages — {numref}`Evidence %s <ev-prefill-rate>`.

(sec-the-traffic-amplification-ratio-rank-spans-by-removable-byte)=
### The traffic-amplification ratio — rank spans by *removable bytes*, not milliseconds

{numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor` gives the model's **irreducible** byte floor. The porting lesson is the ratio between that floor
and what the port **actually moves**:

1. **Build the model's irreducible per-step requirement** — the weights actually read per token (every
   weight element once at M = 1), the KV read per token, the activations. That is {numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor`.
2. **Measure what the port moves** — a byte account of the port's own recipes and materialisation
   passes, per rank per step.
3. **Divide.** `traffic amplification = port bytes ÷ model bytes`.

**The ratio is the finding.** A port that moves a large multiple of the bytes the model requires
**cannot be rescued by a faster kernel.** Making every pass infinitely fast gets you to the port's own
byte count costed at the band and no further: kernel efficiency and byte count are *different levers*,
and on a real port the second is usually the larger. Do this arithmetic *before* optimising a kernel,
because a kernel win is capped by the traffic the kernel is asked to move.

**And it changes the order you attack spans in.** A span already running at the measured band has
**no time headroom** — all of its headroom is in the traffic it moves. Rank a span table by
**milliseconds** and that span sits mid-list; rank it by **removable bytes** and it is the largest item
on it. This is the byte-side companion of {numref}`sec-the-device-time-decomposition-for-orientation-dsv4f`'s rule (*price a removal by its leave-one-out, not its
union*): **a milliseconds-ranked list hides exactly the spans whose cost is traffic rather than time.**

**Count populations, not nodes.** A compiled-graph dump can hold **more than one node of the same
kind**, so a census of "*the*" materialisation must count **populations across recipes**, not one
node in one graph — and a byte account built from one node is short by whatever the other
populations carry.

**A byte account is a model, not a counter.** A profiler trace carries no byte field on a device
event, so traffic is **populations × per-event sizes**, and a warrant that checks the floor against
the model's own generator is checking *self-consistency*, not the port's side of the ratio. Quote the
range the accounting supports, not a point.

**Measurements:** the port's byte ledger and how it is built, the two staging populations, the
byte/time pairing, the compute cross-check, the context-independence surprise, what removing the
traffic buys, and the bounds — {numref}`Evidence %s <ev-traffic-amplification>`.

(sec-batch-size-1-on-a-sparse-model-does-not-amortise-the-way-a-d)=
### Batch size > 1 on a *sparse* model does not amortise the way a dense one does

Everything above is **bs = 1**. The obvious next move — raise the batch, read the same weights once
and serve N tokens — is right in form and much weaker in degree on a MoE.

**The conclusion holds; the mechanism most people reach for does not.** The mechanism people reach
for — that the weight bytes are the **union of the routed experts over the batch**, which grows with
the batch — was tested directly, and it fails.

**What the cost is a function of: the compiled bucket, not the routed-expert set.** A decode step is
compiled per batch bucket, and its cost is a **step function of the bucket** — flat in the number of
real rows inside it. **Rows inside a bucket are free.**

**⇒ The lever this changes.** If the term is fixed per **bucket**, the thing to attack is whatever is
fixed per bucket: the compiled graph's own cost at that bucket, not the expert union. **More rows
inside a bucket is free; crossing into the next bucket is what costs.** Before choosing a batching
change, read `merged` **per token** at the batch sizes you care about ({numref}`sec-the-two-term-relation`) *and* which bucket each maps to — a change that keeps you
inside a bucket has bought nothing however much summed work it moved, and a change that moves you
across one has bought a step.

**Measurements:** the bucket table, the routed-expert test that refutes the mechanism, the
correction record, and the two bounds on the curve — {numref}`Evidence %s <ev-batch-bucket>`.

---

(sec-the-m-1-gemv-ceiling-is-hbm-and-it-has-a-cliff)=
## The M = 1 GEMV ceiling is HBM — and it has a cliff

(sec-the-measured-curve-and-the-cliff)=
### The measured curve, and the cliff

Measure the M = 1 GEMV over a ladder of shapes, using the **per-launch span** — a launch is bounded
by its **slowest** MME view, not the median, because the median understates a memory-bound launch.

**⇒ At the large end the M = 1 GEMV is within a few percent of a pure device memcpy and at most of
hardware peak. Below ~16 MB of traffic it collapses.**

**⇒ Small-tile guidance: keep a decode weight tile at or above ~16 MB.** Below that you are paying
launch/latency, not bandwidth, and the loss is large.

**Measurements:** the shape ladder with its achieved rates and shares of peak, and the small-tile
collapse — {numref}`Evidence %s <ev-gemv-curve>`.

(sec-the-cliff-is-a-tpc-gemv-phenomenon-the-dma-engine-does-not-h)=
### The cliff is a TPC/GEMV phenomenon — the DMA engine does NOT have it

This is a scope correction we had to make, and it matters because the naive reading is *"small
transfers are slow on this hardware"*, which is **false**.

**The DMA engine has no small-size cliff.** Measured as unions over the DMA tids (never sums) and
passing its precondition, it delivers the same rate at the smallest size measured as at the largest,
and that rate is a modest penalty against the TPC *stream* envelope only.

**⇒ The DMA penalty is TWO-REGIME, and it is a penalty against the TPC *stream* envelope only.** And
**against the TPC `memcpy` path the DMA engine is FASTER at every size measured.** **The former
blanket claim that routing bytes through the DMA engine instead of the TPCs costs a fixed percentage
is WITHDRAWN.**

> **Two traps inside this one number, both of which produced wrong figures before:**
>
> 1. **A mislabelled row.** Eager `y.copy_(x)` lowers to a **TPC `memcpy_u8`** kernel, not the DMA
>    engine; under `torch.compile` the same op **does** go to the engine. **Whether an op reaches the
>    DMA engine depends on whether it is inside a compiled region** — check, do not assume.
> 2. **Do not carve an outlier out of this curve.** A bench point below both of its neighbours is a
>    harness artefact until proven otherwise: check whether the bench syncs per repetition, and check
>    the arithmetic before publishing the point. Full treatment: **{doc}`01-hardware`**.

**Measurements:** the DMA-engine size ladder with its precondition, the withdrawn claim, both traps
and the retracted bench point — {numref}`Evidence %s <ev-dma-cliff>`.

(sec-the-general-lesson)=
### The general lesson

**Bandwidth on this hardware is size-dependent, and different engines have different size behaviour.
A bandwidth figure without its size is not a figure.** This is why the manual's convention is to quote
the size with every rate.

**Measurements:** the size dependence, per engine — {numref}`Evidence %s <ev-gemv-curve>` and
{numref}`Evidence %s <ev-dma-cliff>`.

---

(sec-the-moe-path-is-six-materialising-stages-not-four)=
## The MoE path is SIX materialising stages, not four

This is a porting-relevant counting error. A routed-expert path "obviously" has four stages —
gather, dequantize, concatenate, GEMM. On this stack it has **six**, and the two that get forgotten
are the ones that multiply the op count.

(sec-the-chain)=
### The chain

Read from the source. *(The reading is in {numref}`Evidence %s <ev-moe-stages>`.)*

```
compute_routed(flat, topk_ids, topk_weights)
  → g = min(n_local, T*K); gather_ids = topk(hit, g)          # routing
  → deq_gathered(packed, scale, idx):
       p = packed[idx]                                        # (1) gather packed fp4
       s = scale[idx]                                         # (2) gather scales
       dequant_v4_fp4(blocks, scales):
            kexp = ((scales.view(int32) >> 23) & 0xFF) - 127   # (3) bitshift — e8m0 exponent
                   .to(int8).repeat_interleave(16)             # (4) expand  — broadcast
            o0, o1 = FP4_CUSTOM_OP(blocks, kexp)               # (5) dequant kernel
            return torch.cat([o0, o1], dim=-1)                 # (6) cat
       .view(n, R, C*2)
  → fp8_expert_gemm(x, wq):                                    # consumer
       for g in range(G):                                      # 2-D only ⇒ a loop
            torch.ops.hpu.fp8_gemm_v2(A=xq, trans_A=False, B=wq[g],
                trans_B=True, out_dtype=bfloat16,
                A_scale_inv=scale, B_scale_inv=None, ...)
```

**Two of the six are easy to miss:** the **scale gather** (stage 2) and the **`repeat_interleave`
expand** (stage 4). The expand in particular is a *broadcast of an exponent across 16 bytes* — it
looks like a detail and it is one of the largest op-count items in the whole step.

> **TRAP — the e8m0 guard is a `Tensor.item()`, so it is a dynamo GRAPH BREAK inside a compiled region.**
> `decode_e8m0_exponent` / `decode_e8m0_scale` run `_e8m0_guard`, which for **`uint8`** input evaluates
> `int(w.max()) != 0xFF` — a host sync and a branch, which `torch.compile(fullgraph=True)` cannot trace.
> **This port is safe today only because it stores the scales as `float32`** (decoded from the e8m0 byte
> at load time), for which the guard returns before that line. **Any future change that keeps scales as
> `uint8` — or as the checkpoint's own `F8_E8M0`, whose branch tests `torch.isnan(...)` +
> `bool(bad_mask.any())`, also a `.item()` — into the dequant path introduces a graph break in the
> hottest region of the step**, and it will present as a `UserError: Could not guard on data-dependent
> expression` from dynamo, not as a correctness failure.

**Measurements:** the reading of the chain's source, the per-stage op and time table, and the e8m0
guard's provenance — {numref}`Evidence %s <ev-moe-stages>`.

(sec-the-measured-cost-per-stage-dsv4f)=
### The measured cost, per stage [DSv4F]

**The path's op count is several times the three named kernels.** If your port's accounting counts
only the kernels you wrote by hand, you will undercount the path by that factor.

**Measurements:** the per-stage op and time table in two frames —
{numref}`Evidence %s <ev-moe-stages>`.

(sec-fp8gemmv2-is-2-d-only-a-loop-over-experts)=
### `fp8_gemm_v2` is 2-D only ⇒ a loop over experts

`torch.ops.hpu.fp8_gemm_v2(A, trans_A, B, trans_B, D, out_dtype, A_scale_inv, B_scale_inv, bias,
accumulate) -> Tensor` takes **2-D tensors**. It does **not** batch. So a batched expert GEMM becomes
**G separate 2-D calls**.

**⇒ Consequences for a port:**
- **A TPC kernel cannot replace this GEMM** — an MME GEMM is what you want for the arithmetic.
- **The dispatch count of the consumer scales with the expert count**, so a fused producer that emits
  one operand for all G experts still needs G GEMM calls.
- **The op requires a *materialised* operand** (see {numref}`sec-the-operand-contract-this-is-what-a-fused-producer-must-sati`) — there is no producer hook.

(sec-the-operand-contract-this-is-what-a-fused-producer-must-sati)=
### The operand contract (this is what a fused producer must satisfy)

Per expert, per weight, `fp8_gemm_v2` needs:

1. **dtype** `float8_e4m3fn` — consumed with HPU's fp8 **code** semantics, ceiling **240** ({numref}`sec-quantization-formats-and-their-hazards`);
2. **shape** `[N, K]`, 2-D, **row-major contiguous** — consumed with `trans_B=True`, so **the last
   dim is the contraction dim**;
3. **`B_scale_inv=None`** — i.e. the operand must be **scale-free**: the per-32-group e8m0 scale is
   already folded into the fp8 exponent. The op has **no 2-D block-scale input**;
4. **one tensor per expert** (2-D only).

> **The four clauses above are NECESSARY, NOT SUFFICIENT — the runtime's acceptance criteria are
> narrower.** A 2-D call that satisfies every clause raised **`fp8_gemm_v2 is not yet supported on
> HPU`** inside a `torch.compile(fullgraph=True)` region, while the model's own path calls the same op
> successfully. **Which argument it objects to was NOT isolated** (candidates: the `M = 1` extent, the
> 0-dim `A_scale_inv`, the operand alignment), so **do not read the four clauses as a guarantee** — if
> you restructure a call site, budget for bisecting the arguments.

**The K-axis order is FREE**, and this is the single most useful layout fact in the MoE path: because
the contraction is a sum over `K`, **any permutation of `K` applied to *both* operands leaves the
result unchanged.** The reference implementation exploits exactly this — it lets the dequant kernel
emit its **native** 64-byte-chunk interleave and permutes the much smaller **activation** to match,
rather than un-permuting the large weight.

**⇒ A producer can emit the operand in whatever chunk order its kernel naturally writes, provided the
consumer permutes the activation identically.** Verify the identity holds for your shapes before
relying on it.

> **BUT the K-permutation freedom has a precondition that is easy to lose: the layout change must not
> move the axis the split runs along.** The reference dequant's `[o0‖o1]` interleave is emitted by an
> intra-vector unpack, so **it runs along the kernel's VECTOR axis.** With the vector on the packed-byte
> axis the interleave is entirely inside `K` (a K permutation, absorbable as above). **Move the vector
> axis to `N` and the interleave folds the K-parity into `N`: the output stops being an `[N,K]` tensor
> at all, and no activation permutation can undo it.** The fix is an **emission** change — emit the lo
> and hi decodes as *separate outputs at the same `(n,c)`* rather than as one interleaved stream. Done
> that way the operand's K order becomes the packed activation's **natural (byte, nibble)** order, so
> the activation needs no scatter at all, and the operand is row-major `[K,N]` — which the MME consumes
> with **0** layout DMA nodes. **Any layout change on such an op must re-derive the emission, not just
> the strides.**
>
> **A zero-copy `expand` spelling does NOT avoid the broadcast.** Writing the exponent as a stride-0
> view of size > 1 instead of `repeat_interleave` still makes the GC **materialise** the stride-0 dim
> into a `DmaBroadcast` node; only a **size-1** exponent dim compiles to **0** DMA.

**Measurements:** the acceptance probe, the K-permutation probe, the C-major route and its pricing,
and the zero-copy expand test — {numref}`Evidence %s <ev-operand-contract>`.

(sec-dead-end-remove-the-cat)=
### DEAD END: "remove the `cat`"

This one is worth recording in full because it looks like an easy win and it is not.

- **The `cat` is real and on the path.** Read off the compiled IR, `aten::cat` consumes the fp4
  dequant op's output in every graph that contains it.
- **But the GC inserts its own layout ops for GEMM staging regardless — except when it does not.**
  Whether layout DMA appears is a property of the **operand's memory order**, not of the presence of
  a GEMM: the GC **absorbs** a GEMM operand's layout into the GEMM *descriptor* whenever the operand's
  memory order is descriptor-expressible, so a GEMM-containing recipe can compile to **ZERO** layout
  DMA nodes.
- **And the `cat` does not lower to what you would guess.** It lowers to **`concat_logical` with
  engine `None`** plus **2× `memcpy_dma`** — the concat itself carries no engine; the DMA nodes do.
- **The IR cannot decide critical-path membership at all**: the sidecars carry **no unique node ids**
  (a producer reference is an *op name*), so instance-level path questions are undecidable from the
  IR.
- **And the one synthetic measurement of the delta is INCONCLUSIVE, not negative**: it did not assert
  its own precondition, and it **changed the engine mix** while removing the cat.

> **⇒ Verdict: "remove the cat" is NOT an actionable lever.** The ground is narrower than the reason
> the dead-end register first gave, and it is enough: the `cat` lowers to `concat_logical` with engine
> `None` plus `memcpy_dma`; on this path the layout DMA is the **expand's** staging, not the cat's —
> the no-expand control, with the cat present, compiles to **0** layout DMA nodes — and the one
> synthetic measurement of the delta is **inconclusive** (it did not assert its precondition and it
> changed the engine mix). **Do not spend a run on it.**

**Measurements:** the IR census, the A/B arms, the corrected generalisation and the verdict —
{numref}`Evidence %s <ev-dead-end-cat>`.

(sec-what-the-moe-path-is-already-doing-right-so-you-don-t-fix-it)=
### What the MoE path is *already* doing right (so you don't "fix" it)

- **The MoE path is already ONE multi-engine recipe per layer**, carrying most of device time, with
  the dequant and the GEMM **already sharing ONE submission**.
- **Almost all of decode engine-labelled device work is already in multi-engine recipes**, and **no
  MME-only recipe exists anywhere in the corpus**.
- **Concentration**: the step is **one big multi-engine recipe replicated per layer**.

**⇒ "The dequant is in a separate submission / the overlap is missing" is NOT the finding.** The terms
are the **ALU** and the **materialised traffic**. Check your own port's structure before assuming
either.

**And before re-implementing any of this by hand, read {numref}`sec-the-vendor-mxfp4-fused-op-is-it-a-drop-in-for-a-new-model`:** the vendor ships a fused MXFP4 MoE op
(`torch.ops.hpu.mixture_of_experts.mxfp4_fused_weights`) that collapses the six stages above into one,
with a measured conformance table for whether it is a drop-in for *your* model. (For DSv4F it is not —
the activation is the wrong shape.)

---

(sec-what-actually-bounds-a-decode-step)=
## What actually bounds a decode step

(sec-the-two-term-relation)=
### The two-term relation

> **`wall = a + b · merged`**, with `b ≈ 1` over the runs it was fitted to.

where **`merged` ≡ `|union(kernel ∪ hpu_op Dma*)|` — device OCCUPANCY, not summed work.**

**The wall responds to `merged` and to nothing else measured.** Launch count, sync count, recipe
count and interval count are not predictors — several of them have the **wrong sign**.

> **⇒ Reducing total device work does not reduce the wall. Only the UN-OVERLAPPED part counts.**
> A doctrine that optimises summed kernel time optimises the wrong quantity.

**Corollary, and we had to retract our own claim to learn it:** *"the binding resource is the
op-issue path"* is **refuted** for the current code state — a kernel-count reduction at a code state
whose device was only partly occupied left the wall **flat**.

**Measurements:** the fit with its run set, the predictor table, the summed-work-versus-occupancy
parallelism, and the retracted claim — {numref}`Evidence %s <ev-two-term-relation>`.

(sec-the-caveats-and-they-are-the-point-of-this-section)=
### The caveats — and they are the point of this section

We got this wrong once by quoting the relation without its limits. Do not repeat it.

- **The slope is not validated out-of-sample.** Quote it with its run set.
- **Read the evidence as "the kernel channel is REFUTED", not as "the DMA channel is CONFIRMED."**
  One channel being bad does not make the other one *proven*; it makes it the best available.
- **There is more than one fit of the same phenomenon.** Two fits, different run sets, slightly
  different constants. **Say which one you are quoting.**
- **An `a + b·X` fit is only as identifiable as the corpus it was fitted to.** Read any `a + b·X`
  here as a description of its run set, not as a law. Before extrapolating one, check that the corpus
  varied more than one dimension, or that the dimension you are extrapolating along is the one that
  was swept.

**Measurements:** the out-of-sample split, the pooled R² per channel, both fits, and the 2-D sweep
that shows the form failing on a 1-D corpus — {numref}`Evidence %s <ev-decode-caveats>`.

(sec-what-is-not-established-about-decode)=
### What is *not* established about decode

- **Whether the engine's cross-engine intersections are REAL concurrency.** The figure is
  **UNRESOLVED**: the deciding quantity is measured only up to a knife-edge, and the `O ≤ M` test is
  met by one reading and missed by a few percent by the other. Neither reading licenses a claim that
  the intersection is legitimate. **What would settle it** is an **engine-side `DUMP_POST_GRAPHS` on
  one decode step** — **NOT RUN**, and it is the single highest-value next measurement here.
- **The size of the ~21 ms host constant's sync-wait vs host-compute split.** `synchronizeEvent`
  carries a Synapse **stream** id, not an OS tid, so it cannot be intersected with the runner thread.
  Settling it needs a runtime change (a `record_function` around each blocking sync at the point the
  runtime issues it).
- **Whether the DMA channel choice is right for *your* model.** Our verdict rests on three reasons
  (load-tracking, subset/definitional, and the wall fit); a fourth argument we originally gave was
  **retracted**. Re-derive it on your traces.

**Measurements:** the three moves of the intersection figure, the `p` sweep and the `O/M` band, the
reconciliation of the source's own band, and the inverted note — {numref}`Evidence %s <ev-not-established-decode>`.

(sec-the-device-time-decomposition-for-orientation-dsv4f)=
### The device-time decomposition, for orientation [DSv4F]

**The column is the family's own UNION — its device *occupancy* — and it is NOT a removal price.**
The whole step's device union (`merged`) is a different quantity, and a different trace of the same
model gives a different one.

> **⚠ The decomposition is a PRE-OPTIMISATION BASELINE, not a current profile.** Re-take it before
> you steer by it. The two families it ranks first by *union* (`DmaMemcpy`, `DmaTranspose`) are also
> the ones whose op counts fall fastest when staging is fused away — **treat the `Dma*` counts as the
> symptom to watch while fusing staging, not as a budget to optimise within.**

**⚠ Read the LOO column, not the union column, when you are pricing a change.** A family's union is
an *occupancy*; the most a change that removes that family can free is its *leave-one-out* — how much
`merged` actually falls when the family's intervals vanish. The LOO is **below** the union, and the
reason is arithmetic: families overlap. So the union **overstates** what a removal buys, and the LOO
**understates** the family's coverage of that time. **Quote the LOO when you are pricing; quote the
union when you are describing occupancy; never substitute one for the other.**

**And you cannot cut inside a recipe and expect a saving** — the rest of that recipe still occupies
the time. That is why the span boundaries that matter are **recipe** boundaries.

**The families add up exactly, because recipes execute sequentially** — cross-recipe overlap is
zero, so the per-recipe busy sets partition `merged`. Summing **event** durations is the arithmetic
that is illegal ({numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 1) —
not summing recipe unions. Two consequences worth carrying: the partition is the evidence for the
seriality and the seriality is the reason the sum is legal (quote them together); and the sum is
exact only when every device event belongs to a recipe — eager-placed nodes sit outside the partition
and belong in their own row. The arithmetic is **per device, never across devices**.

**Measurements:** the family table with its LOO column, the overlap accounting, both ablation
controls, and the partition arithmetic — {numref}`Evidence %s <ev-device-time-decomposition>`.

#### The node-count census is not a cost model — and there is a family this table cannot show

Two facts hold at once, and a reader needs both:

- **Metadata nodes are numerous and free.** `Reshape`, `StaticReshape`, `logical_slice_fwd`,
  `ExpandDims`, `Split` and `Concatenate` appear in the post-graph dumps and are **absent from the
  device trace entirely**. A census reporting a large share of "metadata" node executions is a
  *graph-node* count with **no device-time implication**, and pricing a fusion from node counts
  overstates the win.
- **Many tiny integer nodes are numerous and expensive.** One family of integer layout arithmetic —
  `ge_i32`, `div_mod_i32`, `where_i32`, `cast_i64_to_i32`, `less_i32`, `and_i8`, `constant_i64`,
  `add_i32`, `gather_elements` — can be the **largest single term** on an arm. Each node is **1–3 µs**,
  so the family is invisible in any per-node ranking and in TPC lane-time, yet together it dominates.

**They are distinguishable only by engine identity in the trace, not by op name.** A table ranked over
node-name families of named kernels has no such row: a 1–3 µs node never reaches a ranking built from
them. Do not mix the two populations.

**⇒ The category this names, for the regime table.** "Many tiny integer nodes" is neither bandwidth-,
compute- nor launch-bound in the usual sense — it is **per-node cost paid many times per recipe**. A
reader following a launch-bound diagnosis concludes "fewer, larger ops", which is right but does not
say *which work to delete*. The audit that does: rank nodes by **engine identity × count × mean
duration**, not by count alone, and look for a large count of sub-5 µs TPC nodes.

**Measurements:** the two censuses, the integer-node family's totals, and the arm they come from —
{numref}`Evidence %s <ev-device-time-decomposition>`.

---

(sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate)=
### The largest single node in the decode step is a KV-slab materialisation — BYTE-bound, and its removal by a span rewrite is settled

**What the node is.** The decode `ATTN_PREAMBLE` recipe compiles to a graph in which **exactly one**
node is a staging copy — a `DmaMemcpy` node — and it is essentially that graph's whole DMA budget.
The operation it performs is a **strided → dense materialisation of the whole paged KV-cache slab** per
layer-launch: the base tensor is an int8 paged slab, the node's input is a **bf16 strided view** of it
and its output is the **dense** form. Read the **pre** graph to see the operation — the post graph's
own descriptors are an address-assignment artefact that reads as a self-copy.

**It is BYTE-bound, not descriptor-bound — and that reframes the fix.** The pass runs at the DMA
engine's measured envelope for its size class, so **it is not inefficient — it is efficiently doing
work that should not need doing.** **The lever is therefore TRAFFIC, not descriptor count.**

**Two identities, and one thing that must stay unexplained.** The descriptor count per launch is fixed
by the node's ROI count and a per-ROI multiplier verified on two independent nodes; **the mechanism of
that multiplier is not established, and must not be invented.** And `dma_expected_duration` is a
computed value, not a measurement: it over-predicts this node's own descriptor sum, so **quote both;
use neither as the other.**

**The instrument lesson: `origin_nodes` is a red herring.** Its id is not in the post graph's own
node-id set, so it cannot name anything. The instrument that *does* name the tensor is the node's
**`input_tensors` / `output_tensors` resolved through the graph's own `tensors` table**, which carries
`dtype`, `max_shape`, `strides`, `alias_of`, `offset`, `allocation` and `persistent`. **Read the
tensors, not the origin ids.**

**The generalisable lesson for any span ranking: report LAUNCHES-PER-SPAN.** A span's headline cost
can be dominated by what the boundary happens to contain, so **any span table should report, per span,
the number of recipe launches it holds**, alongside its milliseconds.

**And the instrument has a hard precondition: a COLD recipe cache.** `DUMP_POST_GRAPHS` is written by
the graph compiler, and a Synapse **recipe-cache hit loads a compiled blob and builds no graph** — so
a warm cache is *stated* to yield an **empty dump directory and a false negative**, not an error.

**The two-arm compile gate, and the rule it teaches.** A **control** that spells the shipped
expression and a **treatment** that spells the rewrite, in one process with a cold recipe cache, show
that the staging pass is a property of the **shipped expression** and does not exist when the slab is
a declared tensor operand read and written through its base address. **The rewrite's floor stands, and
the span is worth rewriting.** Two bounds: it measures that the staging pass disappears — **not what
the replacement costs** (its per-launch term is still unmeasured, {numref}`Evidence %s <sec-the-unknown-register>` item 22) — and it does not
repair the shipped pass's byte denominator. And the rule the gate's earlier attempt earned: **a
control that cannot fail in the way the treatment is supposed to fail cannot license the treatment's
result.**

**Measurements:** the node's identity and dataflow, the byte accounting at the four DMA points, the
population census, the descriptor identities, the compile gate's four arms and its row-count caveat —
{numref}`Evidence %s <ev-kv-slab>`.

---

(sec-an-in-place-write-costs-what-the-functionaliser-can-see-a-vi)=
### An in-place write costs what the functionaliser can SEE — a view-level write forces no second whole-buffer *allocation*, an opaque one is copied

**In the currency of *peak allocation*, the cost of an in-place write is decided by whether the
functionaliser can see it, not by whether it mutates.** On a large int8 slab, a view-level ATen-visible
write costs a fraction of a percent of the buffer in peak allocation, while the same write hidden
inside an op that declares its operand mutated costs several whole buffers — and the **eager** form of
that same op costs almost nothing, which is what establishes that the difference is the compiled
path's, not the runtime's.

**What the two spellings are.** The shipped form is an advanced-index assignment into a **view** — the
page construction and SWA write of `_dsv4_page` / `_write_paged_swa_cache`:

```
page = slab.view(torch.bfloat16)[:, off:off + pe].view(-1, bs, hd)  # STRIDED 3-D view; the probe runs off = 0
page[blocks, offs] = kv                                             # view-level, in-place, ATen-visible
```

The expensive form is the *same write* performed inside a custom op that **declares its operand
mutated** — a `Tensor(a!)` argument, or a Python op registered with `mutates_args=`. That is the route
{numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`'s rewrite would have taken, which is why this section sits here. *(The shipped page offset is
per-layer and wide; the probe below runs with `off = 0` — see the scope paragraph.)*

**The mechanism is torch's, and it needs no HPU to observe.** When a mutation is **opaque** — hidden
inside an op the functionaliser cannot decompose into view updates — AOTAutograd wraps the call in
`torch.ops.higher_order.auto_functionalized_v2`, **whose result is the whole buffer as a new value**, and
then writes that value back with `aten.copy_.default`. Read off a CPU-only run (torch 2.11, no device in
the process, storage traced):

```
auto_functionalized_v2 = torch.ops.higher_order.auto_functionalized_v2(..., _all_bases=[arg0_1])
getitem_1: "f32[2097152]" = auto_functionalized_v2[1]                       # whole base, NEW storage
copy_:     "f32[2097152]" = torch.ops.aten.copy_.default(arg0_1, getitem_1) # whole base, back
```

A **visible** mutation is functionalised *in the same kind* — into a whole-base value — but by a
**structured** primitive, and that is the entire difference:

```
index_put:     "f32[256,32,32]" = aten.index_put.default(...)       # page-sized
slice_scatter: "f32[256,8192]"  = aten.slice_scatter.default(...)   # WHOLE BASE
copy_:         "f32[256,8192]"  = aten.copy_.default(arg0_1, slice_scatter)
```

So the difference between the two spellings is **structured primitive versus opaque hop**, *not*
copy-versus-no-copy — on CPU the structured form materialises a whole base too.

**A backend can decline to pay it, and this one does.** The HPU graph for the structured write
expresses the in-place insert as an **alias** of its input rather than a whole-base materialisation,
and that is why the shipped form is cheap.

**Peak allocation is not a traffic byte count, and "no extra allocation" is not "free".** The dump
carries **no byte field on a node or in its `tensors` table**, so every byte figure for *data movement*
read from a dump is a declared shape × dtype size; the graph's own `workspace_size` is a workspace
*allocation*, not bytes moved. The dump's total is **run-dependent**, and the reconciliation between
its entries is not established. The one genuinely independent instrument is **wall time**.

**Three candidate explanations were tested, and none of them moves the number**: the
`PT_HPU_KEEP_INPUT_MUTATIONS` flag, exclusive ownership of the buffer, and dtype.

**The escape hatch exists and is out of bounds.** Declaring the op **non-mutating** while it writes
does remove the cost — but the ordering that makes the write visible is then **accidental, not
declared**, and the matched control proves the accident is load-bearing: the same declaration with an
**unconsumed** output has its op eliminated and **the write does not land at all**. A false
declaration that happens to give the right answer on one compiler version is undefined behaviour with
a lucky sample, not a design. **Do not use it.**

**The porting rule.** *Do not hide a mutation from the functionaliser.* Prefer a **view-level ATen
in-place write** — the compiler has a cheap path for it. Treat a custom op that declares `Tensor(a!)`
on a **large shared buffer** as a hazard and price it before adopting it: at this geometry it is
23.25 GB of peak per call, not 262 KB.

**Measurements:** the peak-allocation table, the CPU and HPU graph text, what the dump's own
accounting can and cannot say, the three refuted explanations, the escape hatch's control, and the
scope — {numref}`Evidence %s <ev-in-place-write>`. **What this section does not establish:**
{numref}`Evidence %s <ev-in-place-write-open>`.

---

(sec-the-porting-checklist)=
## The porting checklist

**In order. Each step is the next one's precondition.**

**A. Get a trustworthy baseline.**
1. `hl-smi -L`; count AIPs, and read the module set with
   `hl-smi -Q index,module_id,serial,uuid -f csv,nounits`. **Decide the pinning story from what you
   see**, not from what you expect — the module set is box-specific, and the **module id** is the
   numbering to pin in ({numref}`sec-there-are-four-numberings-of-one-card-and-the-module-id-is-t`). **Check the set against the vendor's recommended combinations before
   you build a TP group on it — in module IDs: 2-Gaudi = `0,1` / `2,3` / `4,5` / `6,7`; 4-Gaudi =
   `0,1,2,3` or `4,5,6,7`.** The recommendation covers the *combinations*, and the page's own example
   is non-adjacent — so a set outside the list is not forbidden, but **the manual cannot price it:
   what a non-recommended set costs is not measured here** ({numref}`sec-setting-habanavisibledevices-inside-a-container-that-already`).
2. If a container already limited you, **do not set `HABANA_VISIBLE_DEVICES`** — inside the container
   it is **inert** (nothing in the image reads it), so it neither helps nor isolates.
3. **Pin by module id, and make the pin set a partition.** Export `HLS_MODULE_ID=<module>` per job.
   It is read **lazily** at device-acquire time, so code in the worker may set it after `import`
   (and a launcher may set it in the environment it hands to a spawned worker); either way it must
   precede the worker's first HPU tensor; or use `torch.hpu.set_device(i)` as the **first** HPU
   call, which writes it for you. For a multi-worker job, give each rank a **distinct** module —
   one shared value kills the workers. Read back `os.environ["HLS_MODULE_ID"]` (the self-report
   APIs all lie; unset means **not pinned**).
4. Confirm a clean idle baseline (~768 MiB per device) before and after every run.
5. If scheduling several runs, **stagger them ~2 s** and never sample `hl-smi` during
   startup/teardown.

**B. Know the floor before you write code.**
6. Compute the floor **from the config and the checkpoint headers** — bytes per step, per card, and
   `ms/card` at the achievable bandwidth. **Do not take it from a trace.**
7. **Label each term by share**, and check whether the largest term is the one you were about to
   optimise. *(In our case it was not: attention 40.9 % vs MoE 30.7 %.)*
8. Check whether the FLOPs term binds at all (`R < BW × AI`); for M = 1 decode it does not.
9. Cost every byte at the right **engine** and the right **size** ({numref}`sec-the-cliff-is-a-tpc-gemv-phenomenon-the-dma-engine-does-not-h`).

**C. Get the formats right at load.**
10. Inspect **every scale tensor's dtype**. Handle raw `uint8` exponent bytes explicitly.
11. Apply the fp8 conversion **on the host tensor**, and **assert structurally** that you did.
12. Never pre-dequantize weights at load unless the HBM arithmetic closes.

**D. Get the graph structure right.**
13. **No dynamic shapes, and no varying Python ints in traced code.** If a size is data-dependent,
    make it static with fixed buffers and masks.
14. **Both compile levels must be zero after warmup.** Count `compileGraph` events — they are the
    *Synapse* level, not dynamo.
15. Minimise graph breaks; prefer fewer, larger regions — **but measure the specialization count
    after coalescing**, do not assume.
16. Record the **specialization count, launches, syncs, wall** as standing metrics.

**E. Only then optimise, and price in `merged`.**
17. Report **`merged`** (device occupancy), not summed kernel time.
18. Quote the wall relation **with its run set and its caveats** ({numref}`sec-the-caveats-and-they-are-the-point-of-this-section`).
19. Check the dead-end register ({numref}`Evidence %s <sec-the-dead-end-register>`) before starting anything on the list.
20. For a fused-expert idea, **first check whether the op reads the routed experts or all local
    experts** — the read-set ratio is **10.7×** (6 of 64 vs all 64); against {numref}`sec-the-materialised-traffic-model-and-why-you-must-not-trust-it`'s 44.64 GB
    materialised path, routed-only is **12.9×** and all-local collapses to **1.21×**. *(Corrected
    2026-10-14 — this line read `12.9× vs 1.21×`; {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free`.)*
21. **When you fix a defect, sweep every place that *prescribes* the pattern you changed** — the
    loader, the tests, your own notes, and the docs. In {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free` each of the three defects was found by
    reading **a different file from the one that was wrong**, and one of them was a document telling a
    reader to paste the broken line.
22. **When you substitute a vendor-built artifact for a reference one, assert its symbols in *both*
    directions.** A shared library's *undefined* set is what it deliberately leaves for runtime
    resolution; its *export* set is what the rest of the process will look for **in it**. Comparing
    only the undefined set can pass a library that cannot load. **An optional build variable is a
    silent failure mode: assert the feature's symbols, not the absence of a log line.**
    **`ldd -r` is the mirror of the same trap:** on a plugin library it reports every symbol that the
    *other* libraries in the process will supply as `undefined`, so it reads as authoritative while
    proving nothing about loadability — and it says nothing at all about what the library fails to
    *export*. Neither tool is a substitute for comparing both symbol sets against the reference.
23. **A zero count in a log is a claim about the instrument first.** Before reading "0" as "it never
    happened", check whether the emitter is env-gated.
24. **Check for the artifact before believing the exit code.** On a harness-level failure, **look for
    the output file** before writing the arm off, and check `hl-smi` for leaked modules before the
    next launch.
25. **A detector that filters on a list which excludes the default cannot see the default.** Read
    your detector's allow-list for what it *leaves out*.
26. **A harness that sets environment flags measures a configuration, not the product.** **Read a
    harness's env before you quote its numbers, and say which configuration they belong to.**
    `VLLM_T_COMPILE_DYNAMIC_SHAPES=0` aligns a server run with the measured offline configuration — a
    **configuration choice, not a fix**; the default dynamic-shape path stays an **open defect**. And
    **do not reach for `VLLM_SKIP_WARMUP=1`**: it does not avoid the compile, it moves it to the first
    request that lands in that bucket — **a failed boot becomes a server that dies on its first use**.
    A cold-recipe-cache DSv4 `vllm serve` must also raise its engine-ready timeout, or it reports a
    timeout that is not one.
27. **A serving path that is not a function of its request is not an instrument.** Ten identical
    seeded greedy requests to the same running server can give distinct results. **What that does NOT
    invalidate:** the performance figures, and this chapter's bit-exactness claims, which are scoped
    to the **offline** path. **What it DOES invalidate:** any **HTTP-vs-offline numeric comparison** —
    the server is not a function of its request, so such a comparison cannot attribute a difference to
    anything. And do not overstate the offline path's determinism from a two-run control either.
28. **An env knob that "does not exist" usually lives in the plugin, not in vLLM.** The knob is
    defined in the **plugin**, as a feature flag: `vllm_gaudi/extension/features.py` carries
    `Value('dynamic_shapes_compilation', True, env_var='VLLM_T_COMPILE_DYNAMIC_SHAPES',
    env_var_type=boolean)`, and it works — it is the same variable item 26 above is about. Upstream
    vLLM core cannot contain a plugin's knob, so **the zero count is a property of where the grep
    ran, not of the build.** Grep the plugin tree (`vllm_gaudi/`) for `env_var=`, and check the
    **product default** rather than the absence of the name. The zero count is a
    property of where the grep ran, not of the build. **And "the default is on" does not imply "the
    default reached *your* graph"**: the knob reaches `torch.compile` through exactly **one** consumer,
    and a port that passes `dynamic=False` at its own compile site bypasses it completely. Read the
    consumer before believing the default.

29. **A compile failure surfaces at a FLUSH POINT, not at the culprit — bisect with `synchronize()`
    markers, and two rounds is usually enough.** Inserting `torch.hpu.synchronize()` at successive
    statement boundaries, behind an env flag, took one down in **two runs and no theory**: round 1
    bracketed the model forward and **proved the forward was fine**, collapsing the search to four
    statements; round 2 split those four and collapsed it to two. The theory being pursued in parallel
    was **wrong**, and the markers did not care — which is the point: this instrument does not depend
    on being right about the cause. **Rules that make it safe:** the flag **defaults off** and warns
    once when enabled; every marker costs a **device synchronisation**, so an arm carrying markers
    measures a different thing and must not be used for timing; and the markers are removed by their
    `PROBE EDIT` marker before commit, not left behind a flag.

**Measurements:** the incidents behind items 22–29 — the two-direction symbol check and its working
example, the env-gated emitter, the leaked modules and the dumps that survived them, the `too_late`
detector's allow-list, the `vllm serve` boot and its retry, the serving non-determinism, the plugin
knob's definition site, and the flush-point bisect — {numref}`Evidence %s <ev-checklist-incidents>`.
