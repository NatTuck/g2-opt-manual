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
reads, the dead-end register, the UNKNOWN register, and what this chapter deliberately does not
claim.

Example code for this chapter lives in [`examples/03-porting/`](examples/03-porting/README.md).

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
| 7 | **Keep a dead-end register** so nobody re-walks a closed path. | {numref}`sec-the-dead-end-register` — ours is 15 entries long. | {numref}`sec-the-dead-end-register` |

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
format you propose to use, and that has to be shown for the span at hand. *(The design intent behind
the checkpoint is our reading of it — **ASSUMED**, not measured. The effective precision is
measurable, and that is what the argument must rest on.)*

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
not a conservative approximation; it is a **category error**. *(**source read** — `src/gates/ulpval.py`.)*

**And the composition that does work is not a sum.** The path error is the per-step residuals
**weighted by a product of downstream Jacobians** (`E ≈ Σ_i J_{i+1:n} · δ_i`), and that weighting is what
makes a composed bound useless as an acceptance test: on our own stack the amplification is
**~1.42× per layer and ~2500× by layer 22**, so a coherently propagated per-op bound lands at
**≈ 0.15 relative — `2^-2.7`, about 2.7 bits of mantissa where bf16 offers 7**, i.e. a tolerance worth
roughly a 4-bit float. That bound is *satisfiable*. It is rejected because it is **not falsifiable**:
no width is simultaneously passable by a correct implementation **and** sensitive to a defect that
matters. **A criterion a correct implementation cannot fail, and that a wrong one cannot fail either,
is not a measurement.** *(**MEASURED**; `notes/numeric-acceptance.md` §2–§3.)*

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
for bf16. **The operation is weight-bandwidth-bound by construction.** **INFERRED** (from M = 1
arithmetic; the measured confirmation is {numref}`sec-the-m-1-gemv-ceiling-is-hbm-and-it-has-a-cliff`).

So the useful pre-code exercise is: *how many bytes must cross HBM to advance one decode step, and
how long is that at the achievable bandwidth?*

**Worked example — one `bs=1` decode step, DeepSeek V4 Flash, TP=4, L=230, bf16 KV [DSv4F].**
`bytes/step` is the whole **4-card device**; `ms/card` = `bytes / 4 / 2147 GB/s`. Computed from
`config.json` plus the 46 safetensors headers — **not** from a trace. **MEASURED [DSv4F]**

| stage | bytes/step (4 cards) | ms/card | share |
|---|---:|---:|---:|
| **attention QKV/o projections** | **4.599 GB** | 0.536 | **40.9 %** |
| **routed experts (6 of 256 / layer)** | **3.449 GB** | 0.402 | **30.7 %** |
| shared expert (1, fp8) | 1.082 GB | 0.126 | 9.6 % |
| lm_head (+ final norm / head mix) | 1.060 GB | 0.123 | 9.4 % |
| compressor | 0.526 GB | 0.061 | 4.7 % |
| indexer | 0.276 GB | 0.032 | 2.5 % |
| norms + hyper-connection mix | 0.150 GB | 0.017 | 1.3 % |
| router | 0.090 GB | 0.011 | 0.8 % |
| attention core + KV cache | 0.0069 GB | 0.001 | 0.1 % |
| collectives | 0.0021 GB | 0.000 | 0.0 % |
| **TOTAL** | **11.248 GB (99.7 % weight reads)** | **1.310** | 100 % |
| **per card** | **2.812 GB** | **1.310** | |

**⇒ 99.7 % of the floor is weight reads.** KV is **7.19 MB/step = 0.06 %**; activations
**17.57 MB (0.16 %)**; writes **5.59 MB (0.05 %)**. **MEASURED [DSv4F]**

> ### ⚠ THE HEADLINE CORRECTION — and it is the one most likely to be got wrong
>
> **Attention projections (40.9 %) exceed the routed experts (30.7 %).**
>
> **A MoE-only optimisation targets the *second*-largest term.**
>
> The mistake this corrects is seductive and we made it: the phrase *"at M = 1 the step reduces to
> reading the weights"* is true, but if you silently read "the weights" as *"the expert weights"* you
> build a floor that **cannot see** attention, the shared expert or the lm_head at all — together
> **59 %** of the floor. **MEASURED [DSv4F]**, and independently corroborated by a separate
> implementation of the same model on the same hardware, whose own accounting gives attention 4.598
> vs MoE 2.998 ms/token.

**Context dependence.** At **L = 1M** the KV term grows to **1.59 GB (12.4 %)** and the floor to
**1.492 ms/card**; the ordering of the two largest terms does not change. **MEASURED [DSv4F]**

**Two caveats on the floor, both real:**

- **It costs every byte at the TPC *stream* envelope (2,147 GB/s).** Any byte actually carried by the
  **DMA engine in the 16–64 MB band** should be costed at **~1,776 GB/s — ~17 % slower** ({numref}`sec-the-cliff-is-a-tpc-gemv-phenomenon-the-dma-engine-does-not-h`).
  **MEASURED.**
- **The per-card figure assumes a balanced partition.** With plain expert-parallel dispatch the routed
  experts land on the cards binomially and the **busiest** card sets the wall:
  `E[max of 4 Binomial(6, ¼)] = 2.603` experts ⇒ **1.605 ms/card** instead of 1.310; worst case 2.515.
  **INFERRED [DSv4F]**. *This is a general porting point: **the floor is per card, and an unbalanced
  dispatch can be worth +22 % on it before you optimise anything.***

(sec-the-flops-term-check-whether-it-binds-before-you-optimise-it)=
### The FLOPs term — check whether it binds before you optimise it

For each stage compute `AI = flops / bytes`. The FLOPs term binds only if the MME rate
`R < BW × AI`. **INFERRED.**

**For the DSv4F decode step as a whole, the FLOPs term binds only below ~5.2 TFLOP/s** — about 1 % of
any plausible Gaudi 2 rate — so **decode is not FLOPs-bound**. The only stage where it is even close
is the attention core, which binds below ~273 TFLOP/s and is 0.001 ms of the floor. **INFERRED
[DSv4F]**

**Carry the FLOPs column anyway, so the claim is auditable rather than asserted.** That is the whole
value of doing this arithmetic: it converts "we think it's bandwidth-bound" into a number you can be
wrong about.

(sec-prefill-is-the-opposite)=
### Prefill is the opposite

Prefill runs at **M ≫ 1**, so GEMMs have real arithmetic intensity and the FLOPs term is live.
**MEASURED** (`0.889 ms/prefill-token` for DSv4F **MEASURED [DSv4F]**).

**The MME throughput rate.** A rate exists: **430 TFLOP/s**, from a C++ bench slope, cross-checked at
**407 TFLOP/s** from an independent dump/trace pair (6 % agreement), and at **430.0 vs 430.3**
(0.07 % agreement) from an unrelated third route. It is **MEASURED — but pending a 2× unit
ambiguity**, because the source artifact's own label reads "215 TFLOPS". **Do not use it as a firm
saturation target until that ambiguity is settled.** The clock behind it is sourced from the binary
(`Gaudi2::MmeHalReader::getClkFreqMHz() = 1650 MHz`, matching the SoC clock `hl-smi` reports), and
`262144 FLOP/cycle × 1.65 GHz = 432.5 TFLOP/s` against a measured 430.0–432.7 ⇒ **the MME cost model
is accurate to 0.5 %**. **MEASURED**; the `262144` constant itself is **INFERRED** (it is absent from
the binary).

**The structural prefill moves follow from the `MAX` rule — **{numref}`sec-the-max-rule-and-the-precondition-that-makes-it-true`** — whose precondition is
the four-condition overlap law (**{numref}`sec-the-four-condition-overlap-law`**):**

1. **Co-schedule MME with TPC in one recipe** — they share only HBM, which the MME barely touches
   (13 %), and absorb **82 %** of each other. This is the highest-value prefill scheduling move.
2. **Budget DMA for the MME** — MME operands stage via `memcpy_dma`, so **the MME is DMA-dependent by
   construction**, and those staging nodes ride the same queues as your explicit copies. This is why
   MME×DMA absorbs only **48 %**.
3. **Keep ops clusterable** or you fragment recipes and lose the `MAX`. **MEASURED** (synthetic C-API
   recipes; the percentages do **not** transfer to a real model).

(sec-the-traffic-amplification-ratio-rank-spans-by-removable-byte)=
### The traffic-amplification ratio — rank spans by *removable bytes*, not milliseconds

> **CORRECTED 2026-10-14 — the first version of this section (commit `6c94851`) gave the KV-slab term
> as `13.65 GB` and the port's traffic as `35.083 GB/rank/step = 12.5×`, costed at `19.76 ms → 50.6
> tok/s`. Those figures omitted a whole *population* of the same staging pass — the `ATTN_CORE`
> launches, {numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate` — and are superseded here; the original values are retained in this marker as the
> record. The corrected figures are `20.3172 GB`, `44.996 GB/rank/step = 16.0×`, `25.35 ms → 39.4
> tok/s`. The original was **wrong when written**, and *the way it was wrong* is this section's most
> transferable lesson — see the warrant warning below.**

{numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor` gives the model's **irreducible** byte floor. The porting lesson is the ratio between that floor
and what the port **actually moves**:

1. **Build the model's irreducible per-step requirement** — the weights actually read per token (every
   weight element once at M = 1), the KV read per token, the activations. That is {numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor`.
2. **Measure what the port moves** — a byte account of the port's own recipes and materialisation
   passes, per rank per step.
3. **Divide.** `traffic amplification = port bytes ÷ model bytes`.

**The ratio is the finding.** A port that moves **16× the bytes the model requires cannot be rescued by
a faster kernel.** Making every pass infinitely fast gets you to the port's own byte count costed at the
band and no further: kernel efficiency and byte count are *different levers*, and on a real port the
second is usually the larger. Do this arithmetic *before* optimising a kernel, because a kernel win is
capped by the traffic the kernel is asked to move.

**And it changes the order you attack spans in.** A span already running at ~99 % of the measured band
has **no time headroom** — all of its headroom is in the traffic it moves. Rank a span table by
**milliseconds** and that span sits mid-list; rank it by **removable bytes** and it is the largest item
on it. This is the byte-side companion of {numref}`sec-the-device-time-decomposition-for-orientation-dsv4f`'s rule (*price a removal by its leave-one-out, not its
union*): **a milliseconds-ranked list hides exactly the spans whose cost is traffic rather than time.**

**The worked example — one decode step of the DSv4F port [DSv4F].**

| | GB/step | source |
|---|---:|---|
| **model floor** (weights + KV + activations, one pass, batch 1) | **2.8061 /card** — 11.2244 device | {numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor`'s floor, re-derived independently |
| **what the port moves** | **44.996 /rank** | the port's own recipes and materialisations |
| **amplification** | **16.0×** | |

The floor re-derives from the HF `config.json` and the 46 safetensors headers and **reproduces {numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor`'s
own numbers — 11.248 GB device, 2.812 GB per card — to 0.2 %, and nine of its ten shares to ≤0.1 pp.**
At the TPC stream envelope (2,147 GB/s) the floor is **1.307 ms/token**.

> ### ⚠ That cross-check is aimed at the **wrong half of the model** — and that is how the error above survived it
>
> {numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor` is the **floor**: the model's irreducible requirement. The KV-slab materialisation is **port
> overhead** and has **no row in {numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor` at all**. So the 0.2 % / ≤0.1 pp agreement validates the
> *floor* side of the arithmetic and **cannot, even in principle, see a defect on the *port* side**.
> The aggregate check that gave this section its confidence was **structurally incapable of catching
> the mistake it then made** — the thing that was wrong was not in the thing that was checked.
>
> **Two corollaries a port should carry.**
>
> - **A number that reproduces against its own generator is not verified.** The port's byte model and
>   the figures above come from the same script, so comparing them is *self-consistency*. The {numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor`
>   cross-check was the one genuinely external test — and it was aimed at the other half of the model.
> - **When you build a warrant, say which half it covers.** "The floor agrees" is not "the port's byte
>   account agrees", and only the second would have caught this.

**The port's own bytes, costed at the measured band, are 25.4 ms/token — the current code is ~21 % *short*
of the port's 50 tok/s goal.** 44.996 GB/rank/step at the measured band gives **20.96 ms/token (47.7 tok/s) at
2,147 GB/s, 22.19 ms (45.1) at 2,028 GB/s and 25.35 ms (39.4) at 1,775 GB/s** — the last being the
slowest measured point. The port *currently* runs at a measured **56.6355 ms/step device union**
(`Archive/by-date/2026-10-13/dsv4-profile-run/span_table_P1_rank0.txt`), i.e. **2.2× above its own byte
floor**. **That is the number to take away: the port's traffic, not its kernels, is the first thing
between it and a 50 tok/s step — and measuring your own byte floor is how you find out how far you
are.** *(The first version of this section read "the code as it stands has no algorithmic change left
before it hits the target". The correction moves the code from level with a 50 tok/s step to **21 %
short of it** — the more useful reading, because it tells you the gap is real and where it is.)*

**How 44.996 is built, term by term, so it is reproducible rather than asserted:**

| term | GB/rank/step | note |
|---|---:|---|
| KV-slab staging, `ATTN_PREAMBLE` | 13.6506 | 43 launches × 158.7 MB × 2 (round trip) |
| KV-slab staging, `ATTN_CORE` | **+6.6666** | 21 launches × 158.7 MB × 2 — **the population the first version omitted** |
| kexp read by the dequant | **+3.2464** | the dequant reads the 3.2464 GB int8 `kexp` tensor it was handed ({numref}`sec-the-materialised-traffic-model-and-why-you-must-not-trust-it`) |
| the rest (routed fp4, fp8 write, fp8 GEMM read, attention projections, shared / lm_head / compressor / indexer / HC / router / KV) | 21.4321 | the floor-side terms, unchanged |
| **TOTAL** | **44.996** | **16.0× the 2.8061 GB/card floor** |

The **`+6.6666` and the `+3.2464` are different terms** and both are real: the `ATTN_CORE` population
costed at {numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`'s own per-descriptor size is `25,515 × 130,640 B = 3.333 GB`, which is **close to but
not the same as** the 3.2464 GB the dequant spends re-reading the `kexp` tensor — a coincidence of
magnitude, not an identity.

**Two population facts, one of which names *which* `43` the byte model means.** {numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`'s own
per-descriptor arithmetic gives `158,728,192 ÷ 1,215 = 130,640 B`, so `43 × 1,215 = 52,245` and
`21 × 1,215 = 25,515` descriptors/step, summing to **`77,760 = 64 × 1,215`** — **the `64` is real**. But
the **`43` is *staging launches*, not `ATTN_PREAMBLE`'s own run count**: the span table reports
`ATTN_PREAMBLE` at **63.0 runs/step (42 handles)** and `ATTN_CORE` at **43.0 runs/step**, so a reader
comparing 64 against the span table's 63 is comparing two different things. What the trace settles is
the **descriptor population**, and on populations it is **exact** — the byte size per descriptor is not
in the trace at all.

**The byte/time pairing, because without it the total looks impossible.** `20.3172 GB ÷ 7.7751 ms` would
be **2.61 TB/s** — above every measured bandwidth in {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`, and this manual's own rule (*a floor cannot
exceed its measurement*) says that cannot be right. The resolution is that the two populations have
**two separate unions**, and they are additive because they are disjoint in time:

| population | bytes (round trip) | its own measured union | implied rate | % of the 1,775.1 GB/s point |
|---|---:|---:|---:|---:|
| `ATTN_PREAMBLE` staging | 13.6506 GB | 7.7125 ms | **1.770 TB/s** | **99.7 %** |
| `ATTN_CORE` staging | 6.6666 GB | 3.8588 ms | **1.728 TB/s** | **97.3 %** |
| **both** (overlap **0.0000 ms**) | **20.3172 GB** | **11.5713 ms** | **1.756 TB/s** | **98.9 %** |

*(The `7.7125` and `3.8588` unions are the **DMA-staging subsets** of the two span rows; those rows'
own **whole-span** unions are `ATTN_PREAMBLE` **9.8063** and `ATTN_CORE` **8.1241** ms in the span
table `Archive/by-date/2026-10-13/dsv4-profile-run/span_table_P1_rank0.txt` — all measured on the same
`merged = 56.6355 ms/step` trace. The staging-subset derivation is
`Archive/by-date/2026-10-14/traffic-ledger/`.)* **Every rate is at or just under the band, which is
what makes the correction credible**: the pass is not inefficient, it is doing **1.49× the work the
model credited it with**.

**Two spans are 74 % of that traffic, and one of them has no time headroom at all:**

| span | traffic | measured union | implied rate | share of the port | headroom |
|---|---:|---:|---:|---:|---|
| KV-slab staging, `ATTN_PREAMBLE` + `ATTN_CORE` (strided → dense, **round trip**) | **20.3172 GB** | **11.5713 ms/step** | **1.756 TB/s** = **98.9 %** of the 1,775.1 GB/s DMA point | **45.2 %** | **traffic only** |
| fp4 dequant (fp8 write + GEMM read) | **12.986 GB** | **6.8411 ms/step** | **1.90 TB/s** = **88.4 %** of the 2,147 GB/s TPC envelope | **28.9 %** | **not established** |

- **The KV slab is the largest single removable item in the step, and a milliseconds-ranked list puts it
  second.** It is a 20.3172 GB round trip serving **~2.8 MB of useful fp8 KV** — **~7,200× the payload**,
  one row per page out of a dense `[32768, 2422]` bf16 tensor built per layer-launch ({numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`) — and it
  already runs at 98.9 % of the DMA engine's measured envelope, so **no kernel work can buy anything
  here; only moving less can.**
- **The fp4 dequant's headroom is *not* established, and the earlier "the kernel is done; only its
  traffic is left" is withdrawn.** It is a **TPC** kernel (`fp4_dequant_lutptr_rc_gaudi2`, engine
  `kernel`), so its envelope is the **TPC stream** figure (2,147 GB/s) and not the DMA peak — and its
  implied 1.90 TB/s is **88.4 %** of that, against the dequant's own best single-shape kernel figure of
  **1,885.7 GB/s** ({numref}`sec-promoting-a-custom-kernel-variant-the-library-is-the-interfa`), which the model's implied rate *exceeds*. **So this section has not shown
  that the kernel is at its bandwidth limit rather than its issue limit.** An archived decomposition of
  the **pre-LUT** kernel put **72.7 % of its time in ALU** at 0.95× its own memory bound, and the LUT
  promotion has since changed that kernel — so treat the fp4 row as **traffic worth removing, with a
  kernel cost this section does not measure.**

**Check compute too, so you know traffic is the binding resource.** The step needs **29.14 GFLOP/token**
— an arithmetic intensity of **2.60 FLOP/B** against the floor — so the FLOPs term binds only below
**~5.6 TFLOP/s**; against the **430 TFLOP/s** MME rate ({numref}`sec-prefill-is-the-opposite`) that is a **~77× margin**, and the 2×
unit ambiguity {numref}`sec-prefill-is-the-opposite` flags does not change it (halving the rate still leaves ~38×). **A 16.0× traffic
amplification against a 77× compute margin is the shape of this port's problem: it is bytes, not FLOPs.**

> **A surprise in the *other* direction: a novel architecture is not automatically a porting
> liability.** DSv4's compressed-KV plus learned sparse indexer makes the mandatory per-token KV read
> **14.1 MB/step and independent of context** — 32× less than a dense MLA cache at 20 k positions —
> because both the sliding window (128) and the indexer's `topk` (512) are fixed. **That is measured,
> not argued: the decode step is flat in context, 78.468 → 78.154 ms from 35 to ~20,000 tokens**
> (`Archive/by-date/2026-10-14/dsv4-perf-ab/REPORT.md` {numref}`sec-the-moe-path-is-six-materialising-stages-not-four`). **So build the floor for the architecture
> you have** — a structure that looks expensive (a second compressor, an indexer, a `topk`) can be the
> reason the floor does not grow with context.
>
> **But the chapter now carries two different KV numbers, and they are different quantities — read
> this before quoting either.** {numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor`'s KV term is **7.19 MB/step**, and **6.88 MB of it is exactly
> `640 × 512 × 21`** — the window + top-k read counted on the **21 layers that have an indexer** — with
> the remaining 0.31 MB the indexer's own state *(**INFERRED** — the split is arithmetic; {numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor` does
> not carry the composition)*. The **14.1 MB** here is that same per-layer read
> (`640 × 512 B`) applied to **all 43 layers** (`640 × 512 × 43`). **The two differ by the layer base,
> not by a measurement**, and **neither is the full mandatory read**: the 22 layers without an indexer
> read the window (`128 × 512 B`) rather than a top-k of 512, which {numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor` does not carry and the
> 43-layer count over-applies the top-k to. A layer-aware count therefore sits **between** them. **Both
> tabulate to 0.1 % of the floor — which is exactly why the ≤0.1 pp share test that validates the floor
> cannot see a 1.96× difference between them**, and why the 32× above should be read as a floor on the
> advantage rather than a precise figure.

**What removing the traffic buys, so the target is legible.** Take the three materialisations out of the
44.996 — the KV slab (**−20.3172**), the fp4→fp8 round trip (**−12.986**) and the `kexp`
re-materialisation (**−6.4928**) — and the port lands at **5.20 GB/rank/step → 2.422 ms/token (413
tok/s) at 2,147 GB/s to 2.930 ms (341) at 1,775**, against the model's own irreducible 1.307–1.581 ms.
**And if the routed-expert over-read is fixed too** (the port gathers a **static 6 experts/rank** where
~1.5 are routed there, worth ~2.4 GB/step), it lands at **2.765 GB/rank/step — the model's own 2.8061
GB/card to within 1.5 %** — **1.288 ms → 776 tok/s.** That is what "rank by removable bytes" is worth on
this port: 16.0× down to 1.0×.

> ### The instrument note that would have caught this: **count populations, not nodes**
>
> A compiled-graph dump can hold **more than one node of the same kind**, so a census of "*the*"
> materialisation must count **populations across recipes**, not one node in one graph. The `ATTN_CORE`
> node is **bit-identical** to the `ATTN_PREAMBLE` node — same `guid` (`memcpy_dma`), same `num_of_ROIs`
> (**243**), same `dma_expected_duration` (**3719.180392235825**), same 158,728,192 B payload — and it
> lives in a **different recipe's** dump
> (`Archive/by-date/2026-10-13/staging-origin-nodes-dump/evidence/post_decode_ATTN_CORE_210node.json`,
> node `46_memcpy_124917_internal`, against `…post_decode_ATTN_PREAMBLE_111node.json`'s
> `24_memcpy_116119_internal`). A reader who found one node and stopped had **2/3 of the population**.
> The trace settles it in one pass, because the two populations carry **different event names**
> (`24_memcpy_*_internal` vs `46_memcpy_*_internal`).

**Bounds on all of this, because the section should not read as more precise than it is.**

- **44.996 GB is a *lower* bound.** It uses only the roofline's own per-event byte sources plus the two
  terms the trace shows exist and the model omitted. **If {numref}`sec-the-materialised-traffic-model-and-why-you-must-not-trust-it`'s six-stage MoE model is right about
  the code path**, the port total is **53.92 GB/rank/step = 19.2×** — **22.27** (the non-MoE side; the
  port's routed-expert terms total 22.72) **+ 31.65** ({numref}`sec-the-materialised-traffic-model-and-why-you-must-not-trust-it`'s MoE path: its 44.64 less the
  uncorroborated 12.99 GB `cat`). **⇒ the port's traffic is not determined
  to better than a factor of ~1.2 (44.996 vs 53.92) by the accounting that exists** — quote the range,
  not a point.
- **The port's 44.996 GB is a byte *model*, not a byte counter.** The profiler trace carries **no byte
  field at all**: a device event's arguments are `Device / EventName / HW event name / dataType /
  eventHandle / hidden / recipeHandle / recipeId / recipeName / streamHandle`, and the only place bytes
  appear is on the HCCL collectives (`count (elements) × dtype`). So the port's traffic is
  **populations (exact, from the trace) × per-event sizes (from a compiled-graph dump or the
  checkpoint's shapes)**. The unions above are measurements; the bytes are not.
- **Both sides are per rank against per card**, so the 16.0× is like-for-like — but it is `[DSv4F]`, one
  model on one box. The *shapes* of the argument are the general part: build the floor, measure the
  port, divide, and rank by removable bytes.

(sec-batch-size-1-on-a-sparse-model-does-not-amortise-the-way-a-d)=
### Batch size > 1 on a *sparse* model does not amortise the way a dense one does

Everything above is **bs = 1**. The obvious next move — raise the batch, read the same weights once
and serve N tokens — is right in form and much weaker in degree on a MoE, and the reason is worth
stating before someone plans around it.

**The conclusion holds; the mechanism most people reach for does not.** Both the conclusion and its
replacement were measured on a parallel port of this model, and the second refutes a mechanism this
section previously carried.

**What the cost is a function of: the compiled bucket, not the routed-expert set.** A decode step is
compiled per batch bucket, and its cost is a **step function of the bucket** — flat in the number of
real rows inside it:

| bucket | 1 | 2 | 4 |
|---|---|---|---|
| step time, ms | **10.4** | **25.9** | **32.5** |

Fitted per bucket, the residual rms is **0.11 ms** (max 0.15); fitted as an affine function of rows
it is **3.95 ms**. And **n = 3 and n = 4 are both bucket 4 and cost the same** — +33 % of the rows for
−0.9 % of the time. **Rows inside a bucket are free.** **MEASURED** (a parallel port's serving arm,
TP4×PP1, buckets 1/2/4, 96–128 generated tokens per cohort, median of two cohorts).

**The routed-expert union is NOT the pacing term — it was tested directly, and it failed.** Two
requests carrying the **same** prompt route to nearly the same six experts per layer, holding the
distinct-expert count at its n = 1 minimum; two different-domain prompts reach up to 12. At every n
the two arms are **0.1–0.4 ms apart** — noise. A single-card arm with real prepared N256 weights and
the ids passed as data (so the distinct count varies without recompiling) puts **D = 6 vs D = 36
identical within 1 %** at every row count. And the routed MoE's own row scaling (1.0 / 1.05 / 1.16 /
1.75 at 1/2/4/6 rows) explains **at most 1.16× of the step's 3.13×** growth. **MEASURED**

> **CORRECTED 2026-10-24.** This section previously stated the mechanism as **INFERRED**: that on a
> sparse model the weight bytes are "the **union of the routed experts over the batch**, and that
> union **grows with N**", so the amortisation is N ÷ union growth. The measurement above was
> designed to test exactly that, and it refutes it. The **conclusion** — batching is not ~N× on a
> sparse model — survives and is now **MEASURED** rather than inferred; the **mechanism** does not.

**⇒ The lever this changes — and it is a different lever than the one this section used to name.** If
the term is fixed per **bucket**, the thing to attack is whatever is fixed per bucket: the compiled
graph's own cost at that bucket, not the expert union. **More rows inside a bucket is free; crossing
into the next bucket is what costs.** Before choosing a batching change, read `merged` **per token**
at the batch sizes you care about ({numref}`sec-the-two-term-relation`) *and* which bucket each maps to — a change that keeps you
inside a bucket has bought nothing however much summed work it moved, and a change that moves you
across one has bought a step.

**Two bounds on the curve.** On that port **bs > 4 does not compile** — a wiring limit of that build,
not a kernel limit — so the measured curve ends at bucket 4. And the earlier statement that this
manual carries **no** batch-scaling curve at all is now superseded: it carries one at **1 / 2 / 4**,
on a parallel port's code state, and it is not ours. *(That port separately reports **10.6 / 28.4 /
35.2 ms/step** at bs 1 / 2 / 4 on a **different arm** of the same port — the same bucket-shaped curve
from a different code state, and not directly comparable to the 10.4 / 25.9 / 32.5 above. Quote one
or the other, not a mix. See also {numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor`'s independent-corroboration note for that source's
accounting.)*

---

(sec-the-m-1-gemv-ceiling-is-hbm-and-it-has-a-cliff)=
## The M = 1 GEMV ceiling is HBM — and it has a cliff

(sec-the-measured-curve-and-the-cliff)=
### The measured curve, and the cliff

`[1,4096] @ [4096,N]` bf16, span = per-launch span (a launch is bounded by its **slowest** MME view,
not the median — the median understates a memory-bound launch). **MEASURED**

| N | bytes | achieved | % of 2.45 TB/s nominal | % of a pure `.clone()` (2.07 TB/s) |
|---|---|---|---|---|
| 512 | 4.20 MB | **1.14 TB/s** | 47 % | 55 % |
| 2048 | 16.79 MB | **1.94 TB/s** | 79 % | 94 % |
| 8192 | 67.13 MB | **2.19 TB/s** | 89 % | 106 % |

**⇒ At N ≥ 2048 the M=1 GEMV is within 6 % of a pure device memcpy and at 79–89 % of hardware peak.
Below ~16 MB of traffic it collapses.** **MEASURED**

**⇒ Small-tile guidance: keep a decode weight tile at or above ~16 MB.** Below that you are paying
launch/latency, not bandwidth, and the loss is large (1.14 vs 1.94 TB/s at the two nearest points).
**MEASURED**

(sec-the-cliff-is-a-tpc-gemv-phenomenon-the-dma-engine-does-not-h)=
### The cliff is a TPC/GEMV phenomenon — the DMA engine does NOT have it

This is a scope correction we had to make, and it matters because the naive reading is *"small
transfers are slow on this hardware"*, which is **false**.

**The DMA engine, measured** (unions over the DMA tids, never sums; all four points **pass** their
precondition — busy ≥ 99.8 %, ops available ≥ 18.9): **MEASURED**

| size | DMA engine | vs the TPC *stream* envelope (2,147 GB/s) |
|---|---|---|
| **16 MB** | **1,775.1 GB/s** | −17.3 % |
| 64 MB | 1,776.6 GB/s | −17.2 % |
| 256 MB | 2,021.3 GB/s | −5.9 % |
| 1024 MB | 2,028.4 GB/s | −5.5 % |

**⇒ The DMA engine passes its precondition at 16 MB and delivers 1,775 GB/s. There is NO small-size
cliff on the DMA engine.** The 1.14 TB/s collapse is a **TPC/GEMV** phenomenon. **MEASURED**

**⇒ The DMA penalty is TWO-REGIME, and it is a penalty against the TPC *stream* envelope only.**
And **against the TPC `memcpy` path the DMA engine is FASTER at every size measured** (1,776 vs 1,014
@64 MB; 2,021 vs 1,704 @256 MB; 2,028 vs 1,888 @1024 MB). **The former blanket claim — *"routing
bytes through the DMA engine instead of the TPCs costs 14–24 %"* — is WITHDRAWN.** **MEASURED**

> **Two traps inside this one number, both of which produced wrong figures before:**
>
> 1. **A mislabelled row.** A row reading *"D2D copy (**DMA engine**) | 1,014 / 1,704 / 1,888 GB/s"*
>    is **not** the DMA engine: eager `y.copy_(x)` lowers to a **TPC `memcpy_u8`** kernel (768 TPC
>    kernel events, **zero** DMA-engine events). Under `torch.compile` the same op **does** go to the
>    engine. **Whether an op reaches the DMA engine depends on whether it is inside a compiled
>    region** — check, do not assume. **MEASURED**
> 2. ~~**A 512 MiB C++ bench point reading 1,646 GB/s sits BELOW the measured 256 MB (2,021) and 1 GB
>    (2,028) points.**~~ **CLOSED — RESOLVED 2026-10-11. The point is RETRACTED and the curve is
>    monotone.** Two independent reasons, either of them sufficient: **(a)** the bench times
>    `launch → sync` **inside its repetition loop**, so its **622.1 µs** median is a *host* figure
>    carrying the per-rep launch+sync cost — the device union is **530.5 µs** and is *identical*
>    whether you sync once or per rep, and the ~90 µs difference is exactly the overhead it needs
>    (530.5 + ~90 ≈ 620 ≈ 622.1); **(b)** an **arithmetic slip**: `1,073,741,824 B / 0.6221 ms` is
>    **1,726 GB/s, not 1,646**, and 1,646 corresponds to **652.3 µs**, which is none of the bench's
>    min (608.1) / median (622.1) / mean (635.2) — **it was never a bench figure at all.** The
>    **corrected point is 2,023 GB/s** (flat 1-D **2,022.9** vs shaped 2-D **2,023.5** — **0.03 %
>    apart**, so the 2-D hypothesis is **dead**: the GC flattens a contiguous 2-D memcpy).
>    **MEASURED.** *Artifact: `Archive/by-date/2026-10-11/dma_open_items/OPEN-ITEMS-c2-and-512MiB.md`
>    §2 (the four-cell arm `d2b.py`, the overhead harness `d2b_ovh.py`, the pre-committed falsifier
>    `D2b_PRE_COMMITTED_FALSIFIER.md`).* **⇒ Do not carve an outlier out of this curve.** Full
>    treatment, including how the wrong point survived four passes: **{doc}`01-hardware`**.

(sec-the-general-lesson)=
### The general lesson

**Bandwidth on this hardware is size-dependent, and different engines have different size behaviour.
A bandwidth figure without its size is not a figure.** This is why the manual's convention is to quote
the size with every rate. **MEASURED**

---

(sec-the-moe-path-is-six-materialising-stages-not-four)=
## The MoE path is SIX materialising stages, not four

This is a porting-relevant counting error. A routed-expert path "obviously" has four stages —
gather, dequantize, concatenate, GEMM. On this stack it has **six**, and the two that get forgotten
are the ones that multiply the op count.

(sec-the-chain)=
### The chain

Read from the source. **source read** (the DSv4F implementation)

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
> expression` from dynamo, not as a correctness failure. **source read** — the guard's own comment names
> `isnan` + `bool(bad.any())` as the graph break and cites the port's own rule against it
> (`ops.py:1118-1125`). *(A standalone compiled probe did hit it: the port's pre-flight feeds fp32 scales
> for exactly this reason — `Archive/by-date/2026-10-14/fp4-layout-probe-cm/test_cm_equiv.py`. **The
> failure itself is not logged anywhere a reader can open** — treat that half as inherited, not as a
> measurement.)*

(sec-the-measured-cost-per-stage-dsv4f)=
### The measured cost, per stage [DSv4F]

Two frames: **F2** = whole-trace ÷ 4 steps; **F1** = the decode window. **MEASURED [DSv4F]**

| stage | ops/step (F2 / F1) | merged ms/step (F2) |
|---|---|---|
| (1) gather packed fp4 | 3,096 / 2,826 | 3.85 |
| (2) gather scales (fp32) | 3,096 / 2,826 | 1.89 |
| (3) `bitshift` (e8m0 exponent) | 9,288 / 8,478 | 0.74 |
| (4) `expand` (broadcast) | 45,365 / 41,409 | **10.78** |
| (5) **dequant kernel** | 9,288 / 8,478 | **22.63 / 20.66** |
| (6) `cat` | 4,365 / 3,974 | 0.22 |
| consumer: expert GEMM | 3,096 / 2,826 | 4.07 |
| **producer path (1)–(6)** | **74,498 / 67,990** | **30.84 / 28.15** |
| *the three "obvious" kernels only* | *21,672 / 19,782* | *27.21* |

**⇒ The path's op count is 3.4× the three named kernels.** If your port's accounting counts only the
kernels you wrote by hand, you will undercount the path by that factor.

(sec-fp8gemmv2-is-2-d-only-a-loop-over-experts)=
### `fp8_gemm_v2` is 2-D only ⇒ a loop over experts

`torch.ops.hpu.fp8_gemm_v2(A, trans_A, B, trans_B, D, out_dtype, A_scale_inv, B_scale_inv, bias,
accumulate) -> Tensor` takes **2-D tensors**. It does **not** batch. So a batched expert GEMM becomes
**G separate 2-D calls**. **source read** (schema read from the installed library)

**At K = 6 routed experts per token and 43 layers × 3 weights, that is 774 GEMM calls per decode
step.** **MEASURED [DSv4F]**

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
> narrower.** A 2-D call that satisfies every clause — `A` `float8_e4m3fn` `[1, 4096]`, `B` `[2048,
> 4096]` with `trans_B=True`, `out_dtype=bfloat16`, `A_scale_inv` a **0-dim** float32,
> `B_scale_inv=None` — raised **`fp8_gemm_v2 is not yet supported on HPU`** inside a
> `torch.compile(fullgraph=True)` region, while the model's own path calls the same op successfully.
> **Which argument it objects to was NOT isolated** (candidates: the `M = 1` extent, the 0-dim
> `A_scale_inv`, the operand alignment), so **do not read the four clauses as a guarantee** — if you
> restructure a call site, budget for bisecting the arguments. **MEASURED-as-inconclusive** *Artifact:
> `Archive/by-date/2026-10-14/fp4-layout-probe-cm/test_cm_equiv.py`.*

**The K-axis order is FREE**, and this is the single most useful layout fact in the MoE path: because
the contraction is a sum over `K`, **any permutation of `K` applied to *both* operands leaves the
result unchanged.** The reference implementation exploits exactly this — it lets the dequant kernel
emit its **native** 64-byte-chunk interleave and permutes the much smaller **activation** to match,
rather than un-permuting the large weight. **MEASURED**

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
> the strides.** *Check: a ~30-line probe (identity LUT, a known nibble pattern, `kexp ≡ 0`) reads the
> emission straight off the output bytes — `Archive/by-date/2026-10-14/fp4-layout-probe-cm/`. Verified:
> both kernels match their analytic models at **100.0000 %** over 25,165,824 positions, and the two
> operands are **byte-identical** under the K permutation `s_cm = par(c)`,
> `c_cm = blk + ell(c) + 32·s_sh`.* **MEASURED**
>
> **And the route this describes was then built and priced end-to-end — it is MEASURED, and it is
> BANKED, NOT WIRED: `notes/fp4-cm-major-route.md`; the numbers behind it:
> `Archive/by-date/2026-10-14/fp4-layout-probe-cm/` — `REPORT-CM.md` §4 and
> `REPORT-CM-MEASURED.md`.** Store the packed experts **C-major with N
> innermost** and the four expand nodes go to **zero** (`DmaBroadcast` 0, `DmaMemcpy` 0, one
> 3,146-byte activation permutation left), with the operand's K order becoming the packed
> activation's natural (byte, nibble) order. Traffic **−16.840 GB/step**, confirmed on two independent
> instruments; **3.53–3.58 ms/step** measured at the dequant call — **not** a step time. **Read it
> before re-deriving any of this**, and note the two numbers it says must never be quoted: the expand
> frees only **27.4 of the ~76 µs/call it removes** (the rest was already overlapped with the TPC
> kernel), and the **−9.584 ms/step** figure is a superseded `dma_expected_duration` **prediction**.
> Its residual ~1.2× per-byte cost is **structural** (three candidate mechanisms tested and refuted).
>
> **A zero-copy `expand` spelling does NOT avoid the broadcast.** Writing the exponent as a stride-0
> view of size > 1 instead of `repeat_interleave` still makes the GC **materialise** the stride-0 dim
> into a `DmaBroadcast` node; only a **size-1** exponent dim compiles to **0** DMA. **MEASURED**
> *(same artifact.)*

(sec-dead-end-remove-the-cat)=
### DEAD END: "remove the `cat`"

This one is worth recording in full because it looks like an easy win and it is not.

- **The `cat` is real and on the path.** Read off the compiled IR: in **277 of 277** graphs that
  contain the fp4 dequant op, `aten::cat` consumes its output. The pattern
  `ListConstruct(fp4_dequant, fp4_dequant) → aten::cat → aten::view → aten::select →
  hpu::fp8_gemm_v2(..., select, ...)` is read directly off the IR text. **MEASURED**
- **But the GC inserts its own layout ops for GEMM staging regardless.** In a controlled A/B (one
  synthetic recipe, `cat` vs no `cat`), `concat_logical` is present in **BOTH arms, 2 nodes each** —
  the graph compiler inserts `concat_logical` + `memcpy_dma` itself to stage a GEMM's operands. **A
  recipe containing a GEMM contains DMA layout ops whether or not the user's `cat` is there.**
  **MEASURED**
- **~~A recipe containing a GEMM contains DMA layout ops whether or not the user's `cat` is there.~~**
  **CORRECTED 2026-10-14 — that generalisation is FALSE as stated.** The GC **absorbs** a GEMM
  operand's layout into the GEMM *descriptor* whenever the operand's memory order is
  descriptor-expressible, so a GEMM-containing recipe can compile to **ZERO** layout DMA nodes.
  Measured on the DSv4F dequant path: the *same* recipe, the *same* GEMM, the *same* `cat`, gives
  **4** DMA layout nodes when the `repeat_interleave` expand is inside and **0** when the exponent is
  passed in as an input — and those 4 nodes' own names say `expand/broadcast/33/…`, i.e. they are the
  **broadcast's** staging, **not the GEMM's operand staging**. The `concat_logical` node is present in
  both arms (engine `None`, in place), which is the part of the bullet above that *does* hold.
  Separately measured: an operand whose memory is K-contiguous and one whose memory is N-contiguous
  both give **0** layout DMA nodes, with `trans_B=True` and `False` alike, and a pure GEMM on the same
  logical matrix in either memory gives a **0.0** diff — so the MME genuinely consumes either
  descriptor. **⇒ Whether layout DMA appears is a property of the operand's memory order, not of the
  presence of a GEMM.** *Artifact: `Archive/by-date/2026-10-14/fp4-layout-probe/` (arms B/G/H/J) and
  `Archive/by-date/2026-10-14/fp4-layout-probe-cm/` — `A_CTL` 45 nodes / 2 `DmaTranspose` +
  1 `DmaBroadcast` + 1 `DmaMemcpy` at 1.5101481958762886 / 24.462371134020618 / 24.162371134020617 /
  24.162371134020617 µs (the model's own four expand nodes, to 16 s.f., so the census can fail) vs
  `B_CTL_PRE` 28 nodes / **0** DMA / 2 `Concatenate`.*
- **And the `cat` does not lower to what you would guess.** It lowers to **`concat_logical` with
  engine `None`** plus **2× `memcpy_dma`** — the concat itself carries no engine; the DMA nodes do.
  **MEASURED**
- **The IR cannot decide critical-path membership at all**: the sidecars carry **no unique node ids**
  (a producer reference is an *op name*), so instance-level path questions are undecidable from the
  IR. **MEASURED** (a property of the format)
- **And the one synthetic measurement of the delta is INCONCLUSIVE, not negative**: it did not assert
  its own precondition (no `pending ≥ 2`, no `device_busy ≥ 80 %`), and it **changed the engine mix**
  (DMA 6 → 4, TPC 2 → 4) while removing the cat. Its span delta (42 µs) is consistent with the cat
  costing roughly its own work, i.e. no material extra serialisation — but that is a hint, not a
  result. **MEASURED-as-inconclusive**

> **⇒ Verdict: "remove the cat" is NOT an actionable lever — but NOT for the reason given here until
> 2026-10-14.** That reason ("the GC re-inserts the equivalent layout work for the GEMM's operand
> staging, so removing the user-level `cat` cannot remove the DMA layout ops") is the generalisation
> the bullet above **corrects as FALSE**. The ground is narrower, and it is enough: the `cat` lowers
> to `concat_logical` with engine `None` plus `memcpy_dma`; on this path the layout DMA is the
> **expand's** staging, not the cat's — the no-expand control, with the cat present, compiles to
> **0** layout DMA nodes — and the one synthetic measurement of the delta is **inconclusive** (it did
> not assert its precondition and it changed the engine mix). **Do not spend a run on it.** Recorded
> here so nobody re-walks it. **MEASURED**

(sec-what-the-moe-path-is-already-doing-right-so-you-don-t-fix-it)=
### What the MoE path is *already* doing right (so you don't "fix" it)

- **The MoE path is already ONE multi-engine recipe per layer**, carrying **66–67 % of device time**,
  with the dequant and the GEMM **already sharing ONE submission** (172 launches carry both under one
  recipe handle). **MEASURED / NOTE-CLAIM** — corroborated by two independent instruments at 66.42 %
  and 67.04 % on different ranks. *(The two numbers are **not** identical by construction: a recipe
  handle is a **per-process pointer**, so cross-rank aggregation is invalid.)*
- **99.11 % of decode engine-labelled device work is already in multi-engine recipes**, and **no
  MME-only recipe exists anywhere in the corpus**. **MEASURED**
- **Concentration**: the top-1 recipe is **67.0 %** of engine-labelled time; top-5 77.2 %; top-20
  86.4 %. The step is **one big multi-engine recipe replicated ~43×**. **MEASURED [DSv4F]**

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

> **`wall = 21.724 + 0.996812 · merged`, R² = 0.999931** (n = 12). **MEASURED**

where **`merged` ≡ `|union(kernel ∪ hpu_op Dma*)|` — device OCCUPANCY, not summed work.**
**MEASURED**

**The wall responds to `merged` and to nothing else measured. MEASURED**

| predictor | r² | sign |
|---|---|---|
| `merged` | **0.9999** | correct |
| `~device ops` | 0.565 | correct but far weaker |
| `~syncs` | 0.195 | **wrong sign** |
| `~launches` | 0.15 | **wrong sign** |
| `~interval count` | 0.10 | **wrong sign** |
| `~recipes` | 0.066 | **wrong sign** |

**The number that makes the point: 925.1 ms of summed device work fits inside a 70.5 ms of occupancy
— 13.1× parallelism. MEASURED [DSv4F]**

> **⇒ Reducing total device work does not reduce the wall. Only the UN-OVERLAPPED part counts.**
> A doctrine that optimises summed kernel time optimises the wrong quantity.

**Corollary, and we had to retract our own claim to learn it:** *"the binding resource is the
op-issue path"* is **refuted** for the current code state — a 25 % kernel-count reduction at a
code state whose device was only ~20 % occupied left the wall **flat** (0.307 → 0.316 s).
**MEASURED**

(sec-the-caveats-and-they-are-the-point-of-this-section)=
### The caveats — and they are the point of this section

We got this wrong once by quoting the relation without its limits. Do not repeat it.

> **⚠ CAVEAT 1 — the slope is NOT validated out-of-sample.** A pure-extrapolation split gives
> **`b` = 1.298 instead of 0.997 — 30 % too steep**, under-predicting the slowest run by **94.8 ms**.
> **`b = 0.996812` is determined by one pair of runs (the E4 pair).** **Quote it with its run set.**
> **MEASURED**
>
> **⚠ CAVEAT 2 — read the evidence as "the kernel channel is REFUTED", not as "the DMA channel is
> CONFIRMED."** The kernel channel's pooled out-of-sample R² is **negative in every split** (−1.63,
> −4.18, −9.96, −0.16) while the alternative's is 0.999926 / 0.999898 / 0.996995 / 0.891593. One
> channel being bad does not make the other one *proven*; it makes it the best available.
> **MEASURED**
>
> **⚠ CAVEAT 3 — there is a second fit of the same phenomenon**: `wall = 21.63 + 0.9929·merged`,
> R² = 0.99994 (n = 8). Two fits, different run sets, slightly different constants. **Say which one
> you are quoting.** **MEASURED**
>
> **⚠ CAVEAT 4 (added 2026-10-12) — an `a + b·X` fit is only as identifiable as the corpus it was
> fitted to.** The relation above is a **cross-sectional** fit across runs, so it is not itself the
> case in point — but the project's own 2-D sweep shows how the *form* fails when it is fitted to a
> **1-D** one: `W = a + b·M` gets slope **3.22** when the swept knob is matmul *size* and **1.54** when
> it is matmul *count* — the same physical quantity, a **2× discrepancy** — and the resulting 2-point
> fit misses an intermediate size by **15 %**. **Read any `a + b·X` here as a description of its run
> set, not as a law.** Before extrapolating one, check that the corpus varied more than one dimension,
> or that the dimension you are extrapolating along is the one that was swept. **MEASURED**
> *({numref}`sec-the-co-residency-effect-the-most-useful-worked-example-in-th`'s 2026-10-12 update; `Archive/by-date/2026-10-12/engine-overlap/REPORT.md` {numref}`sec-the-cost-currency-is-the-bundle-not-the-instruction`.)*

(sec-what-is-not-established-about-decode)=
### What is *not* established about decode

- **Whether the engine's cross-engine intersections are REAL concurrency.** A TPC∥DMA intersection
  figure of **12.531 ms/step** has moved three times in one day, each move forced by a measurement. It
  is **UNRESOLVED**: measurement spread (0.09–0.89 %) puts the deciding margin **inside the noise**;
  the load-transfer extrapolation is uncertain by **tens of percent**; and the quantity that decides it
  **was never measured** — the deciding arm held the variable fixed, which made its own pre-committed
  falsifier **unevaluable by construction** (a design flaw, not a null result). Two harness-calibrated
  routes both give `O/M ≤ 1` and differ by **33 %** (0.99 vs 0.66) — **that spread IS the honest
  measure of how soft the estimate is.** **MEASURED**

  > **QUANTIFIED 2026-10-12 — the deciding arm was run, and it lands just over the boundary. The status
  > is otherwise unchanged: still neither established nor dismissed.** The quantity the paragraph above
  > says "was never measured" — `p`, the co-residency inflation that turns the measured DMA union `W`
  > into true DMA busy time `M = W/p` — is now **measured as a function of the TPC:DMA ratio**
  > (**19 arms** — 17 ratio points, the three no-co-tenant `sw_t0_*` arms collapsing into one; it is a 2-D sweep over TPC load × DMA bytes, which the archived 1-D sweeps could not do). The
  > engine's own ratio is `43.493/27.562 = 1.578`; the two arms bracketing it give **`p = 2.23–2.28`**
  > (r 1.51 → 2.28, r 1.77 → 2.23), hence **`M(W0) = 12.1–12.4 ms/step`** and **`O/M = 1.02`**
  > (band **1.01–1.04**).
  >
  > **`O/M` band reconciled 2026-10-12 — the source's band was internally inconsistent.** The band is
  > `O·p/W = 12.531/(27.562/p)` over the **two arms that bracket** the engine's ratio, `p = 2.23–2.28`
  > ⇒ `12.531/12.4 = 1.01` … `12.531/12.1 = 1.04` (exact quotients **1.014–1.037**). The source
  > report's {numref}`sec-vector-registers-and-dtype-rules` **table** prints this as **1.01–1.03** (a truncation of 1.037); its **answer box**
  > prints **1.01–1.59**. **1.59 is not a bracket of the engine's operating point:** it is `O/M` at
  > `p = 3.50`, the inflation measured at TPC:DMA ratio **1.96** — the **third**-nearest arm — whereas
  > the engine's ratio 1.578 lies *between* the two nearest arms (1.51 and 1.77). Widening to the
  > three nearest arms (`p = 2.23–3.50`) is what yields 1.59, and it is incoherent with the same
  > box's central `O/M = 1.02`, which is the two-arm figure (the source's own reducer prints
  > `O/M = 1.21` for the three-arm set). **The two-arm band 1.01–1.04 is what the data supports.**
  > *(Verified by re-running the source's reducer, `Archive/by-date/2026-10-12/engine-overlap/eo_analyze.py` §D.)*
  >
  > **The ceiling for the intersection to be real is `p ≤ 2.200`** (`= W_DMA/O = 27.562/12.531`):
  > above it, the intersection would claim more hidden DMA work than exists. The measured value sits
  > **just over** it. **So the intersection consumes ≈100 % of the DMA work that could possibly be
  > hiding under it** — against **≈45 %** (`12.531/27.562 = 45.5 %`) of the measured `hpu_op` DMA
  > union. *(The source's first mention of this fraction reads "~44 %" and its second "45 %"; the
  > quotient is **45.5 %**, so 45 % is the one the arithmetic supports.)*
  >
  > **Read that as a knife-edge, not as a verdict — in either direction.** Both readings survive every
  > measurement made: if the `hpu_op` window is the execution window (`p = 1`), then `M = 27.56` and
  > **45 %** of the DMA work is hidden — unambiguous overlap; if `p ≈ 2.25`, essentially **all** of it
  > is hidden and the intersection is saturated. **But the `O ≤ M` test does not come out the same under
  > the two readings, and this block previously said it did.** *(Corrected 2026-10-12 — the sentence
  > read "Under **both** readings the intersection is **≤** the available DMA work, so it passes the
  > `O ≤ M` test", which contradicts this block's own `O/M = 1.02` and its "sits just over it"
  > above.)* Under the `p = 1` reading the intersection is comfortably inside the available DMA
  > work (`O/M = 12.531/27.562 = 0.455`); at the bracketing `p = 2.23–2.28` it is **just outside** it
  > (`M = 12.089–12.360`, `O/M = 1.014–1.037`). **So the `O ≤ M` test is met by one reading and missed
  > by 1–4 % by the other — a knife-edge in either direction, and neither reading licenses a claim that
  > the intersection is legitimate.** What does **not** survive is the **magnitude**:
  > the DMA busy behind it is uncertain by **2.2×**, so any pricing that treats the engine's DMA union
  > (27.562 ms/step) as device time is wrong by that factor. **A self-consistent iteration**
  > (`p = f(r_true)` with `r_true = 1.578·p`) converges to `p ≈ 2.25`, so the two conventions agree.
  >
  > **What would settle it, stated plainly:** an **engine-side `DUMP_POST_GRAPHS` on one W0 decode
  > step**, which gives `M(W0)` directly and turns `O/M = 1.02` into a measurement instead of an
  > extrapolation. That needs a **vLLM run** — **NOT RUN**, and it is the single highest-value next
  > measurement here. *(Two smaller gaps the sweep leaves: `p` was not measured at a ratio of exactly
  > 1.578 — the nearest arms are 1.51 and 1.77 — and the engine's DMA **byte** counts are not
  > derivable from the archived traces. Source:
  > `Archive/by-date/2026-10-12/engine-overlap/REPORT.md` {numref}`sec-three-levels-of-concurrency-each-with-its-own-unit`–{numref}`sec-vector-registers-and-dtype-rules`.)*
- **The size of the ~21 ms host constant's sync-wait vs host-compute split.** `synchronizeEvent`
  carries a Synapse **stream** id, not an OS tid, so it cannot be intersected with the runner thread.
  **UNKNOWN** — settling it needs a runtime change (a `record_function` around each blocking sync at
  the point the runtime issues it).
- **Whether the DMA channel choice is right for *your* model.** Our verdict rests on three reasons
  (load-tracking, subset/definitional, and the wall fit); a fourth argument we originally gave
  (seriality/saturation-collapse) was **retracted**, and the supporting sentence in one note **reads
  inverted against its own conclusion**. Re-derive it on your traces. **MEASURED / OPEN**

(sec-the-device-time-decomposition-for-orientation-dsv4f)=
### The device-time decomposition, for orientation [DSv4F]

> **⚠ This table is a PRE-OPTIMISATION BASELINE, not a current profile.** It is one decode arm —
> **`lad_traceW0`, rank 0, 4 decode steps, `merged` = 66.1349 ms/step** — taken at a code state
> **before** the staging work of {numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate` and {numref}`sec-an-in-place-write-costs-what-the-functionaliser-can-see-a-vi` landed. Its own step is **66.13 ms** against
> **10.6 ms** at bucket 1 on a later state of a parallel port of the same model, so it describes
> what was left to fix, not where a tuned step spends its time. **Re-take it before you steer by
> it.** The two families it ranks first by *union* (`DmaMemcpy`, `DmaTranspose`) are also the ones
> whose op counts fall fastest when staging is fused away — **treat the `Dma*` counts as the
> symptom to watch while fusing staging, not as a budget to optimise within.** *(A later
> decomposition of the same model — TPC 88.6 % of the union at bucket 8 — is a different arm on a
> different port state and does not supersede this table's rows; it only shows how far the mix can
> move.)*

**The column is the family's own UNION — its device *occupancy* — and it is NOT a removal price.**
That distinction was missing from this table until 2026-10-13, and the header even called the column
`merged`; it is not `merged` (the whole step's device union, **66.1349 ms/step** — measured on the
**`lad_traceW0`** arm, **rank 0**, 4 decode steps; a different trace of the same model gives a
different `merged`), it is the family's own busy-set union.

| family | ops/step | union ms/step | **leave-one-out (LOO)** | **LOO / union** |
|---|---:|---:|---:|---:|
| `fp4_dequant` | 9,288 | 22.6330 | **12.0862** | **53.4 %** |
| `DmaMemcpy` | 84,090 | 16.9399 | **10.7841** | **63.7 %** |
| `GEMM` | 8,924 | 11.4767 | **7.5155** | **65.5 %** |
| `DmaTranspose` | 50,790 | 7.0449 | **1.6471** | **23.4 %** |
| `DmaBroadcast` | 6,235 | 5.0750 | **1.5357** | **30.3 %** |
| `gather_nd_*_u8` | 3,096 | 4.3820 | **2.0692** | **47.2 %** |
| `fused_wqa_wkv` *(an event-subset cut, not a family)* | — | 0.2505 | **0.0000** | **0 %** |

**Three families are 46 % of `merged` (by the LOO column; 77 % by union).** **MEASURED [DSv4F]**. Note
the shape of this table: the two largest *op counts* are not the two largest *time* items, and the
family with the largest op count is not in the top three by time. **Count and cost are different
questions.**

#### The node-count census is not a cost model — and there is a family this table cannot show

Two facts hold at once, and a reader needs both:

- **Metadata nodes are numerous and free.** `Reshape`, `StaticReshape`, `logical_slice_fwd`,
  `ExpandDims`, `Split` and `Concatenate` appear in the post-graph dumps and are **absent from the
  device trace entirely**. A census reporting "74.6 % of node executions are metadata" is therefore a
  *graph-node* count with **no device-time implication**, and pricing a fusion from node counts
  overstates the win.
- **Many tiny integer nodes are numerous and expensive.** On a parallel port's **bs = 2** arm
  (81 recipes, 14.30 ms attributed), one family of integer layout arithmetic — `ge_i32` 609 µs,
  `div_mod_i32` 599, `where_i32` 542, `cast_i64_to_i32` 493, `less_i32` 446, `and_i8` 431,
  `constant_i64` 306, `add_i32` 213, `gather_elements` 114 — the **nine largest** members total **3,753 µs**, and the family totals
  **4,356 µs, 30.5 % of the attributed step**: the **largest single term** on that arm. Each node is **1–3 µs**, so the family
  is invisible in any per-node ranking and in TPC lane-time, yet together it dominates. In one
  2-layer attention recipe, 78 integer TPC nodes cost ~124 µs of 182 µs per execution.

**They are distinguishable only by engine identity in the trace, not by op name.** That is why the
table above, which ranks node-name families over a *different* arm (W0, bucket 8), has no such row:
its families are named kernels, and a 1–3 µs node never reaches a ranking built from them. **Do not
add this family to the table above** — it is another arm, and it would mix two populations.

**⇒ The category this names, for the regime table.** "Many tiny integer nodes" is neither bandwidth-,
compute- nor launch-bound in the usual sense — it is **per-node cost paid ~78 times per recipe**. A
reader following a launch-bound diagnosis concludes "fewer, larger ops", which is right but does not
say *which work to delete*. The audit that does: rank nodes by **engine identity × count × mean
duration**, not by count alone, and look for a large count of sub-5 µs TPC nodes.
**MEASURED** (a parallel port's bs = 2 arm, TP4×PP1 — their port state, not ours).

> **The quantity the families add up to: `merged` is a SUM of per-recipe unions, and that is exact.**
> Because recipes execute sequentially — **cross-recipe overlap is exactly zero** — the **110
> per-recipe busy sets partition `merged`**: `25.295` (attention) + `40.642` (MoE/FFN) + `0.198`
> (head/embed/sampler) = **66.135** against `merged` = **66.1399**, a **0.007 %** difference.
> **MEASURED.**
>
> So the arithmetic that is *illegal* is summing **event** durations ({numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 1) — not summing
> recipe unions, which is the correct model and is what makes this section's tables additive. Two
> consequences worth carrying:
>
> - **The partition is the evidence for the seriality**, and the seriality is the reason the sum is
>   legal. Neither statement stands alone; quote them together.
> - **The sum is exact only when every device event belongs to a recipe.** Eager-placed nodes have no
>   recipe and sit outside the partition — on a Qwen decode trace the recipe-less events were **11 %**
>   of the device union. Where the partition does not close, the shortfall is the eager work, and it
>   belongs in its own row rather than folded into a family.
> - **Per device, never across devices**: in TP the ranks run in lockstep, so per-rank sums are
>   replicas; the step wall is the slowest rank plus the host term.

> **⚠ Read the LOO column, not the union column, when you are pricing a change.**
>
> **A family's union is an *occupancy*; the most a change that removes that family can free is its
> *leave-one-out* — how much `merged` actually falls when the family's intervals vanish.** The LOO
> is **below** the union, and the reason is arithmetic: families overlap. On this trace the **710**
> family unions sum to **88.65 ms** — the 16 named rows of the per-family ranking summing to
> **76.884** plus that ranking's own derived 694-family remainder of **11.768** — against a `merged`
> of **66.14 ms**, so **22.5 ms (25 %)** of the summed union is cross-family overlap.
>
> Over the **seven** event-subset cuts whose LOO is fractional — the six families above plus the
> `_internal` staging subset, which keeps 63.7 % — **the LOO spans 23.4 %–65.5 % of the cut's own
> union.** So the two readings are not interchangeable in either direction: **the union *overstates*
> what a removal buys** (by **1.5–4.3×** on these rows), and **the LOO *understates* the family's
> coverage** of that time, for the same reason. **Quote the LOO when you are pricing; quote the union
> when you are describing occupancy; never substitute one for the other.**
>
> The `fused_wqa_wkv` row is the sharpest case, and it is not a rounding artefact: **0.2505 ms of
> work and a marginal of exactly 0.0000** — the rest of its recipe still occupies that time, so
> removing it buys **nothing**. **You cannot cut inside a recipe and expect a saving.** That is why
> the span boundaries that matter are **recipe** boundaries.
>
> *Two controls from the same artifact, because the table alone cannot tell you which regime you are
> in.* **(a)** For a **handle-complete** span the trace price is essentially exact: the one clean
> single-variable ablation the archive holds (W1 = W0 with the `fp4_dequant` device body removed, same
> op, same signature, same launches, same recipes) takes `merged` **66.1349 → 51.5456** (the same
> `W0` arm, rank 0, as above), a **−14.5892** fall, of which
> `Δ own_union(MOE_ROUTED) = −14.5465` is **99.7 %**. **(b)** For a cut **inside a
> run** the trace is a **lower bound** and under-prices by a measured **21.1 %**
> (LSO predicts W1 `merged = 54.0936`, measured 51.5456 — the complement's union *shrinks* by 2.55 ms
> once 22.6 ms of TPC work vanishes, because the non-fp4 events **inside the same recipes**
> re-overlap). **The gap is intra-recipe, which is consistent with the measured fact that
> cross-recipe overlap is exactly zero.**
>
> **MEASURED** *(all rows and both controls re-derived for this table from the archived scripts:
> `Archive/by-date/2026-10-12/span-ranking/` — `REPORT.md` §3's event-subset table, `sr8_spans.py`,
> `sr11_final.py`, `sr9_ablation.py`; the family unions and `merged` cross-check against the
> per-family leave-one-out ranking in the same project's `notes/interval-census.md` {numref}`sec-the-failure-measured`.)*

(sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate)=
### The largest single node in the decode step is a KV-slab materialisation — BYTE-bound, and its removal by a span rewrite is MEASURED

*(Added 2026-10-13. A single-node finding from one decode run of the port at **TP=4 across all four
modules, unpinned**. It is a **compiled-graph** measurement plus trace arithmetic, not a timing run,
and it is `[DSv4F]`. **Extended the same day by the two-arm compile gate that discharged the rewrite's
conditionality — the verdict box here, the gate itself at the end of this section.**)*

> **VERDICT — the conditionality behind this span's rewrite is DISCHARGED.** The rewrite plan's floor
> for replacing this span — **`0.2324 ms/step`, 42.2× span-internal / 1.17× model** — rested on an
> **inference**: that spelling the slab as a **declared tensor operand**, read and written **through
> its base address**, **removes the staging pass** rather than moving it elsewhere. **That inference is
> now a measurement**, because the experiment designed to discharge it ran, and **its control
> succeeded — twice**:
>
> | arm | geometry | graph nodes | `memcpy_dma` staging nodes | nodes with non-zero `dma_expected_duration` |
> |---|---:|---:|---:|---:|
> | **control 1** — the shipped chain at this geometry, in the treatment's own process | 2,422 blocks × 1,600,000 B | 33 | **1** (`num_of_ROIs` **243**, dur **3719.180392235825**) | 3 |
> | **control 2** — the **full model at TP=4**, cold recipe cache, 21,769 post-graphs | real | 111 / 210 / 242 | **116** graphs carry it | **3,103** (116 of them the staging signature) |
> | **treatment** — the rewrite's spelling, same geometry, same process | same | 2 | **0** | **0** |
>
> **Control 1 reproduces this section's own node bit-for-bit** — same `guid`, same `num_of_ROIs`, same
> `dma_expected_duration` to the last digit, and the same `slice → memcpy → reshape →
> index_put/scatter_nd → index_select → gather` dataflow. **And the treatment, in the same process, on
> the same geometry, with the same compiler, produces no DMA node of any kind.** So the staging pass is
> a property of the **shipped expression**, and it does not exist when the slab is a declared operand
> accessed through its base address. **The rewrite's floor stands, and the span is worth rewriting.**
>
> **Two bounds on that, stated here rather than in a footnote.** **(1) It measures that the staging
> pass disappears — not what the replacement costs.** The treatment op is a **skeleton** at this
> geometry (the model itself may not be edited), so the rewrite's per-launch intercept — the plan's
> **N4**, its own named principal risk — is **still unmeasured**, and the floor's launch term still
> comes from a **harness kernel**, not from model nodes. **N4 remains UNKNOWN** ({numref}`sec-the-unknown-register` item 22).
> **(2) It does not repair the denominator below.** The `1.81 TB/s` discussion bounds the **shipped**
> pass's byte floor; this gate removes the **pass**. Those are different claims, and the gate settles
> neither the envelope nor the unmeasured regime the stage lives in.
>
> *Artifact: `Archive/by-date/2026-10-13/compile-gate-run/` — `REPORT.md` §0–§3, §5, §7 and the per-arm
> extracts `evidence/control_SHIP_REAL.json`, `evidence/control_SHIP_REAL_READ.json`,
> `evidence/control_SHIP_MINI.json`, `evidence/treatment_R3_REAL.json`. The floor composition and the
> branch table are the rewrite plan's own
> (`Archive/by-date/2026-10-13/attn-preamble-rewrite-plan/REPORT.md` §0–§0.5; that archived copy
> **predates the gate**, so its §0 headline still reads *"conditional on an inference"* — the
> **pre-gate text, retained deliberately as the record**).*

**What the node is.** The decode `ATTN_PREAMBLE` recipe compiles to **one** 111-node graph
(engines: `None` 53 / `TPC` 47 / `DMA` 9 / `MME` 2), and **exactly one** of its nodes is a staging
copy — `24_memcpy_116119_internal`, engine `DMA`, type `DmaMemcpy`, guid `memcpy_dma`,
`num_of_ROIs` **243**, `dma_expected_duration` **3719.180392235825** µs, `origin_nodes [97147]`. It
is **99.96 %** of that graph's whole DMA budget (3719.18 of 3720.59 µs). The operation it performs,
read from the **pre** graph for the same recipe (which has **no** memcpy node at all — the staging is
inserted by placement):

```
pre graph:  slice_7/slice/16750   guid "slice"   in ["8"]   out ["24"]
   8  : bf16 [800000, 2422]  strides [2, 1600000, 3875200000]   <- STRIDED view of the int8 slab
   24 : bf16 [32768, 2422]   strides [2, 65536, 158728192]      <- DENSE
        32768 x 2 = 65536;  2422 x 65536 = 158,728,192          <- the density check
   31 : bf16 [512, 64, 2422] strides [2, 1024, 65536, 158728192]
post graph: the node, inserted by placement
   24_memcpy_116119_internal  (engine DMA)   in [24_memcpy_116119]   out [24]
   24_memcpy_116119 : bf16 [32768,2422]  alias_of "124"  strides [2, 1600000, 3875200000]
   24               : bf16 [32768,2422]  alias_of "124"  strides [2, 1600000, 3875200000]
         ^ identical descriptors — an ADDRESS-ASSIGNMENT ARTEFACT, which reads as a self-copy.
           The pre graph is what settles the operation.
downstream (both graphs):  reshape -> [512, 64, 2422] = [head_dim, block, n_blocks]
   -> index_put/scatter_nd_onnx_fwd_bf16 (TPC)   <- the SWA cache WRITE
   -> ... -> int8 slab 123 -> ... -> 125
   -> index_select_1/gather_fwd_bf16 (TPC)       <- the SWA window READ
   -> gather/gather_elements_fwd_bf16 (TPC)
```

**The origin is the paged KV-cache slab.** The base tensor is int8 `[1600000, 2422]` =
**3,875,200,000 B = 3.875 GB**, `is_dense`, `persistent`, in DRAM; the node's input is a **bf16
strided view** of it and its output is the **dense** form. So the operation is a **strided → dense
materialisation of `32768 × 2422 × 2 = 158,728,192 B (158.7 MB)` per layer-launch** — the whole slab,
all 2,422 blocks, as a bf16 tensor. `n_blocks = 2422` and `block = 64` are fixed by the
`[512, 155008]` input of the `gather_fwd_bf16` in the `ATTN_CORE` instance, since
`155008 = 2422 × 64`.

**It is BYTE-bound, not descriptor-bound — and that reframes the fix.** Byte accounting from the dump:

```
staged destination (dense, MEASURED)   32768 × 2422 × 2 B   =    158,728,192 B  = 158.7 MB / launch
  × 43 launches/step                                        =  6,825,312,256 B  = 6.825 GB/step (one way)
  round trip (strided read + dense write)                   =  13.65 GB/step
byte floor  13.65 GB / 1.81 TB/s  (ASSUMED: midpoint of a RETRACTED range)  =  7.542 ms/step
  the same floor at the four MEASURED DMA points, 16 / 64 / 256 / 1024 MB (see the bandwidth section):
    13.65 GB / 1.7751 / 1.7766 / 2.0213 / 2.0284 TB/s       = 7.6897 / 7.6832 / 6.7531 / 6.7294 ms/step
measured S4 union (this span's own stage)                   =      7.7751 ms/step
  -> 1.011× / 1.012× / 1.151× / 1.155× those floors        = 98.9 / 98.8 / 86.9 / 86.6 % of envelope
```

> **CORRECTED 2026-10-14 — the launch count in the block above is `43`; the step issues `64`.** The same
> staging node runs in **two** recipes — **43 `ATTN_PREAMBLE` launches and 21 `ATTN_CORE` launches**,
> **disjoint in time** — so **every byte figure here scales by `64/43`**: `158.7 MB × 64 = 10.1586 GB`
> one way, **`20.3172 GB` round trip**, and the four byte floors become **`11.446 / 11.436 / 10.052 /
> 10.016 ms/step`**. **The `98.9 / 98.8 / 86.9 / 86.6 %` band is unchanged**, because both the bytes and
> the measured union scale together — so this section's *verdict* (the pass sits at ~99 % of the
> envelope, and the lever is **traffic**) stands; only its denominators were **1.49×** too small. The
> `43`-launch arithmetic is kept above as the record. **Population evidence, the second node's identity,
> and the reconciled rate: {numref}`sec-the-traffic-amplification-ratio-rank-spans-by-removable-byte`** — the `ATTN_CORE` node is `46_memcpy_124917_internal` in
> `Archive/by-date/2026-10-13/staging-origin-nodes-dump/evidence/post_decode_ATTN_CORE_210node.json`.

**The pass runs at 87–99 % of the DMA envelope — and the `~97 %` that used to stand here rests on a
denominator that is ASSUMED, not measured.** It is **not inefficient — it is efficiently doing work
that should not need doing**, which is the same shape of finding as the fp4 decode's fold ({numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free`) and
the same one-line lesson: *check the job before you optimise the kernel.* **The lever is therefore
TRAFFIC, not descriptor count.**

- **`1.81 TB/s` is not a measurement.** It is the arithmetic midpoint of the range `1,731–1,888 GB/s`,
  and **that clause was retracted on 2026-10-11**: those points are the **TPC `memcpy_u8`** path, not
  the DMA engine. **{numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at` carries no `1.81 TB/s` figure at all** — its DMA numbers are **1,775.1 /
  1,776.6 / 2,021.3 / 2,028.4 GB/s** — and {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at` explicitly rules this size class out: *"Below 16 MB
  we have no DMA-engine measurement at all."* **ASSUMED.**
- **Against the four real DMA-engine points the honest figure is a band, not a point.** At the four
  measured points the byte floor is **7.6897 / 7.6832 / 6.7531 / 6.7294 ms/step**, so the stage sits at
  **98.9 % / 98.8 % / 86.9 % / 86.6 %** of the envelope. **The verdict weakens and does not survive as
  stated — but it does not reverse.**
- **The denominator is unmeasured in the regime this stage lives in.** Per descriptor the pass moves
  **130,640 B** (`158,728,192 ÷ 1,215`) — **128× below** the smallest DMA-engine point (**16 MB** per
  copy). So we **cannot tell** whether **7.7751 ms/step** is the DMA engine's floor for this access
  pattern. **UNKNOWN** — a negative from a completed search, not a failed one.
- **The ratio is circular, and that is the most instructive part.** At `1.81 TB/s` the measurement
  implies **14.07 GB** of traffic against the counted **13.65 GB** — a **3.1 %** excess that *is* the
  "**1.031×**". At `2.0213 TB/s` it implies **15.72 GB**. **The denominator was selected to make the
  floor land on the measurement. That is fitting, not bounding.**
- **And a stronger constraint comes free from this section's own data: a floor cannot exceed its
  measurement.** At `1.731 TB/s` the byte floor would be **7.886 ms/step, above the measured
  7.7751** — impossible — so the envelope is bounded **below** by
  `13.65 GB ÷ 7.7751 ms` = **1.756 TB/s**, which **excludes the low end of the cited range on our
  own evidence**.

**What survives is the structural claim, and it is the one that matters: the pass is a 13.65 GB round
trip serving ~2.8 MB of useful fp8 KV.** An earlier reading of this stage bounded its byte floor at
"≤0.72 ms/step" from an assumed ≤30 MB/layer staging budget and concluded that the **descriptor** count
(**5.425 ms/step**) was the binding floor; the dump's real budget **refutes that byte floor by ≥10×**
and displaces it. **MEASURED / DERIVED** for the traffic and the counted bytes; **ASSUMED** for the
envelope; **UNKNOWN** for the envelope below 16 MB.

> **Provenance note, because it is how the wrong number got in.** The `~97 %` came from
> `Archive/by-date/2026-10-13/staging-origin-nodes-dump/REPORT.md`, which states the `1.81 TB/s`
> denominator flatly; the rewrite plan
> (`Archive/by-date/2026-10-13/attn-preamble-rewrite-plan/REPORT.md` §0.8) carries the **same number
> with the retraction attached**. **This section inherited the weaker source on exactly this point.**

> **One apparent tension, and it dissolves — the `17.27` "concurrency" is a marker artefact.** The
> arithmetic above implies **~101.6 GB/s per busy engine** at a "concurrency" of **17.27** — but
> **17.28 descriptors in flight on a five-lane pool is impossible** ({numref}`sec-the-dma-subsystem-eight-tids-four-cores-five-dram-sram-lanes`, *"five lanes in parallel"*),
> because the DMA marker **self-overlaps 14.5×** its own union ({numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 2): `Σdur/union = 17.28` is
> **self-overlap, not concurrency**, so neither the per-engine rate nor any floor built on it stands.
> At the real five-lane pool the descriptor floor is **26.04 ms/step = 3.35× the measurement**, and
> **a floor cannot exceed its measurement**, so the descriptor reading is refuted by its own data. *(That
> 26.04 is the plan's **52,460 descriptors/step**; this section's own identity below counts
> **52,245**/step, at which the same floor is **25.93 ms/step = 3.34×** — the two counts differ by 0.4 %
> and both refute the reading.)*
> **The only trustworthy S4 quantity is the union, 7.7751 ms/step** — which is exactly the quantity
> the byte reading uses, and why the *byte* reading is the one the dump supports. *(Artifact:
> `Archive/by-date/2026-10-13/dma-envelope-provenance/REPORT.md` §5.)*

**Two identities, and one UNKNOWN that must stay UNKNOWN.**

* **`1,215 = 243 ROIs × 5`, verified on two independent nodes.** A 243-ROI node contributes 9,720
  trace events over 8 launches = **1,215 per launch**; a **1**-ROI node contributes 40 events over 8
  launches = **5 per launch**, i.e. **5.0 per ROI**. The same ×5 closes the step total:
  `52,245 descriptors/step ÷ 43 launches = 1,215.0`. **The mechanism of the 5:1 ratio is UNKNOWN** —
  measured on two nodes, unexplained, and immaterial to the identity, which the node name, the budget
  and the count all fix independently. **Do not invent one.**
* **`dma_expected_duration` here is a computed value, not a measurement — and it OVER-predicts.**
  It is bit-identical (**3719.180392235825**) in all **118** instances of this node, across 4 ranks,
  both recipes, and both the decode and prefill compilations. And the trace's own `Σdur` for the
  `24_memcpy_*` population is **536.977 ms over 4 frames = 134.244 ms/step** (208,980 events =
  52,245/step) = **3.1220 ms/launch** — against the model's 3.7192: the model is **1.19× high**.
  **Quote both; use neither as the other.** *(Read this against {numref}`sec-the-cost-models-and-their-error-signs`'s per-transfer reading of the
  same field, where the measured window is **1.03–1.16× the model** — the opposite sign. The two are
  not the same quantity: {numref}`sec-the-cost-models-and-their-error-signs` compares one node's **window** with the model, this compares the model
  with a **sum of descriptor durations over a 243-ROI node**. Neither number transfers to the other
  case, and {numref}`sec-the-instrument-dumppostgraphs` trap 3's "optimistic lower bound" framing is therefore **size- and
  granularity-dependent, not a global sign**.)*
* **The census: 118 instances, ONE distinct staging origin.** Over **21,763** post-graph files,
  **118** staging nodes appear — **31** decode + **28** prefill in `ATTN_PREAMBLE`, **30** decode +
  **29** prefill in `ATTN_CORE` — and there is **one** distinct staging origin class: a strided bf16
  `[32768, 2422]` view of an int8 paged slab, materialised dense. In `ATTN_PREAMBLE` the slab is base
  `123`/`124`; in `ATTN_CORE` it is base `9` — two slabs of the same shape class and nothing else.
  **No weight or operand tensor appears in any staging node's dataflow.** **MEASURED.**

> **The instrument lesson, and it is worth more than the node: `origin_nodes` is a red herring.**
> Its value is `[97147]`, and **that id is not in the post graph's own node-id set** (the graph's ids
> run **97422…97661**), so `origin_nodes` alone **cannot name anything**. The instrument that *does*
> name the tensor is the node's **`input_tensors` / `output_tensors` resolved through the graph's own
> `tensors` table**, which carries `dtype`, `max_shape`, `strides`, `alias_of`, `offset`,
> `allocation` and `persistent`. **Read the tensors, not the origin ids.** ({numref}`sec-the-instrument-dumppostgraphs`.)

**The generalisable lesson for any span ranking: report LAUNCHES-PER-SPAN.** `ATTN_PREAMBLE`'s
**9.8171 ms/step** own union is **79 % — one staging node that its boundary happens to enclose**,
not its own work — and it is simultaneously the largest span whose boundary passes the
acceptance tests *and* the one enclosing **43** large attention launches. A span's headline cost can
be dominated by what the boundary happens to contain, so **any span table should report, per span,
the number of recipe launches it holds**, alongside its milliseconds. **MEASURED / DERIVED.**

**And the instrument has a hard precondition: a COLD recipe cache.** This run pointed
`LAD_RECIPE_CACHE_ROOT` at a fresh empty directory, cold-compiled every decode recipe, and wrote
**21,763** post-graph files. **MEASURED** for the requirement and the run. The *reason* the
precondition is hard is a **stated mechanism, not an observation (`source read`)**: `DUMP_POST_GRAPHS`
is written by the graph compiler, and a Synapse **recipe-cache hit loads a compiled blob and builds no
graph** — so a warm cache is *stated* to yield an **empty dump directory and a false negative**, not an
error. So {numref}`sec-the-instrument-dumppostgraphs`'s last bullet is **refined**, not upgraded: the cold-cache requirement is measured, and
the failure mode is the mechanism the precaution is taken against.

**The two-arm compile gate — and why the earlier attempt could not settle it.** *(Added 2026-10-13.)*
The gate is a **standalone two-arm compile** at this section's own geometry, in **one process** with a
**cold recipe cache**: a **control** that spells the shipped expression exactly — the typed page view,
`page[blocks, offs] = kv`, `page.index_select(0, phys).to(bf16)`, `torch.gather(...)` — and a
**treatment** that spells the rewrite's access forms, with the slab as a **declared tensor operand**,
read and written **through its base address**, and **no `[32768, 2422]` intermediate anywhere in the
expression**. Three further arms are controls on the *instrument* rather than on the design:

* **`SHIP_MINI` — the *previous* falsifier's control, reproduced.** At its miniature geometry (8
  blocks, one contiguous page) it produced **the same two DMA nodes to fourteen significant figures**
  (`DmaBroadcast` **0.5516913659793814**, `transpose_dma` **0.25169136597938147**) and **no staging
  node**. **The cause is geometric, and it is the whole story: an 8-block contiguous page has nothing
  to materialise.** At 2,422 blocks × 1,600,000 B the same expression materialises 158.7 MB. So that
  attempt's zero was **a zero from a configuration that could not produce the thing being tested
  for** — which is why it neither confirmed nor refuted the removal.
* **`SHIP_REAL_READ` — the write removed, the read kept.** The `index_select` + `gather` alone, with no
  `page[blocks, offs] = kv`: **11 nodes, 2 DMA, and no `memcpy` node of any engine.** **The staging is
  therefore forced by the WRITE, not by the read** — which is where an implementer should aim: the
  out-of-place `index_put`/`scatter_nd` on the strided page is what has to materialise its base.
* **`R3_DENSE` — the treatment with a *contiguous* slab operand**: still **0 DMA nodes**, so the zero
  is not an artefact of declaring a strided operand.

**The generalisable rule, and it costs less than the experiment.** *A control that cannot fail in the
way the treatment is supposed to fail cannot license the treatment's result.* That is the same shape as
this section's own **"a floor cannot exceed its measurement"** — a check that costs nothing, applies
before the run, and would have caught the earlier attempt immediately.

**One caveat on the fresh full-model arm, and it is a row count, not a discrepancy.** Control 2's slab
is **2,421** rows — one fewer than the **2,422** this section carries — so its
`dma_expected_duration` is **3717.6702440399486** rather than **3719.180392235825**. The difference is
entirely the byte count at one bandwidth:
`32768 × 2422 × 2 B ÷ 3719.180392235825 µs = 42.678271893281 GB/s` and
`32768 × 2421 × 2 B ÷ 3717.6702440399486 µs = 42.677979913459 GB/s` — **the same bandwidth, agreeing to within ~7×10⁻⁶ relative.** The row count is a KV-cache-sizing outcome of the engine build, not something
the experiment controls, and **control 1 is the 2,422-row reproduction** — so the two durations are one
quantity evaluated at two row counts. **Do not read the one-row difference as a contradiction.**

*Artifact: `Archive/by-date/2026-10-13/staging-origin-nodes-dump/` — `REPORT.md` §1–§3, §5–§6,
`evidence/post_decode_ATTN_PREAMBLE_111node.json`, `evidence/pre_decode_ATTN_PREAMBLE_111node.json`,
`trace_census.json`, `staging_243.json`, `run.log`. The byte floor, the measured union and the 79 %
share are the rewrite plan's own §0.3/{numref}`sec-the-op-engine-map`/§0.7 arithmetic, restated here.*

---

(sec-an-in-place-write-costs-what-the-functionaliser-can-see-a-vi)=
### An in-place write costs what the functionaliser can SEE — a view-level write forces no second whole-buffer *allocation*, an opaque one is copied

*(Added 2026-10-15. Microbenchmarks at the model's own slab geometry — **no model, no vLLM, no server**,
so this is not a `[DSv4F]` workload measurement. One process per arm, cold recipe cache. The write is
verified to land in every arm **where a write is expected**, and verified *not* to land in the negative
control (`nonmut_unused`, which fails both its checks by construction). Two arms carry no such verdict:
`neg_readonly` writes nothing, and `internal_alloc`'s own `args[0]` check is void by construction — its
landing is read off the returned window instead.)*

> **VERDICT — in the currency of *peak allocation*, the cost of an in-place write is decided by whether
> the functionaliser can see it, not by whether it mutates.** On a **3.8752 GB** int8 slab:
>
> | how the write is spelled | peak allocation during the call | × buffer | compiled |
> |---|---:|---:|:--:|
> | `page[blocks, offs] = kv` — **view-level, ATen-visible** (**the shipped form**) | **262,144 B** | **0.00007×** | yes |
> | an **opaque** op declaring `Tensor(a!)`, mutating a **flat contiguous** view | **23.25 GB** | **6.00007×** | yes |
> | the same opaque op, run eager | **8 MiB** | **0.00216×** | **no** |
>
> **The two compiled spellings differ by ≈88,700× in that currency.** They do **not** hold the write's
> operand fixed — the opaque op requires a **flat contiguous** operand while the ATen write targets the
> **strided page**, so that pair is **not** single-variable. The pair that *is* single-variable is the
> opaque op **eager versus compiled** (8 MiB versus 23.25 GB — same arm, same operand), and that is what
> establishes **this is not a property of the runtime.** **MEASURED.**
>
> **Peak allocation is not the whole cost of a write, and "no extra allocation" is not "free".** The
> view-level spelling forces **no second whole-buffer allocation** — but it is the *same* spelling
> {numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate` measures forcing a **strided-page staging pass** of 158.7 MB per layer-launch (13.65 GB/step;
> **20.3 GB/step** under {numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`'s own `43 → 64` launch correction). **Those are two different costs of
> one write**, and this section is about the second one only. Read the two together.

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
copy-versus-no-copy — on CPU the structured form materialises a whole base too. **MEASURED.**

**A backend can decline to pay it, and this one does.** The HPU graph for the structured write carries
`slice_scatter/slice_insert`, `guid logical_slice_insert`, `engine None`, `is_logical True`, and its
output tensor is `alias_of` the **input**, in the **input's own memory section**, `persistent false`.
That is an in-place insert expressed as an alias rather than a whole-base materialisation, and it is why
the shipped form measures 262,144 B. **MEASURED.** *(Scope: the CPU arm and the HPU arm are structurally
but not geometrically equivalent — different dtype, shape and page size — so the supported statement is
"HPU lowers the structured write's whole-base value to an alias while the CPU AOT path materialises it",
**not** "HPU beats CPU".)*

**What the numbers are, and what they are not.** 23.25 GB is the **allocator's** peak delta
(`max_memory_allocated()`) in one run. It is **not** a traffic byte count: the dump carries **no byte
field on a node or in its `tensors` table**, so every byte figure for *data movement* read from a dump is
a declared shape × dtype size. (The graph object does carry a byte-valued `workspace_size`, but that is a
workspace *allocation*, not bytes moved — and in our own local census of this dump family it appears
in only 224 of 21,763 files.) And the dump's own total is **run-dependent** (6 declared entries / 23.25 GB in one keep run, 9 /
34.88 GB in another). By **distinct storage** the dump declares **at most 3** slab-sized storages (11.63 GB), and
"at most" is load-bearing: in the two keep-flag-`0` runs, two of the three entries share a memory section
at identical byte size, so they may be one memory re-typed, and the dump cannot say which. The reconciliation between the two readings is
**UNKNOWN**. The one genuinely independent instrument is **wall time**: the opaque arm costs **+11.77
ms/call** over the read-only control at the same geometry (11.988 vs 0.222 ms), which is **20.9–23.9 GB**
at the measured DMA band ({numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`) and **26–28 GB** at the TPC band
({doc}`02-tpc` {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`) — note the whole-base nodes are TPC (`memcpy_bf16`, and a
`copy_fwd_i8` identity), not DMA. **The copies execute; they are not virtual.** *(Both bands are
imported, not measured in this artifact.)*

**Three things that do NOT explain it, all tested.** **`PT_HPU_KEEP_INPUT_MUTATIONS`** — `0` and `1` both
give **6.00007×** across three runs, with the setting verified applied from each run's own bridge config.
On HPU the flag does not move the number; on **CPU** it is measured to only *relocate* the copy-back
between the graph and the epilogue, leaving the functionalised whole-buffer value in place. **Exclusive
ownership** — allocating the buffer *inside* the compiled region, so nothing external aliases it, still
gives **6.00007×**. **Dtype** — on the **Python**-registered op, bf16, int8, fp32 and fp8 at a fixed
element count all give **1.00002×** across a 4× spread in bytes; the C++ op is bf16-only by construction,
so its behaviour at other dtypes is **UNKNOWN**. **MEASURED.**

**The escape hatch exists and is out of bounds.** Declaring the op **non-mutating** while it writes does
remove the cost — but the graph shows the read of the buffer has **no data dependency on the op's
output**, so the ordering that makes the write visible is **accidental, not declared**. The matched
control proves the accident is load-bearing: the same declaration with an **unconsumed** output has its
op eliminated and **the write does not land at all**. A false declaration that happens to give the right
answer on one compiler version is undefined behaviour with a lucky sample, not a design. **Do not use
it.** **MEASURED.**

**Scope: the shipped port is in the class that forces no second whole-buffer allocation.** The model's own compiled
dumps carry the `memcpy_dma` staging node {numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate` documents — `num_of_ROIs` **243**,
`dma_expected_duration` **3719.180392235825**, fed by a bf16 `[32768, 2422]` view of the slab — and both
this probe's view-level arm and {numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`'s own compile-gate **control 1** reproduce that node exactly, the
latter from a control that spells the **shipped expression** itself. So the identification is made against
the model's own graph, and it is robust on the axis the snippet above fudges: the **118** instances in
the model's decode dumps share one duration, one ROI count and one in-tensor descriptor across **43
distinct `user_mem_offset` values**, `0` on only **three** of them. **MEASURED** *(the node
identification)*. `src/vllm-gaudi` and `src/custom_ops` declare **zero** mutating custom ops — not only
zero `Tensor(a!)`, but zero `Tensor!`, zero `Tensor(x!)` and zero `mutates_args=`, and every op in
`src/custom_ops` is declared non-mutating. In vLLM itself the
`Tensor(a!)` declarations are confined to the CPU and CUDA bindings (`csrc/cpu/torch_bindings.cpp`,
`csrc/libtorch_stable/torch_bindings.cpp`, `csrc/flashkda_registration.cpp`). **The hazard is latent, not
live.** **source read** (`grep -rn 'Tensor(a!)' src/vllm-gaudi src/custom_ops` → 0, and likewise for
`Tensor!`, `Tensor(x!)` and `mutates_args=`).

**The porting rule.** *Do not hide a mutation from the functionaliser.* Prefer a **view-level ATen
in-place write** — the compiler has a cheap path for it. Treat a custom op that declares `Tensor(a!)` on
a **large shared buffer** as a hazard and price it before adopting it: at this geometry it is 23.25 GB of
peak per call, not 262 KB.

**What this section does NOT establish.**

1. **Why the compiled opaque form is 6.00007× while the same pipeline's per-op-lowering form is
   3.00440×.** That residual has **no mechanism**, and the 3.00440 row must be read as *the
   `torch.compile` pipeline up to and including the HPU per-op lowering* — it emits HPU Synapse graphs
   including whole-slab copies — **not** as an isolation of AOTAutograd. Do not decompose the step.
2. **Any size dependence.** Graph structure is size-independent in **both halves** — HPU 4 KB–3.8752 GB,
   CPU 4 KB–1 GB — and only peak *residency* moves, with a cause that is **UNKNOWN**. Quote no threshold.
3. **What `inductor` pays.** Its runtime trace is inert and its wall time is ~6× lower on the same
   graph, so whether it materialises the whole base is **UNRESOLVED** — stated here deliberately, because
   a reader who knows `inductor` would otherwise infer the opposite claim from the rows above.
4. One sighting of a compiled **silent write-drop** on a strided view is recorded only as
   **UNRESOLVED — the observation was never recorded**. Four clean re-runs with preserved artifacts land
   the write every time, so neither "it is a defect" nor "it did not reproduce" is supported.

*Artifacts: `Archive/by-date/2026-10-15/cow-mutability/` — the device half: `REPORT.md`, `logs/*.json`,
the **per-run** censuses (`logs/census_pos_m2__hpu__m0__*.json`, where the "at most 3 distinct storages"
figure lives — the canonically-named per-arm census does not carry those keys) and
`logs/keep-run-bridge-config/*.probe.log`, which is the record that the keep-flag setting was applied.
And `Archive/by-date/2026-10-15/cow-mutability-torch/` — the CPU half: `REPORT.md`, `results.json`,
`evidence/*.txt`, which is where the graph text above is quoted from. The adversarial review behind the
retractions above is at `Archive/by-date/2026-10-15/cow-mutability-review/`. The staging node's own
record, and the control that identifies the shipped expression, are {numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`'s
`Archive/by-date/2026-10-13/staging-origin-nodes-dump/` and
`Archive/by-date/2026-10-13/compile-gate-run/`.*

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
19. Check the dead-end register ({numref}`sec-the-dead-end-register`) before starting anything on the list.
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
    only the undefined set can pass a library that cannot load. **MEASURED:** the patched
    Bridge passed a clean 2,410-vs-2,414 undefined comparison while exporting **0** `HlMlMemory*`
    symbols against the shipped **34**, and `import torch` then died on
    `_hpu_C.so: undefined symbol: HlMlMemoryReporter::GetPath` — a symbol the *installed wheel's own*
    pybind extension needs from that library. The cause was one **optional** CMake variable
    (`SPECS_EMBEDDED_ROOT`, absent from the project's own required-env list), so CMake logged a single
    `STATUS` line and built on. **An optional build variable is a silent failure mode: assert the
    feature's symbols, not the absence of a log line.** Working example: `1cat/build.sh`, whose
    self-check prints exports, `MISSING` against the reference library, and the feature's symbol count.
    *(The measurement, with the counts in both directions: `1cat/REPORT.md` {numref}`sec-the-failure-measured` and {numref}`sec-the-identity-knobs-set-before-the-run`, and
    `1cat/evidence/COUNTS.txt`.)*
    **`ldd -r` is the mirror of the same trap:** on a plugin library it reports every symbol that the
    *other* libraries in the process will supply as `undefined` (75 lines on our backend), so it reads
    as authoritative while proving nothing about loadability — and it says nothing at all about what
    the library fails to *export*. Neither tool is a substitute for comparing both symbol sets against
    the reference.
23. **A zero count in a log is a claim about the instrument first.** Before reading "0" as "it never
    happened", check whether the emitter is env-gated. **MEASURED:** the graph compiler's own
    instantiation handshake for the promoted fp4 LUT kernel prints **only** when
    `FP4_WRAPPER_DEBUG=1` (`src/custom_ops/fp4_dequant/src/entry_points.cpp`, a variable read
    nowhere else), so one arm's **0** `fp4_wrapper` lines read as "the kernel was never instantiated"
    when the debug flag was simply off and the kernel **had** been instantiated.
24. **Check for the artifact before believing the exit code.** **MEASURED:** `HPU_DUMP=1` stalls the
    first forward past the EngineCore's RPC timeout, so the harness reported `TimeoutError` then
    `EngineDeadError` and the workers leaked (all four modules held at ~52.9 GB each — held at
    `15:34:04Z`, free by `15:34:55Z`) — **yet the workers had already written their four dumps**, which
    is why that run's routing measurement exists at all. The failure is the harness's, not the device's:
    the work was done while 52.9 GB per module stayed held. On a harness-level failure, **look for the
    output file** before writing the arm off, and check `hl-smi` for leaked modules before the next launch.
25. **A detector that filters on a list which excludes the default cannot see the default.**
    **MEASURED:** the variant wiring's `too_late` detector filtered `/proc/self/maps` against
    `known_kernel_libs()`, a list that deliberately omitted the image default — so "no promoted library
    is mapped" stayed true while the kernel database was already fixed, and a late write reported
    `applied` for as long as it existed. Read your detector's allow-list for what it *leaves out*.
    *({numref}`sec-promoting-a-custom-kernel-variant-the-library-is-the-interfa`.)*
26. **A harness that sets environment flags measures a configuration, not the product.** **MEASURED:**
    a `vllm serve` (HTTP) boot of the port **failed on all four ranks**, in the framework's
    bucketed prompt warm-up — bucket **11 of 90** (**INFERRED** from the progress bar; a **lower bound** on
    progress, not rank-exact, because the per-rank lines interleave across four processes), the first
    `(bs=1, query=256)` prefill bucket — with
    `RuntimeError: Not Implemented` from the graph compiler's **symbolic-shape execution**
    (`habana_frameworks/torch/dynamo/compile_backend/symbolic_execution.py`'s
    `int(sym_expr.subs(sym_value_dict))`, via symengine `Basic.evalf`). **The defect is not
    server-specific — the harness had been masking it.** The offline harness's own env
    applier sets `VLLM_T_COMPILE_DYNAMIC_SHAPES=0` and `VLLM_SKIP_WARMUP=1`, while
    `dynamic_shapes_compilation` **defaults to `True`**: so **every offline figure this manual reports was
    measured with dynamic shapes OFF and warm-up SKIPPED**, and the server run used the product defaults.
    **CORRECTED 2026-10-14 — that universal is false as written; the *universal*
    above is kept as the record, and the scope is narrower than it says.** **(a) The manual's offline
    *microbenchmark and analysis* campaigns never run the engine at all, so neither variable is theirs to
    set.** Their own headers say so: `engine-overlap`'s harness reads *"No vLLM, no model weights, no
    engine run"*, and `dependency-semantics` (*"Microbenchmarks and hand-built Synapse C-API graphs only.
    No `vllm serve`, no model weights, no engine run"*), `eocensus-t2-rereduce` (*"pure data reduction. No
    device, no HPU, no ports, no vllm"*), `span-ranking` (*"CPU-only"*) and `variant-decision-semantics`
    (*"CPU-only, code-reading"*) say the same of themselves. **(b) The offline *engine* figures older than
    2026-09-21 predate the line.** The `VLLM_T_COMPILE_DYNAMIC_SHAPES` `setdefault` lives in `_apply_env` in
    `src/load_and_decode/engine.py` and arrived with the **2026-09-21** harness commit (`VLLM_SKIP_WARMUP`
    has been there since 2026-09-03); the archived **09-15…09-18** engine logs carry `VLLM_SKIP_WARMUP` and
    **no** `VLLM_T_COMPILE_DYNAMIC_SHAPES` — i.e. the product default. **That leg is UNKNOWN, not
    disproved** — the 09-19/09-20 runs behind this chapter's pre-09-21 engine figures kept no engine log
    (there is no `Archive/by-date/2026-09-20/`, and the sequence jumps 09-19 → 09-26; 09-26 is the earliest
    archived log that carries the variable), while the 09-15…09-18 logs above license only their own window
    — so the operator could in principle have exported the variable by hand on those runs — but the
    **2026-09-21** record measures the setting *changing* the decode wall (**0.324 s → 0.318 s**), which is
    only possible if the pre-09-21 runs were not in it. **What still stands, and it is the point of this
    item:** the **default dynamic-shape path is a latent defect**, and **every archived offline *engine*
    run since 2026-09-21 went through that harness**, so its figures belong to that configuration — quote
    them with that configuration. The
    correction **narrows the scope; it does not retire the claim.** *(Leg (a):
    `Archive/by-date/2026-10-12/engine-overlap/eo_harness.py` header;
    `Archive/by-date/2026-10-13/{dependency-semantics,eocensus-t2-rereduce,variant-decision-semantics}/REPORT.md`;
    `Archive/by-date/2026-10-12/span-ranking/REPORT.md`. Leg (b): the 09-15…09-18 engine logs under
    `Archive/by-date/`; `notes/wall-bound.md`, the L6 de-guard row.)* **Read a harness's env before you
    quote its numbers, and say which
    configuration they belong to.** `VLLM_T_COMPILE_DYNAMIC_SHAPES=0` aligns a server run with the measured
    offline configuration — a **configuration choice, not a fix**; the default dynamic-shape path stays an
    **open defect**. And **do not reach for `VLLM_SKIP_WARMUP=1`**: it does not avoid the compile, it moves
    it to the first request that lands in that bucket — **a failed boot becomes a server that dies on its
    first use**. **What the same run did establish, in a real serving process:** the **KV budget check
    passed** at `--max-model-len 20480` (`GPU KV cache size: 27,364 tokens`, 1.34×) while `262144` cannot
    boot; the **plugin hook fired pre-device in all six processes**, so the fp4 promotion installs **before
    the first HPU op** — the ordering it depends on (the *rewrite* branch was not exercised: the script
    already exported `GC_KERNEL_PATH`); and the **LUT was active on 4 of 4 ranks** (`variant=noguard_floor`,
    md5 `5a1e3296fa3a6ecf3379b688a18e1540`, **96** `LUT` / **0** `OURS` handshakes **over that run's whole
    log**). **The HTTP layer was
    never reached** — no listener came up, so no response exists and none is claimed. **SUPERSEDED
    2026-10-14 — a retry of the same launch reached it.** *This sentence is retained as the record of what
    was true before the retry ran.* **MEASURED, on the retry:** the server **booted** and **answered HTTP
    coherently** — the reference request returned a grammatical, on-topic completion naming **Rayleigh
    scattering** as the mechanism, so the **2026-08-27 echo failure mode is ruled out**. It needed the
    `VLLM_T_COMPILE_DYNAMIC_SHAPES=0` configuration of the paragraph above — the offline path's own setting,
    a **configuration choice, not a fix** — and **still not** `VLLM_SKIP_WARMUP=1`. **It also needed a long
    engine-ready timeout:** ready at **2,118 s** against the stock **600 s** default, so the default would
    have aborted a correct boot as an engine-ready timeout ~1,500 s early — **a cold-recipe-cache DSv4
    `vllm serve` must raise the readiness budget, or it reports a timeout that is not one.** All **90 prompt
    + 9 decode warm-up buckets completed**, and the `Not Implemented` count is **0** (it was **8** here).
    The retry also re-confirmed, and counted, the serving facts above: the **KV budget** identical
    (`27,364 tokens`, 1.34×), the **plugin hook pre-device in 6 of 6 processes**, and the **LUT active on
    4 of 4 ranks** (`variant=noguard_floor`, same md5) with **960** `LUT` / **0** `OURS` handshakes **over
    that run's whole log** — the same rate as this run's 96 over its 10 completed buckets (96 / 10 =
    **9.6**; the retry's 960 over its 99 warmed buckets = **9.7**).
    *(`Archive/by-date/2026-10-13/vllm-serve-smoke/REPORT.md` §3–§4 and §7; the retry:
    `Archive/by-date/2026-10-13/vllm-serve-smoke-retry/REPORT.md` §1–§4 and §9.)*
27. **A serving path that is not a function of its request is not an instrument.** **MEASURED:** ten
    identical **seeded** greedy requests to the same running server gave **two distinct results**, and the
    split is **not random** — for one prompt class it is a deterministic function of the **request's ordinal
    within that class** (even → A, odd → B, **26 of 26** of the requests after the first, p ≈ 1e-8; the very
    first request after readiness is a third form, and for the other prompt class there is **no rule found**
    — which is not the same as "random"). **Those 26 are not one fixed request**: the no-`logprobs`, the
    `logprobs=20` and the `logprobs=20, seed=0` variants are mixed among them, so this is a regularity of
    the **observed sequence**, not yet of a single request. A merely *racy* mechanism would not hold a
    perfect parity over 26 requests; a *stateful, toggling* one fits better — **hypothesis, not
    measurement**. Four obvious
    explanations are **excluded by the records**: it is **not a seed effect** (6 seeded vs 6 unseeded, 4
    distinct results each), **not prefix caching** (**0.0 %** hit rate on every stats line), **not text
    post-processing** (the divergence is in the API's own `logprobs.tokens` / `top_logprobs`, not only
    `text`), and **not batch composition** (all **19** engine-stat lines in the serving window read
    `Running: ≤1`, `Waiting: 0`, and the probe client is synchronous). It is **not the fp4 LUT** — same
    `variant` and same table md5 on both sides. **The mechanism is UNKNOWN, and none is asserted.** The
    **strongest surviving structural candidate is KV-cache block allocation** — the one quantity in the
    serving configuration that differs from the offline one *and* is stateful, cyclic and per-request. The
    remaining not-excluded candidates, in the report's own order: the post-warm-up graph set (weakened —
    the offline path instantiates the same per-request kernel profile and is reproducible), a different
    compiled graph selected under the *same* shapes (not logged today), a heuristic kernel choice
    (`KernelConfig(enable_flashinfer_autotune=True, …)`), a non-deterministic reduction or atomics
    (weakened by the offline control), `enable_chunked_prefill`, and the HTTP layer's own logprob assembly
    (a serving-time-compiled `logsoftmax_fwd_f32` — a **different code path** from the offline arm's).
    **What it does NOT invalidate — the over-claim risk, stated explicitly:** the **performance** figures
    (a difference of order 1e-5 … 0.5 in a returned logprob cannot move a step wall), and this chapter's
    **bit-exactness** claims, which are scoped to the **offline** path ({numref}`sec-promoting-a-custom-kernel-variant-the-library-is-the-interfa`). **What it DOES
    invalidate:** any **HTTP-vs-offline numeric comparison** — the server is not a function of its request,
    so such a comparison cannot attribute a difference to anything, including to the LUT.
    **The offline control, with its own caveat.** The offline engine path **is** reproducible in-process —
    `meas1 == meas2` exactly, on both token ids and logprobs, in every arm — and the harness calls that arm
    its determinism control. **But that control is n = 2 per process**, which is weak on its own: at the
    server's ~30 % A-rate, five independent n = 2 arms would all read "identical" about 6.6 % of the time.
    **Do not overstate the offline path's determinism from it either.**
    **On magnitude, do not repeat the "1–4 bf16 ULP" story.** Recomputed as exact rationals, **51 of 51**
    residuals are **not** multiples of `0.125`, the coarsest grid any residual needs is **2⁻¹⁵**, and both
    sides' logprobs are **float32-exact** — so these are ordinary float32 differences, spanning
    **3e-5 … 0.53**. *({numref}`sec-promoting-a-custom-kernel-variant-the-library-is-the-interfa`; `Archive/by-date/2026-10-13/serve-nondeterminism/REPORT.md` {numref}`sec-the-three-engines`, §3–§5;
    the measurement: `Archive/by-date/2026-10-13/vllm-serve-smoke-retry/REPORT.md` §5–§7 and §11 item 2.)*

28. **An env knob that "does not exist" usually lives in the plugin, not in vLLM.** **MEASURED:** a
    parallel port of this model concluded that `VLLM_T_COMPILE_DYNAMIC_SHAPES` "appears **zero**
    times in the vLLM tree we actually run" and that setting it "is a no-op" — from a grep of
    **upstream vLLM core** (`vllm/`). The knob is defined in the **plugin**, as a feature flag:
    `vllm_gaudi/extension/features.py` carries
    `Value('dynamic_shapes_compilation', True, env_var='VLLM_T_COMPILE_DYNAMIC_SHAPES',
    env_var_type=boolean)`, and it works — it is the same variable item 26 above is about. Upstream
    vLLM core cannot contain a plugin's knob, so **the zero count is a property of where the grep
    ran, not of the build.** Grep the plugin tree (`vllm_gaudi/`) for `env_var=`, and check the
    **product default** rather than the absence of the name. This is item 23 in a new costume, and it
    is worth its own item because the wrong conclusion here is *reassuring* — "the switch does
    nothing, so dynamic shapes are not the problem" — and it retires a live hypothesis without
    testing it. *(The knob's definition site: `vllm_gaudi/extension/features.py`; the consumer:
    `vllm_gaudi/utils.py`'s `HPUCompileConfig`, which reads `get_config().dynamic_shapes_compilation`.
    **And "the default is on" does not imply "the default reached *your* graph".** The knob reaches
    `torch.compile` through exactly **one** consumer — `HPUCompileConfig.__init__` — and a port that
    passes `dynamic=False` at its own compile site bypasses it completely. A parallel port found
    exactly that: every layer-group / bucket entry is compiled at a site that hardcodes
    `dynamic=False`, so `VLLM_T_COMPILE_DYNAMIC_SHAPES=0` changed nothing there — **not because the
    knob was absent, but because the call site overrode it.** Read the consumer before believing the
    default. **Source read.**)*

29. **A compile failure surfaces at a FLUSH POINT, not at the culprit — bisect with `synchronize()`
    markers, and two rounds is usually enough.** **MEASURED:** a graph-compile failure presented at a
    **D2H copy** (`token_host.copy_(token, non_blocking=True)`) — which is simply where the lazy graph
    was flushed, and therefore *not* the location of the defect ({numref}`sec-the-vendor-mxfp4-fused-op-is-it-a-drop-in-for-a-new-model`'s `synStatus 26` shows the
    same pattern from the other side). Inserting `torch.hpu.synchronize()` at successive statement
    boundaries, behind an env flag, took it down in **two runs and no theory**: round 1 bracketed the
    model forward and **proved the forward was fine**, collapsing the search to four statements;
    round 2 split those four and collapsed it to two. The theory being pursued in parallel (a
    collective inside the sampler) was **wrong**, and the markers did not care — which is the point:
    this instrument does not depend on being right about the cause. **Rules that make it safe:** the
    flag **defaults off** and warns once when enabled; every marker costs a **device
    synchronisation**, so an arm carrying markers measures a different thing and must not be used for
    timing; and the markers are removed by their `PROBE EDIT` marker before commit, not left behind a
    flag.
