# Evidence — Porting

This is the evidence file for {doc}`/10-porting`. It carries the measurements, provenance tables,
source reads, experiment narratives, and the UNKNOWN / dead-end registers that the main chapter
cites. Every number in the main chapter has a pointer here.

**Tagging convention** as throughout: **MEASURED** / **source read** / **ASSUMED** / **INFERRED** /
**UNKNOWN**, see `README.md`. The figures in this chapter are from one 4-AIP Gaudi 2 container,
torch 2.13.0 / Habana 1.24.2, driver 1.24.2, on one workload — DeepSeek V4 Flash at TP=4 — unless
the text says otherwise.

---

(ev-span-precision)=
## The precision rule and the span-combination rule, measured

### The precision rule

**For these DeepSeek models a great deal was presumptively designed for native NVIDIA fp4**, so an
argument that *fp32 can drop to bf16*, or *bf16 to fp8*, is **usually available**. It still has to be
**made**: the argument is that the reference's own effective precision is already at or below the
format you propose to use, and that has to be shown for the span at hand. *(The design intent behind
the checkpoint is our reading of it — **ASSUMED**, not measured. The effective precision is
measurable, and that is what the argument must rest on.)*

### The span-combination rule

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

---

(ev-decode-floor)=
## The bs=1 decode floor, measured [DSv4F]

### The weight-bandwidth argument, verbatim

At batch size 1, every GEMM in the step has **M = 1**. A GEMV reuses each weight element exactly
once, so its arithmetic intensity is `2 / bytes_per_element` — 2.0 FLOP/B for fp8, 4.0 for fp4, 1.0
for bf16. **The operation is weight-bandwidth-bound by construction.** **INFERRED** (from M = 1
arithmetic; the measured confirmation is {numref}`sec-the-m-1-gemv-ceiling-is-hbm-and-it-has-a-cliff`).

### The floor, term by term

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

---

(ev-flops-term)=
## Whether the FLOPs term binds, measured [DSv4F]

For each stage compute `AI = flops / bytes`. The FLOPs term binds only if the MME rate
`R < BW × AI`. **INFERRED.**

**For the DSv4F decode step as a whole, the FLOPs term binds only below ~5.2 TFLOP/s** — about 1 % of
any plausible Gaudi 2 rate — so **decode is not FLOPs-bound**. The only stage where it is even close
is the attention core, which binds below ~273 TFLOP/s and is 0.001 ms of the floor. **INFERRED
[DSv4F]**

---

(ev-prefill-rate)=
## The prefill rate and the per-engine absorption, measured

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

1. **Co-schedule MME with TPC in one recipe** — they share only HBM, which the MME barely touches
   (13 %), and absorb **82 %** of each other. This is the highest-value prefill scheduling move.
2. **Budget DMA for the MME** — MME operands stage via `memcpy_dma`, so **the MME is DMA-dependent by
   construction**, and those staging nodes ride the same queues as your explicit copies. This is why
   MME×DMA absorbs only **48 %**.
3. **Keep ops clusterable** or you fragment recipes and lose the `MAX`. **MEASURED** (synthetic C-API
   recipes; the percentages do **not** transfer to a real model).

---

(ev-traffic-amplification)=
## The traffic-amplification ratio, measured [DSv4F]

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

---

(ev-batch-bucket)=
## Batch size > 1 on a sparse model, measured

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

(ev-gemv-curve)=
## The M = 1 GEMV curve, measured

### The size dependence, stated once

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

**Bandwidth on this hardware is size-dependent, and different engines have different size behaviour.
A bandwidth figure without its size is not a figure.** This is why the manual's convention is to quote
the size with every rate. **MEASURED**

---

(ev-dma-cliff)=
## The DMA engine's size behaviour, measured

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

---

(ev-moe-stages)=
## The MoE path's six stages, read and measured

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

---

(ev-operand-contract)=
## The operand contract, measured

`torch.ops.hpu.fp8_gemm_v2(A, trans_A, B, trans_B, D, out_dtype, A_scale_inv, B_scale_inv, bias,
accumulate) -> Tensor` takes **2-D tensors**. It does **not** batch. So a batched expert GEMM becomes
**G separate 2-D calls**. **source read** (schema read from the installed library)

**At K = 6 routed experts per token and 43 layers × 3 weights, that is 774 GEMM calls per decode
step.** **MEASURED [DSv4F]**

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

---

(ev-dead-end-cat)=
## DEAD END: "remove the `cat`" — the measurements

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

- **The MoE path is already ONE multi-engine recipe per layer**, carrying **66–67 % of device time**,
  with the dequant and the GEMM **already sharing ONE submission** (172 launches carry both under one
  recipe handle). **MEASURED / NOTE-CLAIM** — corroborated by two independent instruments at 66.42 %
  and 67.04 % on different ranks. *(The two numbers are **not** identical by construction: a recipe
  handle is a **per-process pointer**, so cross-rank aggregation is invalid.)*
- **99.11 % of decode engine-labelled device work is already in multi-engine recipes**, and **no
  MME-only recipe exists anywhere in the corpus**. **MEASURED**
- **Concentration**: the top-1 recipe is **67.0 %** of engine-labelled time; top-5 77.2 %; top-20
  86.4 %. The step is **one big multi-engine recipe replicated ~43×**. **MEASURED [DSv4F]**

---

(ev-two-term-relation)=
## The two-term relation, measured

> **`wall = 21.724 + 0.996812 · merged`, R² = 0.999931** (n = 12). **MEASURED**

where **`merged` ≡ `|union(kernel ∪ hpu_op Dma*)|` — device OCCUPANCY, not summed work.**
**MEASURED**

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

**Corollary, and we had to retract our own claim to learn it:** *"the binding resource is the
op-issue path"* is **refuted** for the current code state — a 25 % kernel-count reduction at a
code state whose device was only ~20 % occupied left the wall **flat** (0.307 → 0.316 s).
**MEASURED**

---

(ev-decode-caveats)=
## The caveats on the wall relation, measured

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

---

(ev-not-established-decode)=
## What is not established about decode, measured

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

---

(ev-device-time-decomposition)=
## The device-time decomposition, measured [DSv4F]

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

---

(ev-kv-slab)=
## The KV-slab staging node, measured [DSv4F]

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
> comes from a **harness kernel**, not from model nodes. **N4 remains UNKNOWN** ({numref}`Evidence %s <sec-the-unknown-register>` item 22).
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

(ev-in-place-write)=
## The cost of an in-place write, measured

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

---

(ev-in-place-write-open)=
## The in-place write — what is not established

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

(ev-checklist-incidents)=
## The checklist's incidents, measured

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

(sec-the-dead-end-register)=
## The dead-end register

Every entry below cost real time. They are recorded so a port does not re-walk them. **This register is
as valuable as the wins.**

| # | dead end | why it is dead | tag |
|---|---|---|---|
| 1 | **"Remove the `cat`"** | The graph compiler inserts `concat_logical` + `memcpy_dma` for GEMM operand staging regardless; a GEMM recipe contains DMA layout ops whether or not the user's cat is there. And the IR cannot decide critical-path membership. | **MEASURED** |
| 2 | **A 256-entry LUT for the fp4 decode** | **Corrected 2026-10-12 — the dead end was the *diagnosis*, not the LUT.** The narrow observation was right **for the 4-argument call form** (equivalently the 6-argument form with `predicate = 1`) we tested: `v_i8_lookup_1c(idx, 0, 0, tbl, 1, 0)` emits `lookup_1c BV8_0 %V1, %V0, 0x0` — **no table operand** — so the caller's `lut` tensor is never loaded and four different tables give byte-identical output. **The generalisation to "not expressible on this ISA" was wrong.** What made a call-form bug look like an ISA limit: the kernel left the predicate at the header's **default of `1`** — a **constant predicate** — so the table load was **dead-code-eliminated**: the listing of `src/custom_ops/fp4_dequant_lut/kernels/gaudi2/fp4_dequant_lut_gaudi2.c` contains **no load of tensor `0x2` at all** (`rg 'ld_tnsr'` → only `0x1` and `0x0`), i.e. it was measuring a **no-LUT kernel** — **and the device run confirmed the symptom** (four byte-identical tables, `lut != base`, `CHECK: FAIL` in `Archive/by-date/2026-10-09/w1_lut_timing/logs/check.log`, whose archived kernel copy is byte-identical to the tree's at md5 `044e0a8d20437981fec6c416638d5db1`), **while the diagnosis went to the ISA instead of the call form.** The 6-argument form `v_i8_lookup_1c(idx, 0, SW_LUT_PTR, tbl, 1, 0)` — which needs `set_lut_256(2)` to write tensor 2's base into `LUT_FUNC256_BASE2_ADDR_LO/HI` — emits `lookup_1c BV8_0 lut_ptr …` and **does** read the table: with a `0..255` table and an index that is provably the column, the device returns **exactly the 256 table bytes** (256 distinct values, multiset identity), and against the shipped kernel the corrected arm is **bit-exact (0 differing bytes / 50,331,648 at the largest production shape)**. `lookup_1c` is a 128-lane instruction, so a 256-lane lookup is **2 instructions**; the corrected arm costs the **same 22 instructions/iteration** as the broken one and is **faster** — at `[4096,2048]`, span median over 60 launches, **32.16 µs vs `arith2`'s 50.51 µs**. ⇒ **This is not a dead end; it is a live, faster option.** *(Scope — and it is wider than "the lazy path is untested": (i) the standalone GC/recipe harness only, so the engine's lazy path is still untested; (ii) **the table covers `k ∈ [−8,7]` and the `min/max` clamp wraps silently outside it** — the `0 / 50,331,648` cell above is production shapes at **`k ∈ [−8,−1]`**, and the out-of-domain row of the same test is **NOT exact, max byte diff 6…130** — **and this checkpoint reaches `k = −9`** (byte 118, **1,070 groups**), so the arm as measured **wraps to the `k = −8` row on those groups**, a **load-time domain guard is mandatory**, and as things stand **that guard would not pass**; (iii) **the table is a new op input** — the signature becomes `(blocks, kexp, lut) -> (o0, o1)`. Device run and timing: `Archive/by-date/2026-10-09/lut_device/`; the domain limit is that README's §2 table and §6 condition 2; `k = −9` / 1,070 groups: {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free` above and `Archive/by-date/2026-10-12/fp4-op-contract/REPORT.md` {numref}`sec-the-m-1-gemv-ceiling-is-hbm-and-it-has-a-cliff`.)* | **MEASURED** (the narrow observation, and its falsification — our own compile listing + our own device run) |
| 3 | **Re-expressing the dequant in native torch ops** | Bit-exact, and **21.7× slower** — 76 % of the cost is the `torch.gather` **int32 index** (a 100 MB index for a 25 MB payload). No chain of elementwise ops matches one fused memory-bound pass. | **MEASURED** |
| 4 | **Pre-dequantizing experts at load time** | Doubles the weight bytes: **36.8 → 71.4 GB/rank** on a 96 GB card with 12.3 GB free. HBM-blocked. | **NOTE-CLAIM** |
| 5 | **Two HPU streams for cross-engine overlap** | `CROSS = 0.0000` **with a valid precondition** (119.1 ops outstanding, both queues provably loaded). **CORRECTED 2026-10-12 — the precondition is superseded as this row's cited evidence; there are *two* distinct two-stream arms, so this row's arm was *not* the null test; and the "host cost explodes" clause has been moved to the arm it belongs to.** The "0/40 ops in flight" reading is the **E5 audit's `07_streams_indep`** (`Archive/by-date/2026-10-12/e5_method_audit/AUDIT.md` §6 — host-bound, 10.9 % device busy, 0.3 ops outstanding at `H_end`), a **null test**. But the arm *this row* quotes is the **`t2_graph_overlap` arm `t1_02_streams_tpc_mme`** (`Archive/by-date/2026-10-10/t2_graph_overlap/`, README §5), which is **device-bound** — 36 ops/step, **119.1 ops outstanding at `H_end`, 97.8 % device busy, both queues provably loaded** (`precondition_ok = True`) — so the "119.1 / both queues loaded" precondition was **valid for its own arm**, and the 0/40 null belongs to a *different* arm. A **device-bound** re-run (`str_bound`) adds a **third** such arm: `CROSS = 0.0000` **exactly, both runs**, **18.5 ops outstanding / 83.5 % device busy** (run 1) and **55.9 / 97.0 %** (run 2). The dead end therefore stands on **two** device-bound arms. **The "host cost explodes" clause is *not* supported by this row and is now attributed to arm 7.** *(Corrected 2026-10-12 — the clause's provenance is the E5 audit's `07_streams_indep`, the **host-bound** arm: 10.9 % device busy, 0.3 ops outstanding at `H_end`. It is overstated even there: the ~2 ms stream-switch cost that motivated it is profiler **inclusive self-time summed over nested frames**, not a real cost — two `torch.hpu.set_stream` calls measure **~10–24 µs** across **eight** archived calibrations — 9.8 µs in `t2_graph_overlap` (`Archive/by-date/2026-10-10/t2_graph_overlap/raw/calibration.json`), 12.6 / 13.1 / 21.5 µs in the three `recipe_dump` runs, and 22.4 / 22.6 / 22.8 / 23.9 µs in the four `overlap_dma_probe` runs (`Archive/by-date/2026-10-11/{recipe_dump,overlap_dma_probe}/raw*/calibration.json`) — so **9.8 µs is a 2.3× low outlier against a ~22–24 µs mode**. All eight share **one** timing method (the archived `t2_graph_overlap.py` `bench()`, `n=20, w=3`, imported by every driver that produced one of the eight), so the spread is **run-to-run, not methodological**. This row's own arm cannot carry it: `t1_02_streams_tpc_mme`'s record reads `host_issue_span_ms = 131.07` against `device_span_ms = 156.83`, `host_bound_unprofiled = False`.)** *({numref}`Evidence %s <sec-what-this-chapter-does-not-establish>` item 6; `Archive/by-date/2026-10-12/engine-overlap/REPORT.md` {numref}`sec-prefill-and-decode-bind-on-different-resources`.)* | **MEASURED** (the re-run's precondition, asserted and passing) |
| 6 | **"Avoid custom ops" as a heuristic** | **Refuted by the model's own op.** Three arms held customness fixed and flipped the outcome purely on **submission count**: custom op → 0.2217 at 1 submission; custom op → 0.0000 at 2; native op → 0.4179 at 1. The discriminator is the submission count. | **MEASURED** |
| 7 | **Region coalescing alone** | Grouping 4 layers into one compiled unit **moved no operational count** — the *parameter*, not the region boundary, sets the instance count. | **MEASURED** |
| 8 | **Launch count / sync count / recipe count as the lever** | r² 0.15 / 0.195 / 0.066, **all with the wrong sign**. | **MEASURED** |
| 9 | **Optimising for "the step is launch/serialization-bound"** | **Two readings exist, and they point at opposite levers — so name both.** *(i) **launch/serialization-bound**: device idle ~80 %, host busy through most of it, ~573 graph launches and ~1048 host syncs per step.* *(ii) **device-occupancy-bound**: the step is ~76 % device-occupancy and the wall tracks device busy.* **These describe different CODE STATES, not two measurements of one** — the 573/1048 numbers are a 2026-09-19/20 `with_stack=True` state ~3× slower than the current one, and the launch/sync/recipe **counts** fail to predict the wall on the current corpus (wrong sign, r² ≤ 0.2) while `merged` fits at r² 0.9999. A later archived fit re-tests the launch-side model directly and **refutes it again** (`Archive/by-date/2026-10-11/node_law/`: wall = k × node-executions gives R² **0.346** through the origin with a per-run `k` spread of **171 %**, against wall = 21.703 + 0.99713 × `merged` at R² **0.99995**). **⇒ Do not optimise for launch count.** But if you are on a code state with the *other* symptom, the other reading is the right one — check which regime you are in before choosing a lever. | **MEASURED** |
| 10 | **`torch.stack([a, a], dim=-1)` — the same tensor twice** | Costs **22,532 µs vs 301 µs** for two *distinct* tensors — **75×** — on a 50 MB output. It silently destroyed a component benchmark (read 22,500 µs inside a 4,300 µs whole-op measurement). | **MEASURED** |
| 11 | **Profiling with CPU activity enabled** | Inflates the trace's host span **~3×** and collapsed a queue-depth metric from 23.3 to 1.67, manufacturing a false empty queue. **Use HPU-activity-only profiling.** | **MEASURED** |
| 12 | **`**`-globbing a dump directory** | Silently **skips the hidden `.graph_dumps/`** directory — one recon saw **24 of 1,141** files on its first pass. Use `os.walk`/`find`. | **MEASURED** |
| 13 | **Counting "device ops" as a work-unit count** | A device event is a **replication count** — one event per (launch × TPC/DMA engine) — so kernel events ÷ recipe launches was **544 / 569 / 971** across three traces. **Not even a fixed multiple.** | **MEASURED** |
| 14 | **Reaching the 48 MiB SRAM from your own code** | Every route *we tried* is closed. `synDeviceMalloc` at an SRAM address returns **`synSuccess` and relocates to DRAM**; `MEMORY_ATTRIBUTE_SRAM` carries a `// currently not supported` comment (**untried, not refuted** — a comment is not evidence); a TPC kernel **cannot name the address** (32-bit pointers — a 64-bit constant cast to a pointer compiles to `ld_l`/`st_l`, i.e. **local memory**, and *appears to work*); `AuxTensor.sramAlloc` is a **dead field with no readers**. Placement is the compiler's decision, not yours. **{doc}`01-hardware`** is the whole map. | **MEASURED** |
| 15 | **A node-count census as a cost model** | Metadata nodes (`Reshape`, `logical_slice_fwd`, `Split`, `Concatenate`, …) are numerous and **absent from the device trace**; conversely a family of 1–3 µs integer nodes can be **30 % of a step** while never reaching a per-node ranking. Node counts have **no device-time implication in either direction** — rank by **engine identity × count × mean duration**. {numref}`sec-the-device-time-decomposition-for-orientation-dsv4f`. | **MEASURED** |

---

(sec-the-unknown-register)=
## The UNKNOWN register

Stated, not omitted. Each has a note on what would settle it. **Seven entries have been closed since
the first draft — items 1, 2, 3, 4, 10, 14 and 21 — and all are kept in place, marked CLOSED, so the
resolutions are visible rather than silently deleted.** *(Item 3 was closed 2026-11-07 from the shipped
TPC toolchain: the TPC kernel cost model runs at 1800 MHz on Gaudi 2, with its bandwidth getters
hard-wired at 1700 — see {numref}`sec-the-cost-models-and-their-error-signs`. Items 10 and 14 state the fp8 format as
`e4m3fn` codes, bias 7. That is the **configured default** — the bias is **selectable**; see the bias
subsection in {numref}`sec-what-the-device-s-fp8-actually-is-settled`.)*

**Items 17–20 are new, opened 2026-10-12 by the vendor-MXFP4-op conformance probe ({numref}`sec-the-vendor-mxfp4-fused-op-is-it-a-drop-in-for-a-new-model`) — they are
additions, not closures.** **Item 21, opened 2026-10-13 by the fp4 LUT promotion ({numref}`sec-promoting-a-custom-kernel-variant-the-library-is-the-interfa`), is now
CLOSED — the whole-model TP=4 run resolved it (below).** **Item 22 is new, opened 2026-10-13 by the
two-arm compile gate ({numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`), and it is the *bound on that gate's result* rather than a new question.**
**Item 23 is new, opened 2026-10-14, and it is a *negative*: it records an outside compiler failure
that does *not* reproduce here, so it is scoped away from this stack rather than added to it.**
**Item 24 is new, opened 2026-10-21 from a parallel port's batched-decode notes ({numref}`sec-batch-size-1-on-a-sparse-model-does-not-amortise-the-way-a-d`), and
HALF-CLOSED 2026-10-24 by that port's own scaling study — its routed-expert mechanism is refuted, and
what replaces it is measured; what remains open is a `merged`-per-token curve on *our* arm.**
They are registered here rather than left inside {numref}`sec-the-vendor-mxfp4-fused-op-is-it-a-drop-in-for-a-new-model` so that a reader who
consults this register to find out what we do *not* know gets a complete answer.

> **The habit that keeps this honest, and it is cheap.** When a later section **corrects or supersedes**
> a pattern, the **earlier** section that **prescribes** it must be re-checked **in the same pass**. A
> chapter that says *"do X"* in §A and *"X is wrong"* in §B is **worse than one that says nothing**,
> because the reader stops at §A. A mechanical check — *extract every `§X.Y` reference and assert the
> target heading exists* — found four broken references in this chapter, one of them **{numref}`sec-the-e8m0-expert-scale-raw-uint8-bug-and-its-fix`
> prescribing exactly the decode that {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free` says is wrong**. Run that check after any edit — and
> **scope it to refs whose preceding token is not a path**: a document-qualified ref written bare
> (`` `REPORT.md` {numref}`sec-the-objects-and-the-one-word-that-matters` ``) resolves against *this* chapter's {numref}`sec-the-objects-and-the-one-word-that-matters` and **passes silently against the
> wrong target**, while a bare `§7` or `§4.4` in the same style **false-fails**. Both are the check
> lying about what it checked, in opposite directions.

| # | UNKNOWN | what would settle it |
|---|---|---|
| ~~1~~ | ~~**SRAM size.** The only figure anywhere ("48 MB") is marked **unverified by its own erratum**; do not import it.~~ **CLOSED — RESOLVED 2026-10-11. The SRAM is 48 MiB on Gaudi 2** (`SRAM_SIZE = 0x3000000`); the "unverified" marking was right, and the figure survived checking. What *is* measured is unchanged — SRAM staging exists and is visible in the compiler's own output (`"allocation": "SRAM"`). *(Source, public and checkable: the upstream Linux kernel's habanalabs driver — `drivers/accel/habanalabs/include/gaudi2/gaudi2.h:41` (`SRAM_SIZE`); line numbers move between kernel releases, so check the symbol, not the line.)* **Full statement: {numref}`sec-memory`.** | — **done** |
| ~~2~~ | ~~**L1/L2 cache sizes and behaviour.**~~ **CLOSED — RESOLVED 2026-10-11. There is NO L1/L2 cache, and the 48 MiB SRAM is the only on-die memory between HBM and per-TPC local memory.** The vendor's architecture diagram draws exactly that: the TPC's memory hierarchy is **HBM (96 GB) → 48 MB SRAM (on-die, shared, compiler-scheduled staging) → per-TPC local memory (1 KB scalar + 80 KB vector per core, private, kernel-programmer-managed)**, and **no cache level exists between them**. The TPC local memory is *not* the SRAM and is *not* a cache. *(the vendor's TPC user guide: `docs.habana.ai/en/latest/TPC/TPC_User_Guide/Processor_Architectural_Overview.html`.)* **⇒ A bandwidth model must not assume reuse from a cache: reuse has to be engineered into the dataflow (tiling into local memory / SRAM) or it does not happen.** *Substantive material is routed to {doc}`01-hardware`; this entry is closed here so the register is not stale.* | — **done** |
| ~~3~~ | ~~**Whether the TPC cost model consumes the *general* HAL reader** (2000 MHz) rather than an engine-specific one (1650 MHz).~~ **CLOSED — RESOLVED 2026-11-07. NO.** The TPC kernel cost model is in **`libTpcElfReader.so`** (not `libSynapse.so`): `CostModelNodeValueFull::getClockFrequency(DeviceId)` returns **1800 MHz for GAUDI2**, 1700 for GAUDI1/default, 1800 for GAUDI3. The **bandwidth** getters are hard-wired at **1700 MHz** on every device — 5.6 % below the cycle clock — which is the surviving caveat. The **DMA** cost model remains **EXCLUDED** (no clock call at all). **source read**; full statement in {numref}`sec-the-cost-models-and-their-error-signs`. | — **done** |
| ~~4~~ | ~~**The 512 MiB C++ bench point (1,646 GB/s)** — an outlier below the measured 256 MB and 1 GB points.~~ **CLOSED — RESOLVED 2026-10-11. The point is RETRACTED; both falsifiers ran.** **(a)** the bench **syncs per repetition**, so its wall time carries the launch+sync overhead (device union **530.5 µs** vs bench median **622.1 µs**, the ~90 µs gap being exactly that overhead); **(b)** the published number is an **arithmetic error** — the true quotient is **1,726 GB/s**, and 1,646 corresponds to **652.3 µs**, which is no bench statistic at all. The **corrected point is 2,023 GB/s** (flat 1-D 2,022.9 / shaped 2-D 2,023.5 — the **2-D hypothesis is DEAD**, 0.03 %) and **the curve is monotone**. *Artifact: `Archive/by-date/2026-10-11/dma_open_items/OPEN-ITEMS-c2-and-512MiB.md` §2; full treatment, including how the wrong point survived four passes, in **{doc}`01-hardware`**.* | — **done** |
| 5 | **Whether the engine's cross-engine intersections are real concurrency** ({numref}`sec-what-is-not-established-about-decode`). **NARROWED 2026-10-12 — still OPEN, in both directions.** The deciding quantity is now measured rather than flagged: the ceiling on the co-residency inflation is **`p ≤ 2.200`**, the `p` **bracketed at** the engine's own TPC:DMA ratio is **2.23–2.28**, and `O/M = 1.02` — i.e. the intersection sits **just over the ceiling `O = M`** (≈100 % of available DMA work hidden, against ≈45 % of the measured `hpu_op` DMA union), so it **misses the `O ≤ M` test by 1–4 %** at the measured `p` and is **neither established as real nor dismissed as an artefact**. The knife-edge is quantified; the verdict is not changed. | **An engine-side `DUMP_POST_GRAPHS` on one W0 decode step** — it gives `M(W0)` directly and turns the extrapolation into a measurement. **NOT RUN** (needs a vLLM run). The deciding arm that was *missing* has now run and varies the quantity; what is still missing is the **engine's own `M`**. |
| 6 | **The ~21 ms host constant's sync-wait vs host-compute split.** | A runtime change so `synchronizeEvent` carries the calling OS tid, or a `record_function` at the point the C++ runtime issues the sync. |
| 7 | **The per-recipe / per-step / per-queue split of the DMA window's fixed component.** Every sweep arm held nodes, recipes and queues constant, so it is **confounded**. **PARTIALLY NARROWED 2026-10-12.** The 2-D sweep does not vary recipes, but it settles two of the three axes: the window is **invariant to DMA queue load** (per-node `runs/step = 1.00` — one node execution is one contiguous window, marker fan-out 25×–130×) and it is **sensitive to a TPC co-tenant as a step, not a proportion** (the same 3072² node measures **8.89 µs** with no co-tenant (identical in both runs) and **22.4 µs** with one TPC mul (**run 2; run 1 measures 23.12 µs**), yet is **flat** across 1 / 2 / 4 TPC muls at fixed DMA). So most of the "fixed component" is a **first-co-tenant step**. | A sweep that varies **recipes** independently — that axis is still confounded (queue load and co-tenant are now partly covered; see {numref}`sec-the-co-residency-effect-the-most-useful-worked-example-in-th`'s 2026-10-12 update and {numref}`Evidence %s <sec-what-this-chapter-does-not-establish>` item 5). |
| 8 | **Composition for unequal cross-engine groups, or > 2 engines in one recipe.** **HALF-CLOSED 2026-10-12 — the `> 2 engines` half is measured; the unequal half is not.** Three engines in one recipe, independent: `union(all) = 0.7400` against `Σ[kernel] = 1.1232` and `max(single) = 0.6380`, so **all three co-schedule** and the third engine costs only **+0.102 ms** of union (pairwise, **this arm's own record** — corrected 2026-10-12, this parenthetical previously read `TPC∥DMA 0.63–0.99, MME∥DMA 0.79–0.89`, which is not the 3-engine arm's range: TPC∥DMAk 0.632, TPC∥DMAh 0.978, MME∥DMAk 0.549, MME∥DMAh 0.873, so **MME∥DMA here is 0.55–0.87**; over the wider set (**the twelve arms of the source report's {numref}`sec-the-m-1-gemv-ceiling-is-hbm-and-it-has-a-cliff` `ov` table**, `Archive/by-date/2026-10-12/engine-overlap/REPORT.md`) the spans are TPC∥DMAh 0.464–0.994 and MME∥DMAh 0.787–0.963). **Unequal cross-engine groups remain unmeasured** — every arm is duration-matched by construction, so the condition-4 failure regime was never reproduced. | For the unequal half: an arm with a deliberately unequal pair (e.g. 4:1 durations). For the 3-engine half: a **bottleneck-varied** 3-engine recipe (all measured arms are independent bodies). |
| 9 | **Whether the three extra DMA tids (4073, 4082, 4083) are device or host.** Our reading splits an earlier "host PCIe" ruling on 4082/4083. | A targeted probe. |
| ~~10~~ | ~~**Which description of the fp8 top bin is literally correct** ({numref}`sec-what-the-device-s-fp8-actually-is-settled`).~~ **CLOSED — RESOLVED 2026-10-11.** **The device's fp8 is `e4m3fn` codes (bias 7) truncated at 240; it is NOT `e4m3fnuz`.** `torch.float8_e4m3fnuz` is **not a supported dtype on HPU** (`is_supported_type` rejects it), the device's own **encoder** emits bias-7 codes (1.0 → `0x38`, 240 → `0x77`), and `cast_from_fp8` matches the CPU `e4m3fn` table **242/256** vs `e4m3fnuz` **1/256**. So the "storage = fnuz, decode = fn" split does **not** apply — the device does not *write* fnuz codes either. `float8_e4m3fnuz` contributes exactly **one** useful number to this stack: the ceiling **240**. **Full statement, the poison-code set, and the guard rule: {numref}`sec-what-the-device-s-fp8-actually-is-settled`.** *Provenance: settled by a decode+encode sweep on one HPU (one disclosed 11-second device probe), because the archive could not answer it.* | — **done** |
| 11 | **Whether the ~55 MB per compiled instance scales with the instance count.** If it does not, the memory is in transient activation workspace or per-launch state, and the specialization/memory tradeoff is void. | De-guard one region and re-measure the post-warmup footprint. |
| 12 | **Whether the `cat` is on the critical path.** The IR cannot decide it (no unique node ids), and the one synthetic arm was inconclusive and changed the engine mix. | A GC-side post-graph dump from the real model, or an arm that holds the engine mix fixed. |
| 13 | **The exact tensor/line that introduces a data-dependent size into the graph** on our own port. Candidate identified, not pinned. | Per-region guard-key inspection. |
| ~~14~~ | ~~**Whether the fp8 reserved-bin rule is ENGINE-DEPENDENT** — i.e. whether the MME could decode the reserved bin differently from the TPC.~~ **CLOSED — RESOLVED 2026-10-11. NO: the rule is a property of the device, not of an engine.** **`MME == TPC byte-for-byte over all 256 codes: True`**, same 14-code mismatch set, measured **within one process on one code set** (so a within-run two-engine comparison, not two measurements days apart). Calibration passed first — **242/242 exact through the MME** — so the readout is a pure decode. **`e4m3fnuz` is excluded twice over on the MME**: it reads `0x76` as **224** (fnuz would be 112) and `0x80` as **0** (fnuz would be NaN). **⇒ the format statement needs no engine qualifier, and the guard's byte set `0x78–0x7E` / `0xF8–0xFE` is confirmed for BOTH engines.** *Mechanism worth keeping: the fp8 decode happens **inside the GEMM node** — a post-graph dump shows `MME GEMM ['hfloat8','hfloat8'] → ['bf16']` consuming fp8 directly with **no intervening cast**, so **no engine-attribution pass can ever see it** and would have reported "MME, no fp8 cast" and been silently wrong.* **Full statement: {numref}`sec-what-the-device-s-fp8-actually-is-settled`** (see also the closed item 10 above for the format itself). *Provenance: a second disclosed ~11-second device probe, with its own post-graph dump.* | — **done** |
| **15** | **What SELECTS the fp8 exponent bias in a given recipe, and whether it is readable back.** The bias is **selectable** (`{3, 7, 11, 15}`, default **7**) and is carried **per op in the H2D scale tensor** ({numref}`sec-what-the-device-s-fp8-actually-is-settled`), but *which* mechanism sets it for a given op, and whether a compiled recipe's chosen bias is **observable** from a trace or a dump, is **not established**. This matters because {numref}`sec-what-the-device-s-fp8-actually-is-settled`'s poison set is stated **for the default bias** — a recipe that selects another bias has a **different reserved bin**. | A recipe/dump inspection for a bias field, or a decode readout on an arm known to select a non-default bias. *(**Opened** by the bias finding — recorded rather than left implicit, so the closures of items 10 and 14 are not read as "fp8 is fully understood".)* |
| **16** | **How a real `vllm serve` pins its workers end-to-end — and therefore whether a TP=N launch is deterministic or a race.** vllm-gaudi **never references `HLS_MODULE_ID`** (grep, whole tree) and calls `torch.accelerator.set_device_index(local_rank)`, which **does not route** to the device-acquire path (`HPUHooks` does not override `setCurrentDevice`). The measured per-rank mechanism (`HLS_MODULE_ID` distinct per rank) was proven on bare `torch_hpu` processes only; the vLLM integration was deliberately not run. Two further device-pinning questions sit in the same place: **(a)** whether the module-id table also restricts the driver's unpinned by-type choice (**UNKNOWN** — the PT-bridge does not consult it (**INFERRED**), but the driver/thunk level is not settled; `hpu_isolation` §10.2), and **(b)** what `torch.device("hpu", N)` does when N ≠ the pinned module's index (**MEASURED** for an unpinned process — the index is ignored and the bridge warns; only the *pinned* variant is untested). | Launch the **real TP=4 server** with and without `HLS_MODULE_ID` exported per rank, and read each worker's device off `hl-smi`'s process table / `hl-smi -Q index,module_id,memory.used -f csv,nounits`. For (a): a **discriminating** two-process arm — a per-job `HABANA_VISIBLE_MODULES` that *excludes* a cgroup-exposed module, with **no** pin, watching which modules the processes take (the two-process arm we already have used the container's *full* table, so it cannot separate the table from the cgroup). For (b): one probe that pins module 6 and then allocates on `hpu:1` / `hpu:2`. *(Opened 2026-10-12; sources: `Archive/by-date/2026-10-11/hls_module_id/REPORT.md` §8, `hpu_isolation/REPORT.md` §10.1–§10.2.)* |
| **17** | **The on-device semantics of the vendor MXFP4 op's GPT-SwiGLU / clamped path** — `bias_mxfp4_fused_weights` (`gpt_swiglu = true`, `mixture_of_experts_gen.cpp:1553`): the `limit`, the `alpha`, the `beta` / `(up+1)` term, and **the gate/up split layout**. **This is a different op and a different code path from the one we measured** — the non-bias `mxfp4_fused_weights` is `gpt_swiglu = false` (`:1441`) and its split is **measured as `halves`** ({numref}`sec-the-vendor-mxfp4-fused-op-is-it-a-drop-in-for-a-new-model`, row 3). The bias path's own split is **not** measured: a bridge test docstring (`tests/pytest_working/any_mode/test_hpu_mixture_of_experts_mxfp4.py:745`) says *interleaved*, while **vllm-gaudi**'s `swiglu_oai` reference (`vllm_gaudi/models/minimax_m3_sparse.py`) says split/first-half — a **doc-against-doc** disagreement we have not resolved. Do not read either document as evidence about the non-bias path. | A `bias_*` arm on a **non-degenerate** configuration (≥ 2 experts, random weights and biases — the vendor's own test shape). The probe's corner configuration (1 expert, `experts_min == experts_max`, identity `w12`, zero biases) **wedged the compute queue** with a 30 s timeout and was deliberately not retried. The cheapest first step is the **bf16** `bias_fused_weights` op, which traverses the same cguid GPT-SwiGLU lowering **without** the fp4 cast nodes, so it isolates whether the hang is fp4-specific. *(Opened 2026-10-12 by the vendor-op probe; {numref}`sec-the-vendor-mxfp4-fused-op-is-it-a-drop-in-for-a-new-model`; `Archive/by-date/2026-10-12/a1-probe/REPORT.md` §6 and `STATE_AFTER_HANG.md`.)* |
| **18** | **The vendor MXFP4 op's decode *implementation* — two things about it are measured behaviour only.** **(a)** Whether its byte-255 e8m0 scale is `inf` or `NaN`: even `(code 0, byte 255)` — a weight of exactly `0.0` — returns NaN, which requires the *scale* to be non-finite, and the op **cannot distinguish** the two (`0 × either = NaN`). **(b)** The **mechanism of its flush-to-zero**: byte 0 → scale `2^-127` (an fp32 subnormal) is flushed to `0.0` for every nibble, and a bf16-subnormal product flushes too — measured behaviour, unmeasured cause. | Kernel source, which we do not have. *(Contrast our own stack, which **refuses** `0xFF` at load: {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free`; the checkpoint histogram showing `0xFF` is unreachable here — 0 occurrences in 8,858,370,048 routed-expert bytes — is at `src/gates/step_e8m0_byte255_gate.py`.)* *(Opened 2026-10-12; {numref}`sec-the-vendor-mxfp4-fused-op-is-it-a-drop-in-for-a-new-model`; `Archive/by-date/2026-10-12/fp4-builtin-conformance/REPORT.md` {numref}`sec-the-objects-and-the-one-word-that-matters` and `REPORT.md` §7 items 1–2.)* |
| **19** | **Multi-expert correctness of the vendor MXFP4 fused op.** The conformance probe used **one** expert. The vendor's own test uses **3 experts with `topk(2)`**, which is a **different contract**, and a naive all-zeros routing table gave garbage — so `experts_min` / `experts_max` with a real routing table is **not established**, and every axis in {numref}`sec-the-vendor-mxfp4-fused-op-is-it-a-drop-in-for-a-new-model`'s table is single-expert. | The vendor test's own configuration (3 experts, `topk(2)`, random weights and biases) driven against a known-good reference. *(Opened 2026-10-12; {numref}`sec-the-vendor-mxfp4-fused-op-is-it-a-drop-in-for-a-new-model`; `Archive/by-date/2026-10-12/fp4-builtin-conformance/REPORT.md` §7.)* |
| **20** | **A like-for-like cost of the vendor fused op against our dequant + fp8-GEMM chain — and its cost at the real production shape.** The only microbenchmark we have compares the vendor **whole fused op** (routing + 2 GEMMs + activation, **0.591 ms**) against our **dequant alone** (**0.409 ms**), so **no ratio may be quoted from it** ({numref}`sec-the-vendor-mxfp4-fused-op-is-it-a-drop-in-for-a-new-model`); the GEMM term — the term that would make the comparison meaningful — is **not measured at all**. Separately, the shape is **synthetic** (`T = 512, H = 4096, F = 2048`, one expert), not the real production shape with a real expert count. | Build the chain: our `fp4_dequant` **plus** the `fp8_gemm_v2` consumer at the same shape, timed under one protocol; then repeat at the production shape and expert count. *(Opened 2026-10-12; {numref}`sec-the-vendor-mxfp4-fused-op-is-it-a-drop-in-for-a-new-model`; `Archive/by-date/2026-10-12/fp4-builtin-conformance/REPORT.md` {numref}`sec-shuffle-i8-a-correction-recorded-with-its-calibration` and `REPORT.md` §7 items 5–6.)* |
| ~~21~~ | ~~**Whether the promoted fp4 LUT path is safe — and as fast — end to end on the model.**~~ **CLOSED — RESOLVED 2026-10-13: the whole-model TP=4 decode RAN, it is bit-exact, and it is faster by 1.13× / 1.36× — not 3.853×.** Five arms, one engine process each, **four modules held simultaneously**, W0-anchor config, cold per-arm recipe cache. **Both real tables are bit-exact to the shipped path at model level** — `guarded` and `noguard_floor` each 24/24 token ids and **0 of 3072** logprob cells, `max|d| = 0` — and the tie cells are **reached**: **24 of 132,096 routed (token, layer, slot) events** land on a tie-carrying expert, and the amplified `tieprobe` table moves **24/24 positions**, so the `2⁻⁹ → 0` floor fix is a real, reached correction whose effect is **below the model's bf16 output resolution**. The **end-to-end** speedups are **1.1337× on the decode step** and **1.358× on the prefill step**; the **3.853×** is **kernel-local** (the dequant kernel alone at `[4096,2048]`) and is **not** a model-level speedup. Scope: one 35-token prompt, greedy, 24 steps × 2, `max_num_seqs = 1` — step walls, not throughput, and the prefill figure has **n = 2** (the measured-request-#1 ratio). *({numref}`sec-promoting-a-custom-kernel-variant-the-library-is-the-interfa`; `Archive/by-date/2026-10-13/fp4-tp4-model-safety/REPORT.md` VERDICT and §2–§7; the earlier block-level and promotion evidence stays at `Archive/by-date/2026-10-13/fp4-lut-promotion-safety/REPORT.md` §5–§6, §9.)* | — **done** |
| **22** | **The rewrite's per-launch cost — the plan's N4 — is unmeasured, and the two-arm compile gate does not measure it.** The gate ({numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`) establishes that the KV-slab staging pass **disappears** when the slab is a declared operand read and written through its base address; it does **not** establish what the replacement kernel costs. Its treatment op is a **skeleton** at the model's geometry (the model itself may not be edited), and the rewrite's floor still carries a per-launch term read off a **harness** kernel ({numref}`sec-the-per-launch-term-is-a-bundle-law-and-it-is-sublinear`'s bundle law), not off model nodes. So *"the staging pass is removed"* is **MEASURED** while *"R costs `0.2324 ms/step`"* remains **DERIVED**. | Compile the **real** fused per-layer kernel at the model's own geometry and read its per-launch term off its own launch, the way {numref}`sec-the-per-launch-term-is-a-bundle-law-and-it-is-sublinear`'s arms were read. *(Opened 2026-10-13 by the two-arm compile gate; {numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`; `Archive/by-date/2026-10-13/compile-gate-run/`.)* |
| **23** | **Whether a graph whose operations do not form a single connected component breaks the compiler *here* — NO, not on this stack, and it is recorded as a NEGATIVE so nobody re-chases it.** An outside port (`github.com/thediymaker/autoresearch-gaudi`, MIT, commit `a629f04d6ec98224d7e2d31f2ffe70cb3f89d4df`, Habana **1.23.0 / torch 2.9.0**) reports a recurring hard failure: a graph region whose ops do not form one connected component — its own paraphrase, *"multiple connected components"* — hangs or errors in the Synapse tile-size calculator, and the fix is **more** `mark_step` boundaries, not fewer. *(The same source separates **horizontal batching** — one op over N independent instances — from **vertical fusion** — merging sequential stages into one recipe — and reports the first ahead and the second behind; {numref}`sec-coalescing-is-the-direction-and-the-trap-that-makes-it-silen` cites it for that asymmetry, and we have not measured either kind against the other.)* **On Habana 1.24.0 / torch 2.11.0a0 it does not reproduce.** 70 arms, each in its own subprocess under a hard wall-clock timeout with process-group kill, across both `PT_HPU_LAZY_MODE=1` + `mark_step` and `torch.compile(backend="hpu_backend")`: **49 of them handed the compiler a graph with ≥ 2 weakly-connected components, up to 8 in one graph — 0 hangs, 0 errors, 49/49 numerically correct**, every arm compiling in ≤ 0.4 s. The decisive form: lazy mode really does close a graph at `mark_step`, so the *same* computation can be handed over both ways — **one graph with 8 components (0.02 s)** and **8 graphs of 1 component (0.04 s)** — both compile, both correct, so **the prescribed workaround is unnecessary here.** *(That split control is lazy-mode-only: under `torch.compile` `mark_step` is inert, so the compile-config split arms are duplicates of their unsplit twins.)* **MEASURED** (our stack, 2026-10-14). **Scope, and it is the point of the entry: this is NOT a property of the stack this manual documents, and it is NOT a refutation — the failure may well be real on 1.23.0, which is what the source claims and what we cannot test.** What was **not** established: that the tile-size calculator was actually exercised is **INFERRED** (the arms carry MME ops and one arm maximises irreconcilable tilings, but the pass was not instrumented); everything tested was a **microbenchmark** (≤ 8 MB per tensor), so nothing is claimed about scale; and the source's own `train.py` was **never executed**. **The source's evidence problem, so its figures are not built on: its own documented example output block is internally inconsistent** — against its own constants it implies **~107 % of its stated BF16 peak**, and its MFU figure contradicts its own step count — **so its MFU must not be quoted as a measured Gaudi 2 result.** The repo has **no tests, no CI and no issues ever opened**, and **36 of its 46 commits are inherited from upstream.** | An arm on **Habana 1.23.0 / torch 2.9.0** — ideally the source's own `train.py` run there — which is the configuration the claim is scoped to and the one we cannot test. On our stack: instrument the tile-size pass (rather than inferring it ran from fast compiles of MME-bearing graphs), and repeat at model scale. *(Opened 2026-10-14; `Archive/by-date/2026-10-14/connected-components-repro/`.)* |
| **24** | **HALF-CLOSED 2026-10-24 — the routed-expert half is answered (negatively); the `merged`-per-token half is not.** ~~The mechanism is INFERRED: on a sparse model the weight set is the **union of the routed experts**, which grows with the batch.~~ **REFUTED** by a direct test on a parallel port: routing diversity moves step time by **0.1–0.4 ms** at every n, and **D = 6 vs D = 36** is within **1 %**; the routed MoE explains **at most 1.16× of the step's 3.13×** growth. What the step *is* a function of is the **compiled bucket** — 10.4 / 25.9 / 32.5 ms at buckets 1/2/4, **flat in rows inside a bucket** ({numref}`sec-batch-size-1-on-a-sparse-model-does-not-amortise-the-way-a-d`). **Still open:** this manual has **no** `merged`-per-token curve **on its own arm** — the campaign's serving arm never ran a concurrency sweep (`--max-num-seqs 1`, sweep **NOT RUN**) — and the parallel port's curve ends at bucket 4 because **bs > 4 does not compile** there. | The original ask stands, minus its second half: one arm at bs = **1, 2, 4, 8** on **our** code state, reading **`merged` per token** ({numref}`sec-the-two-term-relation`) **and** the bucket each batch size maps to — the bucket, not the expert union, is the quantity to separate "the weights amortised" from "we crossed a step". *(Opened 2026-10-21; half-closed 2026-10-24 by the parallel port's own scaling study; {numref}`sec-batch-size-1-on-a-sparse-model-does-not-amortise-the-way-a-d`.)* |

---

(sec-what-this-chapter-deliberately-does-not-claim)=
## What this chapter deliberately does not claim

- **No general Gaudi 2 law from a single workload.** Every `[DSv4F]` number is one model on one box.
- **No firm prefill saturation target.** The MME rate (430 TFLOP/s) is MEASURED but pending a **2× unit
  ambiguity**.
- **No claim that the 44.64 GB materialised traffic is measured** — it is a model, and its largest
  component is uncorroborated.
- **No claim that cross-engine overlap is absent *or* present.** The 12.531 ms figure is UNRESOLVED.
  *(**Narrowed 2026-10-12, and still unresolved:** the figure now sits **just over the ceiling
  `O = M`** — ceiling `p ≤ 2.200`, `p` **bracketed at** the engine's own ratio **2.23–2.28**, `O/M = 1.02` —
  so it **misses the `O ≤ M` test by 1–4 %** at the measured `p` and is **neither established as real
  concurrency nor dismissed as an artefact**, and this bullet's
  "no claim either way" is **unchanged**. {numref}`sec-what-is-not-established-about-decode`.)*
- ~~**No SRAM size, no L1/L2 behaviour** (UNKNOWN).~~ **RESOLVED — both are settled: the SRAM is 48 MiB on Gaudi 2** (`drivers/accel/habanalabs/include/gaudi2/gaudi2.h:41`), **and there is no L1/L2 cache.** *Stated in {numref}`Evidence %s <sec-the-unknown-register>` (items 1–2) and {numref}`sec-memory`.*
- **No claim that removing the `cat` would help** — see {numref}`sec-dead-end-remove-the-cat`; it is a recorded dead end.
- **No claim that a fix in the tree is a *validated* fix.** The {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free` review found the replacement
  test uninstalled, the headline check arm-dependent, and the first version of the fix changing an
  untested input class. **Re-run the contract on your own build; do not inherit a status block as
  evidence.**

---

## Provenance of every figure

Every number in the main chapter of {doc}`/10-porting` is one of the measurements recorded above;
the sections above are the provenance. The registers this file carries:

| register | where |
|---|---|
| dead ends — do not re-walk these | {numref}`Evidence %s <sec-the-dead-end-register>` |
| UNKNOWN — what we do not know, and what would settle it | {numref}`Evidence %s <sec-the-unknown-register>` |
| what this chapter deliberately does not claim | {numref}`Evidence %s <sec-what-this-chapter-deliberately-does-not-claim>` |
