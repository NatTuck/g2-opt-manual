# Numeric acceptance — what a numerical claim is allowed to be

**Authority for criterion N** (`notes/confirmation-criteria.md` §2/§3) at every granularity, and for
the end-to-end acceptance. Written 2026-10-07, replacing the "N applies to composition too" extension
that `confirmation-criteria.md` §3 carried implicitly.

Supersedes the acceptance discussion in `notes/continue.md` §3/§3.1 (which recorded the question as
*pending*; it is now decided) and amends `PLAN.md` §2.3.

---

## 1. The decision

**Criterion N is admissible only where the comparison's amplification is small enough that the
histogram responds to a control change.** Concretely:

| object | admissible? | rule |
|---|---|---|
| **single op** (one function + signature) | ✅ | ≥99 % within ≤2 ULP for rounding ops, exact for exact-by-nature. Class and budget **declared before measuring**. |
| **op pair** (A's output is B's input, **nothing accumulated between**) | ✅ | Same statistic, but the budget is derived from the pair's **own measured amplification**, declared before the model run. |
| **anything spanning a residual add or any accumulation** — whole layer, layer stack, whole process | ❌ **rejected** | Replaced by the paired-differential and decision-level legs (§4). |

**Whole-process and many-op-composed ULP histograms are explicitly rejected as acceptance
measures.** The rejection is measured, not argued (§3).

**Per-op ULP histograms are retained unchanged.** An op-pair pass is **added** (§5). The three gaps in
§6 that neither covers are named work, not assumptions.

---

## 2. Why the rule was mis-scoped

Criterion N bounds the error an op **introduces**. That is a *local* claim, and locally it is sound.
The extension to composition asks a *global* question — "does the 43-layer stack agree to 2 ULP?" —
whose answer is *no* for every implementation, because the residual stack amplifies any perturbation
to ~15 % of state magnitude by mid-depth (F18).

The two questions differ by a **Jacobian product**. For a path `x_i = O_i(x_{i-1})`:

```
E = (M_n∘…∘M_1)(x_0) − (R_n∘…∘R_1)(x_0)  ≈  Σ_i  J_{i+1:n} · δ_i
```

- the tests bound `δ_i` — the local residuals;
- the path error is those residuals **weighted by a product of downstream Jacobians**;
- nothing local bounds `J`.

**This is not theoretical here.** F12/F13, **as measured before the F13 fix**: the op-level
fp8-vs-bf16 expert GEMM error was **0.02764** and the chain sat at **33.3583** — ~1200×. (Post-fix the
same pair is **0.01412 / 0.1642**, ~11.6×; both of the original numbers are pre-fix and must be
quoted as such.)

The point is not the ratio's magnitude but its **structure**: the per-op test measured a number it was
designed to measure, and the path was three orders of magnitude away from it. Note also that F13 *was*
a real defect in the per-op path, so the **absolute chain number did detect it** — the claim here is
narrower and survives that: **the per-op histogram, as a criterion, cannot bound the path**, which is
why the path needs a different instrument rather than a tighter local one.

---

## 3. The rejection, quantified

A coherent composition rule *does* exist and *is* satisfiable — the user's "bf4" observation, confirmed
by measurement:

| quantity | value |
|---|---|
| bf16 ULP (7 explicit mantissa bits) | ≈ 2⁻⁷ ≈ **0.78 %** relative; the rule's 2 ULP ≈ 1.6 % |
| reference vs **itself**, two rounding sequences, same stack (identical `ids[:384]`) | 0.00006 (l0) → 0.00045 (l1) → 0.00852 (l5) → 0.02855 (l8) → **0.14964 (l22)**, saturating ~0.14 |
| amplification, l0 → l22 | **~2500×** (~1.42×/layer) |
| composed tolerance | **≈0.15 relative = 2⁻²·⁷ → ~2.7 bits of mantissa where bf16 offers 7** |

So propagating a per-op bound coherently yields a tolerance worth **roughly a 4-bit float**. The bound
is finite (the amplification *saturates*, it does not diverge), and therefore satisfiable.

It is rejected because **it cannot be made both satisfiable and falsifiable at the same time**:

- a *correct* implementation cannot achieve ≤2 ULP — the floor is 0.15, not 0.016;
- and the tolerance **cannot be tightened to discriminate**, because the quantity it bounds is
  dominated by the architecture's own amplification — a term present whatever the code does.

**A weaker form of the second clause is withdrawn as false.** An earlier version read "a *wrong*
implementation cannot fail a 15 % tolerance"; F13's pre-fix chain value of **33.3583** exceeds a 15 %
tolerance by 222×, so a gross defect *is* detectable at that width. The real failure is that **no
width is simultaneously satisfiable by a correct implementation and sensitive to a defect of the size
that matters**: set it below 0.15 and correct implementations fail; set it above and it reports the
architecture, not the code.

A criterion that can never pass for a correct implementation, and whose passing tells you nothing
about the implementation, is not a measurement. This is the same class as the hardcoded
`fullgraph=True` checks the mission opened with — **22** of them, not the mission's stated 18: an
instrument whose falsification test cannot run is not evidence.

**The failure is structural, not a matter of better constants.** The bounded quantity — accumulated
error — is dominated by amplification, which is a property of the *architecture*, not of the
implementation. Any bound tight enough to detect an implementation bug is unsatisfiable; any bound
satisfiable is too loose to detect one.

### 3.1 The reframing

For a composed pipeline **there is no ground-truth number.** The reference specifies an *algorithm*,
not a value: two faithful bf16 implementations of that algorithm differ by 15 % at late positions, and
that is the arithmetic, not an error. F17 is the same statement from the other side — the reference's
own output for an identical token prefix differs by 37–71 % between L384 and L512 from a reduction-shape
change alone.

The answerable question is therefore not *"is the output within 2 ULP of correct?"* but:

> **Does this implementation implement the specified algorithm, and does it do so as faithfully as the
> arithmetic permits?**

which decomposes into (i) a causal, *differential* fidelity measure, and (ii) a *decision-level* measure.

---

## 4. The end-to-end acceptance — three legs

Replaces the mission's chain clause ("end-to-end chain gate green over ≥32 prompts × ≥64 tokens").

**Leg 1 — magnitude (reported, coarse).**
`rel = max|err| / max|ref| ≤ REL_CEILING = 2.0`, reference **at the same length**. Purpose: catch
catastrophe. It is **not** a fidelity measure — it sits at ~1.0 for a correct implementation (F18:
fp8-vs-ref 1.0808, bf16-vs-ref 1.0523). Label it coarse wherever it is quoted.

**Leg 2 — attribution (paired, same length). The load-bearing leg.**
Compare the pipeline against a **paired run of itself** differing in exactly one declared choice — here
fp8 expert GEMM vs bf16 expert GEMM, same `T`, same inputs, everything else identical. Properties that
make it the right instrument:

- **an attainable zero** — if the two arms were arithmetically identical the difference is 0 at *every*
  position, however ill-conditioned. The absolute criterion has no such zero (its floor is 0.15);
- **causal** — the number *is* the cost of the one thing changed, so it excludes the target's own
  fragility (F17) and the amplification of everything else;
- **shared common mode** — both arms traverse the same residual stack, so the transfer function applies
  to both and largely cancels (measured: paired 0.6128 vs absolute 1.0808 at late rows);
- **fails in the informative direction** — a change that degrades fidelity grows the number; one that
  does not matter leaves it flat;
- **generalises** — it is a metamorphic relation, so it forms a *family*: fp8-vs-bf16, single-pass
  vs chunked accumulation, window 128 vs 64, ring vs flat state.

**Leg 3 — decision-level (margin-classified logits).**
- *Primary:* the **margin-classified mismatch census** — every position where the fp8 arm differs from
  the bf16 control, classified by its top-1/top-2 margin. **Not** "tokens match": exact match is
  unattainable on both sides for the reason given below, so the operative criterion is the
  classification, not the match.
- *Secondary:* `p99 |Δlogit| < p10 margin` = **0.625** at L512. Never the median (10.125) — that bound
  is vacuous ("a logit error of 10 would pass") and was withdrawn 2026-10-06.
- *Flip census:* a flip at margin < 0.5 is arithmetic; a flip at margin > 2.0 is a defect. The
  **distribution** these sit in is measured (p10 0.625, p50 10.125, p100 16.25); the **two cut points
  0.5 and 2.0 are chosen**, deliberately inside that measured range. They are not themselves
  quantiles and must not be described as measured.
- Engine-vs-reference: **reported, not gated.**

Token-exactness is **unattainable** and must not be declared: 1.17 % of positions have margin 0.0, so
any logit difference flips them (~24 in a 2048-step run). Margin classification replaces a binary
pass/fail with a statement about *where* the disagreement lives.

**Prerequisite — stated as a property, not a dtype.** The reference must **compute** its final logits
(and the final norm feeding them) in **fp32**, so the per-step margin distribution has the resolution
the low-margin tail needs. **Storage dtype alone does not satisfy this:** `refdump.py` already writes
a `step_logits_fp32`, but it is `lg.float()` of a **bfloat16** model output — the file's own comment
calls it "*fp32 logits of bf16 values*". A cast does not change the margin resolution (bf16 ULP ≈
**0.0625–0.125 absolute** at logit magnitude 10–20), so the requirement can be **met in letter while
leaving the defect it names intact**. Either compute the final logits in fp32, or demonstrate the
margin resolution is sufficient for the declared thresholds. Measuring the low-margin tail at the
resolution of the thing being tested would repeat the original defect in a new place.

---

## 5. The admissibility test, and the op-pair pass

### 5.1 The test

The decisive question for **any** ULP histogram is: **does a deliberate control change move it?**

- If a change of the same *kind* that actually differs between the implementations moves `p(≤2)`, the
  histogram carries information → admissible.
- If it does not move, the histogram is saturated → not admissible, regardless of op count.

Every N comparison must therefore report, **next to the histogram**: (i) the **amplification factor**
of the comparison, and (ii) the **control run** the budget came from. Amplification is what makes the
boundary measured rather than a policy.

### 5.2 The op-pair pass

**The boundary is amplification, not op count.** A single-op comparison has amplification 1 (identical
inputs both sides). A pair inside a block has amplification = the product of two condition numbers —
measurable, and **now measured**: the first pair gate (S2) reports **0.83 → 3.2**, i.e. **O(1)** (§5.3).
A 43-layer chain has amplification ~2500×.

**A pair's budget is derivable, not guessable:** perturb the pair's *input* with a known relative
perturbation, observe the *output* relative change. That is what was impossible for the chain, and it
is why a pair can have a budget declared before measuring.

**What a pair catches that a single-op test structurally cannot** — with live instances from this
project:

1. **representation-change defects** — F13 (quantiser ↔ GEMM, the 448-vs-240 ceiling), F14 (scale decode
   ↔ dequant, the `>> 23`). Both single-seam; neither visible from inside either op.
2. **rounding-point-at-a-seam defects** — D6 ("`_rmsnorm` applied weight before the dtype round").
3. **scale-decode correctness** — the e8m0/uint8→fp32 decode happens at *load*, is consumed at
   *dequant*; only the pair exercises both.
4. **compensation/cancellation** across a seam.
5. **layout/stride assumptions** that hold for one op and not its neighbour.

**Scoping: `src/validation/seams.toml`.** A register of the numeric seams of the decode/prefill
dataflow, enumerated by **dataflow, not by walking the gate list** (the gate list is organised by op
and reproduces its own blind spots). Fields and the validation rules are in that file's header;
`check_contract.py` enforces them. Priority 1 = representation-changing seams, because that is where
both live defects sat.

### 5.3 The bright line

**A residual add is where accumulation begins.** A pair with no accumulation between its two ops is
admissible; anything spanning a residual add is not a pair and falls to the differential treatment.

**Stated precisely, because a reviewer was right to push on this:** the *operational* boundary is
**structural** — the residual add — and that is the rule which draws the line. The amplification test
(§5.1) is the *justification* for the boundary and the quantity that must be **reported** for every
comparison.

**The boundary is now calibrated, not asserted.** The first pair gate
(`src/gates/step_pair_S2_gate.py`, seam **S2**) measured it: **0.831** for the no-quantiser control
(flat to **0.07 %** across the ε sweep) rising to **1.86** at ε=1e-2 and **3.21** worst-case — i.e.
**O(1), inside the "O(1)–O(10)" band** this section previously listed as an *expectation*. The control's
flatness is what makes the rise attributable to the quantiser rather than to the instrument. §5.3's
"the structural and amplification rules agree in practice" is therefore **verified for one seam**, and
must be re-measured for each new pair rather than assumed.

---

## 6. Where errors can still live — the gap register

If every op passes and every pair passes, the remaining space is exactly this. Each gap has an owner
and a status; none is closed by the op-pair pass.

| # | gap | what it is | instance here | covered by | status |
|---|---|---|---|---|---|
| **A** | **Jacobian product** | path error = `Σ J·δ`; the tests bound `δ`, nothing bounds `J` | F12/F13: op 0.0276 → chain 33.36 | **the paired differential leg** — the only measurement of cumulative sensitivity | §4 leg 2 |
| **B** | **input regime** | op behaviour is magnitude-dependent; gates feed benign inputs | **counting rule** over `src/gates/*.py`: **51** contain `randn`, **28** contain `randn` *and* `0.5`, **8** contain `capture`, **24** contain `torch.load`. *(An earlier "52 gate files / 17 with a real capture" carried no counting rule and could not be reproduced — withdrawn.)* | **nothing** | needs a declared dynamic-range assertion per numeric gate |
| **C** | **state / history** | op and pair tests are *stateless* transfer-function tests; the path has KV, ring, compressed, indexer state | V16 (ring, `T > win`), V17 (position bias), F16 (position effect) | **nothing at op level** | needs stateful tests (ring wrap, cache reuse, late positions) |
| **D** | **specialization** | the object executed is *op-at-a-shape-at-a-key*, not the op | HPU static compile + int specialization: ~194 recipes/decode step, 160 used by exactly one layer | **K** — if enforced per bucket | enforce |
| **E** | **enumerated ≠ executed graph** | compiler-inserted casts/glue between A and B; a pair test may test a *replica* of the seam | — | **R + F** | enforce |
| **F** | **the criterion's own form** | the histogram casts both sides to bf16 before counting; and a *fraction* permits an unbounded tail | sub-bf16 systematic error is invisible; a systematic 1 % tail is unconstrained | fixable | report `max_ulp`; check the tail is not correlated with the input |
| **G** | **common-mode / misread spec** | if the reference instantiation is wrong, both sides are wrong *together* and everything passes | D8's origin (compress-RoPE rebuilt from a fresh config); **F21** (bf16-loaded reference constants) | careful reading only | F21 open |

**Consequences worth stating plainly:**

- **A paired comparison is blind to common-mode error.** The fp8 and bf16 arms share the compressor,
  rope, attention, router, residual stack. If one of those is wrong, both arms are wrong together and
  the paired difference is flat. This is the division of labour, not a defect: **per-op gates validate
  the shared machinery; the paired leg validates the deliberate deviations; the decision leg validates
  the product outcome.**
- **The pairing must actually vary the thing it claims to vary** (`notes/continue.md` §7.3). A
  "same-length control" that also changes the layout is not a control.

---

## 7. Periodic recheck — the standing obligation

Every angle above is a thing that can silently rot. The obligation, generalising `AGENTS.md`'s
"track the specialization count as a standing metric":

> **A performance number measured on code nobody has re-shown to be correct is not a performance
> number.** Before any perf claim, and after any change to regions, kernels, graphs, or precision, the
> relevant rows below are re-run and their numbers re-recorded.

| angle | instrument | trigger | cost |
|---|---|---|---|
| per-op N | the `src/gates/step*_gate.py` suite at production buckets | any change to the op or its region; periodic full sweep | HPU, minutes |
| seam (op-pair) | pair gates driven from `seams.toml` | any change to either side of the seam; periodic full sweep | HPU |
| path / amplification | the three legs (§4) — chain, logits, paired control | any change to regions/kernels/graphs/precision | HPU, hours |
| input regime (B) | declared dynamic range per gate vs production | any change to a gate's input construction; **audit all now** | no HPU |
| state / history (C) | stateful tests: ring wrap `T > win`, cache reuse, late positions | any change to cache/ring/indexer code; periodic | HPU |
| specialization (D) | criterion K + the recipe count | any change to regions or shapes; **standing metric** | HPU, cheap |
| graph breaks / fusion (E) | B + F + `fusion_census.py` | any change to regions | HPU, cheap |
| reference instantiation (G) | audit constant precision in `build_ref()` / `refdump.py` | once, then on any reference change | no HPU |
| spec misread (G) | reference read against the checkpoint config | any change to the reference or its config | no HPU |

**Cadence.** Cheap rows on every change; the full matrix before any perf number is quoted as a result.
The obligation is recorded in `PLAN.md` **§9**; `PLAN.md` **§10** (performance rounds) inherits it: *a
round that does not re-run the correctness rows is not a round.*

---

## 8. Provenance (F19)

`units.toml`'s `assert` verifies that a gate is **named**, not that its budget is **earned**. Every
gated N criterion therefore records:

```toml
[unit."L0dc-6b".n_budget]
declared = "post_hoc"      # "before" | "post_hoc"
control  = "Archive/by-date/2026-10-07/l0dc6b_stagec_arm_test.py"
reviewed = false
```

`check_contract.py --require-provenance` fails an `assert` whose provenance is missing, whose control
file does not exist, or which is `post_hoc` and unreviewed. The flag rather than a default follows the
`--allow-fail` design: **the downgrade is visible in the command line that produced the run**, so there
is no silent bypass. The target is to flip the default once the 26 `assert` N criteria are backfilled.

**What this is, and what it is not — stated because a reviewer was right to press.** F19 is a
**recording discipline, not a guarantee**. `check_contract` verifies that `control` is a path that
**exists** and that `reviewed` is true; it cannot verify the file's **content** or the claim of review.
All 26 criteria could be backfilled with `declared="before"`, `control="PLAN.md"`, `reviewed=true` and
the default flipped **without a single measurement** — the F19 hole re-expressed as a form. Three
consequences, each of which must be honoured rather than assumed:

1. The guarantee is a **convention** until a human reads the controls. Flipping the default makes the
   *absence* of a record fatal; it does not make the record true.
2. For the 2026-09/10 runs, the honest value is **`post_hoc`** — that *is* the L0dc-6b error, and
   recording it as `before` would be the defect the field exists to catch.
3. **`lad_torch_profile.py` does not pass `--require-provenance`**, so on every run that produces
   numbers F19 is a warning; and under `--quiet` the exit code is the only signal. The migration state
   is therefore *not* currently enforced at the point where numbers are produced.

**The rule this exists to enforce:** *a control establishes the cost of a difference of kind K only if
a difference of kind K actually exists between the two implementations under test.* L0dc-6b's `0.8655`
budget came from a control that changed the rounding points while stages (a)/(b) show the two
implementations share the same rounding-point structure — so it was never this comparison's floor.

---

## 9. Which reference is the spec

Added 2026-10-07. Until this was written, **every absolute comparison in the project silently assumed
the `transformers` reference was the specification.** It is not.

### 9.1 Three references, with an explicit precedence

| # | reference | what it is | status |
|---|---|---|---|
| 1 | **released `inference/` code** (HF snapshot: `inference/model.py`, `kernel.py`) | the only artifact that reproduces the arithmetic the model was **QAT'd against** | **THE SPEC** |
| 2 | `transformers` `modeling_deepseek_v4.py` | dequantize-to-bf16 + bf16 compute — **no quantization simulation** (no `act_quant`, no fake-quant, no Hadamard) | **a lossy re-derivation** — may be *reported*, never gated as fidelity |
| 3 | our engine (`src/vllm-gaudi/`) | the implementation under test | — |

**Evidence that #1 is the spec, and that the spec is an algorithm rather than a piece of silicon.** The
model card lists `-Base` as "FP8 Mixed" and the released instruct model as "**FP4 + FP8 Mixed**", so FP4
for the experts was introduced at the **post-training** stage; and the released inference code documents
the correspondence in three places — `# We performed QAT here` (`inference/model.py:419`, `:527`) and
`# FP8-simulate non-rope dims to match QAT` (`:505`). The quantization *is* the trained arithmetic.

The model was fake-quantized in fp32/bf16 at training time; it was tuned against a **quantization
scheme**, not against a specific accelerator's tiling or accumulation order. Taking "what Blackwell
does" literally would put an unreproducible reduction order inside the acceptance and make it
unsatisfiable in exactly the way the chain histogram was (§3) — we would again be measuring the
architecture instead of the code. What is reproducible, and therefore what we adopt, is
`inference/model.py`'s arithmetic.

### 9.2 The rule this creates

> **Every N comparison names which arm is the spec.** A comparison whose reference arm is *not* the
> spec may be **reported**, never gated as fidelity.

This is the operational form of "do not assume a bf16 approximation is ground truth". Without it the
caution is decoration; with it, the defect class that produced **F13** — a budget conflating *the
specified quantization difference* with *implementation error* — is visible at the point where it is
written down. Every existing comparison against reference #2 must be re-read under this rule.

**Corollary that inverts the project's intuition:** a path that computes *more precisely* than the spec
is a **deviation**, not an improvement. The weights were tuned to compensate for the specified
quantization, so precision beyond it is fidelity *lost*, not gained. This is why the seam register now
carries a per-seam `more_precise` field.

### 9.3 Two facts measured from the checkpoint — no new reference needed

- **`ape` (`position_bias`) is stored `F32`**: `layers.N.attn.compressor.ape` (41 tensors) and
  `layers.N.attn.indexer.compressor.ape` (21), across all 46 shards. The reference module holds a
  bf16-valued copy only because it is *loaded* at bf16. **So the model is correct and the reference is
  the deviant side** — F21 is settled from the artefact, not by preferring a standard.
- **`compress_inv_freq` is not in the checkpoint at all** — the only non-weight tensors are `ape`,
  `attn_sink`, `tid2eid` and the `hc_*` params. It is *derived* from `compress_rope_theta`, so the
  reference's bf16 rounding of it has no checkpoint counterpart. Still open, but now with a known shape.
- Also measured: the compressor's `wkv`/`wgate` ship **BF16** (no `scale_inv`), so the compressor is
  **not** a quantized path — consistent with the L0dc-6b bisect (PLAN.md F21).

### 9.4 The spec-faithful CPU reference — recorded, deliberately **not** built

**The ideal.** A CPU reference emulating the QAT arithmetic: exact fp4 dequant, fp8/fp4 activation
quantization per the scheme, fp32 accumulation, the Hadamard rotation where the spec applies it, rope
dims bf16. `inference/model.py` is plain PyTorch, so this is constructible; only its kernels are TileLang.

**Trigger — build it only when all three hold:** a unit needs an *absolute* target; the unit is on a
quantized path; and the local **quantizer check** (§9.5) cannot settle it.

**What it would NOT solve**, stated so it is not over-invested in:
- the **end-to-end acceptance**, which is engine-vs-engine **by design** (§4 legs 2 and 3) and therefore
  already immune to this problem;
- **F18** (reference-vs-itself; the ill-conditioning is architectural, not a reference artifact);
- **absolute comparison at late positions** (F18 again — nothing fixes that);
- **F21**, which the checkpoint settled.

### 9.5 The cheap substitute that covers most of it

Port the spec's **quantizer** — `act_quant` / `fp4_act_quant` in `inference/kernel.py`: block `amax`,
power-of-2 scale, round, clamp; a few dozen lines — and compare **quantized values** directly, instead of
comparing whole-op outputs against a bf16 module. It is local, needs no HPU, and answers the same
question for the units that actually need it. **This is the next CPU-side task**, not the full reference.

---

## 10. What is not yet done

- **No N comparison yet names which arm is the spec** (§9.2), and **the classification has not been
  done**. Measured: **22** gate files import the `transformers` reference module. The rest compare
  against **our own uncompiled dispatch** — verified: `step12_revalidate`, `step12b_active_experts`,
  `step3_wqa_wkv_block` and `stepR7_indexer_scale_gate` import **no** reference module — or against a
  formula, or against nothing. So the suite contains **two distinct problems**: gates asserting
  fidelity against a **non-spec external arm**, and gates asserting it against **no external arm at
  all**. *(An earlier version of this bullet read "20 gate files … those on quantized paths (`L0dc-12`,
  `L0dc-3`, the indexer units) currently gate fidelity against a non-spec arm" — wrong on both counts;
  those quantized-path gates are in the **second** category, not the first.)*
- **The quantizer port** (§9.5) — the next CPU-side task, and what settles those budgets.
- ~~The indexer quantization deviation is unmeasured~~ — **MEASURED 2026-10-08 (F24/F25).** The spec's
  perturbation is **99× the decision margin** and **5.6× the engine's own**, so the grids genuinely
  differ — but at production sparsity the **top-k selection is not reproducible at bf16 by anyone**: the
  median boundary gap is **2.9e-4 relative (~13× below bf16 precision)**, and a *provably*
  score-preserving control flips **92.64 %** of slots.
  **Consequence for the acceptance: the flip count is inadmissible at production sparsity.** Any top-k
  claim must be stated as **perturbation magnitude relative to the boundary gap**, and must report `k`
  and the gap alongside it. This is **F18's shape again, one level down** — a quantity that looks like a
  fidelity measure but is dominated by a boundary the arithmetic cannot resolve.
- **`A2/D7`'s "0 top-k flips" is a k=4 artifact** — corrected in the `R7-indexer` and `L2dc-7.5` unit
  notes; a production-shape re-run joins mission step 2. The gate's assertion is not falsified, but it
  must not be read as "the production selection is reproducible".
- **No op-pair gate exists yet.** `seams.toml` is the work list; the first pass has not been run. The
  first gate must **measure and record its own amplification** — that is what calibrates the boundary
  in §5.3 rather than asserting it.
- **Gap B is unaudited.** No gate declares its input's dynamic range.
- **Gap C has no instrument.** Stateful tests are scoped but not built.
- **The fp32 logits prerequisite** (§4) is not met — and its *letter* is already satisfied by a cast of
  bf16 values, so it must be re-checked as a **property**, not as a dtype.
- **The paired leg's budget is not derived.** 0.6128 is an *observation*; adopting it as a threshold
  would be the post-hoc declaration this project keeps getting burned by. The budget must come from a
  control that varies the GEMM class at fixed length, **declared first**.
- **F19 backfill** is not started; `--require-provenance` is red by construction (26 criteria).
- **One of the two constant figures is not traceable to an archived artifact.**
  `compress_inv_freq`'s `max|diff| = 0.000954` is printed only by `l0dc6b_stagec_probe.py` (at `.3g`)
  and the probe log is **not** in `Archive/by-date/2026-10-07/`; the APE figure `0.003851` **is**
  (`stagec_bisect_final.log`). Until the probe log is archived, the second constant's magnitude is
  asserted rather than evidenced.
- **Two defects in the seam register itself, found by review and being corrected in the data:**
  (i) `[summary].gated` was **over-counted** — S4 and S7 were listed as spanning their adjacency, but
  neither gate calls both endpoints (S4's gate calls only `_quant_indexer_key`; S7's own `reason` says
  the per-forward dequant has no seam gate) — so the confirmed-gate count is **lower** than first
  published; (ii) the `finding` text asserted a single precision direction across S11–S20 that the
  register's own entries refute (S13 and S15 are counterexamples, S11 is neither). **`PLAN.md` F22 and
  `notes/continue.md` §4 must be re-read from the corrected register**, not from the first summary —
  which is the §7.1 failure mode occurring inside the change set that documents it.
