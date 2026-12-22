# Quantization

**Kind: method.** Quantization formats and their hazards: what the device's fp8 actually is, the
conversion and the wrapper, the order-criticality, the e8m0 expert-scale bug, fp4, the materialised
traffic model, the vendor MXFP4 fused op, and promoting a custom kernel variant.

**This is the section most likely to cost you a week.** Format bugs here are silent, and one class
is unrecoverable.

**Evidence:** {doc}`evidence/11-quantization` carries the measurements and provenance this chapter
cites.

(sec-quantization-formats-and-their-hazards)=
## Quantization formats and their hazards

**This is the section most likely to cost you a week.** Format bugs here are silent, and one class is
**unrecoverable**. *({numref}`sec-what-the-device-s-fp8-actually-is-settled` — what the device's fp8 actually *is* — was carried as an UNKNOWN in the
first draft and is now **SETTLED** by measurement. Read it before anything else in this section: the
wrong format *name* gives the wrong poison set, inverted.)*

> **On sources.** A few claims in this section are **vendor-sourced** — the vendor's C++, the
> vendor's published documentation, and public format specifications. Those are cited inline to a
> file path or a URL a reader can fetch, so the vendor-sourced claims can be checked. **Everything
> else in this section is our own measurement**, and the text says which is which at each claim.
> **Nothing here depends on a source a reader cannot reach**: every claim is also stated in full
> inline.

(sec-what-the-device-s-fp8-actually-is-settled)=
### What the device's fp8 actually is — **SETTLED**

> **HPU's fp8 is `e4m3fn` CODES (bias 7) truncated at 240. It is NOT `e4m3fnuz`.**
>
> **`float8_e4m3fnuz` contributes exactly one useful number to this stack: the ceiling `240`.**

**MEASURED** — and note the provenance: this was settled by a **decode + encode sweep on one HPU**
(one 11-second device probe, disclosed below), because the question was **not answerable from the
archive alone**. Earlier drafts of this chapter carried it as an **UNKNOWN** rather than pick a side;
it is now closed with measurement.

| | device fp8 | checkpoint fp8 (OCP) |
|---|---|---|
| code assignment | **`e4m3fn`, bias 7** | `e4m3fn`, bias 7 |
| max finite | **240** (`0x77`) | **448** (`0x7E`) |
| `E=15` bin | **reserved**: `M==0` → ±inf, `M!=0` → NaN | finite 256…448, plus NaN at `0x7F`/`0xFF` |
| symmetric | yes | signed zero |
| accepted dtype on HPU | `float8_e4m3fn` **only** | — |

**The three decisive facts:**

1. **`torch.float8_e4m3fnuz` is not a supported dtype on HPU.** A fnuz-declared decode is rejected by
   the runtime (`Expected habana_helpers::is_supported_type(dtype) to be true, but got false`).
   **There is no fnuz code path on the device to appeal to** — the only fp8 dtype HPU accepts is
   `e4m3fn`.
2. **The device's own ENCODER emits bias-7 codes.** `cast_to_fp8_v2` writes 1.0 → `0x38`, 0.5 →
   `0x30`, 2.0 → `0x40`, 2⁻⁶ → `0x08`, 240 → `0x77` — all `e4m3fn` codes. (Bias-8 would give
   1.0 → `0x40`, 240 → `0x7F`.) **This is what kills any "storage is fnuz, decode is fn" rescue**:
   the device does not *write* fnuz codes either. Storage and decode agree — on `e4m3fn`.
3. **The consumer agrees.** `cast_from_fp8` matches the CPU `e4m3fn` table **242/256** (the same 14
   codes) and the `e4m3fnuz` table **1/256**, byte-for-byte over all 256 codes. Nothing in the stack
   reads our stored bytes with bias-8 semantics.
4. **The rule is ENGINE-INDEPENDENT — tested, not assumed.** See below.

#### The rule is a property of the *device*, not of an engine

**This was a legitimate worry and it needed measuring.** Facts 1–3 above came from **cast ops, which
run on the TPC** — while the op that actually consumes every fp8 weight in a decode step is
**`fp8_gemm_v2`, which runs on the MME**. A vendor is free to implement different decode behaviour per
engine, so "TPC decodes it this way" does not by itself license a statement about the MME.

It has now been tested in one process, on one code set, in one run:

> **`MME == TPC byte-for-byte over all 256 codes: True.`** Same 14-code mismatch set
> (`0x78–0x7E`, `0xF8–0xFE`). **MEASURED**

- **Calibration passed first**, so the readout is a pure decode: the 242 non-disputed codes are exact
  **through the MME** (242/242), the spot values check (`0x00`→0, `0x38`→1.0, `0x3C`→1.5, `0x40`→2.0,
  `0x76`→224, `0x77`→240), and a B-doubling control holds.
- **`e4m3fnuz` is excluded twice over, on the MME**: it reads `0x76` as **224** (fnuz would be 112) and
  `0x80` as **0** (fnuz would be NaN). The only representation-level difference from the TPC is the
  *sign of zero* at `0x00`/`0x80` (TPC `−0`, MME `0`) — numerically equal.
- **⇒ The format statement needs no engine qualifier.** "`e4m3fn` codes (bias 7), 240 ceiling, `E=15`
  reserved as an inf/NaN bin" holds for **TPC and MME alike**, and **the guard's byte set
  `0x78–0x7E` / `0xF8–0xFE` is confirmed for both engines.** This is the sentence a port needs.

> **Why this had to be measured rather than read off a dump — and the trap it hides.** The fp8 decode
> happens **inside the GEMM node**: a post-graph dump of the same run shows the
> `MME GEMM ['hfloat8','hfloat8'] → ['bf16']` node consuming fp8 operands **directly, with no
> intervening cast node** — i.e. **not a TPC pre-pass**. So **no engine-attribution pass can ever see
> this decode**; engine attribution would have reported *"MME, no fp8 cast"* and been **silently
> wrong**. *(A microarchitectural pre-stage inside the MME node cannot be excluded from a numeric
> readout — but the operational answer is the same either way: the rule seen through the GEMM is
> identical to the TPC's.)* **MEASURED**

**The structural relation — this is the useful part.** Over all 256 codes,
**`e4m3fnuz(c) == e4m3fn(c) / 2` for all 253 codes finite in both.** `e4m3fnuz` is exactly
*`e4m3fn` shifted down one exponent bin* (bias 7 → 8), with the top bin extended to 240 and the NaN
moved to `0x80`. So the two names describe the **same code assignment at two different scales**, and
the only thing the fnuz name buys you here is the number **240**. *(It is also worth recording that
the old "`e4m3fnuz`: max 240, no NaN/inf" description was not even true of the dtype it named:
torch's `float8_e4m3fnuz` has **no inf** but **does** have a NaN code, `0x80` — only 255 of its 256
codes are finite.)*

#### The exponent bias is SELECTABLE — our bias-7 semantics describe the **configured default**

**This is new content, not a correction: our measurement was right, and the *scope* of the claim was
too wide.** It also dissolves an apparent conflict with Intel's `neural_compressor`, which describes
Gaudi 2's fp8 as `float8_e4m3fnuz` (**bias 8**). **Both statements are true about different things.**

**The vendor C++ says the bias is a runtime-selected parameter.** The vendor's PyTorch bridge,
`backend/h2d_scales_cache.cpp:24-88` — public source, `HabanaAI/gaudi-pytorch-bridge` (our copy of
the tree is archived at `data/Archive-2026-10-12/reference-diff/bridge/`):

```cpp
 * Default exp_bias is 7 (only torch.float8_e4m3fn is supported).
 * Possible exp_bias for gaudi2 is [3, 7, 11, 15], so -1 is added as an inversion of 15.
static constexpr int default_bias = 7;
  if (is_gaudi2) { biases = {-1, 3, 7, 11, 15}; }
```

…and the comment says these are *"picked in runtime by fp8 ops supporting H2D scales"* — i.e. the bias
is carried **in the scale tensor**, per op.

**Corroborated three ways:**

- **Vendor documentation** —
  `https://docs.habana.ai/en/latest/PyTorch/Inference_on_PyTorch/Quantization/Inference_Using_FP8.html`
  (verified present in the 1.24.2 docs set): *"In Gaudi 2 there are **4 possible exponent-bias values
  (3, 7, 11, 15), where 7 is the default exponent bias**"*, against Gaudi 3's expanded range (0, 63).
- **Intel's open-source `neural_compressor`** —
  `neural_compressor/torch/algorithms/fp8_quant/_core/fp_utils.py:73-146`:
  `EXP_BIAS_SETS[(GAUDI2, torch.float8_e4m3fn)] = [3, 7, 11, 15]`.
- **The vendor docs describe our measured *default* byte-for-byte** — the vendor's
  model-troubleshooting material: *"S.1110.111 = 240.0"*, *"Encoding for INF (S.1111.000)"*,
  *"more encoding for NaN (S.1111.{001..111})"*. That is exactly the table in {numref}`sec-what-the-device-s-fp8-actually-is-settled`. *(⚠ We could
  not resolve a fetchable URL for that page in the current public docs set — recorded rather than
  papered over. The table it agrees with is measured on the device, so nothing here rests on it.)*

**⇒ The statement to carry:**

> **On Gaudi 2 the fp8 exponent bias is SELECTABLE — `{3, 7, 11, 15}`, default `7`, chosen at RUNTIME
> per op via the H2D scale tensor.** Everything in this section describes the **configured default**.

**The operative consequences:**

- **Scope the ×0.5 mitigation to "bias-7 configurations."** The poison set published below is the
  poison set **for the default bias**. A port that **selects a different bias has a different
  reserved bin**, and the ×0.5 compensation is not automatically the right one for it.
- **The exponent bias is part of the operand's contract, exactly like the dtype.** A model or kernel
  that selects a different bias will not match a bias-7 reference.
- **Nothing needs re-measuring.** The measurement was right; it was the *scope* of the claim that was
  too wide. **Do not read this as casting doubt on the decode/encode tables above** — they are the
  configured default, measured directly.

#### The operational rule — the part a port needs

- **Poison on any HPU decode: `0x78–0x7E` and `0xF8–0xFE` — 14 codes.** The whole `E=15` bin is
  reserved, with `M == 0` → ±inf and `M != 0` → NaN. Measured decode: `0x78` → `+inf`, `0x79–0x7E`
  → NaN, `0xF8` → `−inf`, `0xF9–0xFE` → NaN. **MEASURED — and this set is for the DEFAULT bias (7);
  a port that selects another bias has a different reserved bin (see the bias subsection above).**
- **NOT poison:**
  - **`0x7F` / `0xFF`** — NaN in `e4m3fn` *and* NaN on the device. They **agree**; they are **not**
    mismatches.
  - **`0x80`** — the device reads it as `±0.0`, exactly as `e4m3fn` does.
  - everything else: the two agree on every `|v| ≤ 240`.

> ### ⚠ CPU torch and the HPU DISAGREE about the `E=15` bin — and the HPU is the one that matters
>
> **This is measured, not inferred** (a device probe that casts the same bytes both ways):
>
> | byte | **CPU torch `float8_e4m3fn` reads** | **HPU reads** |
> |---|---|---|
> | `0x78` | **256** | **+inf** |
> | `0x7C` | **384** | **NaN** |
> | `0x7E` | **448** | **NaN** |
> | `0x7F` | NaN | NaN |
>
> **CPU `e4m3fn` treats the whole `E=15` bin as *finite* (up to 448) and reserves only `0x7F` for
> NaN. The HPU reserves the entire bin**, with `M == 0 → ±inf` and `M != 0 → NaN`. **MEASURED**
>
> **⇒ Any fp8 reasoning done from CPU byte behaviour is reasoning about the wrong decoder.** A port
> that validates its fp8 handling on CPU — or that reasons from `torch.finfo(torch.float8_e4m3fn)` —
> will compute the **wrong poison set**, and will be **confident** about it, because the wrong set is
> internally consistent and the CPU never objects. This is the plausible wrong route, and it is the
> reason the poison set is stated here from device measurements rather than from the format
> definition.
>
> **The largest *finite* code on the HPU is `0x77` = 240** — and that is also what the platform's own
> activation encoder (`cast_to_fp8_v2`) **saturates** to. So **240 is the right saturation target,
> not the format's nominal 448.** A saturation bound taken from the CPU dtype's `max` would be 448,
> i.e. ~1.9× too high, and would let the very bytes this section warns about into the operand.

- **The condition is "HPU DECODES the byte", not "the byte is stored".** The upload is **bit-exact**,
  so the bytes are **inert until something decodes them**; the poison is created **at the decode**.
- **The checkpoint legitimately contains those bytes** — anything quantised at `amax/448` fills the
  bin. So *"no poison byte exists"* can never hold for the **input**; it can only hold for **what we
  hand the device**.

> **⚠ WARNING — a naming trap that inverts the guard.** The existing code comment describes the ×0.5
> as fitting the weights *"inside `e4m3fnuz`'s 240"*, i.e. as an `e4m3fn → e4m3fnuz` **format
> conversion**. **It is not a format conversion.** It is **range-fitting the checkpoint's top bin into
> the device's representable range.**
>
> This is not pedantry, because the wrong belief gives the **opposite** poison set: a reader who thinks
> the device is `e4m3fnuz` will treat `0x78–0x7E` as ordinary values (128…224 under bias 8) and guard
> against `0x80` (the bias-8 NaN) — **exactly inverted** for the real hazard. **Recorded so a port does
> not make it.**

> **One honest caveat, carried rather than buried.** The source did **not** inspect Habana's vendor
> documentation. **If the vendor docs call Gaudi 2's fp8 "`e4m3fnuz`", then the documentation and the
> silicon disagree about the code assignment — and a port must code against the silicon**, which is
> what the measurements above describe. Worth a one-line check in the vendor docs before quoting a
> format *name*.

**Provenance — which is which.**
- The **`e4m3fn`-declared decode table** ({numref}`sec-what-the-device-s-fp8-actually-is-settled`'s measured decode values, and the 14-code set) is
  **archive-sourced** — it was measured earlier and archived.
- The **`e4m3fnuz`-specific facts** (facts 1 and 2, and the encoder codes) came from **one new minimal
  device probe** (~11 s, one process, no vLLM), run because the question was **not answerable from the
  archive**.
- The **engine-independence comparison** (fact 4) came from a **second new device probe** (~11 s, one
  process, no vLLM), with its own calibration gates and a post-graph dump of the same run.
- The **e8m0 scale histogram** ({numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free`) was **CPU-only** over the checkpoint — no device.

The **three new measurements** are disclosed rather than presented as archive-sourced. The
**vendor-sourced claims** (the selectable exponent bias and the e8m0 byte-255 definition) are cited
inline to the vendor's own source, the vendor's documentation, and a public format specification —
**not** from our own measurements; the chapter says which is which at each claim.
Device hygiene for both device probes: one HPU, no vLLM, `GC_KERNEL_PATH` untouched, all four AIPs at
the 768 MiB / 0 % idle baseline before and after.

(sec-the-conversion-and-the-wrapper-that-implements-it)=
### The conversion, and the wrapper that implements it

The standard conversion that makes checkpoint fp8 valid on Gaudi 2 multiplies **fp8 weights by 0.5**
and **fp32 scales by 2.0**. The real (dequantized) value is preserved while the fp8 bit pattern is
**range-fitted into the device's representable range** — i.e. the checkpoint's top bin (`0x78–0x7E` /
`0xF8–0xFE`, {numref}`sec-what-the-device-s-fp8-actually-is-settled`) is moved out of the device's reserved `E=15` bin. **It is NOT an
`e4m3fn → e4m3fnuz` format conversion** — see the warning in {numref}`sec-what-the-device-s-fp8-actually-is-settled`. **This is a compensation for the
DEFAULT exponent bias (7); a port that selects another bias needs its own analysis ({numref}`sec-what-the-device-s-fp8-actually-is-settled`).**
**MEASURED**

See [`examples/03-porting/fp8_scale_adjustment.py`](examples/03-porting/fp8_scale_adjustment.py) for
the annotated wrapper logic.

(sec-the-order-criticality-read-this-twice)=
### The order-criticality — READ THIS TWICE

**The halving is safe by LAYOUT, not by design.** It works **only** because it happens on a
**host/checkpoint tensor**, before the value ever meets the device decoder.

> **On an HPU tensor, the same expression is a NO-OP that PRESERVES THE POISON.** Measured: the
> HPU-side variant of the `× 0.5` line leaves **16 inf/NaN bytes** in the stored weights.
>
> **And the poison is UNRECOVERABLE.** Three independent reasons:
> 1. `inf * 0.5 == inf` and `nan * 0.5 == nan`;
> 2. the post-decode map is **many-to-one** with nothing downstream inverting it — `0x79–0x7E`
>    (288…448) all decode to NaN, so the re-encode cannot tell them apart;
> 3. **`0x78` is a fixed point** of the poison — `0x78 → inf → ×0.5 → inf → 0x78` — so iterating the
>    scale does not help.
>
> The re-encode is not even needed: `f_dev.float() * 0.5` left in fp32 is **already** inf/NaN, so a
> dequant built as `decode × scale` is poisoned **whatever the output dtype**. **MEASURED**

**⇒ The guard must be STRUCTURAL: assert that the `× 0.5` is applied to a *host/checkpoint* tensor.**
That is the property that actually prevents the hazard. **A code-value scan is NOT a substitute** — it
is (a) **data-dependent** (a tensor whose `amax` < 256 passes even on the broken path, so its verdict
moves with the data while the structural property does not), (b) **ambiguous** (`0x7F` is a legitimate
`e4m3fn` NaN and `0x78` a legitimate checkpoint code, so it cannot distinguish a genuine NaN from a
collapse), and (c) **detect-only and too late**. Keep it as a cheap **backstop** if you like — but the
checkpoint **legitimately contains** the poison bytes, so a scan can never be the thing that *prevents*
the hazard ({numref}`sec-what-the-device-s-fp8-actually-is-settled`). **MEASURED / INFERRED**

(sec-the-e8m0-expert-scale-raw-uint8-bug-and-its-fix)=
### The e8m0 expert-scale raw-uint8 bug — and its fix

**A concrete instance of the class above, found the hard way.** **MEASURED**

- Some MoE checkpoints store the **e8m0 expert scales as raw `uint8` bytes** (to preserve them for a
  vendor-specific path), rather than as a real float.
- Those bytes then hit the conversion's `else` branch — the `* 2.0` meant for fp32 scales — and are
  **corrupted** (byte 115 → 230).
- **Fix: before the conversion, if `loaded_weight.dtype == torch.uint8`, decode `2 ** (byte - 127)`
  into a real scale.** Then the `× 2.0` applies correctly.
- **⚠ The naive decode just given is itself wrong at one byte, and this is the site where it lives.**
  `2 ** (byte − 127)` returns a finite value at `b = 255`, where the format says **NaN**. That is the
  defect in {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free` — and this load path is one of the **two live** sites it was fixed at. **A port
  should route this decode through a helper that RAISES on 255** rather than paste the one-liner.
- **Do NOT** re-add CPU dequant/requant hacks, and **do NOT** force the MoE onto a different
  execution path. The native path works once the expert scale bytes are decoded. **MEASURED**

**The generalisation for a port: a weight-loading wrapper must be *dtype-aware*, and "scale" tensors
in a checkpoint can arrive as raw exponent bytes.** Inspect every scale tensor's dtype at load and
handle the byte case explicitly. **INFERRED**

(sec-fp4-fold-the-scale-and-the-layout-becomes-free)=
### fp4 — fold the scale, and the layout becomes free

For MXFP4 expert weights:

- **The per-32-group e8m0 scale is an exact power of two**, so it can be **folded into the fp8
  exponent** inside the dequant kernel (it adds `k` to the exponent field). The emitted fp8 operand is
  then **scale-free**, which is exactly what `fp8_gemm_v2` requires ({numref}`sec-the-operand-contract-this-is-what-a-fused-producer-must-sati`). **MEASURED**
- **Folding it is not optional if you want to use `fp8_gemm_v2`** — the op has no 2-D block-scale
  input.
- **The output layout is modellable, and it is a chunk interleave**: the kernel emits `o0` = the
  **even** 64-byte chunks of the dequantized row and `o1` = the **odd** chunks; the `cat` places them
  at columns `[0, C)` and `[C, 2C)`. Equivalently, `cat([o0, o1], -1)` is a flat element interleave
  re-chunked by `[even, odd]`. **MEASURED** (derived from the device, verified at six shapes)
- **And here is the INVERSE, because a port writing an oracle needs it and it is the part that is
  easy to get wrong.** With `interleave` the flat element order:

  ```
  o0  == interleave.view(R, -1, 64)[:, 0::2, :]     # forward: o0 = the EVEN 64-byte chunks
  perm = [0, 4, 1, 5, 2, 6, 3, 7]                   # inverse (nW = 8): interleave from cat([o0, o1])
  #      [0, 2, 4, 6, 1, 3, 5, 7]  is WRONG
  ```

  **The kernel's own comment was right all along**; it was **our inverse permutation that was
  mis-derived** — and the diagnosis built on top of it (*"the oracle's model of the TPC vector-load
  layout over an `[R, C]` tensor is wrong"*) was itself the **mis-diagnosis**. With the correct
  permutation a layout-aware oracle matches **exactly** (0 of 1,024 bytes differ). **MEASURED**
  *(`Archive/by-date/2026-10-11/fp4_clamp/analysis/perm_probe.py`; also `T7` of the replacement
  `Archive/by-date/2026-10-12/fp4-op-contract/test_fp4.py`.)*

  **⇒ This is the manual's own reading lesson in miniature: a wrong inverse made a *correct*
  implementation look wrong, and the wrong conclusion is the one that got written down. When a layout
  disagrees with your oracle, check your inverse before you indict the kernel.**
- **`fp4_dequant_fwd_gaudi2` is bit-exact against its own contract oracle** on the full domain (all
  256 byte values × all 256 `k` values, 8 388 608 bytes) and at six production shapes, including the
  consumer operand. **MEASURED**
  > **⚠ The oracle is a transcription of the kernel, so this says less than it looks.** `test_fp4.py`'s
  > `fold()` contains the kernel's subnormal arithmetic **verbatim**
  > (`((1 << max(t+2,0)) & m) + …`), so it cannot disagree with the kernel on any `t <= 0` cell —
  > `T1` and `T5` therefore pass *by construction* on the whole lower end. Against the
  > **correctly-rounded** `e4m3fn(fp4_value · 2^k)` the kernel differs in **1,764 of 4,096 cells**:
  > the entire `t <= -3` subnormal **floor** and the `k >= 119` wrap. The kernel is bit-exact only for
  > `k >= -8` — see the next subsection and
  > `Archive/by-date/2026-10-12/fp4-op-contract/REPORT.md`.

#### The exponent fold was UNCLAMPED — **FIXED**, APPLIED to the tree, and reviewed

> **Status: FIXED, APPLIED to the shipping tree, and independently REVIEWED.** The fix is
> **a load-time assertion as the primary defence (zero runtime cost)** plus **a magnitude saturation
> to `0x77` as belt-and-braces**, and both are now in the tracked kernel. The review found **three
> real problems in the fix** — one of them a behaviour change the fix's own tests did not cover — and
> **all three are addressed**. The findings are kept in the status block at the end of this
> subsection, because they are the most transferable part of the story.

The kernel folds the scale by **adding `k` to the exponent field** and does **not** clamp the upper
end. Two ways that could bite: the folded exponent `t = exp + k` reaching **15** (the reserved bin,
{numref}`sec-what-the-device-s-fp8-actually-is-settled`) would emit a **poison byte**, and `t ≥ 16` would overflow the 4-bit exponent field into the
sign bit. **We checked whether it can actually happen, and it cannot — on this checkpoint.**

**Exhaustive scan of every e8m0 scale byte in the checkpoint** (not a sample). **MEASURED, CPU-only**

| group | tensors | bytes | byte range | implied `k` | bytes ≥ 133 (`k ≥ 6`) | byte 255 |
|---|---:|---:|---|---|---:|---:|
| **routed experts** | 33,792 | **8,858,370,048** | **[118, 127]** | **[−9, 0]** | **0** | **0** |
| non-expert scales (shared experts etc.) | 375 | 367,616 | [114, 121] | [−13, −6] | **0** | **0** |

- **`k ≥ 6` (needed for the folded exponent to reach the reserved bin): does not occur.** Not one byte
  in 8.86 GB of routed-expert scales, nor in the other 375 scale tensors.
- **`k ≥ 7` (exponent field overflows into the sign bit): does not occur.**
- **byte 255** — where a hand decode `2 ** (b − 127)` disagrees with torch's `float8_e8m0fnu`
  (inf vs NaN) — **does not occur**.

> **⇒ State it as a LATENT DEFECT, not an active bug.** And record *why it survived*: the distribution
> is extraordinarily tight — `k = −6` is 60.1 %, `k = −7` is 39.8 %, everything else 0.1 %; only **10
> distinct byte values exist in the whole 8.86 GB**. `k > 0` never occurs. An unbounded fold never had
> a chance to bite. **That is exactly the shape of defect that breaks on a different checkpoint** — one
> with `amax ≥ ~768` in any block.
>
> **Recommendation (now adopted): add the `t ≥ 15` upper clamp anyway.** It is cheap, and the failure
> mode is **silent** (a poison byte in the operand, {numref}`sec-what-the-device-s-fp8-actually-is-settled`). Defensive work, not a bug fix.

**And the `t ≥ 16` failure mode is worse than "a poison byte": it is a silent WRONG NUMBER.**
Measured on the consumer: `t = 16, mant = 0` emits `0x80`, which the HPU decodes as **`−0.0` — i.e.
zero**; `t = 17` emits `0x84` → **`−0.0078`**, a small *negative* value where the true magnitude is
≥ 256. That is a **silently sign-corrupted number**, not a NaN — and a silent zero is much harder to
notice than an inf or a NaN, which is exactly why this needed a gate rather than an inspection.

**The fix, and its measured cost.** Two variants were built and timed at the production tile
(`[4096, 2048]`, 40 launches = 960 device events per arm), **three times each**:

| arm | instr/iteration | `dur` median | per-event span (3 runs) | Δ span | ms/step @ 387 launches |
|---|---|---:|---|---:|---:|
| **unfixed** (the pre-fix kernel) | 68 | 61.281 µs | 62.186 / 62.173 / 62.173 µs | — | 24.06 |
| exponent clamp (`t ≤ 14`) | 70 | 63.920 µs | 64.594 / 64.603 / 64.603 µs | **+2.41 / +2.43 / +2.43 µs (+3.9 %)** | 25.01 (+0.95) |
| **magnitude saturation → `0x77`** (applied) | 72 | 67.760 µs | 68.636 / 68.543 / 68.543 µs | **+6.45 / +6.37 / +6.37 µs (+10.3 %)** | 26.53 (+2.47) |

**The three runs agree to ±0.1 µs, and the delta is visible in `dur` AND in the launch span** — so it
is not a one-run artefact. The same deltas hold at `8192×1024` and `12288×2048`: relative deltas
3.93 / 4.03 / 4.51 % and 10.27 / 10.41 / 10.90 % — a spread of **~0.6 pp**, *not* the "0.1 %" an
earlier draft claimed (only the absolute span between the two *small* shapes holds to 0.1 %).

> **The cost is NOT predicted by the instruction-count slope, and that is the engineering lesson.**
> The project's measured slope of ~0.81 µs per instruction/iteration predicts **+1.6 µs** for the
> clamp and **+3.2 µs** for the saturation; the measurements are **+2.4** and **+6.4 µs**. The added
> instructions sit on the decode's **dependency chain** (`t → over → mag → or → store`), not in
> parallel issue slots, so each costs ~1.2–1.6 µs rather than 0.81. **A safety fix for a *latent*
> defect that sums to 2.5 ms/step of device time deserves an explicit decision, not a reflex "add the
> clamp".** **MEASURED**
>
> **Honest caveat on that explanation** (from the review): reproducibility *supports* the
> dependency-chain story but does not test it — the marginal cost is superlinear (2 instructions →
> +2.4 µs, 4 → +6.4 µs), which the chain story explains but which register pressure or a VLIW
> bundling change would explain equally. **A fourth control arm with 2–4 *independent* dummy
> instructions would separate "on the chain" from "any instruction".**

**How much of that reaches the wall — and the honest bound on it.** An added `D ≈ 6.4 µs` per launch
is only exposed if the device has a gap to absorb it. Measured from the existing decode trace
(1,548 launches; `Archive/by-date/2026-10-11/fp4_clamp/analysis/exposure.py`; **no engine run**): the fp4 launches are a **packed critical
chain** — **union/sum = 0.965** (90.501 of 93.735 ms), the **median gap to the next launch is
−2.14 µs**, and **1,376 of 1,547** gaps are **≤ 0**. So **88.9 %** of `D` is exposed on the *device*
timeline: **2.20 ms/step** (against a summed-op bound of 2.47 ms/step).

> **The WALL cost is an ESTIMATE, not a measurement** — pinning it down needs an engine run. If the
> dequant's device busy is 22.6 ms/step and its contribution to `merged` is 12.086 ms/step, then ~53 %
> of it is inside the critical region, giving **~1.2 ms/step ≈ 1.4 % of an 88 ms step.** Treat the
> **2.20 ms/step device bound as measured** and the **~1.2 ms/step wall figure as an estimate**.
> **The decision that follows is explicit, not a reflex:** the clamp costs ~2.2 ms/step of device
> time to guard a condition that **cannot fire on this checkpoint** (64× margin — see the correction
> below), while the load-time
> assertion alone costs **0 ms/step**. Both are in place; reverting the clamp is one patch reversal
> plus a rebuild. **MEASURED / ESTIMATED**

**Why the assertion is primary.** The overflow needs `k ≥ 6`, i.e. a scale byte ≥ 133. A **load-time
assertion** makes the defect **unreachable at zero runtime cost** — so the saturation is a
**deliberate correctness-over-speed choice**, not the thing that buys the safety. **The assertion is
written on the scale VALUE, which is the form the loader actually has in hand:**
`max(scale) ≤ 2⁵ = 32.0` ⟺ exponent byte `≤ 132` ⟺ `k ≤ 5` ⟺ `t ≤ 14`. On this checkpoint the global
max over the scales the fp4 kernel is actually **fed** is **0.5 = 2⁻¹** (byte 126,
`layers.35.ffn.experts.12.w2.scale`), i.e. a **64× margin** — and the guard was verified to **fail**
when it should (`2⁵` passes, `2⁶` raises). Keep both if you want safety by construction *and* safety in
fact.

> **Correction (2026-10-12) — this margin was wrong by 4×, and it contradicted this section's own
> table.** An earlier revision said *"max scale = 0.125 = 2⁻³ ⇒ 256× margin"*, measured over **3,840**
> scale tensors — that is **5 of the 44 MoE layers** — and stated as a whole-checkpoint property. An
> exhaustive scan of all **33,792** kernel-fed tensors (`layers.*.ffn.experts.*.w{1,2,3}.scale`,
> 8,857,043,456 elements) gives **max byte 126 → 0.5 = 2⁻¹ ⇒ 64×**. The table two paragraphs above
> already said the byte range is `[118, 127]`, i.e. it *contains* a byte whose scale is `2⁰ = 1.0`
> (⇒ 32×) — that one lives under the **uninstantiated** `mtp.` head, which is why the two figures
> differ. **The assertion itself is correct and passes; only the stated margin was wrong. MEASURED**
> *(`Archive/by-date/2026-10-12/fp4-op-contract/` — `scale_hist.py`, `scale_extremes.py`, REPORT {numref}`sec-the-failure-measured`.)*
> Note it is also a **per-layer** quantity at runtime (`_v4_load_routed_experts` runs once per MoE
> layer), so a single checkpoint-wide number is the wrong *shape* for it as well.

> **Status block — what "FIXED" does and does not mean here.**
> - **APPLIED to the shipping tree, deliberately.** Both protected artifacts are **superseded by
>   design and recorded**: kernel source `9a16d2f7… → b60ff0b5…`, `.so` `0fffb589… → e8622c21…`. The
>   pre-fix source is preserved **byte-identically** in the archive *and* as the `base` arm, so **RED
>   stays reproducible after the apply**; the applied diff is `applied.patch`. **⇒ Do not check a
>   future tree against the old md5s** — they describe a state that no longer exists, and an md5
>   guard-rail that is not updated becomes a false negative.
> - **The shipped binary is the verified binary.** A cross-library byte comparison of the **shipped
>   `.so`** against the verified saturation arm is **IDENTICAL at all six shapes** (`2×256`,
>   `12288×2048`, `24576×1024`, `4096×4096`, `4096×2048`, `8192×1024`; 0 differing bytes of
>   25,165,824 per output at the large shapes). Post-apply: `shipped` **PASS**, saturation arm
>   **PASS**, unfixed arm **FAIL** (544 failing `(byte, k)` pairs, first `(6, 6)`: expected `0x77`,
>   got `0x78`).
> - **The load-time assertion is `max(scale) <= 32.0`** (threshold derivation above), and its margin
>   is measured: on the real checkpoint the global max is **0.5 = 2⁻¹** ⇒ **64× margin** (corrected
>   2026-10-12; an earlier revision said 0.125 ⇒ 256×, from a 5-of-44-layer subset). It **can
>   fail** (verified: `2⁵` passes, `2⁶` raises), costs **zero runtime**, and converts a silent
>   corruption into a loud load-time failure. **Limitation, accepted:** it lives at **one caller**, so
>   a future quantiser or a different checkpoint path bypasses it — which is exactly why the kernel
>   clamp is there as belt-and-braces rather than instead of it.
> - **Independently reviewed — the review found three real problems in the fix, all since addressed.**
>   1. **A behaviour change the fix's own tests did not cover.** The saturation as first written
>      (`mag = over ? 0x77 : mag`, applied *after* the magnitude is zeroed for `idx == 0`) turned an
>      **exact zero into ±240** for a zero nibble at `k ≥ 15` — a value the *unfixed* kernel got
>      right, and **no test covered it** (the identity test stops at `k = 5`; the zero-nibble tests
>      use `k ≤ 8`). Fixed by gating the flag on the nonzero predicate
>      (`over = sel_geq(t_raw, 15, nz, 0)`). **⇒ A fix that replaces a whole expression can change an
>      input class nobody tested — and "it changes nothing that was already correct" is a claim that
>      needs a test per input class, not one boundary probe.**
>   2. **The guard is INERT at the top of the range.** `t_raw = exp + k` is an **8-bit** add, so for
>      `k ≥ 119` (scale byte ≥ 246) it wraps negative, the flag never fires, and **all** arms emit the
>      subnormal floor. Not a regression — but it **falsifies any absolute "`E=15` is now
>      unreachable"**: that holds for `t_raw ∈ [15, 127]` only, and `k` legitimately reaches 127 for
>      the largest e8m0 scale (byte 254). **The load-time assertion closes this hole; the kernel clamp
>      alone does not.** *(This is why the two defences are not redundant.)*
>   3. **The headline defect was not gated.** The test credited with catching the sign-clobber defect
>      **passed on the unfixed kernel**, because its oracle is **arm-dependent** — `want` encodes the
>      arm's own rule, so `got == want` is a self-consistency check, not a test. Only the reserved-bin
>      defect was genuinely RED. Fixed by asserting the **contract** directly (`sign == 0 ⟹ bit 7
>      clear`; `t ≥ 15 ⟹ byte ∈ {0x77, 0xF7}`).
>   **Also found and fixed:** the replacement `test_fp4.py` had **not been installed** in the shipping
>   directory — the old, broken test was still in place, so the shipped kernel was
>   **fixed-but-unvalidated** until that was corrected.
> - **The correctness check that matters:** on a 12,288 × 2,048 tensor with `k ∈ [−9, 0]` (the
>   checkpoint's range) and with `k ∈ [−8, 5]` (the clamp's own boundary), **all three arms are
>   byte-identical** — 0 differing bytes in 25,165,824 per output. **The clamp fires only at
>   `t ≥ 15`; below that the emitted byte is bit-identical to the unfixed kernel.**

**The lower bound: `k < −8` DOES occur — and it is benign, not a poison.** The kernel's own comment
only reasons about the lower bound ("exact for `k ≥ −8`"). It is exceeded: **1,070 routed-expert
bytes**, and **365,620 shared-expert bytes** down to `k = −13`. What happens there is **not
corruption**: the subnormal branch's `sh2 = max(t + 2, 0)` makes the emitted code **saturate to the
e4m3fn subnormal floor `2⁻⁹`** (byte `0x01`), the smallest value the format can represent — an
**overestimate** of weights whose true scaled value is below the floor, not a poison code.
Magnitude-tiny. **Confirmed on device at `k = −9, −10, −13, −20`** — monotone, the emitted byte is
`0x01`/`0x02`, **never `0` and never an `E=15` code**. **Deliberately NOT changed:** it is a
**modelling choice, not a defect**, and changing it would alter currently-correct outputs, so the
error is left in the safe direction and bounded. Recorded so nobody re-derives it. **MEASURED**

> ### ⚠ The lesson worth keeping: **a green test is not evidence about the thing you think it tests**
>
> Both defects in this subsection — **the fold above and the e8m0 decode below** — were **live in
> shipped code behind a passing test.** The story has **two halves**, and both belong in a manual,
> because together they are the most concrete instance we have of the rule that **an instrument which
> cannot fail is not evidence**.
>
> **First half — the old test could not validate anything.** The shipping `test_fp4.py`:
> - called `fp4_dequant(b)` with **one** argument against the **two**-argument schema;
> - its reference implementation **ignored the scale term (`kexp`) entirely** — so it never tested
>   scale folding at all;
> - used the **wrong exponent bias** (8 where the kernel encodes 7), i.e. off by one exponent field
>   even at `k = 0`; and
> - compared the outputs against the low/high nibbles **in input order**, when the kernel emits the
>   `[o0 ‖ o1]` chunk interleave — so every byte would mismatch.
>
> **It passed while the kernel emitted poison.** "Stale" understates it: it could not have caught
> anything.
>
> **Second half — the replacement gate was itself decoration on its first attempt.** Its byte-255
> check used `torch.isfinite`, and **`inf` is not finite** — so it **passed on the defect it existed
> to catch.** It was caught only by running the gate in **break mode** against the unfixed code, which
> is the entire reason to build a break mode.
>
> **The replacement, measured — and this is the shape a real gate has:**
>
> | arm | result |
> |---|---|
> | **unfixed** kernel (the `base` arm — byte-identical to the pre-fix source) | **FAIL, exit 1** — 5 failing checks, incl. **1,396,623 poisoned bytes** on a tensor whose `k` drives `t` to 17 |
> | fixed arm A (exponent clamp) | **PASS, exit 0** |
> | fixed arm B (magnitude saturation) | **PASS, exit 0** |
>
> **All three arms share one library**, so **RED and GREEN come from the same binary** and the only
> difference is which kernel the op resolves to. That is what makes the RED result evidence rather
> than a claim.
>
> **⇒ What to carry into a port.** For any gate you write on a format, a layout or a decode:
> **(a)** run it against the *unfixed* code and require it to fail — if it cannot fail, it is not a
> gate; **(b)** compare against a reference that consumes **all** the inputs (the scale term here was
> silently dropped for months); **(c)** check the *layout* assumption explicitly, because a wrong
> layout assumption makes every byte mismatch and hides a real pass; and **(d)** prefer a
> **structural** check (the pattern must not exist outside the helper) over a value check, because a
> value check moves with the data. **MEASURED**
>
> **And a third instance, from the review of the fix itself.** The gate's *headline* check — the one
> credited with catching the sign clobber — **passed on the unfixed kernel**, because its oracle was
> **arm-dependent**: `want` was produced by the code under test, so `got == want` was a
> self-consistency check. **A gate whose expected value is produced by the thing being tested is not a
> gate** — the same failure as the two halves above, one level up, and it survived until the check was
> made to assert the **contract** directly (`sign == 0 ⟹ bit 7 clear`).

#### The OTHER end of the fold — the subnormal FLOOR, and it is not guarded

> **Status: REAL GAP, NOT FIXED in the shipped kernel, and LIVE on this checkpoint.** Found
> 2026-10-12 while chasing a side finding in the vendor-conformance probe. Instruments + report:
> `Archive/by-date/2026-10-12/fp4-op-contract/`. **No code was changed** — this section is the
> specification of the fix, not the fix.
>
> **Update 2026-10-13 — the kernel half of the fix now exists in a variant, and it is measured.** A
> promoted fp4 LUT library carries a variant whose 240-cell table changes exactly the **2** `k = −9`
> tie cells this section names (codes `0x1`/`0x9`), i.e. it emits ±0 where the shipped decode emits
> ±2⁻⁹ — the *intended* floor fix, and the variant this checkpoint's scale bounds select. Its
> divergence from the shipped op is therefore **bounded and confined**: **954 of 65,536** block
> outputs, `max|d| = 2.441e−04` against `max|A| = 1.572e−01`, and **1084 of 218,103,808** weight bytes
> (= the 1084 engaging tie weights). **The load-time guard this section also specifies is a separate
> change and is not what that is** — do not read the two as one. **At whole-model TP=4 the same
> correction is bit-exact against the shipped path** — 0 of 3072 logprob cells, `max|d| = 0` — because
> the `2⁻⁹ → 0` change is **below the model's bf16 output resolution**, even though the tie cells are
> demonstrably reached; the 954-of-65,536 block divergence above is the same correction seen through
> **synthetic activations and forced routing**. Full statement, including why the two relative-error
> columns must be quoted together: **{numref}`sec-promoting-a-custom-kernel-variant-the-library-is-the-interfa`**.

The upper clamp above guards `t = exp + k` **above**. The same expression is unguarded **below**, and
the subnormal branch is where it shows:

```c
VECTOR sh2 = v_i8_max_b(v_i8_add_b(t, BCAST(2)), BCAST(0));      // clamp EACH term to >= 1
VECTOR sh1 = v_i8_max_b(v_i8_add_b(t, BCAST(1)), BCAST(0));
VECTOR sub = v_i8_add_b(v_i8_shl_b(BCAST(1), sh2),
                        mant ? v_i8_shl_b(BCAST(1), sh1) : 0);
```

**The bug is that the two terms are clamped separately where their SUM should be rounded.** For
`t <= -3` the true value is less than one unit of `2⁻⁹`, so the correctly-rounded answer is `0` — but
`2^max(t+2,0)` cannot go below 1, and the `mant` term cannot either, so the sum floors at 1 (or 2).

**What it is, and what it is not — measured on all 4,096 `(code, k)` cells, one op call.** The kernel's
byte is compared against the correctly-rounded (RNE, 240-ceiling) `e4m3fn(fp4_value · 2^k)`:

| region | condition | cells | differ | worst \|err\| |
|---|---|---:|---:|---:|
| `zero` / `normal` (`t∈[1,14]`) / `sub_ok` (`t∈[−2,0]`) / `sat` | — | 512 / 196 / 42 / 1582 | **0 / 0 / 0 / 0** | 0 |
| **floor** | **`t <= -3`** | **1656** | **1656** | **`2⁻⁸` = 0.00390625** |
| **wrap** | `t` unwrapped `> 127` | **108** | **108** | 1.02e39 |

* The fold is **bit-exact everywhere except those two regions** — so the lower end has **no third
  failure mode**: **0 poison bytes and 0 sign flips in all 4,096 cells** (the int8 add cannot wrap at
  the bottom, `exp + k >= 6 - 128`). It is a **bounded magnitude overshoot**: magnitudes are only ever
  `±2⁻⁹` (mantissa-0 codes 1,2,4,6,9,10,12,14) or `±2⁻⁸` (mantissa-1 codes 3,5,7,11,13,15).
* **Absolute error bounded, relative error unbounded.** `|kernel - true| <= 2⁻⁸` always; the ratio
  reaches 1.3e36 at `k = -128`. **8 of the 1656 cells are exact ties** (true value exactly `2⁻¹⁰`,
  half a unit of `2⁻⁹`) and 1648 are unambiguous.
* **Strictly per-cell.** One group at `k = -128` with 255 benign groups leaves **0 of 4080** benign
  cells changed. Unlike the vendor MXFP4 fused op ({numref}`sec-the-cost-currency-is-the-bundle-not-the-instruction` of the conformance probe), one bad scale
  **cannot** poison a whole tensor here: `0 × inf` needs a non-finite operand and the floor emits a
  finite byte. **Silent**, though — the output is a plausible number, and the shipped gate passes.
* **The device disagrees with the kernel too.** `cast_to_fp8_v2` on the HPU maps `2⁻¹⁰ → 0x00`,
  `1.5·2⁻¹⁰ → 0x02`, `3.5·2⁻⁹ → 0x04` (all RNE), `248`/`256` → `0x77` (the 240 ceiling) and
  `−2⁻¹⁰ → 0x80`. So the kernel's tie-break is a deviation from the hardware's own cast, not just from
  the spec's `T.Cast(FP8, .)`.

**Exactness boundary: `k >= -8`** (exponent byte `>= 119`, scale `>= 2⁻⁸`) — the kernel header states
this correctly, and it is confirmed by measurement (0 mismatches in every `t >= -2` cell). What the
header gets wrong is the attribution: *"exact for the checkpoint's scale range"* — **this checkpoint
reaches `k = -9`** (byte 118, 1,070 groups). **As fixed, the correction landed at seven sites, not
five.** This section named the five *copies* — the four sibling kernel arms (`fp4_dequant_arith`,
`fp4_dequant_lut`, `fp4_dequant_clamp`, `kchain`) and the spec-arm gate's `engine_weight_replica`
docstring (`src/gates/step12_routed_spec_arm_gate.py`). Two more were fixed as well: the **shipped
kernel header** itself, and a **seventh** the reviewer had not listed — `deepseek_v4.py`'s own
`_dequant_v4_fp4` docstring, found by grepping the phrase once the first six were fixed.
(`Archive/by-date/2026-10-12/fp4-op-contract/REPORT.md` {numref}`sec-what-this-chapter-leaves-unknown-2`.)

**Reachability, measured.** The scales the fp4 kernel is actually fed are
`layers.*.ffn.experts.*.w{1,2,3}.scale`: 33,792 tensors, **byte [118, 126] → k ∈ [−9, −1]** (the
`mtp.` head reaches [119,127] but `DeepSeekV4MTP = None`; the non-expert set reaches [114,121] →
`k ∈ [−13,−6]` but never enters this kernel). Byte 118 occurs in 51 tensors / 1,070 groups, and a
byte-level scan of the packed weights finds **1,399 weights** carrying nibble code 1 or 9 — the only
two codes that engage the floor at `k = -9`. Confirmed on the device on real weights (layer 35 `w1`:
experts 101/104/200/231 → 9/0/41/211 = **261**, exactly the scan's layer-35 total). **The margin is
ZERO**: the checkpoint's minimum byte is 118, which is precisely the byte at which the floor stops
being a tie and becomes an unambiguous over-shoot one step deeper (`<= 117`).

**The fix — and what it does NOT do.** A load-time **guard** (a `raise`, like the top one — *not* an
assertion that silently passes) at **`min scale >= 2⁻⁹`**, i.e. exponent byte `>= 118`, `k >= -9`,
costs **0 ms/step**. **It must NOT mirror the top-end assertion:** the *exactness* bound is `2⁻⁸`
(byte `>= 119`) and **that threshold would refuse to load this checkpoint** (its minimum byte is
exactly 118). The right threshold is the *tie* threshold, `2⁻⁹` — the line at which the kernel is
"never worse than a tie". **It has ZERO margin on this checkpoint.**

> **⚠ Correction (2026-10-12, same day, after review).** An earlier revision of this paragraph said
> `2⁻¹⁰` / "byte `>= 118`" — those two are **not the same threshold** (`2⁻¹⁰` is byte **117**) — and
> then claimed the guard makes the condition "unreachable at zero runtime cost". **Both were wrong.**
> `2⁻¹⁰` permits byte 117, whose 6 engaged cells are *unambiguous* over-shoots (up to 3× relative),
> not ties; and **no guard can fix the 1,399 live weights**, because a guard only *refuses* inputs —
> it cannot change how a permitted input is computed. The live case **is** byte 118, which the guard
> must permit to load this model at all. Measured per-`k` profile of the floor (device bytes, RNE
> reference), which is what makes the threshold choice decidable:
>
> | `k` | byte | cells deviating | max \|error\| | max relative | class |
> |---:|---:|---:|---:|---:|---|
> | **−9** | **118** | **2** | **2⁻¹⁰** | **1 (i.e. 2×)** | **exact ties** |
> | −10 | 117 | 6 | 2.4e−3 | 3 | unambiguous |
> | −11 | 116 | 10 | 3.2e−3 | 7 | unambiguous |
> | −12 | 115 | 14 | 3.5e−3 | 15 | unambiguous |
> | −13 | 114 | 14 | 3.7e−3 | 31 | unambiguous |
> | ≤ −20 | — | 14 | → 2⁻⁸ | → 4e3…1.3e36 | unambiguous |
>
> So deeper bytes are worse **in both senses** — more cells *and* a larger per-cell error (8× from the
> boundary to the `2⁻⁸` asymptote) with an unbounded relative error. **The guard buys:** the deviation
> set shrinks from 14 codes to 2, the per-cell bound from `2⁻⁸` to `2⁻¹⁰`, the relative error from
> unbounded to 2×, and any deeper checkpoint becomes a loud load failure instead of a silent one.
> **It does not buy correctness on this checkpoint** — the 1,399 tie weights need the kernel's
> subnormal rounding changed (`(t >= -2) ? sub : ((t == -3) ? mterm : 0)`, ≈ +3–4 instructions, not
> the +2 that only fixes `t <= -4`), and that must be coordinated with whoever holds the kernel. The
> two are **not alternatives**.

**⇒ The transferable lesson.** A **one-sided guard is a claim about the other side.** The top-end
assertion was honest in its own title (*"upper-bound guard"*) and still misled, because every
description around it — the kernel header, the test's contract scope, and this manual — spoke as if
the range were bounded. And *"unreachable on this checkpoint"* needs the checkpoint's histogram **of
the right population**: the old "256× margin" came from a 5-layer subset, and the reported "−13" came
from a scale population that never reaches this kernel. Both numbers were real; only their
populations were wrong.

#### The e8m0 hand decode was WRONG at byte 255 — **FIXED** and reviewed

> **Status: FIXED, and independently REVIEWED — and the review found the fix itself broken as first
> written.** The fix routes the decode sites through **one helper**, uses `torch.float8_e8m0fnu` where
> it can, and **raises** on byte 255 rather than substituting a value. The review then found **(a) a
> regression that broke the decode path outright** and **(b) that the class was not deleted** — both
> since fixed. See the status block below; the findings are kept because they are the transferable
> part.

**The same class as the unclamped fold above, found by the same sweep — and this one is a defect in
our own loader.**

The e8m0 format is defined by the **OCP Microscaling Formats (MX) specification §5.4.1** (public:
the OCP MX v1.0 specification PDF,
`https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf`):

> "E8M0 is an unsigned exponent-only scale format with bias 127. **A finite encoded byte `b` in
> `[0, 254]` represents `2 ** (b - 127)`; `0xFF` is reserved for NaN.**"

**And we confirmed the definition ourselves, so the claim does not rest on the citation:**
`torch.float8_e8m0fnu` reads bytes `0..254` as finite (`0x7F` → `1.0`, `0xFE` → `1.70e38`) and
**byte `255` → `NaN`**. **MEASURED** (our check, torch 2.11).

**So our hand decode is wrong at exactly one byte.** The loader's decode is `2 ** (b − 127)`, which
returns a finite value for `b = 255`; the format says **NaN**. **Torch's own `float8_e8m0fnu` is
right and we are wrong.** **MEASURED**

- **It is LATENT on this checkpoint**: the exhaustive histogram above found **0 occurrences of byte
  255** in **8,858,370,048** routed-expert scale bytes (range `[118, 127]`), and **0** in the
  non-expert scales either.
- **But it is a wrong VALUE at a reachable input — not merely an unreachable branch, and that makes it
  the more dangerous of the two defects in this section.** Compare:
  - the **unclamped fold** is an **unreachable branch**: if it were reached it would emit a *poison
    fp8 byte*, which the format itself marks as inf/NaN and which a reader of the operand could in
    principle notice;
  - the **e8m0 decode** would silently produce a huge/`inf` **scale** and multiply a whole 32-value
    group by it. `inf * 0 == NaN`, so one byte-255 group **silently poisons that group's weights** —
    and nothing downstream flags an `inf` *scale* as a format error, because a scale is just a
    number. **The failure mode is silent in the scale's own path.**
- **The fix, and the sweep that found its real size.** A sweep for the *pattern* (an unconditional
  `2 ** (b − 127)`) found **four sites, not one**:

  | site | path | live? |
  |---|---|---|
  | the block-fp8 scale load | called from three quantisation methods | **LIVE** — load-time |
  | the routed-expert e8m0 load | `_register_v4_routed_packed > _scale_float` | **the `uint8` branch is DEAD for this checkpoint** — every scale tensor in it is stored as **`F8_E8M0`** (**33,792 expert + 375 non-expert**, read from the safetensors headers), so `_scale_float` takes its dtype branch and never reaches the hand decode. Reached only through the **upstream loader's uint8 view** — i.e. via the weight wrapper, which *is* the site that reads those 8.86 × 10⁹ bytes |
  | the pure-Python dequant fallback | the non-custom-op control path | not production |
  | the fp4→fp8 pre-dequant helper | not on the production path | not production |

  **All four now route through one helper**, so the *class* is deleted rather than the instance
  patched four times. **That is the argument for fixing a class rather than an instance: the sweep
  found four where inspection had found one.** **MEASURED**
- **And the sweep still undercounted — the review is what found out. A pattern sweep finds the
  *spelling* you searched for, not the pattern.** The review found **at least six** hand-rolled e8m0
  decodes, including one in a **different model** (`gptoss_mxfp4.py`: `scales − 127` then
  `torch.ldexp`, so byte 255 → `inf` — **the same defect**, invisible to the gate's structural check
  because it is not spelled `pow(2.0, …)`) and one in this file that **silently accepted** `0xFF`
  instead of refusing it. **Widen the search to the arithmetic the pattern implies** (`exp2`,
  `ldexp`, `2.0 **`, `<< 23`), not the call it happens to be written as. All now route through the
  helpers. **MEASURED**
- **The loader RAISES on byte 255** rather than propagating NaN or substituting a finite value.
  Rationale, in order: a NaN scale is unambiguously a corrupt checkpoint (no MX quantiser emits one)
  and the load path's job is to fail loudly; propagating defers the failure to inference, where NaN
  logits are ~43 layers from one bad byte; and **never substitute a finite value** — that converts a
  detectable data error into a wrong number.
- **The dtype can be used after all — for the *conversion*.** `is_supported_type` rejects `e8m0`
  *and* `e4m3fnuz` ({numref}`sec-what-the-device-s-fp8-actually-is-settled`), but that is a constraint on **allocating an HPU tensor**, not on
  converting one: `bytes.view(torch.float8_e8m0fnu).float()` works and gives NaN for 255. So the fix
  prefers the dtype (it cannot drift) with a guarded arithmetic fallback.
- **Cost: one `max()` reduction (0.32 ms per 15.7 M bytes), on the `uint8` path only.**

> **Status block — what "FIXED" does and does not mean here.**
> - **The change is to tracked code** in the port's own source tree (**a 106-line diff**).
> - **The fix as first written BROKE the decode path — and the review caught it by executing, not by
>   reading.** The helper was imported **function-locally**, so the three call sites that use it had
>   **no binding at all** and raised `NameError` for **every** uint8 input: strictly worse than the
>   bug it fixed, on a path the port's own comments call live. Fixed by a **module-level import**.
>   **⇒ Two lessons: import scope is not a style question when one helper is called from several
>   functions; and a gate that imports the helper directly and never imports the *calling module*
>   cannot see this class of break at all.**
> - **The gate had a tautology on its PASS path.** Its "all finite bytes match the dtype" check
>   compared the helper's own body against itself — it has content only in break mode. **Use an
>   independent reference** (a literal 256-entry table, or `2.0 ** (b − 127)` in float64).
> - **A structural AST check** accompanies the fix, so the pattern cannot silently reappear outside
>   the helper — a gate on the *class*, matching the fix. **Its limits, stated:** it matches **one
>   spelling** (`pow(2.0, x − 127)`), so `exp2`, `2.0 **`, `ldexp` and `<< 23` all evade it — and
>   **two of those existed in the tree**. Widen it when you copy the idea.
> - **The refusal's blast radius is the whole load, and that is a design choice worth making
>   consciously.** The guard is on the **whole tensor**, so **one** `0xFF` byte anywhere in an 8.9
>   G-byte scale population aborts the load of the entire model, with no way to skip or repair. If any
>   checkpoint or vendor tool uses `0xFF` as "unset"/padding, that converts a working load into a hard
>   failure. **Prefer a NAMED exception, report the offending indices (not just the count), and give
>   the operator a switch.** *(The policy itself is now shared by both the value and the exponent
>   representations, so at least it is applied uniformly.)*

> **Why we are hand-rolling this at all — and why that makes it worth getting right.** The hand decode
> is **forced, not a shortcut**: two fp8-family dtypes are unusable on this stack. `float8_e4m3fnuz`
> is rejected outright by `is_supported_type` ({numref}`sec-what-the-device-s-fp8-actually-is-settled`), and the `e8m0` dtype is likewise not usable
> through this path. When the platform gives you no supported dtype for a format you must read, **you
> own the decode's correctness** — and this is the second defect found in a hand-rolled decode in this
> section.

*Corroboration, and how not to read it.* A vendor **test helper** clamps rather than special-cases —
`return max(0, min(255, exp + 127))` — so it **allows** 255 (the vendor's PyTorch bridge,
`tests/pytest_working/any_mode/test_hpu_mixture_of_experts_mxfp4.py:83-88`). **Do not read the test
helper as contradicting the spec**: it is a test helper, not a format definition. The OCP citation is
the authority.

**Don't pre-dequantize at load.** Converting fp4 → fp8 at load time **doubles the weight bytes**
(0.5 → 1 B/value), taking the routed buffers from **36.8 → 71.4 GB/rank** (+34.6 GB), on a 96 GB card
with **12.3 GB free** ⇒ **HBM-blocked**. **NOTE-CLAIM [DSv4F]**

**Read only the routed experts.** Reading the 6 routed experts of 64 local is **10.7×** less traffic
than reading **all 64 local** experts (**36.8 GB/step ÷ 3.449 GB/step**; `64 / 6 = 10.7`), and against
**{numref}`sec-the-materialised-traffic-model-and-why-you-must-not-trust-it`'s 44.64 GB** materialised path the fused read of the 6 routed experts is **12.9×** less while
the fused read of **all 64 local** experts collapses to **1.21×** (`44.64 / 36.8 = 1.21`). **I** —
*this is the single check that decides whether a fused-expert optimisation is worth anything.*

> **CORRECTED 2026-10-14 — the sentence this replaces read *"Reading the 6 routed experts of 64 local
> gives a 12.9× traffic win"*, and that ratio does not reproduce for the comparison its wording states;
> the original is kept here as the record.** Reading 6 of 64 local against all 64 local is
> **36.8 ÷ 3.449 = 10.67×** (and `64 / 6 = 10.67`). The `12.9×` is real but belongs to a *different*
> pair: the routed-only read (**3.45 GB**) against {numref}`sec-the-materialised-traffic-model-and-why-you-must-not-trust-it`'s **44.64 GB** materialised BEFORE total
> (`44.64 / 3.45 = 12.94×`) — which is also the baseline of the `1.21×` beside it
> (`44.64 / 36.8 = 1.21×`). **Both comparisons are now stated, and the conclusion is unchanged: read
> only the routed experts.**

(sec-the-materialised-traffic-model-and-why-you-must-not-trust-it)=
### The materialised-traffic model — and why you must not trust its biggest number

A shape × call-count model of the routed-expert path. **MEASURED-as-model [DSv4F]**

| stage | read GB | write GB | total GB |
|---|---:|---:|---:|
| gather packed fp4 | 3.25 | 3.25 | 6.49 |
| gather fp32 scales | 0.81 | 0.81 | 1.62 |
| kexp build | 0.81 | 3.25 | 4.06 |
| dequant kernel | 6.49 | 6.49 | 12.99 |
| **`torch.cat([o0,o1])`** | 6.49 | 6.49 | **12.99** |
| `fp8_gemm_v2` weight read | 6.49 | 0 | 6.49 |
| **BEFORE total** | **24.35** | **20.29** | **44.64** |

Amplification **13.74×** against the 3.25 GB the path itself reads.

> **⚠ THE WEAKEST LINK IN THE TRAFFIC STORY. The profiler trace CARRIES NO BYTE COUNTS.**
> **44.64 GB is a shape × call-count MODEL, not a measurement.**
>
> Its cross-check: the MoE recipes' measured **DMA merged busy** is 14.65 ms/step ⇒ **29.3 GB at
> 2 TB/s**, against the model's DMA share (31.6 GB) — agreement within **8 %**, so the model is
> **consistent with the trace but not verified by it**. **MEASURED**
>
> **And the single largest component — `torch.cat`, 12.99 GB, 28 % of the total — is
> UNCORROBORATED.** The only cat-attributed device ops are **4,365 `DmaTranspose`/step at 0.219 ms
> merged** — **~12× BELOW** what 12.99 GB needs at 2 TB/s (which would be 6.5 ms). Either the cat is
> not lowered to those events, or it is folded. **MEASURED**
>
> **⇒ Do not build a doctrine on the 12.99 GB.** Do not quote it as a measurement.

---

(sec-the-vendor-mxfp4-fused-op-is-it-a-drop-in-for-a-new-model)=
### The vendor MXFP4 fused op — is it a drop-in for a new model?

**The op.** `torch.ops.hpu.mixture_of_experts.mxfp4_fused_weights` is a vendor fused MoE for packed
MXFP4 weights: it takes packed `uint8` weights plus `uint8` E8M0 scales and does the dequantisation,
the two expert GEMMs, the activation and the routing **inside one op** — i.e. it is the fused
alternative to the six materialising stages of {numref}`sec-the-moe-path-is-six-materialising-stages-not-four`. Our tree wraps it at
`src/vllm-gaudi/vllm_gaudi/extension/ops.py` (`VllmMixtureOfExpertsOpMXFP4`, which passes
`permuted_weights=True` hardcoded and selects the `bias_*` variant purely on `has_bias`). **source read** — the artifact is named and quotable, but nothing was executed.

**Why this subsection exists.** *"Can we adapt the stock fp4 builtin to our model?"* is a recurring
question, and the answer is not yes-or-no — it is a **table of axes, each pass / fail / UNKNOWN**.
What follows is that table, from an **op-level unit probe**: one HPU (module 3, pinned
`HLS_MODULE_ID=3`), **no model, no vLLM, no server** — **under 30 s of device time for the
conformance sweep, and ~6 s for the separate activation probe.** Where an axis was not tested it says
**UNKNOWN**, never FAIL.

*Artifacts. The conformance table and every number in it:
`Archive/by-date/2026-10-12/fp4-builtin-conformance/` — `REPORT.md`, the decisive script `xprobe.py`
(the dequant-as-readout table), `consprobe.py` (block size / dtype / shape constraints), `compare.py`
(offline head-to-head against our op), `bench_ours.py`, and `out/*.json`. The activation and layout
axes: `Archive/by-date/2026-10-12/a1-probe/` — `REPORT.md`, `mxfp4_act_probe.py`, `A1.json`. The
clamp census behind the DSv4F line below:
`data/Archive-2026-10-12/a0b-clamp-census/REPORT.md`.*

**Bridge line numbers in this subsection are pinned to a revision.** Every
`mixture_of_experts_gen.cpp:NNN` reference here is to **`gaudi-pytorch-bridge` v1.24.1** (commit
`5176b1b2d6865608514e83a2b1fd66459920676e`, `github.com/HabanaAI/gaudi-pytorch-bridge`) — the
revision our image ships. A newer upstream `master` carries the same code about 20 lines later
(`:1441` → `:1461`, `:1553` → `:1574`, `:1448` → `:1468`), so a check against `master` lands in the
wrong place. **The numbers are right for the revision we measured, not for `master`.**

#### The readout — why the table is a measurement and not a fit

The op's GEMMs are made **transparent**. With `H = F`, `x = ones(T, H)`, exactly one non-zero per row
of `w12` at column `k` (`1.0` in the gate half, the test value in the up half) and `w3 = I_F`, the
device output **is** `relu(gate) · up` at inputs we chose — i.e. the **vendor decode of
`(nibble_k, e8m0_byte_k)`, in bf16, with no weight-quantisation error and no activation error**. One
call reads `F = 128` independent `(nibble, scale-byte)` pairs; the full 16 × 256 isolated table is
4096 cells and takes **2.42 s**. **MEASURED**

> ⚠ **A harness bug that produced a *plausible wrong answer* — kept because it is an instance of the
> op's most important property.** The first table put all 128 channels of a call in one byte group
> (bytes 248..255 together) and reported *"bytes 248–255 decode to NaN for every nibble"*. That is
> **false**: byte 248 decodes correctly to `6 × 2^121 = 1.59507e+37`. It was wrong because of trap 1
> below — the byte-255 channel's weight overflows bf16 to `inf`, and the down-projection GEMM then
> computes `0 × inf = NaN` for **every other channel**. **A dequantisation probe must isolate each
> cell.** The superseded table is kept as evidence (`out/decode_table_device.pt`).
> **MEASURED**

#### The conformance table

| # | axis | result |
|---|---|---|
| 1 | **activation** | **plain SILU, NO clamp** — `h = silu(gate) · up`. `gate = 40, up = 40` → the device returns **1600.0** (a clamp at 10 would give 99.9955; at 7.0, 48.9554). Fitted over 8192 cells: no-clamp `rel = 6.30e-04` (96.24 % within 1 bf16 ulp), against **15.0** for clamp-±10 and **31.7** for clamp-±7.0; on the **1505** cells where the hypotheses differ by more than 2 ulp the device is no-clamp on **100.00 %** and clamp-±10 on **0.00 %**. ⇒ **not a drop-in for a model that clamps.** **The kernel's SILU is not bit-identical to a torch `silu`** — 96.24 % of cells within 1 bf16 ulp, 99.93 % within 2, max **2.13 ulp** — which is why the fit above has a residual at all rather than being exact. **MEASURED** |
| 2 | **`limit` parameter** | **INERT on all three activation modes.** All three activation strings are honoured and none clamps — `relu(40) = 40` on the device, not 7. The clamped path is not merely unselected, it is **unreachable through this op**: `gpt_swiglu` is hardcoded `false` (`hpu_ops/backend/mixture_of_experts_gen.cpp:1441`), so the `1.702 / 7.0` pair that the same file writes into the params is never consumed. **MEASURED** (the inertness); **source read** (the unreachability) |
| 3 | **gate/up layout, non-bias path** | **HALVES, not interleaved** — `w12 = cat(w1, w2, dim=0)`. `halves` fits at `rel = 6.3e-04`; `interleaved` at **`rel = 1.0000`**, i.e. *completely* wrong, so the two are not confusable. ⇒ **a silent gate/up-swap trap.** **Scope: this is the NON-BIAS op only.** The bridge's *bias* / GPT-SwiGLU path is a **different op and a different code path** (`gpt_swiglu = true`, `mixture_of_experts_gen.cpp:1553`, against `false` at `:1441`), and its layout is **UNKNOWN** ({numref}`sec-the-unknown-register` item 17). Do not read the two as a disagreement — see the note under this table. **MEASURED** |
| 4 | **e8m0 decode, bytes 0..254** | **PASS** — **4052 / 4068** finite cells are bit-identical to the correctly-rounded IEEE bf16 of the exact OCP MX value `fp4 × 2^(b−127)`. The 16 that differ are all **flush-to-zero** (see below), and the 28 non-finite cells are *exactly* `{true product exceeds bf16 max} ∪ {byte 255}` — verified by **set equality**. **MEASURED** |
| 5 | **fp4 exponent fold at the top of the range** | **PASS — the op does NOT have our defect.** There is no reserved bin and **no sign clobber**: the overflow is IEEE-correct with the **sign preserved** (code 7, byte 253 → `+inf`; code 15, byte 253 → `−inf`). This is the axis the port actually cared about, and it is the one place the vendor op is **better** than ours. ⇒ **a port does not inherit the `t = exp + k` bug class from this op** — but it must not *assume* our saturating semantics either. **MEASURED** |
| 6 | **block / group size** | **`block_size` is INERT — every value behaves as 32.** `8 / 16 / 64 / 128 / 0` all produce the `block_size = 32` answer, and a scale tensor shaped for anything other than `ceil(cols/32)` columns is a hard **graph-compile failure** (`synStatus 26`). **MEASURED** (the failure); **INFERRED** (the shape attribution — see the `synStatus 26` caveat below) — and it **contradicts the kernel source's own comment** (trap 2). |
| 7 | **input dtype** | **bf16 only.** fp16 and fp32 are **rejected at graph compile** (`synStatus 26`) — **the reason we recorded with it, "the cguid has no moe kernel for those precisions", is an INFERENCE the error code does not carry** (see the `synStatus 26` caveat below). **MEASURED** (the rejection); **INFERRED** (the reason) |
| 8 | **shapes** | **PASS — no alignment requirement.** `T ∈ {1,2,3,5,8,16,17,32,33,64,65,128,129,256,512,1024}` all correct; `H × F` including the non-multiples **31, 33, 65** all correct, with the tail beyond `F` exactly `0`. Output bf16, shape == `hidden_states`; padding is internal. **MEASURED** |
| 9 | **bit-exactness vs a guarded custom dequant** | **NOT bit-exact — 742 / 748 cells identical** over the region both output formats can represent; the 6 differences are all a **subnormal-floor** effect. See below. **MEASURED** |

**A non-conflict worth stating, because the naive reading of row 3 is a false alarm.** The
"interleaved gate/up split" the bridge *documents* belongs to the **`bias_mxfp4_fused_weights` /
GPT-SwiGLU path** (`gpt_swiglu = true`, `hpu_ops/backend/mixture_of_experts_gen.cpp:1553`), which is a
**different op and a different code path** from the one measured here (`mxfp4_fused_weights`,
`gpt_swiglu = false`, `:1441`). So the `halves` result above is **not contradicted** by it, and the two
must not be presented as a disagreement. What the *bias* path's split actually is remains **UNKNOWN**
({numref}`sec-the-unknown-register` item 17) — it is the arm that wedges the card. *(The one genuine disagreement in the vendor
artifacts is doc-against-doc and about that path: a bridge test docstring
(`tests/pytest_working/any_mode/test_hpu_mixture_of_experts_mxfp4.py:745`, in the same archived bridge
tree as the `gen.cpp` comment above) says "interleaved", while **vllm-gaudi**'s own `swiglu_oai`
reference (`vllm_gaudi/models/minimax_m3_sparse.py`) says split/first-half. Neither is a device
measurement, we have not resolved it, and we do not claim to.)*

> **A harness trap inside axis 8, recorded because it faked a result.** The first shape sweep
> reported `FailOnRecompileLimitHit` for 30 of 40 configurations — it measured the *harness*, not the
> op, because dynamo's recompile limit is **per code object** and a fresh `@torch.compile` closure
> does **not** reset it. `torch._dynamo.config.recompile_limit = 512` fixed it. **MEASURED**

**`synStatus 26` / "Current graph is nullptr" is NOT diagnostic either** — it is the sibling of the
`synStatus=8` caveat in {numref}`sec-pinning-a-process`, and it needs the same warning. Three places in this subsection lean
on it as a *cause*: the `block_size`-shape failure and the dtype rejection in the table above (rows 6
and 7), and the three `block_size` / scale-column arms in trap 2. It records **that a graph compile
failed, and nothing more**. A device experiment on this box (one process per arm) shows what it
actually tracks: whether the requested **kernel name is present in the active library's GUID table**.
The GC never calls `InstantiateTpcKernel` for a missing name — the failing step is a lookup *before*
instantiation — the error surfaces at the next `synchronize()` rather than at the op call, and **no
log at the default level names the missing kernel** (a search of `/var/log/habana_logs` after the
failure found **zero** occurrences of the absent name). A concrete instance of this class is now
measured: a **late `GC_KERNEL_PATH` write** reports `applied` and then dies `synStatus 26` at the
first fp4 compile, because the library was never swapped at all — the requested name *is not* in the
active table, and the table is the wrong one (the ordering bug behind that instance is itself now
fixed — {numref}`sec-promoting-a-custom-kernel-variant-the-library-is-the-interfa`). The identical string is produced by a missing GUID with a **single** extension
loaded, and is **absent** when two extensions are loaded and every GUID is present — so it is not
evidence about extension count either, contrary to a rule we had recorded in three places in the
source project. Never read it as "the shape was wrong", "the dtype was wrong" or "the library was
wrong": **it says a lookup failed, not what failed.** What would settle the *cause* in
each case is the GC's own log at a raised level (`LOG_LEVEL_GC`) — **not attempted**, so the
*attributions* in rows 6/7 and trap 2 are **INFERRED**, and only the *rejections* are **MEASURED**.
*(Source: `Archive/by-date/2026-10-12/fp4-guid-probe/REPORT.md` §4–§5 — five device rows, one process
each, `HLS_MODULE_ID=3`, shipped `.so` md5 unchanged before and after.)*

#### The other face of `synStatus 26`: the message TEXT is the handle, and it names the node

The GUID-lookup mechanism above is one cause. **`synStatus 26` is `synFail`** — a generic failure in
the status enum (`synapse/include/synapse_common_types.h`, where `synInvalidArgument = 1`,
`synUnavailable = 24`, `synInvalidTensorDimensions = 25`, `synFail = 26`) — so the number alone can
never be diagnostic. What *is* diagnostic is the **message text**, and one form of it carries more
than the section above suggests.

**MEASURED, on a parallel port of this model:** `synGraphCompile: Invalid Node Params! Node name:
n_aa`, `synStatus 26`, raised at a `synchronize()` flush point. The cause was **not** a missing
kernel. It was an in-place copy into an **offset view of a larger buffer with a mixed dtype**:

```python
packet = torch.empty(b * 10244, dtype=torch.int32, device=dev)
pre    = packet[b * 10240:].view(torch.float32).view(b, 4)   # offset view, same itemsize
pre.copy_(values["pre_mix"])                                 # this was rejected
```

It compiled at `b == 1` and failed at `b == 2`; removing the copy fixed it. **That attribution is
theirs and rests on one A/B** — no log line isolated the node's params — so read it as a reported
cause, not a demonstrated mechanism.

**The message has two forms, and the suffix tells you which constructor fired** (source read,
`synapse/src/infra/types_exception.h`, `InvalidNodeParamsException`):

| text | constructor | what it adds |
|---|---|---|
| `Invalid Node Params! Node name: <n>` | one-arg | a node whose *validation or shape inference* failed |
| `Invalid Node Params! Node name: <n>, param name : <p>` | two-arg | **names the offending user parameter** — far more useful when you get it |

**And the companion line that names the cause does exist — it is just not emitted at the default
log level.** These four strings are all present in the shipped `libSynapse.so` (sha256
`6796f09dac786b95970f55541c8c27dd4005e87a5ecd1b95bb11daec6f3b3913`):

```
Node Validation Failed. Cannot create node {}.
Failure to update output shape for node: "{}"
projectDmaRoisToFullSizes No output roi for node {}
Graph optimization failed pass: {}
```

So the recipe for this form is **raise the level and re-run**, then grep for those four — not "there
is no line". **Verified empirically** on that port's failing run: `synapse_runtime.log` carries only
the top-level re-print (`[SYN_API][critical] exception thrown in function: synGraphCompile, what:
Invalid Node Params! Node name: n_aa`) while its `graph_compiler.log` is **0 bytes** — the
node-naming lines are `GC` / `HABANA_NODE` / `ROI_SPLITTER` / `PASS_MANAGER` category `LOG_ERR`s and
are silent until `LOG_LEVEL_ALL`/`LOG_LEVEL_GC` is set. **A zero count here is a claim about the
instrument** ({numref}`sec-the-porting-checklist` item 23).

**What `n_aa` is — and why it never resolves in a dump.** It is **not** an op name. It matches the
**eager** graph's own name generator (source read, `synapse/src/eager/lib/eager_graph.h`,
`NameBuilder`): prefix `n_`, then **two base-16 letters** (`a`–`p`), starting at `n_aa` for id 0. So
it is an **insertion index in the eager graph** — `n_aa` is the first auto-named eager node. Two
consequences: it will never appear in a `DUMP_POST_GRAPHS` post-graph, whose nodes are named
`<op>/<guid>/<cnt>`, so "the name does not resolve" is expected and not a dead end; and **seeing an
`n_XX` name at all tells you the failing graph is the eager one**, which is a real discriminator when
you are deciding whether to look at the compiled-recipe path or the eager path.

**Reconcile this with the paragraph above, which is not retracted.** "Never read `synStatus 26` as
'the shape was wrong'" is right about the **number** and wrong if applied to the **message**: given
`Invalid Node Params!` plus a node name, a shape, view or alias cause is exactly what the companion
lines report. The GUID-lookup story remains the mechanism for the *unnameable* form; this is the
mechanism for the *named* one. They are different failures sharing a status code.

**Provenance, because it matters here.** The four message strings and the two message forms are
verified in the **shipped 1.24.2** `libSynapse.so` above. The **throw-site enumeration** — the
one-arg constructor is thrown from `graph_compiler/habana_nodes/node_factory.cpp` (a failed
`validateNode()`, and a failed max-dims shape inference) and from
`graph_compiler/roi_splitter.cpp` (`projectDmaRoisToFullSizes`, a DMA ROI with no output ROI), with
the two-arg form thrown from many `habana_nodes/*.cpp` sites passing `"userParams"` — is read from a
vendor Synapse **1.16-era source snapshot**, not from 1.24.2. Treat it as a map of *where the message
comes from*, not as a line-exact citation for the shipping build; **the count of throw sites in
1.24.2 is UNKNOWN** here, and the one place the snapshot and the shipped binary disagree is the
pass-level message text (`Graph optimization failed! Got SynapseException: {}` in the snapshot,
`Graph optimization failed pass: {}` in the binary) — which is why the binary is quoted above and
the snapshot is not. **The `n_aa` decode is INFERRED, not source-read:** it matches that snapshot's
generator format exactly (and the name is identical on all four ranks and across repeats, as a
per-graph counter starting at zero would be), but `NameBuilder` is a header-only class, so there is
no symbol in the shipped binary to confirm it against. *(A vendor-source enumeration of the 1.24.2 throw sites would settle it; **we could not obtain one
during this work**, so that is "could not consult", not "no evidence".)*

**And do not over-generalise this caveat.** The dump-directory `synStatus 26` failures elsewhere in
this manual — {numref}`sec-the-instrument-dumppostgraphs` trap 1 and {numref}`sec-where-to-look-things-up-yourself` — are **not** in this class: they rest on
their own controlled A/B evidence and carry **distinct corroborating symptoms** of their own
(`rename failed after 3 retries … errno: 2`, i.e. positive evidence about a missing path, alongside
`size mismatch after 3 retries … expected 29855 got 0`), so they **stay MEASURED**. This caveat is
about `synStatus 26` read as a *cause* on its own; it is not a general retraction of every
`synStatus 26` in the chapter.

#### ⚠ TRAP 1 — one out-of-range scale NaNs the ENTIRE layer, not one channel

**This is the single most important porting fact in this subsection.**

With exactly **one** channel carrying an overflowing weight — `(code 7, byte 254)` — and the other
127 channels exactly `0.0`, the probe channel returns `+inf` and **all 1016 benign outputs (127
channels × 8 tokens) return NaN**. The down-projection GEMM computes `0 × inf = NaN`, so there is
**no per-channel containment**. **MEASURED**

**The op has no guard on the scale.** Contrast our own path, where the analogous failure is
*bounded*: the stack refuses `0xFF` at load and asserts a bound on the max scale ({numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free`), and the
kernel saturates to the fp8 ceiling. On the vendor op a bad checkpoint scale is **global** — the
whole layer output becomes NaN, not one weight. **MEASURED** (the whole-layer NaN) / **INFERRED**
(the absence of a guard — an absence claim, supported by the byte-255 row below)

**And byte 255 is not refused either.** Even `(code 0, byte 255)` — a weight of exactly `0.0` —
returns NaN, which requires the *scale* to be non-finite. **UNKNOWN whether that scale is `inf` or
`NaN`**: the op cannot distinguish them (`0 × either = NaN`). Either reading means the op lets a
non-finite scale into the tensor rather than rejecting it. **MEASURED** (the NaN); **UNKNOWN** (which
non-finite).

⇒ **Before choosing this op, histogram the real scale tensors.** On our own checkpoint the
routed-expert scales live at bytes `[118, 127]` and the non-expert scales at `[114, 121]`, so byte
255 is unreachable *here* — which is exactly why the guard is cheap to keep and easy to lose.
**MEASURED** — the histogram and the byte ranges come from our e8m0 byte-255 gate,
`src/gates/step_e8m0_byte255_gate.py`.

#### ⚠ TRAP 2 — `block_size` is a decoy

The op *takes* `block_size`, and the bridge's own source comment says why, verbatim
(`hpu_ops/backend/mixture_of_experts_gen.cpp:1448-1450` in **bridge v1.24.1** — upstream `master`
has this at `:1468`; see the revision note above. Our copy of that tree is archived at
`data/Archive-2026-10-12/reference-diff/bridge/`):

```
// block_size must always be set for MXFP4: the cguid-inserted
// cast_packed_mxfp4_to_bf16 kernel uses it to index E8M0 scales
// regardless of whether expert-parallelism chunking is active.
```

**It does not.** Measured with a discriminating design — scale column 0 = byte 127 (scale `1.0`),
every other column = byte 0, so a *honoured* `block_size` would give `6.0` for channels `k < bs` and
`~0` for `k ≥ bs`: **MEASURED**

| declared `block_size` | scale columns | `k = 0..24` | `k = 32` | verdict |
|---:|---:|---:|---:|---|
| 32 | 4 | 6.0 | 0.0 | baseline, correct |
| 64 | 2 | — | — | **compile FAIL `synStatus 26`** |
| 64 | 4 | 6.0 | **0.0** | honoured would give `6.0` at `k = 32` ⇒ **inert** |
| 128 | 1 | — | — | **compile FAIL** |
| 128 | 4 | 6.0 | 0.0 | **inert** |
| 16 | 8 | — | — | **compile FAIL** |
| 16 | 4 | 6.0 | 0.0 | honoured would give `0.0` at `k = 16`; it gives `6.0` ⇒ **inert** |
| 8 | 4 | 6.0 | 0.0 | **inert** |
| 0 | 4 | 6.0 | 0.0 | **inert** |

⇒ **Fixed at 32.** The declared value is a no-op for E8M0 indexing, and the scale *shape* is what is
enforced — by a compile-time failure, not by a runtime check. The vendor's own test asserts the same
(`tests/pytest_working/any_mode/test_hpu_mixture_of_experts_mxfp4.py:103`:
`assert block_size == MXFP4_GROUP_SIZE, "TPC kernel requires group_size=32"`), and our own
`fp4_dequant` uses the same 32-wide group. **A port that "sets `block_size` to match the checkpoint"
silently gets group-32 semantics.**

**This is the {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free` lesson in the vendor's tree rather than ours: a source comment is a claim, not a
measurement.** It is stated plainly here because a porter will find the comment and not the
measurement.

#### Not bit-exact — even where the two formats agree

Over the region **both output formats can represent**, **742 / 748 cells are bit-identical and 6
differ, by 64 bf16 ulp**: **MEASURED**

| cell | exact | vendor | ours |
|---|---:|---:|---:|
| code 3, byte 118 (`k = −9`) | 0.0029296875 | 0.0029296875 | 0.00390625 |
| code 5, byte 117 (`k = −10`) | 0.0029296875 | 0.0029296875 | 0.00390625 |
| code 7, byte 116 (`k = −11`) | 0.0029296875 | 0.0029296875 | 0.00390625 |
| *(plus the three negative mirrors, codes 11 / 13 / 15)* | | | |

Our op's e4m3 output grid **floors** magnitudes below `2^-9` to `2^-9` and **rounds within the
binade**, so `1.5 × 2^-9` lands on `2^-8` — a factor of **4/3**, which is the 64 bf16 ulp quoted
above (measured against the exact value's binade).
**These cells are inside the checkpoint's own scale range**: 52 of 128 cells differ over bytes
`[114, 121]`, and 4 of 160 over the routed-expert range `[118, 127]`. There are **zero** arithmetic
disagreements outside our fp8 representability, so this is a **format limit, not an arithmetic
error** — but it is real, it is quantified, and it means the two ops are **not interchangeable at
small magnitudes**. **⇒ "Adapt the builtin" is not a drop-in even where the formats agree.**
**MEASURED**

**The vendor decode also flushes subnormals to zero, and our kernel does not.** Byte 0 → scale
`2^-127` is an **fp32 subnormal**, flushed to `0.0` for every nibble — including code 7, whose true
product `3.53e-38` is a perfectly *normal* bf16. A **bf16-subnormal product** flushes too (code 1,
byte 1 → `2^-127` → `0.0`; code 1, byte 2 → `1.18e-38` → kept). Our kernel instead floors to its own
fp8 subnormal minimum. **Both are wrong; they are wrong differently.** **MEASURED**

#### What to check before adopting

Adopt the vendor op **iff all six hold.** Anything else is a rewrite or a rejection, not a config
change.

1. **Its activation matches the model's.** This op is plain SILU with no clamp, and the clamped path
   is **unreachable through it**. A model that clamps the gate/up is **not** a candidate — and this
   check alone rejects **DSv4F**, whose spec is `silu(clamp(gate, max=10)) · clamp(up, ±10)`: the
   census prices dropping that clamp at worst-frame `rel = 1.184`, with 7 of 96 decode frames above
   `8.524e-2`. **MEASURED [DSv4F]** (CPU census over captured decode frames)
2. **Its gate/up layout matches the checkpoint's.** The non-bias path is **halves**; the checkpoint
   must be `cat(w1, w2, dim=0)`. An interleaved checkpoint does not fit — and the mismatch is
   *silent* in the sense that the op still returns a plausible number, wrong by `rel = 1.0`. Verify
   it; do not assume it.
3. **Every scale in the checkpoint is provably in range.** There is **no runtime guard** — an
   **INFERRED** absence claim, whose measurement is the whole-layer NaN below. The first byte that
   can overflow is **253**, not 248: byte 248 decodes to `6 × 2^121 = 1.59507e+37` and byte 252 to
   `6 × 2^125 = 2.552e38`, both below bf16 max `3.3895e38`; the derivation is
   `6 × 2^(b−127) > bf16 max ⟺ b ≥ 253`, which first bites at nibbles 6/7/14/15. One such byte turns
   the **entire layer output** into NaN (trap 1). Histogram the real scale tensors first, and check
   byte 0 for the FTZ.
4. **The input is bf16.** fp16 / fp32 do not compile.
5. **A 32-wide block matches the checkpoint's quantisation.** `block_size` is inert; the *shape* of
   the scale tensor is not, and any column count other than `ceil(cols/32)` fails to compile.
6. **The tolerance budget accepts an IEEE-±inf-vs-saturation difference at the top of the range.**
   Ours saturates at the 240 ceiling inside its contract; the vendor overflows to `±inf`. Both
   preserve the sign — that is the only thing they agree on up there.

**The one-line version:** *the vendor op is a drop-in only for a bf16-input, SILU, no-clamp, block-32
MXFP4 model whose scales keep every `|weight| ≤ bf16 max`.*

#### Performance: measured, but NOT like-for-like — do not quote a ratio

A microbenchmark exists and is deliberately **withheld as a ratio**. Vendor **whole fused op** at
`T = 512, H = 4096, F = 2048`: **0.591 ms** median (min 0.519). Our `fp4_dequant` **alone** at the
same packed size (16.8 M fp4 values): **0.409 ms** median (min 0.361). **The vendor number buys
routing + two GEMMs + the activation; ours buys a dequant only** — so a naive ratio of the two
numbers would be misleading in the vendor's favour by an unknown factor. The honest statement is: the
fused op is cheap (**0.6 ms** at a production-ish decode shape); our dequant alone is the same order
**as the vendor number, which buys more work**; and **the GEMM term is not measured here**. **A
like-for-like chain benchmark is not yet built.**
**MEASURED / NOT COMPARABLE**

#### What this subsection does not establish

| # | UNKNOWN | why it is open |
|---|---|---|
| 1 | the on-device semantics of the **GPT-SwiGLU clamped path** (`limit`, `alpha`, the gate/up split) — **a different op** (`bias_mxfp4_fused_weights`, `gpt_swiglu = true`) from the one measured above | the op that reaches it **wedged the compute queue** with a 30 s timeout on its first execution and was not retried. Its split is **UNKNOWN**: a bridge test docstring (`tests/pytest_working/any_mode/test_hpu_mixture_of_experts_mxfp4.py:745`) says *interleaved*, while vllm-gaudi's own `swiglu_oai` reference (`vllm_gaudi/models/minimax_m3_sparse.py`) says split/first-half — a doc-against-doc disagreement we have not resolved, and **not** evidence about the non-bias path's measured `halves`. The clamped formula we have is framework source, **not** a device measurement. ({numref}`sec-the-unknown-register` item 17.) |
| 2 | whether the byte-255 scale is `inf` or `NaN` | the op cannot distinguish them (`0 × either = NaN`). ({numref}`sec-the-unknown-register` item 18a.) |
| 3 | the mechanism of the flush-to-zero | measured behaviour, unmeasured cause. ({numref}`sec-the-unknown-register` item 18b.) |
| 4 | **multi-expert correctness** | the probe used one expert; a `topk` routing table is a different contract, and a naive all-zeros table gave garbage. ({numref}`sec-the-unknown-register` item 19.) |
| 5 | like-for-like cost of the vendor op vs a dequant + fp8-GEMM chain | not built (above). ({numref}`sec-the-unknown-register` item 20.) |
| 6 | cost at the real production shape and real expert count | the microbenchmark shape is synthetic. ({numref}`sec-the-unknown-register` item 20.) |

---

(sec-promoting-a-custom-kernel-variant-the-library-is-the-interfa)=
### Promoting a custom kernel variant: the library is the interface

*(Added 2026-10-13. This is the fp4 decode's variant-selection question — the fix {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free` specifies for
the subnormal floor lives in one of the variants — and it **corrects a reading of our own**: the
wiring's blocker had been recorded as a missing GUID. It is not — the blocker was the late write, and
that is fixed below.)*

**The problem, and its two halves.** A variant-selection wiring (`dsv4_fp4_variant.py`) picks a kernel
variant from the checkpoint's routed-expert scale bounds and then writes the environment, from the
**load path**:

```
prev = os.environ.get("GC_KERNEL_PATH")
os.environ["GC_KERNEL_PATH"] = target          <-- the write
```

**That write could not work.** The worker fixes its kernel database at its **first HPU op** — when the
compiler builds its kernel DB and reads the variable — and the load path reaches this write ~40 s
later, so it landed **too late**. And the failure was not loud: with `GC_KERNEL_PATH` at the **image
default** (`/usr/lib/habanalabs/libtpc_kernels.so`) the wiring's `too_late` detector was **blind** —
it filtered `/proc/self/maps` against `known_kernel_libs()`, a list that **deliberately excludes the
image default**, so the code could not see that a database was already fixed. It **reported
`applied`**, wrote a path nothing would read, and the run then died at the first fp4 compile with
**`synStatus 26`**. **MEASURED**, and *reproduced first* on the unmodified tree: `load-path verdict =
'applied'` → `RuntimeError: Graph compile failed … synStatus 26` → `promoted library LOADED = False`.

**Both halves are now FIXED — the blind detector, and the ordering, which is now structural rather
than "usually true".** The install moved off the load path onto `register_utils()`, the
**`vllm.general_plugins` hook**, which runs at `WorkerWrapperBase.init_worker` — **before `init_device` and
before any `torch.compile`** — so the variable is set before the first HPU op *by construction*. It is
env-gated on `DSV4_FP4_LUT=1` and non-fatal (imported by path, wrapped so it cannot break plugin
loading). With the promotion in effect the load path now **writes nothing** — a write there would be
unread *and* would undo the promotion. The detector is closed the same way: `_kernel_libs_in_maps()`
**includes** the image default, and `kernel_db_fixed()` is the honest "an HPU op has already run" test
the load path now consults instead of the old blind filter — and an install that *is* late still
happens (a later-spawned worker inherits it) but is now **loud**, recording `db_already_fixed=True`
and naming the library actually in use.

**The evidence is the right shape — a reproduction and then a fix, not a fix alone.** In the passing
run the loaded library path is **read from `/proc/self/maps` rather than inferred**
(`libfp4_dequant_lut_kernels.so` is mapped after the first HPU op) and **both fp4 ops execute**: the
arithmetic op, whose GUID is not in the image default, and the promoted LUT op, whose GUID exists only
in the promoted library — the latter returning `0x00` at the `k = −9` floor cell, i.e. the floor-fixed
decode. The install itself is **unchanged**: `libfp4_dequant_lut_kernels.so`, md5
`abf368253d1433c3a79134863850d901`, 87,704 B — only *when* it is installed changed. **MEASURED /
source read.**

> **The limit, stated rather than glossed: there was no end-to-end engine decode.** The ordering is
> argued from the call site — `load_general_plugins()` at `WorkerWrapperBase.init_worker`, before
> `init_device` — **not measured in an engine run**. What is measured is one process on one module:
> the plugin hook, the load path, and both ops. **SUPERSEDED 2026-10-14 — a retry of the same launch
> completed the end-to-end engine decode; this paragraph is retained as the record of what was true
> before it ran (the retry note is below).**
>
> **Narrowed — the ordering is now measured in a real serving process.** In the `vllm serve` launch
> item 26 records, the hook fired pre-device in **all six** processes, before any HPU op — but still
> **without an end-to-end engine decode**: that run died at boot ({numref}`sec-the-porting-checklist` item 26;
> `Archive/by-date/2026-10-13/vllm-serve-smoke/REPORT.md` §2). **SUPERSEDED 2026-10-14 — a retry of the
> same launch completed the end-to-end engine decode.** *The clause above is retained as the record of
> what was true before the retry ran.* On the retry the server **booted**, ran all **90 prompt + 9
> decode** warm-up buckets, and **answered HTTP coherently** — so an end-to-end engine decode is now
> **MEASURED** in the **`VLLM_T_COMPILE_DYNAMIC_SHAPES=0`** configuration: the measured offline
> configuration, and a **configuration choice, not a fix**, so what is established is that a decode
> completes **in that configuration**, not that the product defaults work. The retry's other serving
> facts, and the serving path's own non-reproducibility, are {numref}`sec-the-porting-checklist` items 26 and 27
> (`Archive/by-date/2026-10-13/vllm-serve-smoke-retry/REPORT.md` §1–§4).

> **The correction, stated plainly.** **The blocker was the late write, not the GUID gap — and the late
> write is now fixed (above).** The GUID gap is a **separate, one-line fix**, and it only matters at
> **`DSV4_COMPRESSOR_OP=1`**: the single-GUID arm libraries bind one GUID where the shipped library
> binds two, and the wiring's own warning is conditional on exactly that variable
> (`if os.environ.get("DSV4_COMPRESSOR_OP", "0") == "1":` → *"the arm libraries expose ONE GUID … The
> E3a node will fail to instantiate"*). At the default `DSV4_COMPRESSOR_OP=0` it is **inert**. The
> promoted library does not have the gap at all. **MEASURED.**

**The fix that dissolves the *variant* half: promotion.** Instead of choosing a library at run time,
put the kernel's *name* into the **active** library's `GetKernelGuids` table — the *variant* then
rides the 240-byte table (below) rather than which library is mapped, so the op is callable from the
first compile. The promoted library is a **superset** of the shipped one, so it can be
`GC_KERNEL_PATH` for a whole run:

| library | md5 | size | GUIDs for `DEVICE_ID_GAUDI2` |
|---|---|---:|---|
| `libfp4_dequant_kernels.so` (shipped; the promotion never writes it) | `25c54d818a4c60e222720adbc155e741` | 62,624 B | 2 — `fp4_dequant_fwd_gaudi2`, `dsv4_comp_ident_gaudi2` |
| `libfp4_dequant_lut_kernels.so` (promoted) | `abf368253d1433c3a79134863850d901` | 87,704 B | **3** — the two above + `fp4_dequant_lutptr_rc_gaudi2` |

plus a **new op registered in the EXISTING `custom_op` namespace** (`custom_op::fp4_dequant_lut`) —
which is also exactly what {numref}`sec-recipe-boundaries-are-placement-not-op-identity`'s engineering recipe requires, and for a measured reason: the backend
short-circuits on `node.target.namespace == "custom_op"` and clusters the node regardless of what the
shared-layer validator would say, so a defensive new namespace would **cost the co-scheduling**.

**`GetKernelGuids` is per-`DeviceId`, and that is what makes the table a gate.** It is read by calling
the library's own exported function in the same two-call shape the graph compiler uses — query the
count, then fill:

| `DeviceId` | label | GUIDs | ours |
|---|---:|---:|---|
| 1 | GAUDI | 2,021 | `[]` |
| **3** | **GAUDI2** | **3,253** | `['fp4_dequant_fwd_gaudi2', 'dsv4_comp_ident_gaudi2', 'fp4_dequant_lutptr_rc_gaudi2']` |
| 4 | GAUDI3 | 3,358 | `[]` |

All three of ours are present for GAUDI2 and **only** for GAUDI2 — the library's `is_ours()` is
`deviceId == DEVICE_ID_GAUDI2`. **MEASURED.** *(A docstring in the wiring says **3252**; the measured
value is **3253**. The comment is stale and was left alone.)*

**Selection is active three independent ways.** *(a)* The graph compiler's own instantiation
handshake fires for the promoted name — `InstantiateTpcKernel LUT name='fp4_dequant_lutptr_rc_gaudi2'`
→ `18` ("not found, build it") then → `0` (success). *(b)* The load path's own gate reads the
`GetKernelGuids` table rather than trusting the build: `_install_fp4_lut('noguard_floor') -> True`.
*(c)* **The activity falsifier**: an all-zero 240-byte table changes **65,536 of 65,536** block
outputs, so the table flows into the compiled graph as **runtime data** and is not baked in at trace
time. The timing corroborates it — the two *branch* compiles cost **30.17 s and 29.98 s**, while two
new table *values* cost **0.02 s each** because they reuse the compiled graph. **MEASURED.**

**Which variant this checkpoint selects — the mechanism, and the half that is operational.** The
selection runs on the load path: `_prep_compress_caches` → `_check_v4_routed_all` →
`_select_fp4_variant_all`, which calls `decide_and_apply_from_bounds(hi, lo)` and then
`_install_fp4_lut(out["decision"].variant)`. On this checkpoint the
routed-expert scale exponent bytes are `[118, 126]`, so `top_guard_needed=False` (the upper guard's
cheapest firing needs byte 133) and `floor_fix_needed=True` with **zero margin** (byte 118 *is* the
boundary) → **`noguard_floor`**. Both predicates are tight, and the decision logic is **correct, not
defective**. **source read.** *(The single byte-127 element is in the `mtp.` head, which is not
instantiated.)*

**`guarded` means "reproduces the shipped kernel" — and the shipped kernel is the arm with the
defect. "Bit-exact" does not mean "correct".** The shipped decode says so in its own header: below
`t = -3` the two terms of the subnormal branch are each clamped where their *sum* should be rounded,
so the magnitude **FLOORS** to `2⁻⁹`, and at the `t = -3` **exact tie** (true value `2⁻¹⁰`) the code
resolves *away from zero* where RNE — and the HPU's own `cast_to_fp8_v2`, measured — resolve it to `0`
(`src/custom_ops/fp4_dequant/kernels/gaudi2/fp4_dequant_fwd_gaudi2.c`). So the two arms are:

| variant | its 240-byte table | what it is |
|---|---|---|
| `guarded` | md5 `c713d706…` | **reproduces the shipped kernel's `k = −9`, `t = −3` behaviour** (the `±2⁻⁹` floor) |
| `noguard_floor` | md5 `5a1e3296…` | **correctly rounded (RNE)** — `±0` at those cells |

They differ on exactly **2 of 240** cells, both at `k = −9` (nibbles `0x1`/`0x9`), and the
`5a1e3296…` md5 is the one the engine actually installs. **`guard` and `noguard` carry the *same* 240
bytes** — both md5 `c713d706…`, because the guard branch fires only at `t ≥ 15`, outside the table's
`k ∈ [−9, 5]` domain — so the selector's guard half cannot hurt you. The
**`954 of 65,536` difference between the arms is measured against the shipped kernel, and it is a
correctness improvement, not a regression** — it is the floor fix {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free` specifies, and it moves the
decode *toward* the correctly-rounded reference. **MEASURED** for the tables and the 2 cells;
**source read** for the header.

**No environment variable makes the *selector* install `guarded` — and on correctness grounds that is
the right outcome, not a workaround.** (The one way to install it is the env-gated test seam
`DSV4_FP4_LUT_TABLE_VARIANT=guard` — which is **default off**: with it
unset, production behaviour is byte-identical, and it is how the block-test arms above are produced.)
`DSV4_FP4_VARIANT=guard` is consumed by `apply_selection` for the **library**
choice, while the **table** comes from `out["decision"].variant`, which that variable does not
affect — and since the shipped library **is** the `guard` variant, naming it would additionally
repoint `GC_KERNEL_PATH` at the shipped library, which carries **no LUT kernel**, killing the
promotion. The variant the engine selects is the **correctly-rounded** one. **source read.**

**Whether the tie cells are reached is MEASURED — twice, by two independent instruments — and the
answer is yes.** *Established from the checkpoint's own packed bytes:* **1,070** byte-118 groups, of
which **316** carry at least one tie nibble — **1,399** tie nibbles in **23** (layer, expert, tag) pairs,
every one of them `w1`, in layers 34/35/37/39/40 — and at TP=4 (`n_local = 64`, `g = min(n_local, T·K)`) a chunk with **T ≥ 11**
gathers **every** local expert, with all four ranks holding tie-carrying experts (**387 / 562 / 131 /
319** nibbles). The earlier TP=1 test had to **force** the 26 byte-118 experts in; a TP=4 prefill does
not. **But the gather argument alone proves nothing**: `out = (y * gate_wg).sum(0)` and `gate_w` is
exactly `0` for a gathered-but-unrouted expert, so only *routing* reaches. *(a) Routing, from the
model's own dump.* A `HPU_DUMP=1` arm saves the model's own `topk_ids` per layer per rank; reducing it
gives **132,096 routed (token, layer, slot) events** over one prefill forward (T = 128 padded tokens,
43 layers, 6 slots per token per layer), of which **24 are on a tie-carrying expert** — rank1 **16**,
rank2 **4**, rank3 **4**, rank0 **0**. The experts actually hit are layer 35 expert 101 (×14) and layer
39 experts 112 (×1), 81 (×1), 166 (×4), 213 (×4). *(b) Influence.* The `tieprobe` table is `guarded`
except at **exactly the 2 `k = −9` tie cells**, with the magnitude raised from `2⁻⁹` to `240` (≈2¹⁷×);
it moves **all 24 positions** (2746/2746 shared logprob cells, 3/24 token ids,
`max|d| = 1.283638e+01`), starting at position 0. ⇒ The cells are **reached and load-bearing**.
**One new scope statement from the same scan:** it covered all three tags `{w1, w3, w2}`, and **every
one of the 23 tie pairs is in `w1`** — no tie nibble lives in `w3` or `w2`, so the tie enters the model
only through the `w1` (gate) GEMM. **MEASURED.**

**The `guard_floor` mis-mapping — FIXED, with zero effect on this checkpoint.** `VARIANT_DECODE`
(`lut_tables.py`) used to map `"guard_floor"` onto `guarded`, **silently dropping the floor fix** for
a variant whose own predicate says the fix is needed — and **no guard+floor decode existed at all**,
contradicting the design's own rule that the floor fix must be present in **both** `_floor` arms. It
now maps to a real guard+floor decode (a shared `_floor_fixed()` backs both floor-fixing decodes, so
the fix cannot be present in one and absent from the other), whose table md5 is `5a1e3296…` with
**both** `k = −9` cells fixed. **The selected table is unchanged**: this checkpoint still selects
`noguard_floor`, md5 `5a1e3296fa3a6ecf3379b688a18e1540`, so nothing the engine runs today can move.
**source read / MEASURED.**

**The structural answer, and it outranks the fix: the `guard`/`noguard` distinction is meaningless in
the LUT path.** The LUT kernel clamps `k` into `[−9, 5]` (`LUT_K_LO`/`LUT_K_HI` in
`fp4_dequant_lutptr_rc_gaudi2.c`), so `t = exp + k ≤ 14 < 15` and the guard — which fires at
`t ≥ 15` (i.e. `k ≥ 6` at the top code) — **can never fire**. `guard` and `noguard` therefore build
**byte-identical** tables (`c713d706…`). ⇒ For any checkpoint that *needs* the upper guard, the LUT
path is **wrong by construction**, not merely unselected — a `k ≥ 6` group is decoded with the
`k = 5` row. The distinction stays meaningful **only for the arithmetic kernel**, which has no such
clamp and whose decode still carries the guard (`dec_guarded(0x06, 6) = 0x77` vs
`dec_pre_guard(0x06, 6) = 0x78`). ⇒ `guard_floor` was **both mis-mapped *and* unreachable on
the sound path**: any `guard*` variant needs `max_byte > 132`, i.e. exactly `not admitted`, and the
fresh-load upper-bound assertion raises *before* the selection runs. So the defect had **no numerical
consequence in the LUT path in any reachable case today** — but it is a **live trap if the clamp is
widened or a `k ≥ 6` checkpoint is admitted**, which is why it was fixed now rather than when it
bites. **source read.**

**FINDING, not a fix: the range-guard admission check is unsound on the snapshot-restore path.** This
is a **latent** path, not a demonstrated failure — **no checkpoint with such scales has been run
here** — and the code already concedes the gap in prose. The upper-bound assertion lives inside
`_register_v4_routed_packed`, which **returns early when the routed buffers are already filled** —
exactly the snapshot-restore case — while the **selection still runs on restore** (`_check_v4_routed_all`
→ `_select_fp4_variant_all(where="snapshot restore")`) and **takes the bounds itself**
(`_v4_fp4_scale_bounds`, a plain min/max with **no guard**). The lower-bound guard is skipped the same
way: `_v4_fp4_scale_lower_bound` is called only inside `_register_v4_routed_packed`. ⇒ A **restored**
checkpoint with `max_byte > 132` or `min_byte < 118` **selects what the fresh-load path refuses** —
and with `DSV4_FP4_LUT=1` the `[−9, 5]` clamp then yields a **silently wrong finite value** (the
`k = 5` row) instead of the guard's saturation. The code's own comment on the restore path says a
snapshot restore never ran the load-time selection *"nor the two range guards — pre-existing,
deliberately unchanged here"*, so this is a **known-but-unfixed hole, not a discovery**; what is
recorded here is that it is a finding with a stated precondition — a **restored** checkpoint whose
routed-expert scale bytes leave `[118, 132]`. **source read.**

**Block-level safety — and it is a BLOCK, not a model.** `_compute_v4_routed` (the model's own MoE
function) compiled with `torch.compile(fullgraph=True)`, on **real layer-39 checkpoint weights** (all
256 experts), at `H=4096, inter=2048, T=16, topk=6, g=96`, with all **26** byte-118 experts forced
into the gathered set. The output block is `(16, 4096)` bf16 = **65,536** elements:

| arm | table | op taken | vs shipped | differing | `max\|d\|` | `max_rel_vs_maxA` | `max_rel_on_differing` |
|---|---|---|---|---:|---:|---:|---:|
| `A_shipped` | none | `fp4_dequant_fwd_gaudi2` | — | — | — | — | — |
| `B_lut_guarded` | `guarded` | `_FP4_LUT_OP` | **bit-exact** | **0 / 65,536** | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| `C_lut_noguard_floor` | `noguard_floor` | `_FP4_LUT_OP` | divergent | **954 / 65,536** | **2.441e−04** | **1.553e−03** | **2.209e+01** |
| `D_lut_all_zeros` | 240 zero bytes | `_FP4_LUT_OP` | falsifier | 65,536 / 65,536 | 1.572e−01 | 1.000e+00 | 1.000e+00 |

**Quote both relative columns.** `max_rel_vs_maxA = 1.553e−03` is the flattering one — its denominator
is `max|A| = 1.572e−01`, a large output. `max_rel_on_differing = 2.209e+01` is the relative error
**on the differing elements only**, where the output is near zero. The divergence is bounded in
**magnitude** (`max|d| = 2.441e−04`, `rms|d| = 6.669e−06`) and **unbounded in relative terms**. **The
flattering column must not stand alone.** **MEASURED.** At the weight level, straight through the two
ops on the 26 experts' real `w1` (**218,103,808** bytes): `guarded` **0 differ**,
`noguard_floor` **1084 differ** — exactly the **1084** engaging tie weights in those experts' **842**
byte-118 groups. **MEASURED.**

**The divergence is confined to the `k = −9` floor fix — and it is the fix {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free` asks for.** The two
tables differ on **2 of 240** cells, both at `k = −9`, nibble codes `0x1` and `0x9` (the `t = −3`
tie): the `guarded` table emits `0x01`/`0x81` (the shipped ±2⁻⁹) where `noguard_floor` emits
`0x00`/`0x80` (±0). That is precisely the **subnormal-floor correction** {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free` specifies as *not
fixed*, and **the variant this checkpoint's scale bounds select is `noguard_floor`**. **MEASURED.**
*Consequence for anyone promoting a LUT: **a promoted LUT needs a table per variant.** The 240-cell
table **is** the variant's specification, so two variants cannot share one table — and the table is a
runtime op input, so nothing about it is checked at build time.*

**The cost, and its scope — read this next to the safety result.** The flagged `lutptr` arm with
`-mllvm --pre-RA-sched=vliw-td` at `[4096,2048]` measures **17.794 µs / 1885.7 GB/s** against the
shipped kernel's **68.553 µs / 489.5 GB/s** — a composed **3.853×** — landing at **77.6 %** of the
box's measured **2.431 TB/s** peak (`n = 60`, `warm = 5`, 3/3 reps identical to ≤0.06 µs, one process,
arms interleaved, and the three control arms reproducing the archived module-0 numbers to 0.13 %).
The flag moves the **bundle** count (**38.25 → 20.75** per iteration) and leaves the **vector-op**
count (**14.2 → 14.5**) and the instruction count (**24.75 → 25.75** non-NOP) where they were —
**scheduling headroom, not arithmetic headroom** ({numref}`sec-headroom-and-the-4-that-was-never-there`'s lever, applied to the LUT arm). **MEASURED.**
**The 3.853× is KERNEL-LOCAL — one kernel body at one shape `[4096,2048]` — and it is NOT a
model-level speedup.** The whole-model counterpart is measured below and is **1.1337× on the decode
step** and **1.358× on the prefill step**; the dequant is a small share of a 43-layer step, so the
3.853× does not survive to the model. Both numbers are real; they are **different quantities**, and
the 3.853× must never be read as "the model got 3.853× faster".

> The **3.853×** was timed on the **`lutptr`** arm and the bit-exactness on the **`guarded`** arm, but
> a static census of both listings shows them to be **the same kernel** — identical in every column
> (**20.75 bundles/iter, 14.5 vector ops, hr 1.431** — the same census; the `3616 B` of `.text` is
> measured on the timed listing only, and identical counts imply identical length) — because the
> 240-byte table is a **runtime op input** and cannot change the schedule. Read what "bit-exact" means
> here: the `guarded` arm is bit-exact **to the shipped kernel — which is the arm that reproduces the
> `k = −9` tie defect** ({numref}`sec-promoting-a-custom-kernel-variant-the-library-is-the-interfa`); the correctly-rounded arm is **`noguard_floor`**, and that is the one
> the engine installs. **What remains untimed *at the kernel level* is the `noguard_floor` table
> itself** — a **0.02 s** swap on the same compiled graph, not a safety margin; end to end it **is**
> timed below (`noguard_floor` 0.0817 s vs `shipped` 0.0927 s). On the **timed** distribution every
> arm is bit-exact against the shipped kernel, and on the exhaustive domain `lutptr` differs from it
> by **384 of 8,192** cells — the pre-existing pre-guard difference, **not** a `vliw-td` effect (the
> diff counts are identical for both schedules).

**Whole-model decode at TP=4 — the run that closes {numref}`sec-the-unknown-register` item 21, and it is bit-exact.** *Five arms,
one engine process each, **four modules held simultaneously** (`HABANA_VISIBLE_MODULES = 0,3,6,7` —
**not** one of the vendor's recommended 4-Gaudi combinations; {numref}`sec-setting-habanavisibledevices-inside-a-container-that-already`), the
W0-anchor config (TP=4, EP, `max_model_len` 2048, fp8 quant, bf16 KV), a **cold per-arm recipe cache**,
and `hl-smi` confirmed at the **768 MiB baseline with no compute processes** immediately before every
launch.* One fixed prompt of 35 real tokens padded to the model runner's `('prompt', 1, 128, 0)`
bucket, greedy, 24 decode steps, twice per arm, `logprobs=128`; decode-step medians over the **46
pooled steady steps** (2 × 23). **MEASURED.**

| arm | table md5 | token ids vs `shipped` | logprob cells | `max\|d\|` | decode-step median | prefill step |
|---|---|---|---:|---:|---:|---:|
| `shipped` (baseline) | — | — | — | — | 0.0927 s | 0.6659 s |
| `guarded` | `c713d706…` | **24/24 identical** | **0/3072** | **0.000000e+00** | 0.0818 s | 0.4903 s |
| `noguard_floor` (**the default**) | `5a1e3296…` | **24/24 identical** | **0/3072** | **0.000000e+00** | 0.0817 s | 0.4925 s |
| `zeros` (activity falsifier) | `cea67ffa…` | 2/24 | 740/740 | 1.327644e+01 | 0.0822 s | 0.4904 s |
| `tieprobe` (sensitivity probe) | `e34cdee7…` | 21/24 | 2746/2746 | 1.283638e+01 | 0.0822 s | 0.4957 s |

`max|A| = 1.806262e+01`, and for **both** bit-exact arms `max_rel_vs_maxA = 0` and
`max_rel_on_differing = 0`. Same-process control in every arm: `meas1` vs `meas2` = 24/24 token ids and
0/3072 cells, `max|d| = 0`.

**The end-to-end numbers, with their scopes — and they are 1.134× / 1.358×, not 3.853×.** The
whole-model decode-step speedup is **1.1337×** (`guarded`) / **1.1347×** (`noguard_floor`); those
multiples come from the **unrounded pooled medians** (`0.092696` / `0.081765` / `0.081692 s` over the
46 pooled steps), not from the 4-dp medians printed above (`0.0927 / 0.0818 = 1.1333`). The prefill
step is **1.358×** / **1.352×** — the **measured-request-#1** ratios; the second measurement gives
**1.3538×** / **1.3634×**. The **3.853×** (above) is a **kernel-local** ratio on the dequant
kernel alone at `[4096,2048]`; the dequant is a small share of a 43-layer step, so the two figures are
**different quantities** and the 3.853× must not be read as a model speedup. Nor is this a benchmark:
one prompt, `max_num_seqs = 1`, so these are end-to-end **step walls**, not throughput, and the prefill
figure has **n = 2**. **MEASURED.**

**Both real tables are bit-exact to the shipped path at model level — so the default is not merely
"safe enough", it is exact.** `guarded` and `noguard_floor` each reproduce `shipped` on 24/24 token ids
and **0 of 3072** logprob cells with `max|d| = 0`. The tie cells are **reached and load-bearing** (24
routed tie events in one prefill forward; the amplified `tieprobe` table moves 24/24 positions), so the
honest statement is: **the `2⁻⁹ → 0` floor fix is a real, reached correction whose effect is below the
model's bf16 output resolution** — *not* that the cells were never hit, and *not* a safety margin.
**MEASURED.**

**Selection and activity, counted from the artifact.** The load path printed
`[v4-fp4-lut] LUT path ACTIVE: variant=… md5=… kernel=fp4_dequant_lutptr_rc_gaudi2` **four times per
LUT arm** (one per worker) with that arm's expected md5; the graph compiler's own handshake
`InstantiateTpcKernel LUT name='fp4_dequant_lutptr_rc_gaudi2'` fired **192×, 96 of them `-> 0`**; and
`InstantiateTpcKernel OURS` fired **0×** (the shipped `fp4_dequant_fwd_gaudi2` was not instantiated in
the LUT arms, which is what the LUT branch replacing it predicts). *Both counters come from the
`[fp4_wrapper]` diagnostic, which is emitted **only** under `FP4_WRAPPER_DEBUG=1` — so a zero from an
arm that did not set it is a claim about the instrument, not about the kernel ({numref}`sec-the-porting-checklist` item 23).* The
`zeros` falsifier moves **22/24 tokens and 740/740 cells**, which is what makes "selected" mean "and
doing something". **MEASURED.**

**On the restored scales the selector picks `noguard_floor` on every rank, in every arm.** The scales
are byte `[118, 126]` on ranks 0/2 and `[118, 125]` on ranks 1/3, so `top_guard_needed=False` and
`floor_fix_needed=True` (zero margin on the boundary byte 118) ⇒ **all four ranks print
`=> VARIANT: NOGUARD_FLOOR`**, in the `shipped` arm as well. **MEASURED.**

**The test seam used to produce these arms is default-off, provably inert, and not the shipping
mechanism.** `_install_fp4_lut` in `src/vllm-gaudi/vllm_gaudi/models/deepseek_v4.py` is the only `src/`
file touched; with **neither** env var set, the `else` branch executes the pre-edit line unchanged, and the
`noguard_floor` arm ran with `DSV4_FP4_LUT_TABLE_VARIANT` **unset** and installed exactly
`5a1e3296fa3a6ecf3379b688a18e1540` — the same md5 the builder produced before the edit. **If a
different variant should ship, that is a change to the decision logic, and the seam must not be how it
is selected.** **MEASURED / source read.** *(No line numbers for that file: it is under active edit and
this seam is uncommitted, so the symbol — not a line — is the stable anchor. The archived report that
first recorded the seam keeps its own line numbers: an archive is a record of what was true when it was
written; this manual is the living document.)*

*Artifact: `Archive/by-date/2026-10-13/fp4-lut-promotion-safety/REPORT.md` and its logs
(`logs_device_probe.txt:4-14`, `:50-61`, `:93-97`, `:102-109`, `:138-150`;
`logs_lut_model_safety.txt:46-55`, `:62-66`, `:71-73`; `logs_lut_tables.txt:4-6`;
`logs_variant_gate.txt:76-78`, `:87`, `:112`, `:122`). The variant semantics, the tie census and the
latent defects: `Archive/by-date/2026-10-13/variant-decision-semantics/REPORT.md` §1–§4. The 3.853×
timing and its bundle/vector-op census: `Archive/by-date/2026-10-13/fp4-lutptr-vliw/REPORT.md` §1–§2.
The late-write evidence: the archived `fp4-e2e-variant` report's `[latewrite] wiring verdict = applied`
and `THE FP4 OP DID NOT RUN: … synStatus=synStatus 26` probe output. **The whole-model TP=4 arms, the
routing measurement and the selection evidence:
`Archive/by-date/2026-10-13/fp4-tp4-model-safety/REPORT.md` — its VERDICT (the five-arm table), §2 (the
end-to-end numbers), §4 (routing and influence), §5 (the selection/activity counts), §6 (the seam) and
§7 (device hygiene); the reductions are `compare.py`, `tp4_decode_compare.py`, `tie_scan.py`,
`reduce_routing.py` and the JSONs `shipped.json`, `guarded.json`, `noguard_floor.json`, `zeros.json`,
`tieprobe.json`, `tie_experts.json`, `routing.json` in the same bundle.***

*The two code fixes and the restore-path finding:
`Archive/by-date/2026-10-13/fp4-code-fixes/REPORT.md` — {numref}`sec-the-three-engines` the late-write reproduction on the
unmodified tree, {numref}`sec-the-dma-subsystem-eight-tids-four-cores-five-dram-sram-lanes` the restructure onto the `vllm.general_plugins` hook, {numref}`sec-the-op-engine-map` the acceptance run
(the loaded path read from `/proc/self/maps`, both ops executing), {numref}`sec-the-compilation-model-static-shapes-specialized-integers` the pre-fix-vs-fixed
blind-spot pair, {numref}`sec-memory` the ordering guard, {numref}`sec-the-objects-and-the-one-word-that-matters`–{numref}`sec-recipe-boundaries-are-placement-not-op-identity` the `guard_floor` mapping and the structural
answer, {numref}`sec-region-strategy-breaks-coalescing-and-the-specialization-cou` the restore-path finding. Logs: `accept_before_fix.txt`, `accept_after_fix.txt`,
`blindspot_before_after.txt`, `late_promotion.txt`, `variant_mapping_before.txt`,
`variant_mapping_after.txt`, `lut_tables_after.txt`, `gate_variant_selection_after.txt`, with
`MANIFEST.md5` over the bundle's 44 files and the pre-fix module copies in its `backup/`. Every
pre-fix line number in that report is the archive's own record; the manual cites the symbols.*
