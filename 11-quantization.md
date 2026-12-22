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
**unrecoverable**. *({numref}`sec-what-the-device-s-fp8-actually-is-settled` — what the device's fp8 actually *is* — was carried as an open question in the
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

It has been tested in one process, on one code set, in one run: **the MME and the TPC decode all 256 codes identically**, with the same 14-code mismatch set — and `e4m3fnuz` is excluded on the MME twice over, because it reads `0x76` as 224 (fnuz would be 112) and `0x80` as 0 (fnuz would be NaN). **⇒ The format statement needs no engine qualifier**, and the guard's byte set `0x78–0x7E` / `0xF8–0xFE` is confirmed for **both** engines. That is the sentence a port needs.

**And the decode is invisible to engine attribution**: the fp8 decode happens **inside the GEMM node** — a post-graph dump shows the `MME GEMM ['hfloat8','hfloat8'] → ['bf16']` node consuming fp8 operands **directly, with no intervening cast node**, not a TPC pre-pass. So no engine-attribution pass can ever see this decode, and one would have reported *"MME, no fp8 cast"* and been **silently wrong**.

**Measurements:** the decode/encode sweep that settled the format, the MME-versus-TPC byte comparison with its calibration gates, the CPU-torch-versus-HPU `E=15` table, and the provenance of each probe — {numref}`Evidence %s <ev-fp8-format>`.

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

**Source read and corroboration:** the vendor C++ that selects the bias at run time, the vendor documentation and `neural_compressor` that corroborate the range — {numref}`Evidence %s <ev-fp8-bias>`.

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

- **Poison on any HPU decode: `0x78–0x7E` and `0xF8–0xFE` — 14 codes.** The whole `E=15` bin is reserved, with `M == 0` → ±inf and `M != 0` → NaN. **This set is for the DEFAULT bias (7)** — a port that selects another bias has a different reserved bin ({numref}`sec-what-the-device-s-fp8-actually-is-settled`).
- **NOT poison:** `0x7F` / `0xFF` — NaN in `e4m3fn` *and* NaN on the device, so they **agree** and are not mismatches; `0x80` — the device reads it as `±0.0`, exactly as `e4m3fn` does; and everything else, where the two agree on every `|v| ≤ 240`.
- **The largest *finite* code on the HPU is `0x77` = 240**, which is also what the platform's own activation encoder (`cast_to_fp8_v2`) **saturates** to. **240 is the right saturation target, not the format's nominal 448** — a bound taken from the CPU dtype's `max` would be ~1.9× too high and would admit the very bytes this section warns about.
- **Any fp8 reasoning done from CPU byte behaviour is reasoning about the wrong decoder.** CPU `e4m3fn` treats the whole `E=15` bin as *finite* (up to 448) and reserves only `0x7F` for NaN; the HPU reserves the entire bin. A port that validates its fp8 handling on CPU — or that reasons from `torch.finfo(torch.float8_e4m3fn)` — computes the **wrong poison set**, and will be **confident** about it, because the wrong set is internally consistent and the CPU never objects.

**Measurements:** the device decode of every disputed byte, the CPU-versus-HPU comparison, the encoder's saturation codes, and the engine-independence sweep — {numref}`Evidence %s <ev-fp8-format>`.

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

(sec-the-conversion-and-the-wrapper-that-implements-it)=
### The conversion, and the wrapper that implements it

The standard conversion that makes checkpoint fp8 valid on Gaudi 2 multiplies **fp8 weights by 0.5** and **fp32 scales by 2.0**. The real (dequantized) value is preserved while the fp8 bit pattern is **range-fitted into the device's representable range** — the checkpoint's top bin (`0x78–0x7E` / `0xF8–0xFE`, {numref}`sec-what-the-device-s-fp8-actually-is-settled`) is moved out of the device's reserved `E=15` bin.

**It is NOT an `e4m3fn → e4m3fnuz` format conversion** — see the warning in {numref}`sec-what-the-device-s-fp8-actually-is-settled`. **It is a compensation for the DEFAULT exponent bias (7)**; a port that selects another bias needs its own analysis.

See [`examples/10-porting/fp8_scale_adjustment.py`](examples/10-porting/fp8_scale_adjustment.py) for
the annotated wrapper logic.

**Measurements:** the conversion's provenance and the wrapper that implements it — {numref}`Evidence %s <ev-conversion>`.

(sec-the-order-criticality-read-this-twice)=
### The order-criticality — READ THIS TWICE

**The halving is safe by LAYOUT, not by design.** It works **only** because it happens on a
**host/checkpoint tensor**, before the value ever meets the device decoder.

**On an HPU tensor, the same expression is a NO-OP that PRESERVES THE POISON.** The HPU-side variant of the `× 0.5` line leaves inf/NaN bytes in the stored weights, and the poison is **unrecoverable**:

1. `inf * 0.5 == inf` and `nan * 0.5 == nan`;
2. the post-decode map is **many-to-one** with nothing downstream inverting it — `0x79–0x7E` all decode to NaN, so a re-encode cannot tell them apart;
3. **`0x78` is a fixed point** of the poison — `0x78 → inf → ×0.5 → inf → 0x78` — so iterating the scale does not help.

A dequant built as `decode × scale` is poisoned **whatever the output dtype**.

**⇒ The guard must be STRUCTURAL: assert that the `× 0.5` is applied to a *host/checkpoint* tensor.** That is the property that actually prevents the hazard. **A code-value scan is NOT a substitute** — it is **data-dependent** (a tensor whose `amax` < 256 passes even on the broken path), **ambiguous** (`0x7F` is a legitimate `e4m3fn` NaN and `0x78` a legitimate checkpoint code, so it cannot distinguish a genuine NaN from a collapse), and **detect-only and too late**. Keep it as a cheap **backstop** if you like — but the checkpoint legitimately contains the poison bytes, so a scan can never be the thing that *prevents* the hazard.

**Measurements:** the HPU-side no-op, the surviving inf/NaN bytes, and the three reasons the poison is unrecoverable — {numref}`Evidence %s <ev-order-criticality>`.

(sec-the-e8m0-expert-scale-raw-uint8-bug-and-its-fix)=
### The e8m0 expert-scale raw-uint8 bug — and its fix

- Some MoE checkpoints store the **e8m0 expert scales as raw `uint8` bytes** (to preserve them for a vendor-specific path), rather than as a real float. Those bytes hit the conversion's `else` branch — the `* 2.0` meant for fp32 scales — and are **corrupted**.
- **Fix: before the conversion, if `loaded_weight.dtype == torch.uint8`, decode `2 ** (byte - 127)` into a real scale.** Then the `× 2.0` applies correctly. Route the decode through a helper that **RAISES on byte 255** rather than pasting the one-liner — that one-liner is wrong at that byte, and this load path is one of the live sites ({numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free`).
- **Do NOT** re-add CPU dequant/requant hacks, and **do NOT** force the MoE onto a different execution path. The native path works once the expert scale bytes are decoded.
- **The generalisation for a port: a weight-loading wrapper must be *dtype-aware*, and "scale" tensors in a checkpoint can arrive as raw exponent bytes.** Inspect every scale tensor's dtype at load and handle the byte case explicitly.

**Measurements:** the raw-`uint8` corruption and the fix's sites — {numref}`Evidence %s <ev-e8m0-uint8>`.

(sec-fp4-fold-the-scale-and-the-layout-becomes-free)=
### fp4 — fold the scale, and the layout becomes free

For MXFP4 expert weights:

- **The per-32-group e8m0 scale is an exact power of two**, so it is **folded into the fp8 exponent** inside the dequant kernel (it adds `k` to the exponent field). The emitted fp8 operand is then **scale-free**, which is exactly what `fp8_gemm_v2` requires ({numref}`sec-the-operand-contract-this-is-what-a-fused-producer-must-sati`).
- **Folding it is not optional if you want to use `fp8_gemm_v2`** — the op has no 2-D block-scale input.
- **The output layout is a chunk interleave**: the kernel emits `o0` = the **even** 64-byte chunks of the dequantized row and `o1` = the **odd** chunks; the `cat` places them at columns `[0, C)` and `[C, 2C)`. Equivalently, `cat([o0, o1], -1)` is a flat element interleave re-chunked by `[even, odd]`. The inverse, which a port writing an oracle needs:

  ```
  o0  == interleave.view(R, -1, 64)[:, 0::2, :]     # forward: o0 = the EVEN 64-byte chunks
  perm = [0, 4, 1, 5, 2, 6, 3, 7]                   # inverse (nW = 8): interleave from cat([o0, o1])
  #      [0, 2, 4, 6, 1, 3, 5, 7]  is WRONG
  ```

  **When a layout disagrees with your oracle, check your inverse before you indict the kernel.** A mis-derived inverse made a *correct* implementation look wrong, and the wrong conclusion is the one that got written down.

**Measurements:** the layout derived from the device and verified at six shapes, the inverse permutation, and the bit-exactness sweep against the contract oracle — {numref}`Evidence %s <ev-fp4-fold>`.

#### The exponent fold was UNCLAMPED — **FIXED**, APPLIED to the tree, and reviewed

The kernel folds the scale by **adding `k` to the exponent field** and does **not** clamp the upper
end. Two ways that could bite: the folded exponent `t = exp + k` reaching **15** (the reserved bin,
{numref}`sec-what-the-device-s-fp8-actually-is-settled`) would emit a **poison byte**, and `t ≥ 16` would overflow the 4-bit exponent field into the
sign bit. **We checked whether it can actually happen, and it cannot — on this checkpoint.**

**The fix, as applied.** A **load-time assertion as the primary defence** (zero runtime cost) plus **a magnitude saturation to `0x77` as belt-and-braces**, both in the tracked kernel. The assertion is written on the scale **value**, which is the form the loader has in hand: `max(scale) ≤ 2⁵ = 32.0` ⇔ exponent byte `≤ 132` ⇔ `k ≤ 5` ⇔ `t ≤ 14`. It converts a silent corruption into a loud load-time failure, and it **can fail** (verified). **Limitation, accepted:** it lives at **one caller**, which is why the kernel clamp is there as belt-and-braces rather than instead of it.

**The clamp's cost is real and is NOT predicted by the instruction-count slope** — the added instructions sit on the decode's **dependency chain**, not in parallel issue slots. **A safety fix for a *latent* defect that sums to milliseconds per step deserves an explicit decision, not a reflex.** Both defences are in place; reverting the clamp is one patch reversal plus a rebuild.

**⚠ The lesson to carry: a green test is not evidence about the thing you think it tests.** Both defects in this section were **live in shipped code behind a passing test**. For any gate you write on a format, a layout or a decode:

**(a)** run it against the *unfixed* code and require it to fail — if it cannot fail, it is not a gate; **(b)** compare against a reference that consumes **all** the inputs; **(c)** check the *layout* assumption explicitly, because a wrong layout assumption makes every byte mismatch and hides a real pass; **(d)** prefer a **structural** check over a value check, because a value check moves with the data; and **(e)** never let the expected value be produced by the code under test — `got == want` is a self-consistency check, not a test.

**Measurements:** the exhaustive scale-byte scan, the clamp's cost at three shapes, the exposure calculation, the status block, the review's three findings, and the test arms that make RED and GREEN come from one binary — {numref}`Evidence %s <ev-fp4-clamp>`.

#### The OTHER end of the fold — the subnormal FLOOR, and it is not guarded

The upper clamp guards `t = exp + k` **above**. The same expression is unguarded **below**, and the subnormal branch is where it shows: the two terms are clamped **separately** where their *sum* should be rounded, so for `t <= -3` the true value is below one unit of `2⁻⁹` and the correctly-rounded answer is `0`, while the kernel's sum floors at 1 (or 2).

**What it is — a bounded magnitude overshoot, not a poison.** The fold is bit-exact everywhere except the subnormal floor (`t <= -3`) and the `k ≥ 119` wrap: **0 poison bytes and 0 sign flips**. The absolute error is bounded (`|kernel − true| ≤ 2⁻⁸`) and the relative error is **unbounded**; it is **strictly per-cell**, so one bad scale cannot poison a whole tensor here; and it is **silent** — the output is a plausible number and the shipped gate passes. The device's own `cast_to_fp8_v2` disagrees with the kernel's tie-break too.

**Exactness boundary: `k >= -8`** (exponent byte `>= 119`, scale `>= 2⁻⁸`). This checkpoint reaches `k = -9` (byte 118).

**The guard to add** is a load-time `raise` (not a silently-passing assertion) at `min scale >= 2⁻⁹`, i.e. exponent byte `>= 118`, `k >= -9`, costing **0 ms/step**. **It must NOT mirror the top-end assertion**: the *exactness* bound `2⁻⁸` would refuse to load this checkpoint. The right threshold is the *tie* threshold, `2⁻⁹` — the line at which the kernel is never worse than a tie. **It has ZERO margin on this checkpoint.**

**No guard fixes a live weight**: a guard only *refuses* inputs; it cannot change how a permitted input is computed. The tie weights need the kernel's subnormal rounding changed (`(t >= -2) ? sub : ((t == -3) ? mterm : 0)`), coordinated with whoever holds the kernel. The two are **not alternatives**.

**⇒ A one-sided guard is a claim about the other side**, and *"unreachable on this checkpoint"* needs the checkpoint's histogram **of the right population**.

**Measurements:** the 4,096-cell table, the per-`k` floor profile that makes the threshold choice decidable, the reachability scan, and the status — {numref}`Evidence %s <ev-fp4-floor>`.

#### The e8m0 hand decode was WRONG at byte 255 — **FIXED** and reviewed

The e8m0 format is defined by the **OCP Microscaling Formats (MX) specification §5.4.1** (public:
the OCP MX v1.0 specification PDF,
`https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf`):

> "E8M0 is an unsigned exponent-only scale format with bias 127. **A finite encoded byte `b` in
> `[0, 254]` represents `2 ** (b - 127)`; `0xFF` is reserved for NaN.**"

**Our hand decode `2 ** (b − 127)` is wrong at exactly one byte**: it returns a finite value for `b = 255`, where the format says **NaN**. Torch's own `float8_e8m0fnu` is right and a hand-rolled decode is wrong.

- **The fix**: route every decode site through **one helper**, use `torch.float8_e8m0fnu` where it can, and **raise** on byte 255 rather than propagating NaN or substituting a finite value. Rationale: a NaN scale is unambiguously a corrupt checkpoint, the load path's job is to fail loudly, and **never substitute a finite value** — that converts a detectable data error into a wrong number.
- **The dtype can be used for the *conversion*** even though `is_supported_type` rejects it for **allocating** an HPU tensor: `bytes.view(torch.float8_e8m0fnu).float()` works and gives NaN for 255. Prefer the dtype (it cannot drift) with a guarded arithmetic fallback.
- **A pattern sweep finds the *spelling* you searched for, not the pattern.** Widen the search to the arithmetic the pattern implies (`exp2`, `ldexp`, `2.0 **`, `<< 23`). Keep a **structural AST check** so the pattern cannot reappear outside the helper — and remember such a check matches one spelling only.
- **The refusal's blast radius is the whole load.** The guard is on the whole tensor, so one `0xFF` byte anywhere in a multi-gigabyte scale population aborts the load of the entire model. Prefer a **NAMED** exception, report the offending indices (not just the count), and give the operator a switch.
- **Why hand-roll at all**: two fp8-family dtypes are unusable on this stack — `float8_e4m3fnuz` is rejected outright by `is_supported_type` ({numref}`sec-what-the-device-s-fp8-actually-is-settled`) and the `e8m0` dtype is likewise not usable through this path. **When the platform gives you no supported dtype for a format you must read, you own the decode's correctness.**

**Measurements:** the byte-255 definition checked against `torch.float8_e8m0fnu`, the four sites the sweep found, the review's findings, and the status block — {numref}`Evidence %s <ev-e8m0-byte255>`.

**Don't pre-dequantize at load.** Converting fp4 → fp8 at load time **doubles the weight bytes** (0.5 → 1 B/value), and the routed buffers no longer fit: on a 96 GB card with 12.3 GB free it is **HBM-blocked**.

**Read only the routed experts.** Reading the 6 routed experts of 64 local is **10.7×** less traffic than reading **all 64 local** experts, and against {numref}`sec-the-materialised-traffic-model-and-why-you-must-not-trust-it`'s materialised path the fused read of the 6 routed experts is **12.9×** less while the fused read of **all 64 local** experts collapses to **1.21×**. *This is the single check that decides whether a fused-expert optimisation is worth anything.*

**Measurements:** the pre-dequantize HBM arithmetic and both traffic comparisons, with the corrected statement of which pair each ratio belongs to — {numref}`Evidence %s <ev-traffic-model>`.

(sec-the-materialised-traffic-model-and-why-you-must-not-trust-it)=
### The materialised-traffic model — and why you must not trust its biggest number

| stage | read GB | write GB | total GB |
|---|---:|---:|---:|
| gather packed fp4 | 3.25 | 3.25 | 6.49 |
| gather fp32 scales | 0.81 | 0.81 | 1.62 |
| kexp build | 0.81 | 3.25 | 4.06 |
| dequant kernel | 6.49 | 6.49 | 12.99 |
| **`torch.cat([o0,o1])`** | 6.49 | 6.49 | **12.99** |
| `fp8_gemm_v2` weight read | 6.49 | 0 | 6.49 |
| **BEFORE total** | **24.35** | **20.29** | **44.64** |

**The profiler trace carries no byte counts, so this is a shape × call-count MODEL, not a measurement.** It is consistent with the trace's DMA busy but not verified by it.

**And its single largest component — `torch.cat`, 12.99 GB, 28 % of the total — is UNCORROBORATED**: the only cat-attributed device ops are about **12× below** what that volume needs at 2 TB/s. **Do not build a doctrine on it, and do not quote it as a measurement.**

**Measurements:** the stage model, the DMA cross-check, and the cat term's shortfall — {numref}`Evidence %s <ev-traffic-model>`.

(sec-the-vendor-mxfp4-fused-op-is-it-a-drop-in-for-a-new-model)=
### The vendor MXFP4 fused op — is it a drop-in for a new model?

**The op.** `torch.ops.hpu.mixture_of_experts.mxfp4_fused_weights` is a vendor fused MoE for packed MXFP4 weights: it takes packed `uint8` weights plus `uint8` E8M0 scales and does the dequantisation, the two expert GEMMs, the activation and the routing **inside one op** — the fused alternative to the six materialising stages of {numref}`sec-the-moe-path-is-six-materialising-stages-not-four`. Our tree wraps it at `src/vllm-gaudi/vllm_gaudi/extension/ops.py` (`VllmMixtureOfExpertsOpMXFP4`, which passes `permuted_weights=True` hardcoded and selects the `bias_*` variant purely on `has_bias`).

**The question it answers** is *"can we adapt the stock fp4 builtin to our model?"* — and the answer is not yes-or-no: it is a **table of axes, each pass / fail / not tested**, from an op-level unit probe (one HPU, no model, no vLLM). An axis that was not tested is marked as not tested, never as a failure. **Bridge line numbers in the evidence are pinned to `gaudi-pytorch-bridge` v1.24.1**; a check against `master` lands about 20 lines later.

**Measurements and the conformance table:** the transparent-GEMM readout and its harness bug, the nine axes, the `synStatus 26` readings, and the pinned revision — {numref}`Evidence %s <ev-vendor-op>`.

**`synStatus 26` / "Current graph is nullptr" is NOT diagnostic either** — it records **that a graph compile failed, and nothing more.** A device experiment shows what it actually tracks: whether the requested **kernel name is present in the active library's GUID table**. The GC never calls `InstantiateTpcKernel` for a missing name — the failing step is a lookup *before* instantiation — the error surfaces at the next `synchronize()` rather than at the op call, and **no log at the default level names the missing kernel**. Never read it as "the shape was wrong", "the dtype was wrong" or "the library was wrong": it says a lookup failed, not what failed. What settles the *cause* is the GC's own log at a raised level (`LOG_LEVEL_GC`).

**Measurements:** the GUID probe's arms and the log search that shows the missing name is never emitted at the default level — {numref}`Evidence %s <ev-synstatus-26>`.

#### The other face of `synStatus 26`: the message TEXT is the handle, and it names the node

The GUID-lookup mechanism above is one cause. **`synStatus 26` is `synFail`** — a generic failure in
the status enum (`synapse/include/synapse_common_types.h`, where `synInvalidArgument = 1`,
`synUnavailable = 24`, `synInvalidTensorDimensions = 25`, `synFail = 26`) — so the number alone can
never be diagnostic. What *is* diagnostic is the **message text**, and one form of it carries more
than the paragraph above suggests.

**On a parallel port of this model** the message is `synGraphCompile: Invalid Node Params! Node name: n_aa`, `synStatus 26`, raised at a `synchronize()` flush point — with a cause that was **not** a missing kernel. *(The in-place copy into an offset view with a mixed dtype, its A/B, and the caveat that the attribution rests on one A/B: {numref}`Evidence %s <ev-synstatus-26>`.)*

**The message has two forms, and the suffix tells you which constructor fired** — the vendor
header is `synapse/src/infra/types_exception.h`, `InvalidNodeParamsException`:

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
**eager** graph's own name generator (the vendor header is
`synapse/src/eager/lib/eager_graph.h`, `NameBuilder`): prefix `n_`, then **two base-16 letters** (`a`–`p`), starting at `n_aa` for id 0. So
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
1.24.2 is not established here**, and the one place the snapshot and the shipped binary disagree is the
pass-level message text (`Graph optimization failed! Got SynapseException: {}` in the snapshot,
`Graph optimization failed pass: {}` in the binary) — which is why the binary is quoted above and
the snapshot is not. **The `n_aa` decode is an inference from that snapshot, not a symbol read:** it matches the snapshot's
generator format exactly (and the name is identical on all four ranks and across repeats, as a
per-graph counter starting at zero would be), but `NameBuilder` is a header-only class, so there is
no symbol in the shipped binary to confirm it against. *(A vendor-source enumeration of the 1.24.2 throw sites would settle it; **we could not obtain one
during this work**, so that is "could not consult", not "no evidence".)*

**And do not over-generalise this caveat.** The dump-directory `synStatus 26` failures elsewhere in
this manual — {numref}`sec-the-instrument-dumppostgraphs` trap 1 and {numref}`sec-where-to-look-things-up-yourself` — are **not** in this class: they rest on
their own controlled A/B evidence and carry **distinct corroborating symptoms** of their own
(`rename failed after 3 retries … errno: 2`, i.e. positive evidence about a missing path, alongside
`size mismatch after 3 retries … expected 29855 got 0`), so they **stand as measurements**. This caveat is
about `synStatus 26` read as a *cause* on its own; it is not a general retraction of every
`synStatus 26` in the chapter.

#### ⚠ TRAP 1 — one out-of-range scale NaNs the ENTIRE layer, not one channel

**This is the single most important porting fact in this subsection.**

With exactly **one** channel carrying an overflowing weight and the other 127 channels exactly `0.0`, the probe channel returns `+inf` and **all** the benign outputs return NaN: the down-projection GEMM computes `0 × inf = NaN`, so there is **no per-channel containment**. **The op has no guard on the scale.** Contrast our own path, where the analogous failure is *bounded*: the stack refuses `0xFF` at load and asserts a bound on the max scale ({numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free`), and the kernel saturates to the fp8 ceiling. On the vendor op a bad checkpoint scale is **global** — the whole layer output becomes NaN, not one weight. **And byte 255 is not refused either**: even a weight of exactly `0.0` at byte 255 returns NaN, which requires the *scale* to be non-finite.

⇒ **Before choosing this op, histogram the real scale tensors.** On our own checkpoint the byte ranges make byte 255 unreachable — which is exactly why the guard is cheap to keep and easy to lose.

**Measurements:** the whole-layer NaN, the byte-255 arm, the absent guard, and the checkpoint's own byte ranges — {numref}`Evidence %s <ev-vendor-op-traps>`.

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

**It does not.** The declared `block_size` is a no-op for E8M0 indexing: the scale *shape* is what is enforced, and by a compile-time failure rather than a runtime check.

**Measurements:** the discriminating sweep and the per-arm verdicts — {numref}`Evidence %s <ev-vendor-op-traps>`.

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

Over the region **both output formats can represent**, the two ops are **not bit-identical**: our e4m3 output grid **floors** magnitudes below `2^-9` to `2^-9` and **rounds within the binade**, so `1.5 × 2^-9` lands on `2^-8` — a factor of **4/3**. And the vendor decode **flushes subnormals to zero** where our kernel floors to its own fp8 subnormal minimum. **Both are wrong; they are wrong differently.** There are zero arithmetic disagreements outside our fp8 representability, so this is a **format limit, not an arithmetic error** — but it is real and it means the two ops are **not interchangeable at small magnitudes**.

**⇒ "Adapt the builtin" is not a drop-in even where the formats agree.**

**Measurements:** the differing cells, their exact values, and the subnormal-flush arms — {numref}`Evidence %s <ev-vendor-op-exact>`.

#### What to check before adopting

Adopt the vendor op **iff all six hold.** Anything else is a rewrite or a rejection, not a config
change.

1. **Its activation matches the model's.** This op is plain SILU with no clamp, and the clamped path is **unreachable through it**. A model that clamps the gate/up is **not** a candidate — and this check alone rejects DSv4F, whose spec is `silu(clamp(gate, max=10)) · clamp(up, ±10)`.
2. **Its gate/up layout matches the checkpoint's.** The non-bias path is **halves**; the checkpoint must be `cat(w1, w2, dim=0)`. An interleaved checkpoint does not fit — and the mismatch is *silent* in the sense that the op still returns a plausible number, wrong by an order of magnitude. Verify it; do not assume it. *(Scope: the NON-BIAS op only. The `bias_*` / GPT-SwiGLU path is a different op and its split is not established.)*
3. **Every scale in the checkpoint is provably in range.** There is **no runtime guard**. The first byte that can overflow is **253**, not 248: `6 × 2^(b−127) > bf16 max ⇔ b ≥ 253`, which first bites at nibbles 6/7/14/15. One such byte turns the **entire layer output** into NaN. Histogram the real scale tensors first, and check byte 0 for the flush-to-zero.
4. **The input is bf16.** fp16 / fp32 do not compile.
5. **A 32-wide block matches the checkpoint's quantisation.** `block_size` is inert; the *shape* of the scale tensor is not, and any column count other than `ceil(cols/32)` fails to compile.
6. **The tolerance budget accepts an IEEE-±inf-vs-saturation difference at the top of the range.** Ours saturates at the 240 ceiling; the vendor overflows to `±inf`. Both preserve the sign — that is the only thing they agree on up there.

**Measurements:** the axis-by-axis table behind these six, and the DSv4F clamp census — {numref}`Evidence %s <ev-vendor-op>`.

**The one-line version:** *the vendor op is a drop-in only for a bf16-input, SILU, no-clamp, block-32
MXFP4 model whose scales keep every `|weight| ≤ bf16 max`.*

#### Performance: measured, but NOT like-for-like — do not quote a ratio

A microbenchmark exists and is deliberately **withheld as a ratio**. The vendor number is for its **whole fused op** (routing + two GEMMs + the activation); ours is for **`fp4_dequant` alone** at the same packed size — so a naive ratio would be misleading in the vendor's favour by an unknown factor. The honest statement: the fused op is cheap; our dequant alone is the same order; and **the GEMM term is not measured here**. **A like-for-like chain benchmark is not yet built.**

**Measurements:** the two microbenchmark numbers and their scope — {numref}`Evidence %s <ev-vendor-op-perf>`.

**What this probe does not establish** — the GPT-SwiGLU clamped path's on-device semantics, whether the byte-255 scale is `inf` or `NaN`, the flush-to-zero mechanism, multi-expert correctness, the like-for-like cost, and the cost at the production shape and expert count — is tabulated in {numref}`Evidence %s <ev-vendor-op-open>`.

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

**That write could not work, and the failure was not loud.** The worker fixes its kernel database at its **first HPU op**, and the load path reaches the write ~40 s later, so it landed **too late**. With `GC_KERNEL_PATH` at the image default the wiring's `too_late` detector was **blind** — it filtered `/proc/self/maps` against a list that **deliberately excludes the image default** — so it **reported `applied`**, wrote a path nothing would read, and the run died at the first fp4 compile with `synStatus 26`.

**Both halves are fixed, and the ordering is now structural rather than "usually true".** The install moved off the load path onto `register_utils()`, the **`vllm.general_plugins` hook**, which runs at `WorkerWrapperBase.init_worker` — **before `init_device` and before any `torch.compile`** — so the variable is set before the first HPU op *by construction*. It is env-gated on `DSV4_FP4_LUT=1` and non-fatal. With the promotion in effect the load path **writes nothing**. The detector now **includes** the image default, and `kernel_db_fixed()` is the honest "an HPU op has already run" test the load path consults; a late install still happens (a later-spawned worker inherits it) but is now **loud**.

**⇒ The blocker was the late write, not the GUID gap.** The GUID gap is a **separate, one-line** fix, and it only matters at `DSV4_COMPRESSOR_OP=1`: the single-GUID arm libraries bind one GUID where the shipped library binds two. At the default `DSV4_COMPRESSOR_OP=0` it is **inert**. The promoted library does not have the gap at all.

**Measurements:** the reproduction on the unmodified tree, the acceptance run, the ordering measured in a real serving process, and the end-to-end engine decode — {numref}`Evidence %s <ev-lut-promotion>`.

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

All three of ours are present for GAUDI2 and **only** for GAUDI2 — the library's `is_ours()` is `deviceId == DEVICE_ID_GAUDI2`.

**Selection is active three independent ways.** *(a)* The graph compiler's own instantiation handshake fires for the promoted name — `InstantiateTpcKernel LUT name='fp4_dequant_lutptr_rc_gaudi2'` → `18` ("not found, build it") then → `0` (success). *(b)* The load path's own gate reads the `GetKernelGuids` table rather than trusting the build. *(c)* **The activity falsifier**: an all-zero 240-byte table changes **every** block output, so the table flows into the compiled graph as **runtime data** and is not baked in at trace time — and the timing corroborates it (two branch compiles cost ~30 s each while two new table *values* cost 0.02 s, because they reuse the compiled graph).

**Measurements:** the GUID table by `DeviceId`, the three-way selection evidence, the falsifier and the compile timings — {numref}`Evidence %s <ev-lut-promotion>`.

**Which variant this checkpoint selects.** The selection runs on the load path: `_prep_compress_caches` → `_check_v4_routed_all` → `_select_fp4_variant_all`, which calls `decide_and_apply_from_bounds(hi, lo)` and then `_install_fp4_lut(out["decision"].variant)`. On this checkpoint the routed-expert scale exponent bytes sit at the bottom of the admitted range, so `top_guard_needed=False` and `floor_fix_needed=True` with **zero margin** on the boundary byte → **`noguard_floor`**. Both predicates are tight, and the decision logic is **correct, not defective**.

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

They differ on exactly **2 of 240** cells, both at `k = −9` (nibbles `0x1`/`0x9`), and the `noguard_floor` md5 is the one the engine actually installs. **`guard` and `noguard` carry the *same* 240 bytes** — because the guard branch fires only at `t ≥ 15`, outside the table's `k ∈ [−9, 5]` domain — so the selector's guard half cannot hurt you. The difference between the arms is **a correctness improvement, not a regression**: it is the floor fix {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free` specifies, and it moves the decode *toward* the correctly-rounded reference.

**Measurements:** the table md5s, the differing cells, and the header that states the shipped kernel's floor — {numref}`Evidence %s <ev-lut-promotion>`.

**No environment variable makes the *selector* install `guarded`** — and on correctness grounds that is the right outcome, not a workaround. The one way to install it is the env-gated test seam `DSV4_FP4_LUT_TABLE_VARIANT=guard`, which is **default off**. `DSV4_FP4_VARIANT=guard` is consumed by `apply_selection` for the **library** choice, while the **table** comes from the decision object, which that variable does not affect — and since the shipped library **is** the `guard` variant, naming it would additionally repoint `GC_KERNEL_PATH` at the shipped library, which carries **no LUT kernel**, killing the promotion. **If a different variant should ship, that is a change to the decision logic, and the seam must not be how it is selected.**

**Whether the tie cells are reached is answered twice, by two independent instruments — the checkpoint's own packed bytes and the model's own routing dump — and the answer is yes.** Tie nibbles exist in the checkpoint, a prefill routes tokens to tie-carrying experts, and an amplified `tieprobe` table moves every position that routes to them. **One scope statement from the same scan: every tie pair is in `w1`** — no tie nibble lives in `w3` or `w2`, so the tie enters the model only through the gate GEMM.

**The structural answer, and it outranks the fix: the `guard`/`noguard` distinction is meaningless in the LUT path.** The LUT kernel clamps `k` into `[−9, 5]` (`LUT_K_LO`/`LUT_K_HI`), so `t = exp + k ≤ 14 < 15` and the guard **can never fire** — `guard` and `noguard` build **byte-identical** tables. ⇒ For any checkpoint that *needs* the upper guard, the LUT path is **wrong by construction**, not merely unselected. The distinction stays meaningful **only for the arithmetic kernel**. `guard_floor` was both mis-mapped and unreachable on the sound path, and now maps to a real guard+floor decode backed by one shared `_floor_fixed()`.

**FINDING, not a fix: the range-guard admission check is unsound on the snapshot-restore path.** The upper-bound assertion lives inside `_register_v4_routed_packed`, which **returns early when the routed buffers are already filled** — exactly the snapshot-restore case — while the **selection still runs on restore** and takes the bounds itself (`_v4_fp4_scale_bounds`, a plain min/max with no guard); the lower-bound guard is skipped the same way. ⇒ A **restored** checkpoint with `max_byte > 132` or `min_byte < 118` **selects what the fresh-load path refuses** — and with `DSV4_FP4_LUT=1` the `[−9, 5]` clamp then yields a **silently wrong finite value** instead of the guard's saturation. **Precondition: a *restored* checkpoint whose routed-expert scale bytes leave `[118, 132]`.**

**Measurements:** the tie census from the packed bytes, the routing reduction, the influence probe, the variant tables, the two code fixes and the restore-path finding — {numref}`Evidence %s <ev-lut-promotion>`.

**Block-level safety — and it is a BLOCK, not a model.** `_compute_v4_routed` (the model's own MoE
function) compiled with `torch.compile(fullgraph=True)`, on **real layer-39 checkpoint weights** (all
256 experts), at `H=4096, inter=2048, T=16, topk=6, g=96`, with all **26** byte-118 experts forced
into the gathered set. The output block is `(16, 4096)` bf16 = **65,536** elements:

**Quote both relative columns.** The divergence is bounded in **magnitude** and **unbounded in relative terms**: the flattering relative column's denominator is `max|A|`, a large output, while the relative error **on the differing elements only** — where the output is near zero — is the honest one. **The flattering column must not stand alone.**

**The divergence is confined to the `k = −9` floor fix** — precisely the subnormal-floor correction {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free` specifies as not fixed — and the variant this checkpoint's scale bounds select is `noguard_floor`.

*Consequence for anyone promoting a LUT: **a promoted LUT needs a table per variant.** The 240-cell table **is** the variant's specification, so two variants cannot share one table — and the table is a runtime op input, so nothing about it is checked at build time.*

**Measurements:** the block-level arms, the weight-level byte counts, the two tables' differing cells — {numref}`Evidence %s <ev-lut-promotion>`.

**The kernel-local speedup is not a model-level speedup.** The flagged `lutptr` arm measures **17.794 µs / 1885.7 GB/s** against the shipped kernel's **68.553 µs / 489.5 GB/s** — a composed **3.853×** at `[4096,2048]`, landing at **77.6 %** of the box's measured peak. The flag moves the **bundle** count and leaves the **vector-op** and instruction counts where they were: **scheduling headroom, not arithmetic headroom** ({numref}`sec-headroom-and-the-4-that-was-never-there`'s lever, applied to the LUT arm).

**The 3.853× is KERNEL-LOCAL — one kernel body at one shape — and it is NOT a model-level speedup.** The whole-model counterpart is **1.1337× on the decode step** and **1.358× on the prefill step**; the dequant is a small share of a 43-layer step, so the 3.853× does not survive to the model. Both numbers are real; they are **different quantities**, and the 3.853× must never be read as "the model got 3.853× faster".

**Measurements:** the timed arms, the bundle/vector-op census, and the scope of each ratio — {numref}`Evidence %s <ev-lut-promotion>`.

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

**Whole-model decode at TP=4: both real tables are bit-exact to the shipped path at model level** — five arms, one engine process each, four modules held simultaneously, a cold per-arm recipe cache, one fixed prompt, greedy. `guarded` and `noguard_floor` each reproduce `shipped` on 24/24 token ids and **0 of 3072** logprob cells with `max|d| = 0`; the `zeros` and `tieprobe` arms are the falsifiers that make "selected" mean "and doing something".

**The end-to-end numbers, with their scopes: 1.134× / 1.358×, not 3.853×.** The decode-step speedup is **1.1337×** (`guarded`) / **1.1347×** (`noguard_floor`) from the unrounded pooled medians; the prefill step is **1.358×** / **1.352×**. Nor is this a benchmark: one prompt, `max_num_seqs = 1`, so these are end-to-end **step walls**, not throughput, and the prefill figure has **n = 2**.

**So the default is not merely "safe enough", it is exact.** The tie cells are **reached and load-bearing**, so the honest statement is: **the `2⁻⁹ → 0` floor fix is a real, reached correction whose effect is below the model's bf16 output resolution** — *not* that the cells were never hit, and *not* a safety margin.

**Measurements:** the five-arm table, the pooled medians, the selection and activity counts, and the byte ranges the selector sees on every rank — {numref}`Evidence %s <ev-lut-promotion>`.

**The test seam used to produce these arms is default-off, provably inert, and not the shipping mechanism.** `_install_fp4_lut` in `src/vllm-gaudi/vllm_gaudi/models/deepseek_v4.py` is the only `src/` file touched; with **neither** env var set, the `else` branch executes the pre-edit line unchanged. *(No line numbers for that file: it is under active edit and the seam is uncommitted, so the symbol — not a line — is the stable anchor.)*

**Measurements:** the seam's inertness, and the artifact list this chapter's promotion evidence comes from — {numref}`Evidence %s <ev-lut-promotion>`.
