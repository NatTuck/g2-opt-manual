# The C-major (N-innermost) fp4 dequant route — MEASURED, value-verified, **BANKED, NOT WIRED**

**Status: BANKED / UNWIRED. This is not a landed change and nothing here is installed.**
`deepseek_v4.py` is **UNEDITED**; the wiring module is **inert** (env-gated on
`DSV4_FP4_CM`, default `0`, and **no shipped module imports it** — verified by a `--no-ignore`
`rg`), and as of 2026-10-14 it is **archived rather than in the tree**, at
`Archive/by-date/2026-10-14/vllm-gaudi-dsv4-fp4-cm/` (`dsv4_fp4_cm.py` + a README) — **restore it
from there before running the two harnesses below**, which import it by name.

**Built by** `fp4-jrg-layout`, 2026-10-14. **Banked by** `bank-cmajor-route`, 2026-10-14 —
record-keeping only: no device work, no re-run, no `src/` edit, frozen `.so`s untouched.

**Primary sources (read these, not this note, for the evidence).**
`Archive/by-date/2026-10-14/fp4-layout-probe-cm/` (200 kB) —
`REPORT-CM.md` (the route + the order search + the first census),
`REPORT-CM-ADDENDUM.md` (the residual → 5 harness bugs → **RESOLUTION**, and the census re-run),
`REPORT-CM-MEASURED.md` (the wall-clock ablation, and **Addenda 2–3**: the axis sweep, the
per-byte gap, the three refuted mechanisms),
`probe_fix.py` / `probe_split.py` (the value probes), `census2.py`, `arms_cm_v2.json`,
`test_cm_equiv.py` (the GEMM pre-flight), `time_dequant_calls.py`, `sweep_axes.py`,
`time_kernels_alone.py`, the final kernel `fp4_dequant_cm_gaudi2.c`, and all logs.
The **excluded** order `(j,r,g)` is quantified in the sibling
`Archive/by-date/2026-10-14/fp4-layout-probe/REPORT.md` §1.

---

## 0. One paragraph

The shipped dequant materialises the exponent: `repeat_interleave(16)` expands each per-16-byte
e8m0 exponent to byte granularity, and on the compiled graph that expand costs **four DMA nodes**
(`transpose_before` + `DmaBroadcast` + `memcpy` + `transpose_after`). It exists only because the
kernel's 256-lane **vector spans the packed-byte axis**, so the exponent must be addressable per
byte. **Move the vector axis to N** — i.e. store the packed experts in **C-major memory order with
N innermost** — and the exponent for 256 consecutive N values at one packed byte is a contiguous
256-byte load from the **un-broadcast** `[G,N]` exponent. The materialisation disappears (the *read*
does not shrink). The operand layout is then absorbed into the GEMM **descriptor** and the whole
expand family goes to **zero** DMA nodes. That is the route. It is **value-exact**, it removes
**−16.840 GB/step** of traffic, it is worth **~3.5 ms/step measured** — and it is **not installed**,
because the same workstream's own accounting put it at ~4 % of wall while the KV-slab item is
**45.2 %** of the port's traffic (§3.1.4). It is banked here so the measurement is not lost.

## 1. What it does

- **Memory order:** `(g, j, r)` — the packed-byte axis `c = g*16 + j` **outer**, the operand's
  **N axis innermost**. `(j, g, r)` is a **tie by construction**: both make N the contiguous axis, so
  the GC descriptor is `[N,C]` either way and the dump cannot distinguish them. `(g,j,r)` was chosen
  on "fewest moving parts in the consumer", which is a *logical* choice, not a byte count — the
  report says so rather than pretending the criterion decided it.
- **Kernel:** a **new** kernel `fp4_dequant_cm_gaudi2.c` (built under new names; the frozen `.so`s are
  never written), differing from the frozen one in exactly three ways:
  1. the **256-lane vector spans N** (dim0 = N), not the packed-byte axis;
  2. the exponent is indexed **per packed byte at `c>>4`**, reading the **1/16-size un-broadcast**
     exponent (the read volume is unchanged — only the materialisation goes);
  3. **`dst_lo` = the lo decode, `dst_hi` = the hi decode** — no `unpack`, so the parity stays in K
     and the pair concatenates along the packed-byte axis into a row-major `[2C, N] = [K, N]` operand.
- **K order:** `k = 2c + split` (byte-major, split innermost) is the packed activation's **natural
  (byte, nibble)** order, and `torch.stack([dst_lo, dst_hi], dim=1).view(g, 2C, N)` is a **free
  view** — so under this relabelling the activation needs **no** scatter. In the *shipped* K order
  the same fact is a K permutation (see §3).
- **What is left on the path:** one `DmaTranspose`, `transpose/transpose/298_0`, rois = 3,
  **3,146 B / 0.0039 µs per call** — the `[1,4096]` **activation** permutation. `DmaBroadcast` **0**,
  `DmaMemcpy` **0**.
  *(Minor unreconciled point, immaterial at ≤0.0005 ms/step: the as-built arm leaves that 3,146-byte
  activation node, while the wiring module's docstring records a pairing under which even it is a free
  view. The archive does not reconcile the two; whoever wires this should settle it.)*

## 2. The order that does NOT work — and it is a loss, not a saving

**`(j, r, g)`** (the order in the original brief) puts the **N axis *between* the K components**, so
the dequant's output is neither K- nor N-contiguous and **no** relabelling makes it a row-major GEMM
operand. The model must then transpose the whole 50 MB/call output, and the GC executes that as
**2 `DmaTranspose` at 48.3247 µs each (201.3 MB/call)** — **1.30× the time and 1.54× the bytes of the
entire four-node expand family it would remove**: net **+9.13 GB/step and +2.88 ms/step of DMA**.
*(Source: `Archive/by-date/2026-10-14/fp4-layout-probe/REPORT.md` §1, sibling artifact.)*

**Lesson worth carrying: a layout change must be priced through the whole consumer, not only through
the kernel being rewritten.** The brief's arithmetic was right about the *operand loads* (where
`(j,r,g)` does make both loads contiguous) and never priced the layout end-to-end through the GEMM
operand and the output.

## 3. Value — exact, and it is a proof, not a fit

| probe | result |
|---|---|
| both kernels vs their **analytic** models, `probe_fix.py`, over **25,165,824** positions | **100.0000 %** on every output plane (`o0`, `o1`, `dst_lo`, `dst_hi`), 0 mismatches |
| geometry independence | 100.0000 % at **C = 256 and C = 2048** ⇒ the `ell`/`par` model is geometry-independent and the 256-byte block wrap is confirmed at C = 2048 |
| **byte-identical operands under a proven K permutation** | `0 differing of 25,165,824` on **both** `s_sh = 0` and `s_sh = 1`, 240 distinct values — **discriminating** negative control |
| end-to-end GEMM equivalence (`M_CM_GEMM`, `arms_cm_v2.json`) | **0.0** |

The identity, **proved** rather than asserted:

```
W_sh[n, s_sh*C + c]  ==  W_cm[ par(c)*C + (blk + ell(c) + 32*s_sh), n ]

ell(c) = 64*((c%256)//64) + (c%64)//2
par(c) = (c%64) % 2
blk    = 256*(c//256)
```

a **bijection onto [0, 2C)** — **4096/4096** at C = 2048, also checked at 256 and 512 — with a broken
negative control. **The CM's split *is* the shipped parity, and the CM's byte index is exactly the
byte the shipped kernel reads.**

**Provenance warning (carried forward from the workstream):** five harness bugs (H0–H4) preceded this
result, and two of the earlier "negative controls" were **degenerate** — one comparison was a
tautology (both sides built from the same gather) and another was **vacuous** (fp8 cast to `int16`
with `.to(torch.int16)` truncates; both sides collapsed to all zeros). **A vacuous pass is worse than
a failure. Verify the control fires *before* trusting the pass, and compare fp8 outputs as BYTES**
(`.view(torch.uint8)`), never `.to(int16)`.

## 4. Traffic — **−16.840 GB/step**, confirmed on TWO independent instruments

| arm | nodes | `DmaBroadcast` | `DmaMemcpy` | `DmaTranspose` | bytes/call | µs/call (predicted) |
|---|---:|---:|---:|---:|---:|---:|
| `A_CTL` shipped (**positive control**) | 45 | **1** | **1** | **2** | **130,547,712** | **74.2973** |
| `B_CTL_PRE` (**negative control**) | 28 | 0 | 0 | 0 | — | — |
| `L_CM_ROUTE` (producer transposes inside) | 37 | 0 | 0 | 2 | 3,149,874 | 1.5141 |
| **`L2_CM_ROUTE_NATIVE`** (scales stored `(g,r)`) | **34** | **0** | **0** | **1** | **3,146** | **0.0039** |

- **Instrument 1 — the node census.** All four expand-family nodes are **gone** in the route arms.
  `A_CTL` **reproduces the model's own four nodes to 16 significant figures**
  (`1.5101481958762886 / 24.462371134020618 / 24.162371134020617 / 24.162371134020617`), so the
  census **can fail**; `B_CTL_PRE` gives 0 DMA, so the zero is a real absence, not a blind spot.
  The fix to the kernel (`dst_lo` was never written) left the census **unchanged**.
- **Instrument 2 — a wall-clock ablation at the model's own shapes** (`time_dequant_calls.py`).
  `SHIPPED` vs `SHIPPED_NOEXPAND` use the **same op, same kernel, same shapes, same output
  assembly**; the only difference is whether `repeat_interleave` runs inside the compiled call. So the
  difference **is** the expand: measured **68.1 / 83.8 µs (mean ≈ 76)** against the four nodes'
  **74.2973 µs** — **agreement to ~3 % on the mean**.
- **⇒ The −16.840 GB/step attribution is confirmed and trustworthy.** Net bytes: **−130,544,566 B per
  call** (130,547,712 − 3,146) at **129 calls/step** (3 weights × 43 layers).
- **What is *not* confirmed by instrument 2:** the *saving*. The ablation validates the **removal**,
  not the wall-clock freed — see §5 and §6.
- **`L_CM_ROUTE`'s first `DmaTranspose` is not part of the route.** It is *exactly the shipped
  `transpose_before_0`* (same shape, same 3,145,728 B, same `dma_expected_duration` to 16 s.f.) and it
  exists **only because the exponent producer was spelled `E.transpose(0,1).contiguous()` inside the
  region**. Store the scale buffers `(g, r)` at load time and it is **zero**.

## 5. Time — **3.53–3.58 ms/step MEASURED** (figure of record: 3.55–3.58)

| run | `SHIPPED` µs/call | `C-MAJOR` µs/call | **ROUTE = shipped − c-major** | ×129 |
|---|---:|---:|---:|---:|
| run 1 (10 warm-ups only — **a warm-up artefact**) | 141.421 | 129.281 | 12.140 | 1.566 |
| run 2 | 140.103 | 112.735 | **27.368** | **3.530** |
| run 3 | 139.372 | 111.694 | **27.678** | **3.570** |
| run 6 | 139.402 | 111.637 | **27.765** | **3.582** |

`SHIPPED` is very stable (139.4–141.4); `C-MAJOR` settles at ~112 after run 1.

**Two provenance caveats, recorded rather than smoothed:**
1. The workstream's figure of record is "**3.55–3.58 ms/step across five runs** (27.4 / 27.5 / 27.8 /
   27.5 / 27.8 µs/call)". **The archive's logs support three non-warm-up runs, not five** —
   `timedq2.log` (27.368), `timedq6.log` (27.765) and the run-3 column in `REPORT-CM-MEASURED.md`
   (27.678); `timedq3.log` is a **failed invocation** (`time_dequant_calls.py 500` passed as a
   filename, rc = 2). The low end from the archived logs is **3.53**, not 3.55. Every recovered value
   is the same magnitude, so the conclusion is unaffected — but the "five runs" cannot be
   reconstructed from the archive.
2. **This is the dequant CALL at the model's own shapes (g = 6, N = 2048, H = 4096, C = 2048,
   G = 128), not a step time.** No serve, no request plan, no certified window. The step-time A/B was
   never taken.

**`−9.584 ms/step` is SUPERSEDED and must NEVER be quoted as a measured number.** It is the graph
compiler's `dma_expected_duration` for the four nodes (74.2973 µs × 129) — i.e. **one cost model
predicting both sides**, with no trace anywhere in the workstream. The measurement contradicts it by
**~2.7×, in the unfavourable direction**: the prediction assumed the removed DMA was free wall-clock,
and it was not — the expand's DMA was **already overlapped with the TPC kernel**. Arithmetic:
`76 (removed) − 27.4 (net) ≈ 49 µs/call` is the C-major kernel plus its assembly costing **more**
than the LUT kernel it replaces.

## 6. The structural residual — three mechanisms tested, all REFUTED

**First, a self-correction to the workstream's own headline.** "The C-major kernel is 1.7× slower per
byte" compared `LUT op + cat` against `CM op + stack` — kernel-plus-a-50-MB-copy against
kernel-plus-a-50-MB-copy, which is not a kernel comparison. Kernel to kernel, same real shapes, same
volume (`time_kernels_alone.py`, 500 iters):

| | µs/call | GB/s out |
|---|---:|---:|
| **LUT op ALONE** | 72.798 / 77.390 / 79.477 | 633–691 (~9 % spread) |
| **CM op ALONE** | 94.761 / 94.843 / 94.913 | **531** (very stable) |

**⇒ 1.19–1.30×, gap ~15–22 µs/call** (not 1.7×).

| mechanism | verdict |
|---|---|
| **1. loop unroll** | **A REAL BUG, FIXED, +1.5 % — NOT THE CAUSE.** `#pragma unroll 4` sat on a degenerate `for (int j = 0; j < 1; j++)` wrapper, so the pragma landed on a loop that runs **once** and the loop over the packed-byte axis ran **un-unrolled** while the frozen kernel unrolls its equivalent 4×. Fixed (pragma moved; wrapper deleted): **523 → 528 GB/s**. A genuine defect, **kept** — but it is not the gap. |
| **2. the exponent read volume / load count** | **BUILT, CORRECT, AND BUYS NOTHING.** `widthStep = 16` makes each TPC's width range group-aligned, licensing the 1/16-load hoist the kernel's own header *claims* and never had (1 exponent load per 16-byte group instead of per byte). **Correct** — all value probes 100.0000 %, byte-exact, both controls firing — and it buys **nothing**: 94.761 vs 94.913 µs/call, inside run-to-run noise. The redundant loads were already **L1 hits**. **REVERTED**; the simpler kernel has no correctness coupling to the index-space granularity, and the source records the experiment. |
| **3. the index-space grid** | **REFUTED** by a constant-work sweep (`sweep_axes.py`, work held at N·C = 25,165,824). Final sweep (`sweep2.log`): `(8,3072)` 95.005 / `(16,1536)` 95.632 / `(24,1024)` 95.637 / `(32,768)` 95.460 / `(48,512)` 95.395 µs/call — **flat to 0.66 %** from one extreme to the other, and the census arms' grid is the *fastest*, not the slowest. (The pre-fix sweep in `sweep.log`, quoted in `REPORT-CM-MEASURED.md` Addendum 2, is 96.458→97.337, flat to 1.1 % — same conclusion.) The hypothesis that the census's clean node count was hiding a grid problem is **dead**, and **no fix was built for a cause measurement had excluded**. |

**⇒ The residual ~1.2× is the price of the C-major memory order itself**, not of anything changeable
without abandoning the order — and the order is what removes the expand. **The gap is not where the
missing time is:** closing it entirely takes the route from ~27.5 to ~45 µs/call, i.e. **3.58 →
~5.8 ms/step** — still far short of the predicted 9.584, because **the prediction counted the REMOVED
work while only the on-critical-path part is recoverable.** The union rule, one level down.

## 7. What wiring needs — and the one-time cost, which is BOUNDED, NOT MEASURED

Wiring = **the model-side edit + three data movements**:

1. **a model-side edit in `deepseek_v4.py`** — **not made**, and it is what blocks everything;
2. **a one-time load-time transpose of the packed weights to C-major** (`repack_cmajor`:
   `[n,R,C] → [n,C,R]`). Moves **34 GB/rank ⇒ 68 GB/rank of traffic**, once. **Bounded, NOT measured:**
   ≈**34–38 s/rank** at the box's 1.775–2.028 TB/s band. It must also be carried by (or re-applied at)
   the **snapshot restore**, so first-boot cost is a one-time ≈34–38 s/rank **plus** whatever the
   snapshot path adds. **Do not report this as a measured bound — it is not measured.**
3. **the exponent producer** — store the scales `(g, r)` at load time (removes `L_CM_ROUTE`'s
   `transpose_before`, 3,145,728 B/call); and
4. **the activation** — see §1 (free view under `2c+split`; ≤3,146 B/call otherwise).

The wiring module is already written and inert, and as of 2026-10-14 it is **archived** at
`Archive/by-date/2026-10-14/vllm-gaudi-dsv4-fp4-cm/dsv4_fp4_cm.py` — enablement `DSV4_FP4_CM=1` (plus
`DSV4_FP4_LUT=1` so the LUT table and the variant selection come from the model's own plumbing,
`DSV4_FP4_EXT=<path>` for the CM extension — a **superset** of the frozen one, so it must be the
**only** fp4 extension loaded — and `GC_KERNEL_PATH` → `libfp4_dequant_cm_kernels.so`).

**The blocker found on the pre-flight, and it is not the route's fault:** `test_cm_equiv.py` stopped
on **`fp8_gemm_v2 is not yet supported on HPU`** at **M = 1** inside a `torch.compile(fullgraph=True)`
region — the *same* obstacle the manual's **§3.3.4** records (a 2-D call satisfying all four clauses,
still rejected; **which argument it objects to was NOT isolated**). **So the step-time A/B is
unblocked by the route's own work and blocked by the operand contract.** Budget for bisecting the
arguments before assuming the wiring is a pure layout change.

**Still open, carried forward:**
- the one-time transpose is **unexercised** (needs the wiring);
- `synStatus 26` — a bare **2-argument** `torch.compile` wrapper around the new op failed to compile
  while the 4-argument arms compiled and ran. **Unexplained** (`REPORT-CM-ADDENDUM.md` §1 anomaly 1).
  *(The companion NaN anomaly **was** explained: H0 — `dst_lo` was never written, so stale fp8 bytes
  reached the GEMM. One store added; the NaN is gone.)*
- `fp8_gemm_v2`'s acceptance criteria are **narrower than the manual's §3.3.4 contract implies**.

## 8. Why it was BANKED rather than landed

The payoff is **~4 % of wall** (3.53–3.58 ms/step against the 86.957 ms/token metric of record —
see §11 for a framing note), while the **KV-slab staging span** is **20.3172 GB/step = 45.2 % of the
port's traffic** and is the largest single removable item (manual §3.1.4 / §3.6.5). **The KV-slab item
was judged the better target**, so the route was recorded rather than wired.

## 9. Never quote these

| do not quote | why |
|---|---|
| **−9.584 ms/step** | a `dma_expected_duration` **prediction**, superseded by measurement (~2.7× too big, in the unfavourable direction). **Never as a measured number.** |
| **"the per-byte gap is 1.7×"** | corrected to **1.19–1.30×**; the 1.7× compared kernel+copy against kernel+copy. |
| **any "recovered X ms/step" claim for this route** | the step-time A/B was never taken. The measured thing is the **dequant call** (27.4–27.8 µs/call). |
| **the one-time transpose as a bound** | it is **bounded, not measured**, and it is not reported as a bound. |
| **"the expand's removal frees 9.6 ms/step"** | the removed work was 74.2973 µs/call *predicted* / ~76 µs *measured*; the **freed** amount is 27.4 µs/call, because the expand's DMA was already overlapped with the TPC kernel. |
| **"the axis assignment is the bug"** | refuted by a constant-work sweep flat to 0.66 %. |

## 10. Artifacts and md5s

```
scratch/fp4-cm-build/                     the new kernel + glue + build_cm.sh (working tree)
  kernels/gaudi2/fp4_dequant_cm_gaudi2.c   the final kernel source
  libfp4_dequant_cm_kernels.so             the built library
Archive/by-date/2026-10-14/fp4-layout-probe-cm/   the frozen record (200 kB, all of the above + logs)
Archive/by-date/2026-10-14/fp4-layout-probe/      the (j,r,g) exclusion + arms B/G/H/J
```

| object | md5 |
|---|---|
| **`libfp4_dequant_cm_kernels.so`** (final library — built 16:17, measured 16:18) | **`21c2fad18c156892101d11e4dcfbe8a6`** |
| `fp4_dequant_cm_gaudi2.c` (final **source**) | **`66f08b8875d49aa33e5c636a4e07b49b`** |
| frozen, shipped `libfp4_dequant_kernels.so` | `25c54d818a4c60e222720adbc155e741` — **unchanged** |
| frozen, promoted `libfp4_dequant_lut_kernels.so` | `abf368253d1433c3a79134863850d901` — **unchanged** |

> **Provenance correction to the archive.** `REPORT-CM-MEASURED.md` Addendum 3 labels
> `21c2fad18c156892101d11e4dcfbe8a6` as "final kernel `fp4_dequant_cm_gaudi2.c` md5". **It is the
> built LIBRARY's md5, not the source's** — the source is `66f08b8875d49aa33e5c636a4e07b49b`, and both
> the archive copy and the working-tree copy hash to it. Recorded here so a future reader does not
> "fail to reproduce" a source hash. Intermediate library md5s seen during the session
> (`bb0ebaa833d25438d00309152943ad35`, then `f9c486b6c4134021cf602cf2a7405f85`) are **superseded** by
> the final one above.

## 11. Framing notes (this note's own arithmetic, marked as such)

- **"~4 % of wall":** 3.53–3.58 ms/step against the **86.957 ms/token** metric of record
  (`notes/decode-path-synthesis.md` §1a) = **4.06–4.12 %**; against the **66.135 ms** device union it
  is **5.3–5.4 %**. The "**~4.6 %**" in the banking brief **could not be reproduced from any figure in
  the workspace** and is therefore **not** recorded as fact here.
- **All `µs/call`, `ms/step`, `GB/step` and node-count figures above are MEASURED** unless the row says
  *predicted* / `dma_expected_duration`. **The shipped-side 74.2973 µs / 16.841 GB/step / 9.584 ms/step
  are predictions** (the graph compiler's own cost model) — they are validated as an *attribution* by
  the §4 ablation to ~3 %, but they are not trace measurements, and **no trace exists anywhere in this
  workstream**.
