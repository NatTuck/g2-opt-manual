# Evidence — Iteration

This is the evidence file for {doc}`/09-iteration`. It carries the measurements, provenance tables,
source reads, experiment narratives, and the UNKNOWN / dead-end registers that the main chapter
cites. Every number in the main chapter has a pointer here.

(ev-boundary-arithmetic)=
## The recipe-boundary arithmetic, measured

**Device work across recipes is serial.** The evidence is an identity, not a correlation: the 110
per-recipe busy sets **partition `merged`** — **66.135 ms** of per-recipe unions against
`merged` = **66.1399 ms**, a **0.007 %** difference ({numref}`sec-the-device-time-decomposition-for-orientation-dsv4f`,
{numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that` rule 1). That identity is
why a span's union can be *added* to the other recipes' unions to predict the step, even though
summing **event** durations is illegal.

**The wall tracks the union of device occupancy:** `wall = 21.724 + 0.996812 · merged`
(R² **0.999931**, {numref}`sec-the-two-term-relation`).

**Where it fails, with the numbers:**

- **A cut inside a recipe.** The removal frees its leave-one-out, which is **23–66 %** of the union
  on the rows {numref}`sec-the-device-time-decomposition-for-orientation-dsv4f` measures. You will
  over-predict by up to **4×** (the manual's "the union overstates what a removal buys, by
  1.5–4.3×").
- **A change that alters the host cost per submission.** The `a = 21.7 ms` term is *outside* the
  span.

*(The slope `0.996812` is not validated out-of-sample and rests on one pair of runs —
{numref}`sec-the-caveats-and-they-are-the-point-of-this-section` caveat 1. Quote it with that. The
proportionality is robust; the third digit is not.)*

---

(ev-first-span-dsv4f)=
## The worked example's first span — the numbers

From the run behind {numref}`sec-the-real-model-40-layers-256-experts-89-4-attributed`
(`Qwen3.6-35B-A3B-FP8`, one card, decode):

| source line | engine union |
|---|---|
| `hpu_fused_moe.py:756:…patched_fused_moe_forward…` | **TPC 27.7 ms, MME 21.2 ms** |
| `qwen3_next.py:549:forward` (decoder layer) | TPC 13.3 ms, DMA 8.3 ms |
| `hpu_gdn_pytorch.py:841:hpu_chunk_gated_delta_rule` | MME 4.5 ms |

### The floor, computed before any rewrite

**The computation.** Per token, per layer: 8 of 256 routed experts, each 3 matrices of
`[hidden 2048, moe_intermediate 512]`, plus one shared expert of the same shape; 40 layers.

| quantity | value |
|---|---|
| routed-expert parameters per token | 8 × 3 × 2048 × 512 × 40 = **1.007 G** |
| shared-expert parameters per token | 3 × 2048 × 512 × 40 = **0.126 G** |
| **bytes per token at fp8** | **1.132 GB** |
| FLOPs per token | 2.27 GFLOP |
| arithmetic intensity | **2.0 FLOP/byte** — against a ridge of ~200, so **bandwidth-bound by ~100×** |

**The floor.** At the two envelopes this manual has measured:

| carrier | rate | floor |
|---|---|---|
| DMA engine, 16–64 MB band ({numref}`sec-the-cliff-is-a-tpc-gemv-phenomenon-the-dma-engine-does-not-h`) | 1,776 GB/s | **0.638 ms/token** |
| TPC stream envelope ({numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor`) | 2,147 GB/s | **0.527 ms/token** |

So the declared floor is **~0.53–0.64 ms per token**, and the compute term (**0.005 ms**) is
irrelevant.

**The measured value.** The decode recipe for this span executes once per layer per step; in the
profiled window it runs **21 steps**:

| | |
|---|---|
| merged union, decode recipe | **34.1 ms** |
| steps in the window | **21** |
| **measured** | **1.62 ms/step** |
| **ratio to floor** | **2.5×** |

*(The span's other recipe — **30.0 ms** — is the prefill path, **80 execution clusters** against the
decode recipe's **643**. Attributing it as decode would have inflated the figure to **3.05 ms/step**.
Check which recipe is which before dividing.)*

**So there is ~1.0 ms/step of headroom in this span**, and the floor says where to look: bytes. The
plausible explanations are the ones this manual has already named — a static expert count read where
fewer are routed ({numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor`'s over-read),
bandwidth not reached at these tile sizes
({numref}`sec-the-measured-curve-and-the-cliff`'s cliff), or scaffolding around the GEMMs (the
prefill recipe of the same span carries **1,024** `MoeMultiplexer` nodes, **514** `ExpandDims` and
**258** `Reshape`). **Which one it is has not been established** — that is the rewrite's job.

**What this example does not yet have:** the rewrite. The floor is declared, the measured value is
attributed, and the gap is quantified — but no rewrite has been attempted and no harness exists for
this span. {numref}`Evidence %s <sec-what-this-chapter-does-not-establish-3>` records that as the open item.

---

(ev-span-size-numbers)=
## The span-size numbers

### The small end

- **A host sync on this stack is on the order of 20 µs** ({numref}`sec-the-two-term-relation`'s
  ~21.7 ms host constant spread over the ~1,048 syncs per step of {numref}`sec-the-porting-checklist`
  item 9 — an order of magnitude, not a measurement of one sync).
- On the Qwen decode step the device union is **5.80 ms/step** (121.7 ms over 21 steps). A **15 µs**
  span is **0.26 %** of the step; a **3×** win in it buys **0.17 %** — far below any full run's
  noise.

### The large end

**A whole 1-token decode step** runs in **~5.8 ms per iteration** after a one-time model load.

### The three rungs

| rung | harness cost | the question it alone can answer |
|---|---|---|
| **block harness** — a repeated block across layers (the MoE is **28 %** of a Qwen step) | ~0.1 s/iter | *"can this computation be made faster?"* — **exploration** |
| **step harness** — one whole 1-token decode | ~5.8 ms/iter after a load | *"does the change survive integration?"* |
| **full run** | minutes | *"does it still work, and is the wall down?"* — **confirmation** |

### Worked numbers, on the Qwen run

| granularity | share of the 5.80 ms step | harness | verdict |
|---|---|---|---|
| full run | — | minutes | confirmation only |
| whole decode step | 100 % | ~5.8 ms/iter | valid; **integration**, not exploration |
| MoE block, all 40 layers | **28 %** (1.62 ms) | ~0.1 s/iter | **the sweet spot** |
| one layer | ~2.5 % (0.15 ms) | ms | good when the block is too big to reason about |
| one recipe | 0.1–28 %, varies wildly | µs–ms | good *when it is a big recipe* |
| two small recipes, 15 µs | 0.26 % | below the harness floor | **a waste of a day** |

**The MoE span runs 840 times** in the profiled window — once per layer per step.

---

(ev-batch-gates)=
## The `== 1` gates, measured

Ours had three, and **all three were `== 1` tests on a performance path**:

| gate | consequence |
|---|---|
| `tokens == 1` → a 6-row expert kernel instead of the width-generic one | **+70 launches, ~909 µs** |
| `value.shape[0] == 1` → one packed MLA op instead of three | **~1.07 ms** |
| a per-selection layout cache that only the single-row path effectively shared | **3.8–4.2 ms of span** |

**In our case three of the four largest levers were instances of it.**

Ours had the recipe's own node names naming one kernel and the torch trace naming another for the
**same call** — and that **disagreement was the finding**, not a nuisance to resolve.

---

(ev-floor-assumptions)=
## The floor's assumptions, with the numbers

- **which engine carries the bytes** — the TPC stream envelope (**2,147 GB/s**) is not the DMA
  engine's (**~1,776 GB/s** in the 16–64 MB band,
  {numref}`sec-the-cliff-is-a-tpc-gemv-phenomenon-the-dma-engine-does-not-h`), and the two differ by
  **~17 %**;
- **which dtype** — the byte count is `elements × bytes_per_element`, and fp8/fp4 change it by
  **2–4×**;
- **which tile size** — below **~16 MB** the GEMV cliff means you are paying launch, not bandwidth
  ({numref}`sec-the-measured-curve-and-the-cliff`), and the floor is not the binding term at all;
- **whether the bytes are actually read once** — a materialisation reads and writes the same payload
  twice, so the *avoidable* byte count is larger than the necessary one.

**The trace carries no byte field at all**, so every byte figure is a *population × per-event-size*
model ({numref}`sec-the-materialised-traffic-model-and-why-you-must-not-trust-it`), and the model can
be wrong by a factor.

---

(ev-eager-vs-compiled)=
## Eager vs compiled, and the position effect

**1. Eager is not merely slower — it ranks differently.** The same op measured **29–31 ms eager**
and **0.356 ms compiled** (`hpu_backend`, `fullgraph=True`, `dynamic=False`) — an **81–87×**
difference — and the eager ranking was ordered by **launch cost, not device time**. This project has
measured the gap at **81×** — an expert kernel at **29 ms eager against 0.356 ms compiled**.

**2. Position in the process dominates when more than two variants share it.** A 4-variant sweep
reported the production selection as **2.3× slower** than an alternative. The same A/B run **in both
orders, two variants per process**, came back **equal** — **0.308 / 0.306 ms** and **0.308 /
0.317 ms**. The first variant pays the **cold ~130 MiB weight read**, and later ones inherit a
different cache and compile state.

---

(ev-gate-case-matrix)=
## The gate case matrix, measured

**Three times in one day a gate passed on code that could not run, and each time the assertion was
fine. The defect was always what the gate never tried:**

| gate | passed | what it could not see |
|---|---|---|
| eager bit-exact, 38 cases | on **uncompilable** code | the region is traced; nothing compiled it |
| compiled arm, 38 + 4 cases | on a cache with **no lifetime** | every case built *and* consumed at one batch |
| `source/`-grep for `id(` | cleanly, on the tree that then died | the construct was not textual |

A textual version of the AST backstop produced **19 false positives on a correct tree**, which is
how a backstop gets switched off.

### The traced-cache measurement

Measured, `backend="eager"`, `dynamic=True`, `fullgraph=True`, CPU only:

```python
CACHE = {}
def cached(x):
    hit = CACHE.get("k")
    if hit is not None:
        return hit * 2          # <- on a HIT this is a baked constant
    CACHE["k"] = x + 1
    return CACHE["k"] * 2
```

| call | result | |
|---|---|---|
| write-then-read **within one call** | `22.0` / `202.0` for inputs 10 / 100 | follows the data |
| read on a **hit**, after a trace call with `0.0` | `2.0` / `2.0` for inputs 10 / 100 | **the input is ignored** |

And a region calling `inner(x) + inner(x + 1000.0)`:

| clear point | `outer(10)` | `outer(20)` | correct |
|---|---:|---:|---|
| **none** | 44.0 | **44.0** | 2044 / 2084 — input ignored **entirely**, across calls |
| **top of the traced region** | 44.0 | **84.0** | still wrong — the **in-trace** reuse survives |
| **top of each use** | **2044.0** | **2084.0** | correct |

### The two identity-test messages, verified on torch 2.13 CPU-only

- an in-region `id()` used in a **comparison** raises `Comparison on compile-time-only id or hash
  value`;
- the same `id()` used as a **dict key or membership test** raises `Reconstruction of
  FakeIdVariable`.

**Which message you get depends on how the id is USED, not on where the cache lives.** `id()` of a
**passed-in** tensor does **not** raise. `base[0] is selected` traces **silently**, and on that
build its compiled result *matched* the eager branch — because dynamo reuses its wrapper object
across calls, so `is` compared `True` by accident.

**Pre-warm:** with `dynamic=True` dynamo traces once static and once dynamic, so the second call
re-traces by design; **three** calls were needed before the graph count stopped moving.

**The pre-fix construct:** a change keyed a cache on `id(tensor)`, and after that was fixed, on
`base[0] is selected`. **All 38 cases passed.** **Every engine run of that tree died in the batch
path before producing a number**, and the eager gate never noticed.

---

(ev-kv-cache-size)=
## The KV-cache size, for the timing-invisibility claim

For Qwen3.6 at **2,048 tokens** the KV read is **~84 MB/token** against a **1.13 GB/token** MoE
floor, but at **32 k** it is **~13 %** of the step.

---

(sec-what-this-chapter-does-not-establish-3)=
## What this chapter does not establish

| # | open | what would settle it |
|---|---|---|
| 1 | **The Δunion → Δwall transfer has not been measured end to end** for a span optimised in a harness and confirmed in situ. {numref}`sec-why-cutting-at-a-recipe-boundary-works`'s arithmetic is a composition of three measured facts, not a measurement of the workflow itself. | One span, taken through all six steps, with both the harness delta and the in-situ delta recorded. |
| 2 | **How far a harness can drift before the proxy check matters.** The check compares recipe count, node mix, op counts and union, but no threshold on any of them is calibrated. | Two harnesses of the same span at deliberately different fidelity, and the point at which their speedups diverge. |
| 3 | **The cost of a faithful multi-card harness** for a span containing a collective — measured only as "expensive", not as a number. | Build one for a collective-bearing span and time the rebuild cycle. |
| 4 | **Whether a captured span reproduces the in-situ data distribution.** A capture is one sample; a span whose cost depends on data (routed-expert patterns, sparsity) may be unrepresentative. | Compare harness union across several captures against the in-situ union across several steps. |
| 4a | **No span has yet been *rewritten* against a declared floor.** {numref}`sec-that-span-s-floor-declared-before-any-rewrite` now does the first half on real numbers — floor declared, measured value attributed, gap quantified at **2.5×** — but the rewrite itself has not been attempted and no harness exists for that span. So "the floor was reached" has no worked instance anywhere in this manual. | Build the harness for {numref}`sec-that-span-s-floor-declared-before-any-rewrite`'s span ({numref}`sec-step-3-capture-the-inputs-and-outputs`–6.7), rewrite it ({numref}`sec-the-conceptual-task-an-optimal-rewrite-against-a-ceiling`), and report the achieved/floor ratio — including the case where the floor turns out to be wrong ({numref}`sec-this-is-the-loop-s-stopping-condition`). |
| 4b | **Which of three explanations owns the 2.5× gap in {numref}`sec-that-span-s-floor-declared-before-any-rewrite`** — a static expert count read where fewer are routed ({numref}`sec-decode-at-bs-1-is-weight-read-bound-the-floor`), bandwidth not reached at these tile sizes ({numref}`sec-the-measured-curve-and-the-cliff`), or scaffolding around the GEMMs (the same span's prefill recipe carries 1,024 `MoeMultiplexer` nodes). | The rewrite, plus a per-node byte/op accounting of the decode recipe against the 1.132 GB/token the floor assumes. |
| 5 | **The correctness-gate tier for a span that ends in a reduction over experts.** Bit-exactness is unavailable once routing changes; what bound is defensible is not established here. | A ulp histogram across a set of realistic routing patterns, with the bound declared first. |

---

**Tagging convention** as throughout: **MEASURED** / **source read** / **ASSUMED** / **INFERRED** /
**UNKNOWN** — see `README.md`. The load-time figure is from one run on one box; the seriality and
wall-fit figures are {doc}`/10-porting`'s, quoted with their caveats.
