# Hardware

**Kind: reference.** The hardware model the rest of the manual builds on: what executes your
code, how many of each thing there is, how fast each can move data, and how to tell what actually
happened. Nothing here is specific to one model or one container.

**Read the [tag legend](README.md#how-to-read-this-manual) before using any number here.** Every
non-obvious claim carries **MEASURED / ASSUMED / INFERRED / UNKNOWN**. Where we did not measure
something, it says **UNKNOWN** and says what would settle it — that is deliberate, and it is the
most useful property of this document.

This chapter also carries the **on-die SRAM** material: the 48 MiB pool, what decides placement,
the routes that do not work, how to observe it, what it is worth, and how to brick a card.

**Evidence:** {doc}`evidence/01-hardware` carries the measurements, provenance tables, source
reads and the UNKNOWN register this chapter cites.

Example code for this chapter lives in [`examples/01-hardware/`](examples/01-hardware/README.md).

(sec-the-three-engines)=
## The three engines

A Gaudi 2 has **three** kinds of compute/data-movement engine. They are physically distinct
units, they are scheduled independently, and **which one your op lands on is not something you
choose at the call site** — the Synapse graph compiler assigns it during lowering.

| engine | count | what it does | how you get work onto it |
|---|---|---|---|
| **TPC** | **24** | general-purpose VLIW cores. Elementwise ops, reductions, gathers/scatters, casts, softmax, and **any custom kernel you compile yourself** | native elementwise/reduce ops; custom TPC kernels via `GC_KERNEL_PATH` |
| **MME** | **4** | fixed-function matrix-multiply (systolic) engines | a matrix-multiply node; the GC lowers it there |
| **DMA** | **8 tids** (see {numref}`sec-the-dma-subsystem-eight-tids-four-cores-five-dram-sram-lanes`) | data movement between HBM and on-die SRAM, and H2D/D2H | `DmaMemcpy`/`DmaBroadcast`/`DmaMemset`/`DmaTranspose` — mostly inserted by the compiler |

**MEASURED** — the counts are stable across 141 traces, two days, four worker processes, with
**zero** tid-window shifts. The tid namespace is **per worker process, not per device**: two
traces whose device events carry *different* device labels use the *identical* tid block. That is
why the windows are reliable, and it is also why they are not a property of "device 0".

**The compiler's own HAL agrees with these counts, in its own numbering.** `Gaudi2HalReader::getNumMmeEnginesOnDcore()`
returns **1**, so four DCOREs give **4 MME engines** — the same number as the tid windows and the
driver's `GAUDI2_NUM_MME`. Two neighbouring getters read differently and must not be confused with it:
`getNumMmeEngines()` and `getNumMmeCoresPerEngine()` both return **2**, i.e. two *cores per engine*
(eight cores in total), and `getNumTpcEnginesOnDcore()` returns **6** (⇒ 24 TPCs). **So "4 MME" is an
engine count and "8" would be a core count** — and a claim of "24 MME cores" is the TPC count leaking
into the MME row. **source read** (shipped 1.24.2 `libSynapse.so`).

**MEASURED** — every device event also carries Synapse's own engine label in
`args["HW event name"]`. Coverage is **98.85 %**, and it agrees with the tid windows on **100 %**
of device work across **21.9 M events**. The 1.15 % without a label are exactly the host spans,
which correctly have no engine. **Use this field** — it is the runtime's own answer, and {numref}`sec-markers-and-what-a-duration-actually-means`
explains why a *name heuristic* is not a substitute.

> **Reading trap.** A node's `guid` (the string you pass to `synNodeCreate`) selects an
> **operation / node type**, not an engine. `gemm` is a GC-native node-type name and does land on
> MME — but that is the compiler's node-type→engine mapping, not the GUID naming hardware.
> Corroboration: `matrix_multiply_dram_f32` exists as a **TPC kernel**, so "the matmul GUID" is
> not unique. **MEASURED**

### The tid windows

| engine | tid range | marker |
|---|---|---|
| TPC | `7021–7046` (24 tids; `7027` is skipped) | `TPC_SPU_START_TO_SPU_HALT` |
| MME | `6050, 6060, 6070, 6080` | `MMEH_WB1_MON_TS_BIT1` / `MMEH_WB0_MON_TS_BIT1` |
| DMA | `4052, 4053, 4062, 4063, 4072, 4073, 4082, 4083` | `DBG_DMA_TRC_WR_DATA_LAST` |

**These windows are a convenience, not the ground truth.** They are stable on every trace we
have, but the DMA window in particular is **correct by accident**: its upper bound truncates a
stride-10 channel series one channel before tids that are *already in use* by another path. If
the hardware ever uses the next channel, a window cannot separate the two, whereas
`args["HW event name"]` plus "is this event in a compiled recipe" can. **MEASURED**

---

(sec-the-op-engine-map)=
## The op → engine map

| op / pattern | engine |
|---|---|
| `DmaMemcpy`, `DmaBroadcast`, `DmaMemset`, `DmaTranspose`, `StridedDmaViaTranspose` | **DMA** |
| `fp4_dequant_fwd_gaudi2`, `gather_nd_mxnet_fwd_*`, `gather_fwd_*`, `gather_elements_fwd_*`, `scatter_nd_onnx_fwd_bf16`, `bitshift_fwd_*` | **TPC** |
| `fused_kernel_0x<HASH>_<IDX>_<dtype>` (the compiler's fused TPC nodes) | **TPC** |
| casts, reduces, softmax, `mult_*`, `add_*`, `sub_*`, `div_*`, `clamp_*`, `where*`, `exp/log/sqrt/rsqrt_*`, `constant_*`, `range_i32`, `memcpy_*`, `bitwise_*`, `generate_bitonic_chunks_*` | **TPC** |
| `GEMM` | **MME** |
| `synchronizeEvent`, `enqueueWithExternalEventsExt`, `compileGraph`, `eventRecord`, `streamWaitEvent`, `hcclAllReduce`, `allocateDeviceMemory` | **HOST — no engine** |

**MEASURED.** Note the last row: these are the *only* events that carry no `HW event name` at
all, which is why the marker's 98.85 % coverage is not a limitation — the missing 1.15 % is
exactly the host bookkeeping, and "no engine" is the correct answer for it.

### A single compiled recipe routinely contains all three engines

This is the single most important structural fact in the chapter, because it means
"which engine does this recipe use?" is usually the wrong question.

Of **4,765** distinct recipe handles across the corpus:

| engines present in the recipe | handles |
|---|---|
| exactly 1 | **3,301** |
| exactly 2 | **475** |
| **all 3** | **989** |

**MEASURED.** One observed example, a recipe built from two independent ops in one
`torch.compile(fullgraph=True)` region — nine nodes, **DMA ×3, MME ×3, TPC ×1**, plus two
logical wrappers:

```
id   engine  logical  type         guid                          exec  bundle  origin_nodes
453  None    True     Split        split_logical                 0     0       [394]
455  DMA     False    DmaMemcpy    memcpy_dma                    1     0       [394]
447  MME     False    GEMM         gemm                          2     0       [394]
456  DMA     False    DmaMemcpy    memcpy_dma                    3     0       [394]
457  DMA     False    DmaMemcpy    memcpy_dma                    4     0       [394]
448  MME     False    GEMM         gemm                          5     0       [394]
449  MME     False    GEMM         gemm                          6     0       [394]
454  None    True     Concatenate  concat_logical                7     0       [394]
444  TPC     False    fused_kernel_0xDD31D959_1_f32  fused_..._1  8     None    [391,392,393]
```

**MEASURED.** See [`examples/01-hardware/dump_post_graphs.py`](examples/01-hardware/dump_post_graphs.py)
for how to produce this yourself.

> **Do not count nodes naively.** Two traps, both measured: (a) `is_logical=true` marks **only
> the wrappers** (`Split`, `Concatenate`, `StaticReshape`, `Identity`) — all with
> `engine=None`; (b) the real multiplication goes the *other* way — `origin_nodes` is
> **many-to-one in both directions** (one origin node expands into 9 graph nodes, while a TPC
> node carries three origins), and **bundle slicing** turns one IR node into several physical
> engine tasks. **One IR node ≠ one engine task.** **MEASURED**

### How a recipe gets its boundaries

A compiled region is split into recipes at **placement** boundaries, not at op-name or
namespace boundaries:

> **One recipe per maximal contiguous run of `hpu_cluster`-placed nodes.** A node the
> shared-layer op validator rejects is placed **eager**, is not clusterable, and **splits the
> run into two recipes**.

The rule is therefore ***"cannot be clustered"*, not *"is custom"*** — a **native** op that fails
the same validator splits identically. Verified on 24/24 arms, from both the trace and the live
graph. **MEASURED** ({doc}`07-overlap` develops what this does to concurrency.)

---

(sec-memory)=
## Memory

| level | size | scope | basis |
|---|---|---|---|
| **HBM2E** | **96 GiB per HPU** | per card | **MEASURED** |
| **SRAM** | **48 MiB** (Gaudi 2) | on-die, **shared** — compiler-scheduled slicing of MME operands (**{doc}`01-hardware`**) | **source read** |
| **TPC local memory** | **1 KB scalar + 80 KB vector** | **per TPC core, private** | **ASSUMED** (vendor documentation) |
| **TPC instruction cache** | **64 KiB** | **per TPC core, private** | **source read** (shipped 1.24.2 `libSynapse.so`: `Gaudi2HalReader::getTPCICacheSize` returns `0x10000`) |
| **TPC data cache** | **32 lines**; the line size is the 128 B alignment attribute, so **4 KiB if so** | **per TPC core, private** | **source read** (`getDCacheLineNr` = `0x20`) / **INFERRED** for the byte size |
| **L1 / L2 data cache** | — | **there is none between HBM and SRAM** | **ASSUMED** (vendor documentation) |

*(Rows tagged **ASSUMED** are taken from documentation or a vendor constant; where the number comes
from a **named source file with a path and line** it is tagged **source read** instead, as the SRAM
row is. Neither is a measurement on our hardware. Each is cited to a public source — a URL or an
upstream file path — so you can check it. See {numref}`sec-where-to-look-things-up-yourself`.)*

**HBM is 96 GiB per card**, with an idle baseline of ~768 MiB. **MEASURED**

**SRAM is 48 MiB on Gaudi 2.** `SRAM_SIZE = 0x3000000`. For scale across the family the same
constant is **Gaudi 1 = `0x1400000` (20 MiB)** and **Gaudi 3 = `0x10000000` (256 MiB)**.

- **Source (public, checkable):** the upstream Linux kernel's habanalabs driver —
  `drivers/accel/habanalabs/include/gaudi2/gaudi2.h:41` (`SRAM_SIZE`).

The *mechanism* was already confirmed from the compiler's own output — recipe-dump tensors carry
`"allocation": "SRAM"` with a distinct `sp_index` for MME operand slices — and now the *capacity*
is sourced too.

> **A number we carried unverified turned out to be right.** Our own notes had *"48 MB on-die
> SRAM"* marked **"Unverified here; not load-bearing"** by its own erratum. It is correct. That is
> worth one line because it is the *opposite* of the three errors the UNKNOWN note at the top of
> this manual describes: an inherited number that **survived** checking. Two things follow.
> **(a)** Marking it unverified was still right — the marking is what made it checkable.
> **(b)** Building on an unverified number *before* checking it would still have been wrong, even
> though it would have happened to work. The habit is what is being taught, not the outcome.

**The 48 MiB SRAM is the only on-die memory between HBM and per-TPC local memory — there is no
separate L1/L2 cache.** **Read "no cache" as a statement about the hierarchy a tensor stream passes
through, not about the TPC core:** each TPC does carry a small private **instruction cache (64 KiB)**
and a **data cache (32 lines)** — `source read`, the table above — which serve code and short-lived
local traffic. Neither caches HBM-resident tensor data, so the engineering consequence below is
unchanged. This is a *positive* finding, not a gap, and it is read off the vendor's
architecture diagram, which draws exactly three levels — **HBM2E → 48 MiB shared SRAM → per-TPC local
memory** — with **no cache level between them**. The same page names three subsystems (compute,
memory, networking) and two compute-engine families (MME + TPC). **source read** (the vendor's
architecture diagram). *(The same diagram is wrong about the MME count — it labels the block "2×MME"
where the driver headers and the trace say 4, {numref}`sec-the-three-engines` — so it is cited here for the memory hierarchy it
draws, not for engine counts.)*

**What the TPC does have is *local memory*, and it is a scratchpad, not a cache:**

> "Each TPC processor has its own instance of local memory. Each TPC can only access its own local
> copy. That is, TPC A cannot access TPC B local memory. … **Scalar local memory: Size is 1 KB.**
> … **Vector local memory: Size is 80 KB. If the program utilizes special functions such as tanh,
> sin, or cos, only 16 KBs are available.**"

- **Source (public, checkable):** the vendor's TPC user guide —
  `https://docs.habana.ai/en/latest/TPC/TPC_User_Guide/Processor_Architectural_Overview.html`

> ### ⚠ Do not conflate the SRAM with the TPC local memory
>
> They are different levels, with different sizes, different owners and different lifetimes. A
> bandwidth model that merges them will be wrong.
>
> | | **48 MiB SRAM** | **TPC local memory** |
> |---|---|---|
> | **scope** | one on-die pool, **shared** by every engine | **private to one TPC core** (24 cores ⇒ ~1.92 MB aggregate, but **not addressable across cores**) |
> | **who schedules it** | the **compiler** — MME/DMA staging, SRAM slicing | the **kernel programmer**, explicitly |
> | **size** | 48 MiB | 1 KB + 80 KB **per core** |
> | **is it a cache?** | no | no |
> | **visible how** | `"allocation": "SRAM"` in the recipe dump | only from inside a TPC kernel |
>
> **Neither is a cache, so there is no automatic reuse anywhere in this hierarchy.** Data reuse
> must be **engineered** — tiled into local memory, or staged through SRAM — or it does not
> happen. That is the single most important consequence of this section for a bandwidth model, and
> it is why the figures in {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at` are *stream* bandwidths rather than cache-resident ones.

**This section establishes the level and its size. The operating manual for it is
{doc}`01-hardware`** — what actually reaches SRAM, what decides placement, how to observe it,
what it is worth, and the routes to it that are closed.

---

(sec-bandwidth-and-the-size-each-figure-is-valid-at)=
## Bandwidth — and the size each figure is valid at

**Bandwidth on this hardware is size-dependent. A bandwidth number without its size is not a
number.** This section is therefore a table with a size column, and it is the section most likely
to save you from a wrong answer.

| figure | value | **valid at** | basis |
|---|---|---|---|
| spec nominal | 2,450 GB/s | spec | **ASSUMED** |
| **TPC stream envelope** | **2,147 GB/s** (86 % of nominal) | **≥ 134 MB** | **MEASURED** |
| production tile | 2,200 GB/s | 33.55 MB burst | **MEASURED** |
| **DMA engine** (flat 1-D copy) | **1,775.1 / 1,776.6 / 2,021.3 / 2,028.4 GB/s** | **16 / 64 / 256 / 1024 MB** | **MEASURED** |
| TPC `memcpy_u8` D2D copy | 1,014 / 1,704 / 1,888 GB/s | 64 / 256 / 1024 MB | **MEASURED** |
| single DMA node, C++ bench | **2,023 GB/s** *(1,646 retracted — see below)* | 512 MiB operand, flat 1-D (2-D control agrees to 0.03 %) | **MEASURED** |

> **The 2,147 GB/s row is the HBM-fed TPC stream envelope.** An **SRAM-fed** TPC read reaches
> **2,338 GB/s** at 512 MB read ({numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`) — **MEASURED** — so 2,147 GB/s bounds a stream
> *from HBM*, not a stream from anywhere. **What caps the SRAM-fed stream at 2,338 GB/s is not
> established**: the array's own limit and SRAM's supply to a TPC are both consistent with one point.

### The DMA engine is a two-regime curve

| size | DMA engine | vs the TPC stream envelope (2,147) |
|---|---|---|
| 16 MB | **1,775 GB/s** | −17.3 % |
| 64 MB | **1,777 GB/s** | −17.2 % |
| 256 MB | **2,021 GB/s** | −5.9 % |
| **512 MiB** | **2,023 GB/s** | −5.8 % |
| 1024 MB | **2,028 GB/s** | −5.5 % |

Every point is **DMA-engine**, measured as `2·bytes / device union`, and every point **passed its
precondition**. **MEASURED.**

**The curve is monotone in size, as it should be**, and the summary is two-regime:

> **~1,776 GB/s at 16–64 MB (82.7 % of the TPC envelope) · ~2,025 GB/s at ≥256 MB (94.3 %).**

> ### ⚠ RETRACTION — the 512 MiB point used to read 1,646 GB/s
>
> The 512 MiB row was **published as 1,646 GB/s** and has been **replaced by 2,023 GB/s**. The old
> figure was **wrong for two independent reasons** (both below). It is recorded here rather than
> silently swapped, because a corrected claim should show its history — see *"how a wrong curve
> point survives"* below.
>
> **What is unchanged:** every other point, the two-regime shape, and the direction of every
> comparison.

Two things follow, and **you must say which comparison you mean**:

- **Against the TPC *stream* envelope**, the DMA engine is **~17 % slower at ≤64 MB** and
  **~5.7 % slower at ≥256 MB**. This is a real, size-dependent penalty, and the ≤64 MB band is
  the band a small decode step actually lives in.
- **Against the TPC *memcpy* path**, the DMA engine is **faster at every size measured**
  (1,776 vs 1,014 @64 MB; 2,021 vs 1,704 @256 MB; 2,028 vs 1,888 @1024 MB).

A blanket "routing bytes through the DMA engine costs 14–24 %" was written down during this work
and is **withdrawn** — it was neither size-scoped nor direction-scoped. **MEASURED**

### ⚠ The trap we fell into: `torch.copy_` is NOT the DMA engine

> **An eager `y.copy_(x)` lowers to a TPC kernel (`memcpy_u8`), not to the DMA engine.** Measured:
> **768 TPC kernel events, zero `compute_edma` events.** Under `torch.compile` the same op *does*
> go to the engine. **MEASURED**

A row reading *"D2D copy (DMA engine) | 1,014 / 1,704 / 1,888 GB/s"* was carried in two of our
notes on the strength of its label. Those numbers are **TPC** numbers. Any "DMA engine" figure
taken from `torch.copy_` in eager mode is TPC data, and the error is invisible from the label
alone — which is exactly the failure mode {numref}`sec-markers-and-what-a-duration-actually-means`'s reading trap describes.

**How to tell them apart:** count events by `args["HW event name"]`, not by the op name you
called. A TPC copy shows up on the TPC tids; a real DMA transfer shows up on the DMA tids. See
[`examples/01-hardware/trace_engines.py`](examples/01-hardware/trace_engines.py).

### Why the 512 MiB point was wrong, and how it survived

The old 512 MiB figure (**1,646 GB/s**) was wrong for **two independent reasons**. Either one alone
would have made it wrong; neither was checked.

1. **A per-repetition wall time was read as a device time.** The C++ bench times **`launch → sync`
   inside the repetition loop**, so its **622.1 µs** median is a *host* figure that carries the
   per-repetition launch + sync cost. The device work is **530.5 µs** — and the tell is the
   statistic this manual keeps insisting on: the DMA **union is identical (530.5 µs) whether you
   sync once or per repetition**, because the union is blind to the host's sync pattern. The
   ~90 µs difference is exactly the overhead the bench needs (530.5 + ~90 ≈ 620 µs ≈ its 622.1 µs
   median). **That an overhead of this order is real was measured separately**, in a torch harness
   that does the same copy: **322.9 µs per rep** on *that* path. Note the size — it is **3.5×**
   the C++ bench's, so it **bounds the effect's existence without pinning the bench's number**, and
   the two must not be quoted as the same quantity. **MEASURED**
2. **An arithmetic slip in the record.** `1,073,741,824 B / 0.6221 ms` is **1,726 GB/s, not
   1,646** — a further **4.6 %** error. 1,646 corresponds to **652.3 µs**, which is none of the
   bench's min (608.1), median (622.1) or mean (635.2) — it was never a bench figure at all.

*Source: `Archive/by-date/2026-10-11/dma_open_items/OPEN-ITEMS-c2-and-512MiB.md` §2 — the
four-cell arm (`d2b.py`), the overhead harness (`d2b_ovh.py`) and the pre-committed falsifier
(`D2b_PRE_COMMITTED_FALSIFIER.md`).*

**A hypothesis that died with it.** The point had been attributed to the bench's copy being **2-D**
where the other measurements are flat **1-D**. Measured directly: flat 1-D **2,022.9 GB/s** vs
shaped 2-D **2,023.5 GB/s** — **0.03 % apart**. **The compiler flattens a contiguous 2-D memcpy.**
So the *shape* hypothesis is **dead**, and the *sync* hypothesis is **live and sufficient**.

> **How a wrong curve point survives — worth reading once.** This figure sat in the record through
> several passes. It survived because:
>
> - **a timing artefact looked like a physical result.** "This size is slower" is a *plausible*
>   finding, and the point arrived with a ready-made mechanism to blame — the bench's copy was
>   **2-D** where every other point is flat **1-D** — so nothing about it invited doubt. **The
>   mechanism was false** (0.03 % apart), and the anomaly it "explained" was not real.
> - **the number was never re-derived.** The division was written once and copied. A **4.6 %**
>   arithmetic slip is invisible to anyone who does not redo the division, and it is the **second
>   time this session a figure survived because nobody re-derived it.**
> - **two independent errors cancelled into one plausible-looking story.** The timing artefact
>   produced a low number; the arithmetic error made it lower still; and the low number was then
>   *explained* by a shape hypothesis that turned out to be false. **An explanation is not
>   evidence for the thing it explains.**
>
> The manual's rule follows: **state a number's derivation, not just the number.** A figure whose
> derivation is written down can be re-checked by a reader in a minute; a figure that is only
> quoted cannot be re-checked at all.

### The only remaining interpolation is below 16 MB — and it is not a DMA curve

Every DMA-engine point we have is **≥ 16 MB**, and the curve is now monotone across them. **Below
16 MB we have no DMA-engine measurement at all.**

The only evidence in that range is a **TPC / GEMV** cliff — small-tile matmuls lose bandwidth
sharply. **That is a TPC phenomenon and must NOT be read as a DMA-engine curve.** The two engines
have different behaviour at small sizes, and the DMA engine passes its precondition at **16 MB**
with **1,775 GB/s** — i.e. there is **no measured small-size collapse on the DMA engine**.

> **The trap, stated plainly:** if you need a DMA-engine number for a transfer **below 16 MB**, we
> do not have one. Do not substitute the TPC cliff for it. Either measure it, or bound the
> conclusion to "≥ 16 MB".

### Consequence for any bandwidth-bound floor

A floor that costs bytes at **2,147 GB/s** is using the **TPC stream** envelope. Any byte actually
carried by the **DMA engine in the 16–64 MB band** must be costed at **~1,776 GB/s — about 17 %
slower**. If you build a roofline and then route the traffic differently from how you costed it,
the roofline is wrong in the direction that flatters the change.

### Why there is no vendor bandwidth table in this section — a deliberate choice

**Every per-engine bandwidth figure above is ours.** We looked for a vendor table to import and
found none: the public vendor material — the `docs.habana.ai` documentation set, the Gaudi 2
whitepaper and the published datasheet — gives the **aggregate** HBM figure (2.45 TB/s, and see the
unit-typo warning below) and **no per-engine split**: no share percentages, no bytes/cycle per
engine, no per-TPC table. The libraries shipped with the runtime (`libscal`,
`libGraphCompilerPlugin`, `libSynapseMmeReference`, the habanalabs driver) do not expose one either.

**Read that as a negative result from our own search, not as a vendor statement** — we may simply
not have found the table, and a vendor per-engine figure would be worth having. Until one turns up,
"we measured it ourselves" is not a limitation of this manual; **it is the only option.** If you see
a per-engine Gaudi 2 bandwidth figure anywhere, ask where it came from.

### ⚠ Warning: a 1000× units typo you will probably find

A vendor datasheet in circulation reads:

> "Gaudi2 integrates 96GB of HBM2e memories on chip, at **2.45GB/sec** bandwidth"

That is **GB**, where the unit should be **TB**. The figure is **wrong by 1000×**. The vendor's
documentation, the whitepaper and the launch fact sheet all say **2.45 TB/sec**. **Do not propagate
the datasheet's row.**

**Why this deserves a warning box:** it is the single most likely number a reader will grep for
when looking up Gaudi 2 bandwidth, it is wrong by three orders of magnitude, and it is *in a
datasheet* — the genre a reader trusts most. **If a bandwidth figure looks 1000× off, check the
unit before you check the physics.**

### The compiler's own planning constants — source read, and three different scopes

The GC does not use the measured envelopes above; it carries hardcoded constants of its own, and
**each is at a different scope**. Quoting one as a card-level bandwidth is the recurring error:

| constant | value | scope |
|---|---:|---|
| `Gaudi2HalReader::getHbmBwGBps` | **1945 GB/s** | whole-card HBM — the GC's planning figure, 79.4 % of the 2,450 nominal |
| `Gaudi2HalReader::getSramBwGBps` | **6554 GB/s** | the **SRAM pool** (see {doc}`01-hardware`) |
| `Gaudi2HalReader::getDmaBwGBps` | **970 GB/s** | **per DMA engine**, not per card |
| `Gaudi2HalReader::getNumDmaEngines` | **10** | the compiler's DMA engine count — a third numbering alongside the trace's 8 tids and the 5 HBM↔SRAM lanes ({numref}`sec-the-dma-subsystem-eight-tids-four-cores-five-dram-sram-lanes`) |

**source read** (shipped 1.24.2 `libSynapse.so`; each is a `mov $imm,%eax; ret` getter). These are
**planning constants, not measurements**: the 1945 sits *below* the 2,147 GB/s TPC stream envelope we
measured and *between* our two DMA points, and the 970 is per engine — so 10 × 970 says nothing about
what a card can move. Use them to understand what the compiler is optimising *for*, never as a
hardware figure.

---

(sec-the-cost-models-and-their-error-signs)=
## The cost models — and their error signs

The compiler emits per-node *estimates*. They are useful, but **they are not neutral references**,
and the two we have looked at fail in **opposite** directions.

### `mme_expected_compute_cycles` — accurate

- The MME cost model emits a **cycle count** per node: **131,072** cycles for one sliced GEMM
  node, **524,288** for the unsliced node.
- It converts cycles to time using a clock it reads from its **own** HAL reader:
  `libSynapseMme.so` → `Gaudi2::MmeHalReader::getClkFreqMHz()` returns **1650 MHz** (a hardcoded
  immediate). **source read** (read out of the shipped binary).
- **1650 MHz is exactly the SoC clock the vendor tool reports**, so the agreement is a
  *validation*, not a restatement — the value comes from the binary, not from a measurement.
- **The prediction is accurate to 0.5 %.** 524,288 cycles ÷ 1650 MHz = **317.8 µs**, against a
  measured **319.6 µs** on a precondition-passing arm. Independently: 262,144 FLOP/cycle ×
  1.65 GHz = **432.5 TFLOP/s** against a measured **430.0–432.7**. **MEASURED**

*For the record, the whole clock family found in the two libraries:* base `gaudi::MmeHalReader`
**1800**, `Gaudi2` **1650**, `gaudi3` **1600**; and the **general** `Gaudi2HalReader` — a
**different library** — **2000**. **MEASURED** — *artifact:
`Archive/by-date/2026-10-11/synapse_cpp/GC_COST_MODEL_CLOCK.md` §8 (the family table, with the
`mov` immediates quoted and the `readelf -rW` vtable resolution to the MME cost model).* Note the
implication: the general reader is **21 % high** against the real SoC clock.

> **CLOSED 2026-11-07 — the TPC cost model does not use the general reader, and its clock is 1800 MHz
> on Gaudi 2.** The TPC kernel cost model is **not in `libSynapse.so` at all**: `TPCNode::getCostModelResult`
> calls `GetTpcProgramCostModelValuesV4`, imported from **`libTpcElfReader.so`**, and that library's
> `CostModelNodeValueFull::getClockFrequency(DeviceId)` returns a hardcoded immediate per device —
> **1800 MHz for GAUDI2**, 1800 for GAUDI3, and **1700 for GAUDI1 and for the default case**. So the
> "21 %-high general reader" worry is **refuted for the cycle terms**: 1800 MHz is also what `hl-smi`
> reports as `clocks.limit.tpc`, and it is *not* the 2000 MHz `Gaudi2HalReader` value above.
> **source read** (shipped 1.24.2 `libTpcElfReader.so`, `getClockFrequency` @ `0x107030`; the
> `getMaxNumCores` neighbour returns 24 for GAUDI2, cross-checking the device id mapping).
>
> **The new, smaller caveat is an internal inconsistency: the model's *bandwidth* terms are hard-wired
> at 1700 MHz on every device.** `getBWE`, `getLoadBWE` and `getStoreBWE` each multiply by `0x6a4`
> (`imul $0x6a4`) regardless of device, i.e. **5.6 % below** the 1800 MHz the cycle terms use on
> Gaudi 2. A TPC estimate whose dominant term is bytes is therefore ~5.6 % pessimistic in time, and
> one whose dominant term is cycles is right. **source read** (`0x106ea0` / `0x106f00` / `0x106f60`).
> *(The **DMA** model remains **excluded** — its disassembly found **no clock call at all**.)*

### `dma_expected_duration` — a LOWER BOUND

`dma_expected_duration` is a per-node **execution-time estimate** at an **assumed ~2,080 GB/s**
peak (85 % of the 2,450 nominal) plus a small per-node constant. It contains **no queue wait, no
contention, and no launch latency beyond that constant**. **MEASURED** (recovered from the field
across four recipes).

Because it assumes an optimistic peak and excludes every source of loss, it is a **lower bound**,
and the *ratio* you compute from it is:

```
measured window  ÷  an OPTIMISTIC execution estimate
```

That framing is the reusable part, and it explains a result that otherwise looks arbitrary: a
**1.15×** reading **validates** (the estimate was nearly right) while a **5.53×** reading does
**not** (an optimistic lower bound cannot be 5.5× above reality without something else going on).

**How optimistic, measured:**

| size | model | measured | measured ÷ modelled |
|---|---|---|---|
| 64 MB | 65.111 µs | 75.55 µs | **1.160×** |
| 256 MB | 258.032 µs | 265.61 µs | **1.029×** |

⇒ **~16 % optimistic at 64 MB, ~3 % optimistic at ≥256 MB — a two-regime error, not a single
factor.** The model's error and the engine's own two-regime behaviour ({numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`) **agree in shape**,
which is a good sign for both. **MEASURED**

An earlier single figure ("1.21× optimistic") rested on a mislabelled TPC row **and on the
since-retracted 1,646 GB/s point** (`2,080 / 1,646 = 1.264`). With the corrected 512 MiB value
(**2,023 GB/s**) the model is only **~1.03× high** at that size — consistent with the ≥256 MB row
above. The single figure is **replaced** by the size-dependent pair. **MEASURED**

### The TPC cost model

The TPC side has a cost field (`tpc_tpc_cycles`) and a working-engine count
(`tpc_working_engines`, e.g. `[24,24,24]`). **Its clock is settled above** — 1800 MHz on Gaudi 2,
with the bandwidth getters hard-wired at 1700 — **and what remains unobtainable is the *field
itself*.** *(Refined
2026-10-13; mechanism **corrected** the same day. The field is **gated**, not absent, and the gate is
**two-part**: `DUMP_TPC_COST_MODEL_DATA=1` **and** `ENABLE_EXPERIMENTAL_FLAGS=1` — without the latter
the config is **silently ignored** (libSynapse: *"is internal config. cannot be set without
ENABLE_EXPERIMENTAL_FLAGS"*; a sibling `DUMP_*` config writes no file without it and a 51 KB JSON with
it). **But the kernel-side half cannot be satisfied on this compiler:** the gate's own message names
`--kernel-cost`, and `tpc-clang` **2.7.33 has no such flag** — rejected as a driver option, as
`-mllvm`, and through `CCC_OVERRIDE_OPTIONS`, with the string occurring **0** times in the binary. The
nearest real cost-json flags are **inert**: no pass in the codegen pipeline at any `-O` level writes
the cost model, so they set a variable nothing reads. **MEASURED:** a dumped node carries **21 keys
whose only `tpc_*` key is `tpc_working_engines`** — the stock `relu_fwd_bf16` node compiled in the
same process behaves identically — and across **every** node in every dump taken that session
(**11** nodes in the `ENABLE_EXPERIMENTAL_FLAGS` run), the set of keys matching `cycle` or `asic` is
**empty**. So **"not obtained"** is the accurate state. A larger, independent census agrees — **766 of
766 nodes** across six graph-dump sets (84 / 150 / 416 / 100 / 8 / 8), with `tpc_working_engines` on
**every** node and `tpc_tpc_cycles` on **none**; it was taken through a different harness, which sets
neither `ENABLE_EXPERIMENTAL_FLAGS` nor `DUMP_TPC_COST_MODEL_DATA`. *(That census is **inherited from
the source report's prose**; its three largest sets — 84 / 150 / 416, i.e. 650 of the 766 — are
re-derivable from the same report's `logs/dumpfields.log`, `logs/dumpfields2.log` and
`logs/dumpfields3.log`, each of which reads `tpc_working_engines` equal to its node count and
`tpc_tpc_cycles` 0.)* The companion field is
better understood: `tpc_working_engines` is the **dispatch width**, and it is now **exactly
predictable** from the glue's declared index space —
{numref}`sec-how-many-tpcs-does-a-node-get-we-is-derived-not-chosen` — as well as **exactly equal to the trace's `tid` count in
14 of 14** dumped shapes, which is what makes it a cheap instrument you can trust
({numref}`sec-there-is-no-fourth-level-no-wave-no-warp-no-occupancy`).)*

**Be precise about which kind of unknown this is — and note that it is now the field, not the clock.**
`tpc_tpc_cycles` is **gated** (above) and cannot be read out of a dump on this compiler, so the *cycle
count* is unobtainable; the *clock that would convert it* is known ({numref}`sec-the-cost-models-and-their-error-signs`'s closure note). The
distinction {numref}`sec-what-this-chapter-leaves-unknown` records still applies to the field: a route that could not be completed is
*"not checked"*, **not** *"checked and absent"*. *What would settle the field:* a compiler whose
kernel-cost gate is satisfiable, i.e. one whose `tpc-clang` accepts the `--kernel-cost` flag the gate
names.

> **If you are writing your own TPC kernel, the unit of cost is the VLIW *bundle*, not the
> instruction** — an *issue group*, **not** the graph `bundle_index` sense of {numref}`sec-the-op-engine-map`.
> {doc}`02-tpc` prices TPC code that way.

### The rule that follows

> **Two cost models, same field family, different error signs.** The MME model is **accurate
> (0.5 %)**; the DMA model is **optimistic, size-dependently (3–16 %)**; the TPC model's clock is
> **1800 MHz (cycles) against 1700 MHz (bytes) — 5.6 % apart on Gaudi 2, and the sign of the error
> depends on which term dominates.** **Neither may be used as a neutral reference without saying
> which one you mean.** **MEASURED / source read**

---

(sec-device-identity-and-pinning)=
## Device identity and pinning

There are **two distinct notions of device identity**, and conflating them produces a failure that
looks like a hardware fault:

| notion | what it is | how you see it |
|---|---|---|
| **local device index** | a **dense** `0..N-1` numbering over the devices *visible to your process* | what `torch.hpu.device_count()` reports and what `torch.hpu.set_device(i)` indexes — **not** the vendor tool's index order |
| **physical module id / AIP** | the **fixed** per-card identity, stable across processes | the vendor tool's per-AIP listing (Module ID / PCI bus); its **index order is a third numbering** — and the row number that listing prints is a **fourth** — neither the module id nor the local index ({numref}`sec-multi-device-pinning-and-concurrent-processes`) |

**`*_VISIBLE_DEVICES` is a container-runtime input, consumed *outside* the container.** Setting it
*inside* a container does nothing — nothing in the image reads it; the container's own device flags
are what select the cards. **INFERRED**
**`*_VISIBLE_MODULES` is not a filter in this stack** (**INFERRED**). It is a **local-index →
module-id table**, and it can differ from the vendor tool's index order. **MEASURED**

**The failure:** two processes that each pick the same **physical** module under different
**local** views do **not** both get it. Module acquisition is an **exclusive lock** — one module,
one process. The second requester **fails loudly** at device-acquire, and if it is a worker that
surfaces as a worker-init failure that reads like a device fault. There is **no silent sharing and
no state in which both run**. **MEASURED**

**Rules that follow:**

1. **Check what you can see before choosing anything.** Count the devices you have, and read the
   module-id list, before you decide how to pin.
2. **Use the view you were given.** If the environment already gives you a clean dense view, use
   **relative** numbering — and pin by **module id**, not by the vendor tool's index order, which is
   a third numbering ({numref}`sec-multi-device-pinning-and-concurrent-processes`).
3. **Pinning is the first device call you make — or an environment variable you export.** Setting
   the device as the first HPU call writes the module-id variable and establishes the mapping; you
   can also **export that variable yourself** to pin a process, which is what a launcher or a
   per-rank worker does. It is read **lazily** at device-acquire time, so it may be set *after* the
   imports as long as it precedes the first HPU tensor; a non-numeric value fails at **allocation**,
   not at import. **MEASURED**
4. **No self-report API is reliable** — the obvious "which device am I on?" calls can all report
   `0` regardless. **Read the module-id environment variable** (the one the runtime writes, or the
   one you exported) rather than asking the tensor. **MEASURED**
5. **Pin to an idle device; a device above baseline is *held*, not shared.** Acquisition is
   exclusive (the failure mode described above), so a device showing much more than the idle
   footprint has a process **holding** it — ordinarily **another HPU job** (another agent's, another
   user's, or yours), and only secondarily a non-HPU holder or a stale/interrupted run. A pin set
   must therefore be a **partition**: one distinct module per job.

This section is deliberately general: it is about the *mechanism*, and the specific environment
variables are named per-deployment. The manual does not assume any one container layout.

**What this section does not know.** Whether the module-id table's own value also restricts the
candidate set the driver picks from when *nothing* is pinned is **not established** — the binary
analysis finds the PT-bridge's by-type function does not consult it (**INFERRED**), but the
driver/thunk level is not settled (`hpu_isolation` §10.2), and the two-process arm we *have*
(two unpinned processes, watching which modules they take) used the container's **full** table,
so it cannot separate the table from the container's `--device` cgroup. A **discriminating** arm
is still open. The deployment-named treatment, the numberings, and the per-rank rule are in
**{numref}`sec-multi-device-pinning-and-concurrent-processes`**.

---

(sec-where-to-look-things-up-yourself)=
## Where to look things up yourself

Three introspection routes, all of which we used to produce this chapter:

| route | what it gives | example |
|---|---|---|
| **`DUMP_POST_GRAPHS=<dir>`** | one JSON per compiled graph with a **literal per-node `"engine"` field**, plus `guid`, `type`, `is_logical`, `origin_nodes`, `exec_order_idx`, `bundle_index`, and the cost fields ({numref}`sec-the-cost-models-and-their-error-signs`) | [`dump_post_graphs.py`](examples/01-hardware/dump_post_graphs.py) |
| **`LOG_LEVEL_ALL=2` alone** | per-recipe arc jobs naming the engines: `(for 0[TPC])`, `(for 1[MME])`, `(for 2[DMA])` — the cheapest independent confirmation | same example, second half |
| **the SynapseAI C++ API** | build and launch a graph yourself; enumerate the recipe's launch tensors; read the GC's own node-type GUID table | [`synapse_cpp_minimal.cpp`](examples/01-hardware/synapse_cpp_minimal.cpp) |

Two gotchas worth knowing before you try them:

- **`DUMP_POST_GRAPHS=<path>` must point at a directory that already exists.** If it does not, the
  compiler treats the path as a *file*, and concurrent writers race and fail the compile
  (`synStatus 26`). `mkdir -p` first. **MEASURED**
- **`**`-globbing skips hidden directories.** The dumps land in a dot-directory, so a shell glob
  can silently see a small fraction of them (one recon saw **24 of 1,141** files). Use
  `os.walk`/`find`. **MEASURED**
- **There are two dump mechanisms, and confusing them costs a run.** `DUMP_POST_GRAPHS` is the
  **graph compiler's** post-graph JSON — the per-node table the row above describes. The torch
  bridge has a separate family: **`PT_HPU_GRAPH_DUMP`** (on/off), **`PT_HPU_GRAPH_DUMP_MODE`**,
  **`PT_HPU_GRAPH_DUMP_FORMAT`** and **`PT_HPU_GRAPH_DUMP_PREFIX`**, which writes torch-level graph
  visualisations, not post-graph node tables. Both exist in the shipped libraries — `GCFG_DUMP_POST_GRAPHS`
  in `libSynapse.so`, the four `PT_HPU_GRAPH_DUMP*` env-flags in the bridge's
  `libhabana_pytorch_backend.so` (**source read**, verified by symbol and string in the shipped
  binaries) — so a project can enable one, believe it enabled the other, and read the empty
  directory as a failure. **Check which instrument you enabled before you conclude anything from an
  empty dump.** *(The value set of `PT_HPU_GRAPH_DUMP_MODE` is **UNKNOWN** here: only the literal
  `compile` was found in the shipped binary, and the package ships no documentation for it. What
  would settle it is a read of the bridge's env-flag registration.)*
- **`DUMP_POST_GRAPHS` is read once per process.** In a job that compiles in more than one phase, the
  per-phase directories all land in the **first** phase's — so a later phase's empty directory is
  **not** evidence of "no compile". **MEASURED**

### A note on where the vendor claims in this chapter come from

The vendor rows cited above — the SRAM size, the TPC local memory, the queue taxonomy, the fp8
datatype description — are cited to **public sources**: the upstream Linux kernel's habanalabs
driver, the vendor's published documentation (`docs.habana.ai`) and the vendor's published PDFs.
Every citation in this chapter is a URL or an upstream file path that a reader can fetch.

**The manual does not depend on those sources being reachable.** Every claim is stated in full in
the text — the citation is for *checkability*, not for access. A reader who cannot fetch a vendor
page still gets the same chapter, and those rows are the ones least likely to change.

---

## What to carry forward

1. **Three engines — 24 TPC, 4 MME, 8 DMA tids (4 cores × 2 lanes; 5 DRAM/SRAM lanes).** "5
   queues" and "8 tids" are both correct about different things.
2. **One transfer at a time per lane; five lanes in parallel (measured Σ/union 2.79–2.97×).**
3. **No op → queue mapping** — the lane is a per-transfer round-robin choice.
4. **One compiled recipe routinely contains all three engines** (989 of 4,765 handles carry all
   three). Do not count nodes naively.
5. **Bandwidth is size-dependent.** 2,147 GB/s for the TPC stream at ≥134 MB; the DMA engine is
   ~1,776 GB/s at 16–64 MB and ~2,025 at ≥256 MB. **Eager `torch.copy_` is TPC, not the DMA
   engine.**
6. **The cost models have different error signs** — the MME model is accurate to 0.5 %; the DMA
   model is a size-dependently optimistic lower bound; the TPC model runs at **1800 MHz** for cycles
   and **1700 MHz** for its bandwidth terms, so its error's sign depends on which term dominates.
7. **A marker duration is not automatically an execution window.** Only TPC is a true start→halt
   span; the MME's inflation is cross-tid (so its union is usable); the DMA's is not.
8. **Never quote a rate from an arm that failed its precondition.**
9. **Pre-flight every trace** — a stale profiler plugin path silently yields a trace with no
   device events at all.
10. **Two notions of device identity** — conflating them mis-pins a process with no error at pick
time; and a module is acquired **exclusively**, so a second requester of a held module **fails
loudly** rather than sharing it.
11. **Everything is compiled for the exact values it saw** — shapes *and* integers. An N-layer
    model is an O(N × buckets) graph count **by construction**; check a count against that
    arithmetic before treating it as a bug.

**Next:** {doc}`07-overlap` takes the engine model
above and derives the rules for making independent work actually run at the same time.

---

(sec-what-it-is-one-48-mib-pool-immediately-below-dram)=
## What it is: one 48 MiB pool, immediately below DRAM

The aperture is a **raw device address range** in the same "driver device map" address space that
`synDeviceMalloc` hands out. Read from the device at runtime via `synDeviceGetAttribute`:

```
SRAM_BASE_ADDRESS      = 0x1000fffffd000000
SRAM_SIZE              = 50331648        (48 MiB, exactly)
TPC_ENABLED_MASK       = 0xffffff        (24 TPCs)
ADDRESS_ALIGNMENT_SIZE = 128
CLK_RATE               = 1650 MHz
MAX_RMW_SIZE           = 16777216
```

**MEASURED.** The arithmetic closes exactly, and it closes against the **driver's** constant rather
than against every address the runtime reports: `SRAM_BASE + 48 MiB = 0x1001000000000000`, which is
`DRAM_PHYS_BASE` in the public header cited below. **A one-byte overrun at the top walks into DRAM**,
and copying past the aperture faults the card ({numref}`sec-safety-how-to-brick-a-card-and-how-not-to`) — that fault is measured, and it is the reason
the bounds rule exists.

> **⚠ There are two different "DRAM base" numbers, and they are not interchangeable.**
> `synDeviceGetAttribute` reports a `DRAM_BASE_ADDRESS` of `0x1001001800000000`; the **physical** base
> in the driver header is `0x1001000000000000`. They are different constants from different spaces,
> and **subtracting one from the other does not give a hole** — an earlier revision of this chapter
> did exactly that and published a "384 MiB hole" that matches neither figure. What is *measured* is
> narrower and sufficient for the safety rule: **copies past the aperture fault the device.** The size
> of any unmapped gap between them is **UNKNOWN** here.

The base and size are also in the public driver:

- **Source (public, checkable):** the upstream Linux kernel's habanalabs driver —
  `drivers/accel/habanalabs/include/gaudi2/gaudi2.h` (`SRAM_BASE_ADDR`, `SRAM_SIZE`). Line numbers
  move between releases; check the symbol, not the line. This is the same citation {numref}`sec-memory` uses for the
  48 MiB figure.

**Reserved low.** The HCL reservation (320 KiB) and the per-graph non-bundle reservation ({numref}`sec-the-budget-is-the-device-s-size-minus-a-graph-dependent-rese`) come off the top of
the budget. The 2 KiB SCAL reservation (`SCAL_RESERVED_SRAM_SIZE_H6 = 0x800`) is **inside** the
HAL's SRAM size rather than subtracted again — the measured budget identity in {numref}`sec-the-budget-is-the-device-s-size-minus-a-graph-dependent-rese` has no term
for it, which is how this was caught. In practice **the graph compiler places the first
tensor it puts in SRAM at `SRAM_BASE + 0x80000`** (512 KiB) — **MEASURED**, and stable across
unrelated graphs. **An address scan that finds values at exactly `SRAM_BASE + 0x80000` has found a
real placement, not a coincidence**; an audit that reports "SRAM is in use" from one such hit alone
has not distinguished a placed operand from this fixed first-allocation offset.

**One pool, many clients.** `NUM_OF_DCORES = 4`, `NUM_OF_TPC_PER_DCORE = 6` → **24 TPCs**;
`NUM_OF_MME_PER_DCORE = 1`, `GAUDI2_NUM_MME = 4` → **4 MMEs**; one central SRAM. So SRAM is a
**28-client contended resource** — there is no per-TPC and no per-MME SRAM. Any claim that a tensor
"is in SRAM" is therefore a claim about a contended pool, and the useful measurement is a contention
curve, not a single peak number.

> **The vendor block diagram is wrong about the MME count** — it labels the right-hand block
> "2×MME", while the driver headers give **4** and a trace shows **4 MME tids** ({numref}`sec-the-three-engines`). The same
> diagram is right about the 6 HBM stacks and the single central 48 MB SRAM. **A vendor block diagram
> can carry a wrong engine count while being right about everything else** — confirm a load-bearing
> layout fact against a header constant before building on it.

**On bandwidth, and the negative it leaves.** HBM spec is **2.45 TB/s**; **2.147 TB/s** is the
achieved rate (87.6 % of spec), not a second envelope — {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`'s framing is correct and this chapter does
not change it. Across ~150 gated measurement points in the campaign behind this chapter, the maximum
bandwidth observed **anywhere** was **2,306 GB/s = 94 % of spec**, and nothing in that set exceeded it.
On-die SRAM slower than off-die HBM is not credible, so a ceiling that never rises above HBM was
consistent with **nothing in that programme being SRAM-resident at a size that mattered** — which {numref}`sec-the-compiler-already-slices-into-it`
explains.

**The compiler carries its own number for the pool, and it is much higher than anything measured:
6,554 GB/s.** `Gaudi2HalReader::getSramBwGBps()` returns `0x199a` — a **planning constant, not a
measurement**, and about **2.7×** the ~2.3–2.4 TB/s per-core band the TPC arms reach ({numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`, {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`).
Read it as the ceiling an engine with more appetite would be chasing — the MME — and not as a rate
any TPC has achieved from the pool. **source read** (shipped 1.24.2 `libSynapse.so`; the same reader
returns 1945 for HBM and 970 *per DMA engine*, {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`).

**That negative has since been tested, and it moved by 1.4 %.** The one **SRAM-resident** arm measured
since ({numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`) reaches **2,338 GB/s = 95.4 % of spec** — above the old 2,306 GB/s ceiling, and still
below spec. {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s independent HBM-side measurement brackets it too: six well-packed TPC arms sit
dead flat at **2.26–2.43 TB/s**. **MEASURED.** **The size of that move is the finding**: it points at the
**TPC array**, not the memory, as what limits a TPC read — so putting the bytes in SRAM buys a per cent
or two at that limit rather than the multiple the two memories' specifications would imply. **That last
step is INFERRED rather than measured** — one SRAM point inside an HBM-fed band does not distinguish the
array's cap from SRAM's own supply to a TPC ({numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`).

---

(sec-the-compiler-already-slices-into-it)=
## The compiler already slices into it

This is the part most readers do not know, and it inverts the usual intuition. SRAM placement is not
something you opt into; **it is a graph-compiler pass that runs on every multi-node graph**, and the
question is only whether your tensors qualify.

(sec-there-are-two-sram-subsystems-and-one-of-them-is-dead-code)=
### There are two SRAM subsystems, and one of them is dead code

**The dead one.** `Gaudi2Graph`'s constructor hardcodes the allocation mode:

```c
getGraphAnnotation().memoryStrategyParams.allocatinMode = ALL_IN_DRAM;   // sic: "allocatinMode"
```

and the compiler *contains* a complete SRAM memory-strategy optimizer —
`MemoryStrategyManager::runOptimizationTrials` — which trials `ALL_IN_SRAM_PERSISTENT`, then
"activations in SRAM + static tensors prefetched", then falls back to DRAM, with capacity accounting,
fragmentation and prefetch-buffer sizing.

**Nothing calls it.** Its only call site is inside its own file, and its header is included by no
other file in the tree. **The memory-strategy optimizer is orphaned dead code in the 1.16-era tree we read** — it was not
checked against the 1.24.2 binary. **source read.** Most likely the static-tensor *prefetch* path is
Gaudi 1-era and was never validated on Gaudi 2 — that is the source's own guess, and it is **open**.

**The live one.** `passes/sram_management/` — **18,074 lines** across ~90 files — is a different
system and it *does* run. Its entry point is `SRAMSlicingManager::sliceGraph()`, which is gated on one
knob and then builds and solves slicing strategies:

```c
if (GCFG_SRAM_SLICER_MAX_CAPACITY_BYTES.value() == 0UL) return true;   // 0 = DISABLED
snapshotPreSlicingSizes(m_graph);
DuplicateMmeInputsHandler::handleDuplicateMmeInputs(m_graph);
m_normsHandler.findAndRemoveSliceNormNodes();
generateInitialBundles();
generateInitialStrategies();
expandAllBundles();
preSlicingOptimizations();
sliceAllBundles();
```

`generateInitialBundles()` produces five typed bundle classes — `m_mmeBundles`,
`m_tpcScalarPipeBundles`, `m_tpcBundles`, `m_rmwSectionBundles`, `m_dmaTransposeBundles`.
**`m_mmeBundles` exists specifically to slice MME operands so they fit in SRAM and to bundle nodes so
data stays resident**, and `flatten_mme.cpp` carries the comment *"If operand is in sram, flattened
tensor should also be in sram"*. **The compiler is designed for the MME to read SRAM.** **source read**

(sec-the-budget-is-the-device-s-size-minus-a-graph-dependent-rese)=
### The budget is the device's size minus a graph-dependent reservation

The arithmetic, in `SlicingBrain::initKnobsValues()`:

```
nonBundleSramCap   = NonBundleSramTensorComp::getGraphNonBundleTensorSramSize(graph);
calculatedSRAMSize = halReader->getSRAMSizeInBytes() - nonBundleSramCap;   // aligned down to 256 KiB
knobs.maxSRAMCapInBytes = std::min(GCFG_SRAM_SLICER_MAX_CAPACITY_BYTES, calculatedSRAMSize);
```

Measured byte-exact on one graph: `maxRange.size = 49,805,312` = `50,331,648 − 526,336`, where
526,336 = 327,680 (HCL) + **198,656** (non-bundle). **The non-bundle reservation varies with the
graph**, so treat ~194 KiB as a floor, not a constant. The log line reads "available SRAM 47.25 MB";
**trust the byte value**, because the log's MB unit does not reconcile exactly against either decimal
or binary MB.

At defaults **neither knob is responsible for the budget** — it is simply the device's SRAM size minus
the reservation. **The one user-settable lever is `GCFG_SET_SRAM_SIZE`, and it can only *lower* the
budget** (`min`).

(sec-the-knobs-quoted-from-the-shipping-binary)=
### The knobs, quoted from the shipping binary

These are all present in the **1.24.2** `libSynapse.so` this manual was written against, with the
help text below — **source read**, checkable on any install with
`strings -a /usr/lib/habanalabs/libSynapse.so | rg GCFG_SRAM`:

| knob | help text in the shipped binary |
|---|---|
| `GCFG_SRAM_SLICER_MAX_CAPACITY_BYTES` | *"Maximal SRAM capacity to use when slicing operation to fit in SRAM **(0: Slicing disabled; -1: Use platform default)**"* |
| `GCFG_SET_SRAM_SIZE` | *"Set SRAM size in bytes **(0 == default)**"* |
| `GCFG_SCRATCHPAD_SRAM_MAX_SIZE` | *"This flag controls the max size for auxTensor without data to be in SRAM"* |
| `GCFG_SRAM_SLICER_COST_MODEL_ENABLED` | — |
| `GCFG_SRAM_SLICER_GRAPH_SIZE_OPTIMIZATION_ENABLED` | — |
| `GCFG_MIN_SLICE_SIZE_FOR_SRAM_FILLING` | *"Minimal slice size eligible for fill directive (fetch) from HBM to SRAM. Smaller slices will be read from HBM regardless of the solver directives."* |
| `GCFG_NON_BUNDLE_SRAM_ALLOCATION_FACTOR` | *"Factor to allocate non bundle tensors in SRAM — factor from max live capacity. <1 for disable"* |

> **Read the help text, not the name — it is where this subsystem's two traps live.**
> **(a)** `SRAM_SLICER_MAX_CAPACITY_BYTES = 0` **disables slicing**; `UINT64_MAX` (the default) means
> "no user cap", i.e. the **full** budget with slicing **on**. A value of `UINT64_MAX` observed
> anywhere means *"slicing enabled, no cap"* and must **never** be read as "SRAM disabled".
> **(b)** `GCFG_SET_SRAM_SIZE` clamps with `min` against an **`unsigned`**, and the next step
> **subtracts** the non-bundle reservation from it. Set it **below** that reservation and the
> subtraction **underflows** to a huge budget — the exact opposite of the clamp, and it looks
> identical to "the slicer ignored my setting". **To force a fallback, use a value comfortably above
> the reservation** (4 MiB, not 1 MiB), and **gate on `maxRange.size` in the log**, never on
> `inSram: false`.

Private (`MakePrivate`) knobs are refused with *"is internal config. cannot be set without
ENABLE_EXPERIMENTAL_FLAGS"* — but they **are** settable once `ENABLE_EXPERIMENTAL_FLAGS=true` is set
in the environment **before Synapse init**, in both directions. That gives you a working control arm:

```bash
ENABLE_EXPERIMENTAL_FLAGS=true SRAM_SLICER_MAX_CAPACITY_BYTES=0   # slicing OFF  <- the control
ENABLE_EXPERIMENTAL_FLAGS=true SRAM_SLICER_MAX_CAPACITY_BYTES=46137344   # 44 MiB cap
```

**MEASURED:** with `=0`, `inSram: true` drops **3 → 0** on the same graph and the `EPOCH_ALLOC`
"Allocate N Tensors in Sram" lines drop 2 → 1. Note `synConfigurationSet` is **context-dependent**: **without** experimental flags it returns
`synInvalidArgument` and the env path is silently ignored; **with** them it works at runtime (rc = 0,
exact readback) — but the capacity is **latched before the first compile**, so a runtime change does
not affect a graph compiled afterwards in the same process ({numref}`sec-interleave-the-arms`). Set it in the environment, and
give each arm its own process.

(sec-allindram-is-the-default-mode-and-it-does-not-mean-nothing-i)=
### `ALL_IN_DRAM` is the default mode — and it does not mean nothing is in SRAM

The `ALL_IN_DRAM` default ({numref}`sec-there-are-two-sram-subsystems-and-one-of-them-is-dead-code`) invites the conclusion *"therefore no ordinary graph uses SRAM"*.
**That conclusion is wrong, and it was wrong in this project's own notes first.** `ALL_IN_DRAM` is the
default *allocation strategy*; specific tensor classes are placed in SRAM regardless of mode, by the
`setTensorInSram()` call sites and by the live slicer.

An empirical scan of the engine's own recipe cache refutes it directly: **≥ 31 % of that port's decode
recipes already contain SRAM-window tensor addresses** (92 of 299, 13 distinct offsets, up to
`+25.31 MiB`). **MEASURED**, and the fraction is a **lower bound**: a serialized recipe stores **one** SRAM base at
a fixed offset and encodes per-node placement as base-relative patch data, so an absolute-address
scan of a recipe **under-reports**. The same class of evidence exists here — **32 of our own archived
post-graph dumps carry `"allocation": "SRAM"`** (plus 40 more in working scratch, which is
disposable and will not survive a cleanup). Re-runnable: `rg -l '"allocation"\s*:\s*"SRAM"'`.

So SRAM **is** in use in production decode graphs — for **small scratch tensors at 0.3–1 MiB scale,
not for activations or weight tiles.** That is the honest reading, and it is a statement about
**capacity**, not about absence.

---

(sec-the-routes-that-do-not-work-and-one-nobody-has-tried)=
## The routes that do not work — and one nobody has tried

Each of these was tried and refused. Two of them **fail silently**, which is why they are here.

| route | result |
|---|---|
| `synDeviceMalloc` at a requested SRAM address | returns **`synSuccess`** and hands back a **DRAM** address. The header says the request is *"a hint"* and that malloc *"will succeed regardless"* — **the returned-address comparison is the only thing that catches it.** |
| `synTensorSetDeviceAddress` / `synSectionSetDeviceAddress` | **not declared in the shipped headers** — a search, not a proof of absence |
| `MEMORY_ATTRIBUTE_SRAM = 4` | **untried, not refuted** — the only support for this row is a header comment (`// currently not supported`), and a header comment is not evidence ({numref}`sec-using-sram-directly-the-two-routes-that-work`). Nobody has tried it. |
| a TPC kernel computing the address | **impossible, and silently wrong** — see below |
| `AuxTensor.sramAlloc` | **dead field** ({numref}`sec-using-sram-directly-the-two-routes-that-work`) |
| asking the orphaned memory-strategy optimizer | **dead code** ({numref}`sec-there-are-two-sram-subsystems-and-one-of-them-is-dead-code`) |

### The TPC cannot address SRAM, and it fails without an error

`tpc-clang -march=gaudi2` has **no 64-bit integer type** — it rejects `unsigned long long` outright —
and reports `__SIZEOF_POINTER__ 4`, `__POINTER_WIDTH__ 32`. **Both `void*` and `__global void*` are
32-bit.** A TPC pointer cannot hold a 48-bit device address.

Global memory is reachable **only through a tensor descriptor** (`gen_addr` + `ld_g`/`st_g`), whose
base register Synapse patches. Write `*(volatile uint*)0x1000fffffd100000 = x` and you get:

```
ld_l  %S0, -0x2f00000      # LOCAL load
st_l  -0x2f00000, %S1      # LOCAL store
ld_l  %S1, -0x2f00000
```

`-0x2f00000` is the signed 32-bit reading of `0xFD100000` — the low half of the address. `0x1000ffff`
was **silently discarded**, and the emitted ops are **local-memory**, not global. Because TPC local
memory is 1 KiB scalar + 80 KiB vector, the offset **aliases** (`0xFD100000 mod 0x20000 == 0` → local
offset 0, the kernel's own scalar state). **The round trip genuinely holds — at the wrong address.**
In the run behind this section the readback returned a value a *previous process* had left there, so
the probe reported success. It then faulted the engine asynchronously **while every Synapse call in
the run returned `synSuccess (0)`**. **MEASURED**

> **Rule: "it compiles" is not evidence that a TPC kernel emits the access you think.** Read
> `tpc-clang -S` and look for `ld_g`/`st_g` (global, tensor-relative) versus `ld_l`/`st_l` (local). A
> hardcoded address that compiles to `ld_l`/`st_l` is not an address at all. This is the same class as
> {numref}`sec-the-cost-currency-is-the-bundle-not-the-instruction`'s VLIW-bundle point: the listing is the ground truth, not the source.

---

(sec-how-to-observe-it)=
## How to observe it

You cannot control placement, so **observing** it is the skill. There are two instruments and both
have a trap that makes silence look like a result.

(sec-the-loggers)=
### The loggers

`hl_logger` resolves levels in this precedence:

```
LOG_LEVEL_<LOGGER_NAME>      highest
LOG_LEVEL_ALL_<prefix>
LOG_LEVEL_ALL                lowest
```

Values are **integers, not strings**: `TRACE=0 DEBUG=1 INFO=2 WARN=3 ERROR=4 CRITICAL=5 OFF=6`. There
is a **parallel `LAZY_LOG_LEVEL_*` set**, and **which one is live depends on the execution mode** —
so **set both forms**. Logger names come from `HLLOG_DEFINE_MODULE_LOGGER(...)`:

```bash
LOG_LEVEL_SRAM_SLICE=0 LAZY_LOG_LEVEL_SRAM_SLICE=0        # slicer strategy dumps
LOG_LEVEL_SRAM_SOL_GEN=0 LAZY_LOG_LEVEL_SRAM_SOL_GEN=0    # solution generation  <- the inSram lines
LOG_LEVEL_EPOCH_ALLOC=0 LAZY_LOG_LEVEL_EPOCH_ALLOC=0      # why a tensor went to SRAM or DRAM
LOG_LEVEL_COST_MODEL=0                                    # what slicing is thought to be worth
LOG_LEVEL_GC=2                                            # "Memory strategy params are:"
```

The binary also carries a metrics line worth grepping for:
*"Metrics : SRAM Capacity : {}[MB], MME Utilization : {}, HBM Bandwidth: {}[GB/s], SB Reuse : {},
Double-Buffer : {}"*.

> **⚠ The compiler is ASYNCHRONOUS, and the log is truncated twice — two independent ways to read
> silence as a result.**
>
> 1. **`torch.hpu.synchronize()` returns while the graph compiler is still working.** Its placement
>    lines land **seconds later** (measured: TPC-binary extraction at 04:32:54, `SRAM_SOL_GEN` at
>    04:32:58, against a synchronise that returned in 0.2 s). Reading `graph_compiler.log` straight
>    after the first call is therefore **a race, and it is usually lost**. **Poll until the log's
>    delta contains `epoch size:`** — or the slicer's explicit give-up line `No slicing dims were
>    found` — before reporting anything.
> 2. **The log is truncated at process start and again at exit**, so a shell `cp` taken after the
>    process ends reliably captures **0 bytes**. That is the real mechanism behind "every log in this
>    batch was empty", and it is **not** the same as "logging was off". **Read the log in-process**,
>    and print its size in the harness so a failed capture is visible as a failed capture.
>
> **Every placement reading in the campaign behind this chapter was exposed to (1)**, including
> readings reported as facts. Treat any placement number not gated on a completed log delta as
> provisional. GC may also write to a *separate* file (`GRAPH_COMPILER_SEPARATE_LOG_FILE`).

(sec-the-gates-that-make-an-a-b-an-a-b)=
### The gates that make an A/B an A/B

Four gates, and an arm that fails any of them is not the arm you think it is:

1. **The placement line for the operand you are actually measuring — not a count of `inSram: true`
   lines.** A count can be non-zero for an operand that is not the one under test; that happened
   ({numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`), and it reads as a pass. Not "the run succeeded" either.
2. **`maxRange.size` identical across arms.** If the clamp did not take effect, any timing under it
   is meaningless ({numref}`sec-the-knobs-quoted-from-the-shipping-binary`).
3. **`hl-smi` uncorrected-event count before and after** ({numref}`sec-safety-how-to-brick-a-card-and-how-not-to`).
4. **The graph's `workspace_size`, when the arm is supposed to materialise a DRAM copy.** **256 B** means
   nothing was materialised; anything substantially larger means a DRAM copy was allocated. The expected
   size is arithmetic only for a **single** aux tensor — `2 × buffer + 256 B` ({numref}`sec-using-sram-directly-the-two-routes-that-work`) — because with N
   aux allocations in one graph the workspace is one **pool** ({numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`'s 16-node arm reads 92,274,944 B).
   Either way it is also what catches a tile that silently fell back.

(sec-interleave-the-arms)=
### Interleave the arms

`A,B,A,B` — not `A,A,B,B`. Sequential blocks confound drift with effect.

**But the interleaving has to be at PROCESS level, and that is not obvious.**
`synConfigurationSet` for the capacity knob **does** work at runtime — rc = 0, exact readback,
accepts `0` / `4194304` / `33554432` / `UINT64_MAX` — yet **it does not change placement for a graph
compiled afterwards in the same process**: compile #1 at the default and compile #2 with the capacity
set to `0` both report `inSram: true`. **The capacity is latched before the first compile**, so an
**in-process A/B is dead** and the two arms must be separate processes. Set the knob in the
environment and give each arm its own process.

**And interleaving does not replace measuring the floor.** This project's own first attempt *was*
interleaved — `A,B,A,B`, two rounds — and still produced a confident **12.9 % "slower"** result. The
error was not the ordering; it was that **no noise floor had been measured yet**. Ordering removes
drift; only a floor tells you whether the delta is real.

---

(sec-verifying-that-a-tensor-is-actually-in-sram)=
### Verifying that a tensor is actually in SRAM

**Placement fails silently** — the graph still runs, just from HBM — so "I think it's in SRAM" is
worth nothing. There is a ladder of instruments; each proves something different, and each has a trap.

| instrument | what it proves | its trap |
|---|---|---|
| `[SRAM_SOL_GEN]` **`inSram: true`** plus the slice/buffer line | the slicer placed **this** operand | valid only after a **completed log delta** — the compiler is asynchronous ({numref}`sec-the-loggers`) |
| `[EPOCH_ALLOC]` `Allocate N Tensors in Sram` / `epoch size:` | how much actually went to SRAM | 0 bytes is not "no slicing" until the give-up line is present |
| **`No slicing dims were found`** | placement was **attempted and refused** | this is the *positive* evidence of a silent failure — the most useful line in the log |
| `maxRange.size` | the budget actually in force | must be identical across arms, or the clamp did not take ({numref}`sec-the-knobs-quoted-from-the-shipping-binary`) |
| post-graph dump `"allocation": "SRAM"` | a tensor is section-backed in SRAM | a **graph-node** fact, not runtime occupancy — and it needs a cold cache, since a hit builds no graph |
| a scan of the recipe for 64-bit values inside `[SRAM_BASE, SRAM_BASE + 48 MiB)` | a recipe carries SRAM addresses | **under-reports**: one base at a fixed offset, with per-node placement as base-relative patch data |
| **`synRecipeSerialize`** → scan the written file for in-window 64-bit values | the aux tensor's **actual device address** | the check that separates real placement from a silent fallback — one in-window value at a fixed offset here, none in the DRAM window |
| **the graph's `workspace_size`** — 256 B against a non-trivial value; `2 × buffer + 256 B` only for a **single** aux | whether the compiler **materialised a DRAM copy** of the buffer | it is a **graph-object** field, so it appears in only a minority of dump files (224 of 21,763 in one census, {numref}`sec-an-in-place-write-costs-what-the-functionaliser-can-see-a-vi`); read it for *the* graph that ran, and prefer it to any count of placement lines |
| **a runtime signature scan** — write a known pattern into the aperture and DMA it back | the aperture is real and yours to populate | needs `synHostMalloc` staging; a plain heap buffer returns 34 and tells you nothing ({numref}`sec-using-sram-directly-the-two-routes-that-work`) |
| re-gating the placement line for the operand under test on the **exact graph** | *this* graph placed *that* tensor, not one that looked equivalent | construction decides placement, not shape ({numref}`sec-graph-structure-not-execution-mode`); and a **count** of `inSram: true` lines is not the gate ({numref}`sec-the-gates-that-make-an-a-b-an-a-b`) |

**The principle under all of them, and it is the transferable part:** *require a property the wrong
explanation cannot produce.* An address inside the aperture. A byte-exact host DMA match. `st_g`
rather than `st_l` in a TPC listing. A fault that the alternative explanation would also have produced
proves nothing.

---

(sec-what-it-is-worth-measured-and-why-the-gain-is-small)=
## What it is worth — measured, and why the gain is small

**This section used to take a position instead of quoting a number:**

> **SRAM should be significantly faster than HBM for a compute engine that reads from it. We have not
> yet demonstrated that.**

**That is out of date. It has been demonstrated on the TPC path**, and this section states the size of
the effect and — the more useful half — what can and cannot be said about why the gain is small.

**The measurement, and the conditions that decide what it means.** One **custom TPC kernel**
(`sram_bw_gaudi2`), built with `tpc-clang` on the same glue and entry-point pattern as `fp4_dequant`,
driven from a C++ Synapse harness. The buffer is declared as an **aux tensor** with `noInit = 1` — the
one route to a guaranteed SRAM buffer ({numref}`sec-using-sram-directly-the-two-routes-that-work`). **Same kernel, same buffer size, same launch in both
arms**; the only difference is placement, selected by `SCRATCHPAD_SRAM_MAX_SIZE` — at the default the
buffer is in SRAM, at 1 MiB the compiler sends it to the DRAM workspace instead. *(This is a plain
size comparison, and **not** the knob whose unsigned-underflow trap {numref}`sec-the-knobs-quoted-from-the-shipping-binary` warns about — that one is
`GCFG_SET_SRAM_SIZE`; and neither arm is gated on the knob's name, only on the workspace size below.)*

**The placement gate is the workspace size.** **256 B** means nothing was materialised; a non-trivial
workspace means a DRAM copy was allocated. **Both arms' values are observed, and the DRAM one is named to
its configuration:**

| arm | workspace | configuration | what it means |
|---|---|---|---|
| SRAM | **256 B** | **4 MB × 16 nodes** (observed) — and definitionally the value for *any* aux that lands in SRAM | nothing materialised; the buffer is in the aperture |
| DRAM | **92,274,944 B** (88 MiB + 256 B) | **4 MB × 16 nodes** | the compiler allocated a DRAM copy |

**Do not expect `2 × buffer + 256 B` here.** That rule is a **per-tensor accounting for a single-aux
graph** ({numref}`sec-using-sram-directly-the-two-routes-that-work` — exact on a 12 MiB aux and on a 64 MB tile), and it **does not describe a 16-node arm**:
with 16 independent aux allocations in one graph the workspace is one **pool**, which is why 16 × 4 MB
reads 88 MiB + 256 B rather than 8 MiB + 256 B. So the gate has a **quantitative** form for one aux and a
**qualitative** form here — 256 B against tens of MB — and a reader reproducing the 16-node configuration
should expect the pool, not ~8.4 MB. *(The 32 MB × 16 arm's DRAM workspace value is not in the record
behind this section.)*

| configuration | SRAM | DRAM | ratio |
|---|---|---|---|
| **4 MB × 16 nodes = 64 MB read** | **1,141.7 GB/s** (1154.6 / 1123.7 / 1146.8) | **1,036.4 GB/s** (1046.1 / 1032.2 / 1031.0) | **+10.2 %** |
| **32 MB × 16 nodes = 512 MB read** (highest rate) | **2,338 GB/s** | **1,974 GB/s** | **1.18×** |

**MEASURED** — same box, one process per arm, gate read on every run. *(The DRAM value is the one observed
on the **4 MB × 16** arm. The **32 MB × 16** arm's DRAM workspace byte value is not in the record behind
this section, so that row's gate is the qualitative one: an SRAM arm at 256 B against a non-trivial DRAM
workspace.)*

**The 4 MB row is the one that carries the direction, and it is the headline.** Three reps per arm, and
the distributions do not overlap: SRAM's **minimum** (1,123.7) is above DRAM's **maximum** (1,046.1). A
confirmation run gave 1,151.6 against 1,022.8 — **12.6 %**.

**The 32 MB row is the highest rate we saw, and it is weaker evidence than its precision suggests.** It
is **one SRAM rep against the best of three DRAM runs**, and the DRAM arm alone spanned **1,573–1,974
GB/s across those three identical runs** — so 1.18× is **best-vs-best**, and that arm's own spread is
wider than the effect it is being used to show. That comparison is **conservative for SRAM** (its single
rep against DRAM's best), and it is still not an effect size: quote it as the configuration that reaches
the highest rate. The two rows are also **different kernel versions** (8 accumulators at 4 MB, 16 at
32 MB), so they are two A/Bs, not a size sweep of one.

**Why the gap is small — and the honest answer is that we can say where each arm lands, not fully
why.** `DUMP_POST_GRAPHS` reports **`tpc_working_engines: [24,24,24]` on all 16 nodes**: the full TPC
array is **engaged**, in both arms. **Engaged is not saturated** — that field counts working engines,
and it is not a bandwidth measurement.

| | aggregate | per core (÷ 24 TPCs) | against the measured ceilings |
|---|---|---|---|
| SRAM arm | 2,338 GB/s | **97.4 GB/s** | **+9 %** on {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`'s 89.5 GB/s-per-core stream envelope; **103 %** of {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s 2.26 TB/s floor |
| DRAM arm | 1,974 GB/s | **82.3 GB/s** | **−8 %** on {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`'s envelope; **87 %** of {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s 2.26 TB/s floor, i.e. **~13 % below** it; 81 % of the 2,450 GB/s spec |

**Where each arm lands, with no mechanism attached.** The SRAM arm's 2,338 GB/s is **inside** {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s
**HBM-fed** band of 2.26–2.43 TB/s. The DRAM arm's 1,974 GB/s is **~13 % below that band's floor**. **Why
a DRAM-resident read of this kernel falls short of a rate that HBM demonstrably supplies in {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n` is
NOT established** — and it cannot be a supply limit, because {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s six arms are themselves HBM-fed
and they exceed this arm. The distance between the two arms here is **~18 %** (97.4 against 82.3 GB/s
per core), which is the room SRAM had to win in at this configuration.

**⚠ "The engines bind, not the memory" is INFERRED, not measured, and one point cannot separate the two
explanations that fit it.** What is measured is that **one** SRAM point (2,338 GB/s) lands inside a band
measured **from HBM**. That is equally consistent with **(i)** the TPC array capping at ~2.3–2.4 TB/s
and **(ii)** SRAM's own supply to a TPC happening to be ~2.3–2.4 TB/s. **Nothing in this measurement
distinguishes them**; the discriminating test is {numref}`sec-what-this-chapter-does-not-establish-4` item 2(b) — push the SRAM arm past the array's
rate, or use an engine with more appetite per core.

*(The per-core column in the table above is a division of the aggregate by the 24 TPCs in
`TPC_ENABLED_MASK` ({numref}`sec-what-it-is-one-48-mib-pool-immediately-below-dram`); the same division on {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`'s **2,147 GB/s** aggregate gives **89.5 GB/s per
core**. {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at` quotes the aggregate — the per-core form is spelled out here because it is what makes the
comparison to the array a comparison.)*

> **The honest framing, in one sentence.** *This is a real, repeatable SRAM advantage over HBM on the
> TPC path — **+10.2 % at 4 MB with non-overlapping distributions, and 1.18× at the highest rate we saw
> (32 MB, one rep against the best of three)** — and it is small because both arms land within ~10 % of
> the same per-core band, ~2.3–2.4 TB/s, which **points at** the array rather than the memory as the
> binding constraint (**INFERRED**, above — one measurement does not settle it).*

**Reaching SRAM's own bandwidth needs an engine with more appetite, and that engine is the MME.** The
design intent is explicit — the vendor's architecture page says the SRAM has *"sufficient bandwidth to
allow MME, TPC, DMAs and RDMA NICs to operate in parallel"* — and the compiler is built for it
(`m_mmeBundles` slices MME operands to fit SRAM; `flatten_mme` propagates SRAM placement onto them,
{numref}`sec-there-are-two-sram-subsystems-and-one-of-them-is-dead-code`). **ASSUMED** for the design-intent quote, **source read** for the passes. **What stops it is the
compiler, not the silicon — MEASURED:** an MME operand marked `inSram: true` with `Num of slices: 1`
does **not** shrink the workspace, so that placement **adds a staging copy rather than replacing one**.
That is {numref}`sec-what-this-chapter-does-not-establish-4` item 1, and it is the open half of the question.

**The levers that produced these numbers, in the order they paid** — kernel-level, and transferable to
any TPC kernel that streams:

1. **Loads in flight 8 → 16 per loop iteration, with independent accumulators.** The largest single
   gain. The original `acc = acc + x` chain was latency-bound; independent accumulators keep many loads
   outstanding. **32 accumulators did not help** (2,303 against 2,339 GB/s) — **16 is the knee.**
2. **A bigger tile per node:** 4 MB × 16 → 32 MB × 16, with `SCRATCHPAD_SRAM_MAX_SIZE` raised so a
   32 MB aux still lands in SRAM ({numref}`sec-using-sram-directly-the-two-routes-that-work`).
3. **Chunk 2,048 → 4,096 bytes** per index-space unit, so the inner body is 16 loads rather than 8.

**And the order matters more than the list: the same instrument reported 431.5 GB/s (SRAM) against
429.5 GB/s (DRAM) — identical — before the kernel was fixed.** At five times below the envelope it
could not distinguish memories at all. **A null from a slow kernel is a null about the kernel.**

**Three traps that produced confident nonsense first, recorded as method:**

- **A rate above the hardware's supply is a bug, not a result.** An early version reported **3.3 TB/s**,
  above HBM's 2.45 TB/s spec and therefore impossible. The 1-D index space covered only the innermost
  dimension, so each node read **4 KB instead of 4 MB** and the rate was inflated ~1,000×. **Do that one
  division against the supply before believing the finding** — it is the cheapest check in this chapter.
- **Gate on the specific tensor, never on a count of `inSram: true` lines.** A run reported two operands
  "in SRAM" while the one that mattered was not. The workspace size cannot be fooled this way ({numref}`sec-the-gates-that-make-an-a-b-an-a-b`,
  {numref}`sec-verifying-that-a-tensor-is-actually-in-sram`).
- **64 MB tiles silently fall back to DRAM** — they exceed the 48 MiB aperture, and the *SRAM* arm then
  reads `workspace = 134,217,984 B`. The gate caught a mislabelled arm, which is exactly what the ladder
  in {numref}`sec-verifying-that-a-tensor-is-actually-in-sram` exists for.

**What this measurement does not establish, stated so it is not built on:**

- **Nothing about the MME path.** This is a TPC result; {numref}`sec-what-this-chapter-does-not-establish-4` item 1 is untouched by it.
- **Nothing about SRAM's bandwidth above the TPC band.** 2,338 GB/s is where our **instrument** stopped
  — whether that is the array's cap or SRAM's own supply to a TPC is not separated by one point ({numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`).
- **The harness's own per-rep overhead is not measured**, so the two ratios are **lower bounds** on
  anything: a fixed additive overhead depresses both arms and compresses the ratio ({numref}`sec-what-a-valid-measurement-must-satisfy` item 4).
- **Nothing about a production span.** This is a standalone kernel, not a span A/B, so it does not price
  SRAM for a real decode step. **It routes around the reasons this chapter previously quoted nothing; it
  does not repair them**, and they still stand for any span-level measurement:

  - **The span sample is small and the arms overlap.** Five to ten gated runs per arm, and the pooled
    ranges of the SRAM and control arms overlap — the best control run beat the worst SRAM run.
  - **Those gates are log reads, and log reads are racy** — the compiler is asynchronous and its
    placement lines land seconds after `synchronize()` returns ({numref}`sec-the-loggers`). The source's own later note is
    blunt: *"every placement reading in this project was exposed to this, **including readings reported
    as facts**."*
  - **The arms cannot be interleaved in one process** — capacity is latched before the first compile
    ({numref}`sec-interleave-the-arms`), so any interleaved run needs one process per arm.
  - **The measured span may not be the span that matters.** One arm is a `mul`-producer bf16 GEMM graph;
    another is a compute-bound dequant span where slicing adds double-buffer overhead and there is
    nothing to win. **Neither is a production decode step**, and neither result transfers to the other.

**So a number is quoted now, and its scope is the measurement's scope**: a TPC kernel streaming from a
guaranteed-SRAM buffer, at the two configurations above, gated on the workspace size. **It is not a span
speedup and must not be carried into a decode-step model** — the span A/B that would license that is
still the open item, and {numref}`sec-what-a-valid-measurement-must-satisfy` is what it has to satisfy.

(sec-what-a-valid-measurement-must-satisfy)=
### What a valid measurement must satisfy

This is the part of the work that **is** solid — several of these were learned by getting them wrong —
and any future measurement of this effect has to meet all of them:

1. **One process per arm.** Capacity is latched before the first compile ({numref}`sec-interleave-the-arms`).
2. **Interleave at process level** (`A,B,A,B`), and **measure the noise floor for the graph you are
   measuring.** It is workload-dependent: ±3 % on a 2.1 ms graph, ~10 % / ~30 % on a 0.4 ms one. **A
   floor carried across graphs is not a floor.**
3. **Gate every run on a completed log delta**, never on a log read taken after `synchronize()`
   ({numref}`sec-the-loggers`) — and assert the gate's own reading, for the arm you believe you are in.
4. **Time with `torch.hpu.Event(enable_timing=True)` and `elapsed_time()`.** Wall-clock around
   `synchronize()` did not resolve a delta; events did.
5. **Do not try to raise the timed unit by repeating the work.** `--repeat 4` gave 351 us and
   `--repeat 8` gave 345 us — identical — because `torch.compile` CSEs identical subgraphs. **Vary**
   the work instead.
6. **Quote min and median together, and compare distributions, not single pairs.** A single pairing
   can differ by 2 % while the arms differ by 20 % typically.
7. **Re-gate placement on the exact graph every time.** Whether a tensor is placed at all depends on
   the graph's **construction**, not its shape ({numref}`sec-graph-structure-not-execution-mode`) — so a span that looks equivalent to one that
   was placed can lose placement entirely, silently.

**How {numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`'s measurement scores against this list**, because the list exists to be applied rather than
admired:

| item | {numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`'s measurement |
|---|---|
| 1, one process per arm | **met** — separate process per `SCRATCHPAD_SRAM_MAX_SIZE` value |
| 2, process-level interleave and a floor for *this* workload | **partly met — and the floor is what fails** — a floor was measured and it is **larger than the 32 MB effect** (three identical DRAM runs spanned **1,573–1,974 GB/s**, a **25 %** spread against that row's 18 % ratio), which is why that row is a **rate** and not an effect size; **process-level `A,B,A,B` interleaving is not evidenced** by anything we have |
| 3, gate on a completed log delta | **exceeded** — the gate is a **byte value in the graph dump** (256 B against 92,274,944 B on the 4 MB × 16 arm), not a race with an asynchronous log |
| 4, time with `torch.hpu.Event` | **UNKNOWN, and it is the item to check before reusing these numbers** — this is a C++ Synapse harness, so it has no `torch.hpu.Event`; {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at` records exactly this trap (a per-repetition `launch → sync` read as a device time: bench median 622.1 µs against a device union of 530.5 µs). The per-rep host overhead of *this* harness was not measured. **If it is non-zero it depresses both arms equally and therefore compresses the ratio**, so 10.2 % / 1.18× are lower bounds rather than inflated |
| 5, vary the work rather than repeat it | **met** — the work was varied (buffer size, and later kernel form) rather than the timed unit being raised by repetition; where reps exist they are reported as a distribution |
| 6, min and median together, distributions not single pairs | **met for the 4 MB pair** (three reps, non-overlapping); **explicitly not met for 32 MB**, which is flagged as one SRAM rep against the best of three DRAM runs |
| 7, re-gate on the exact graph | **met** — one kernel, one graph per arm, gated every run |

**The rule that follows is the general one: a measurement is only as good as its weakest item, and
naming which item it is makes the number usable.** Here **four and a half of the seven** are met or
exceeded, item 2 is **partly met**, item 4 is **UNKNOWN**, and the consequence is stated rather than
assumed: the **4 MB** figure is usable as an effect size at its stated scope, and the **32 MB** figure
is usable as a *rate*, not as an effect size.

---

(sec-safety-how-to-brick-a-card-and-how-not-to)=
## Safety: how to brick a card, and how not to

**`synMemCopyAsync` does not validate device addresses.** It returns **`synSuccess`**, issues the
transaction, and an unmapped destination surfaces **asynchronously as a DFA**.

**MEASURED — we did this.** A read-only sweep that walked past `SRAM_BASE + SRAM_SIZE` into the
unmapped space above the aperture, plus a read of a raw DRAM-window address outside any allocation,
produced two DFAs.
Uncorrected events went **3 → 450**; the device dropped to 0 °C / 50 W / Perf N/A, then recovered to
Operational but **required a hard reset** (`hl-smi -r -i <pci-bus-id>`) to clear the counters.

**Rules:**

1. Only ever copy to an address **inside `[SRAM_BASE, SRAM_BASE + SRAM_SIZE)`** or inside a range you
   allocated yourself.
2. **Bound every sweep by `SRAM_BASE + SRAM_SIZE`, read from `synDeviceGetAttribute` at runtime and
   asserted** — not hardcoded twice.
3. **If you cannot establish an address's provenance, do not copy to it.**
4. `hl-smi -Q bus_id,module_id,ecc.errors.uncorrected.volatile.total -f csv` **before and after**;
   abort on any rise.
5. **Host staging buffers must come from `synHostMalloc`.** A plain heap buffer returns
   **`synMappingNotFound (34)`**, which is a statement about the **host** side and says nothing about
   the device address. This exact confusion produced a retracted conclusion — *"SRAM is not
   DMA-addressable"* — in this project's own notes.

> **This is the same error class as item 8 below, "a return code is not a measurement."** Here it costs
> a card rather than a number: `synDeviceMalloc` returned success and relocated, `synMemCopyAsync`
> returned success and faulted, and `synGraphCompile` returned success on a kernel writing to the
> wrong address. **Every Synapse call in the fatal run returned `synSuccess`.**

**Device numbering — four orderings that disagree.** `HABANA_VISIBLE_MODULES` id, PCI bus id,
`/sys/class/accel` node, and the `hl-smi` display row are **four different numberings**. On the box
behind this chapter:

| Module ID | PCI bus | accel node | hl-smi display row |
|---|---|---|---|
| 0 | `0000:43:00.0` | `accel2` | `[2]` |
| 1 | `0000:44:00.0` | `accel6` | `[6]` |
| 2 | `0000:19:00.0` | `accel0` | `[0]` |
| 3 | `0000:1a:00.0` | `accel3` | `[3]` |

**Resolve every device with `synDeviceGetPCIBusId` before touching it, and print the bus id in every
run log.** Never by index, never by row order. ({numref}`sec-multi-device-pinning-and-concurrent-processes` has the pinning rules that follow from this;
this table is the raw mapping.)

---

## What to carry forward

1. **SRAM is 48 MiB at `0x1000fffffd000000`, one pool shared by 24 TPCs and 4 MMEs**, and
   `SRAM_BASE + 48 MiB` is the driver's `DRAM_PHYS_BASE`. **Copying past the aperture faults the
   card** — that is the measured fact; the size of any gap above it is UNKNOWN.
2. **You cannot place a tensor in it.** `synDeviceMalloc` relocates, the attribute is unsupported,
   a TPC has 32-bit pointers (a 64-bit address compiles to a *local* access and appears to work), and
   `AuxTensor.sramAlloc` is dead. **Placement is the compiler's decision** — but a **host DMA into the
   aperture** and a **TPC writing through an aux tensor** are both verified working ({numref}`sec-using-sram-directly-the-two-routes-that-work`), which is
   how you *populate* or *observe* it, not how you place a tensor.
3. **The live slicer is `passes/sram_management/`, and it runs on every multi-node graph.** It is
   not the orphaned `optimize_memory_strategy` optimizer, which is dead code **in the 1.16 tree we
   read**.
4. **`ALL_IN_DRAM` is the default allocation *mode* and does not mean nothing is in SRAM** — ≥ 31 %
   of one port's decode recipes carry SRAM-window addresses.
5. **Eligibility is graph structure: a tensor needs a real compute producer.** A view does not
   qualify; an elementwise op does. **Give a weight a producer that costs nothing *extra*** — one
   elementwise pass, not a view.
6. **Observe, do not request.** Gate on the placement line for the operand under test, on
   `maxRange.size`, and — for an aux arm — on `workspace_size`: **256 B** means nothing was
   materialised, anything substantially larger means a DRAM copy was (`2 × buffer + 256 B` predicts it
   only for a **single** aux; a multi-node graph gets one pool, {numref}`sec-using-sram-directly-the-two-routes-that-work`). Treat a 0-byte
   `graph_compiler.log` as a capture failure; interleave the arms.
7. **SRAM reads measurably faster than HBM on the TPC path — +10.2 % at 4 MB with non-overlapping
   distributions, and 1.18× at the highest rate we saw (32 MB, one rep against the best of three) —
   and the gain is small because both arms land within ~10 % of the same per-core band, ~2.3–2.4 TB/s.**
   2,338 GB/s over 24 TPCs is **97.4 GB/s per core** against {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`'s **89.5 GB/s per core** envelope, and
   {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n` measures the same band from the **HBM** side. That **points at** the array rather than the
   memory as the binding constraint — **INFERRED, not measured**: one SRAM point inside an HBM-fed band
   cannot separate "the array caps here" from "SRAM's supply to a TPC happens to be here" ({numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`).
   Reaching the pool's own bandwidth needs the **MME**, which the compiler cannot currently feed from
   SRAM without adding a staging copy. **{numref}`sec-what-a-valid-measurement-must-satisfy` is what a *span-level* measurement still has
   to satisfy** — this one is a kernel, not a span.
8. **A return code is not a measurement, and here it costs a card.** `synMemCopyAsync` accepts any
   address and faults asynchronously.
