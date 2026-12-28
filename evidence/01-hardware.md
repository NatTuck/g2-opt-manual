# Evidence — Hardware

This is the evidence file for {doc}`01-hardware`. It carries the measurements, provenance tables,
source reads, experiment narratives, and the UNKNOWN / dead-end registers that the main chapter
cites. Every number in the main chapter has a pointer here.

**Read the [tag legend](../README.md#how-to-read-this-manual) before using any number here.** Every
non-obvious claim carries **MEASURED / ASSUMED / INFERRED / UNKNOWN**. Where we did not measure
something, it says **UNKNOWN** and says what would settle it — that is deliberate, and it is the
most useful property of this document.

---

(ev-the-three-engines)=
## The three engines, measured

The engine counts across the corpus, the compiler's own HAL numbering, the event-label coverage, the reading trap, and the tid windows.

**MEASURED** — the counts are stable across 141 traces, two days, four worker processes, with
**zero** tid-window shifts. The tid namespace is **per worker process, not per device**: two
traces whose device events carry *different* device labels use the *identical* tid block. That is
why the windows are reliable, and it is also why they are not a property of "device 0".

**The compiler's own HAL agrees with these counts, in its own numbering.**
`Gaudi2HalReader::getNumMmeEnginesOnDcore()` returns **1**, so four DCOREs give **4 MME sites**.
The "4 MME" is the tid count, not an engine count. `Gaudi2HalReader::getNumMmeEngines()` returns **2** and
`getNumMmeCoresPerEngine()` returns **2**, i.e. **2 engines × 2 cores = 4 MME cores**; the trace
shows **4 MME tids**, one per core, and `getNumMmeEnginesWithSlaves()` returns
`getNumMmeEngines() * 2 = 4` (the two engines plus their two slaves). `getNumMmeEnginesOnDcore()`
returns **1**, so four DCOREs give **4** MME sites — and the SCAL config lists the two MME engines
by name (`DCORE0_MME_0`, `DCORE2_MME_0`). `getNumTpcEnginesOnDcore()` returns **6** (⇒ 24 TPCs).
**So "4 MME" is a count of cores/tids and of engine sites; the engine count is 2** — and a claim of
"24 MME cores" is the TPC count leaking into the MME row. The vendor block diagram's "2×MME" is
therefore right about the engines, while the tid windows (4) are right about the cores.
**source read** (shipped 1.24.2 `libSynapse.so`; the 1.16 `hal.h:65-66,90` gives the same constants).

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

**These windows are a convenience, not the ground truth.** They are stable on every trace we
have, but the DMA window in particular is **correct by accident**: its upper bound truncates a
stride-10 channel series one channel before tids that are *already in use* by another path. If
the hardware ever uses the next channel, a window cannot separate the two, whereas
`args["HW event name"]` plus "is this event in a compiled recipe" can. **MEASURED**

**For reference, the structure this measures:**

| engine | count | what it does | how you get work onto it |
|---|---|---|---|
| **TPC** | **24** | general-purpose VLIW cores. Elementwise ops, reductions, gathers/scatters, casts, softmax, and **any custom kernel you compile yourself** | native elementwise/reduce ops; custom TPC kernels via `GC_KERNEL_PATH` |
| **MME** | **4** | fixed-function matrix-multiply (systolic) engines | a matrix-multiply node; the GC lowers it there |
| **DMA** | **8 tids** (see {numref}`sec-the-dma-subsystem-eight-tids-four-cores-five-dram-sram-lanes`) | data movement between HBM and on-die SRAM, and H2D/D2H | `DmaMemcpy`/`DmaBroadcast`/`DmaMemset`/`DmaTranspose` — mostly inserted by the compiler |

| engine | tid range | marker |
|---|---|---|
| TPC | `7021–7046` (24 tids; `7027` is skipped) | `TPC_SPU_START_TO_SPU_HALT` |
| MME | `6050, 6060, 6070, 6080` | `MMEH_WB1_MON_TS_BIT1` / `MMEH_WB0_MON_TS_BIT1` |
| DMA | `4052, 4053, 4062, 4063, 4072, 4073, 4082, 4083` | `DBG_DMA_TRC_WR_DATA_LAST` |

---

(ev-the-op-engine-map)=
## The op → engine map, measured

The engine composition of real recipes, the handle counts, one dump reproduced in full, and the two traps that make a naive node count wrong.

**MEASURED.** Note the last row: these are the *only* events that carry no `HW event name` at
all, which is why the marker's 98.85 % coverage is not a limitation — the missing 1.15 % is
exactly the host bookkeeping, and "no engine" is the correct answer for it.

**The aggregation unit is one `recipeHandle` within one trace.** A handle id is a per-process
pointer, so it must never be pooled across traces (the same document that reports this also shows
the dominant decode recipe carrying a *different* handle in every rank). Counting **handle
instances, per trace**, over the 141-trace corpus (**8,698** handles):

| engines present in the recipe | handles | % handles |
|---|---:|---:|
| TPC only | 7,137 | 82.05 |
| DMA only | 207 | 2.38 |
| TPC + MME | 261 | 3.00 |
| TPC + DMA | 78 | 0.90 |
| MME + DMA | 26 | 0.30 |
| **TPC + MME + DMA** | **989** | **11.37** |
| **MME only** | **0** | 0.00 |
| **total** | **8,698** | 100.00 |

By count of engines: **7,344** single-engine, **365** two-engine, **989** three-engine.

**Correction (2026-12-24).** This entry previously read **4,765** handles (3,301 / 475 / 989).
That was a **pooling artifact**: the archived `recipes.json` reduction keyed a *global* dict by
handle id across all 141 traces, so 1,393 of the 4,765 keys were a handle id reused in more than
one trace (the sentinel `"0"` alone appears in all 141), and the rest are one row per
trace-handle. The per-trace reduction is the valid one: **8,698** handle instances. The
three-engine count is 989 either way (by coincidence of the reduction — the 989 pooled keys are
the 989 per-trace instances). **MEASURED** (recomputed from
`Archive-2026-10-11/engine-map/recipes.json` and `by-date/2026-10-11/recipe_engines/per_trace_recipes.json`).

**MEASURED.** One observed example, a recipe built from two independent ops in one
`torch.compile(fullgraph=True)` region — nine nodes, **DMA ×3, MME ×3, TPC ×1**, plus two
logical wrappers:

**MEASURED.** See [`examples/01-hardware/dump_post_graphs.py`](../examples/01-hardware/dump_post_graphs.py)
for how to produce this yourself.

> **Do not count nodes naively.** Two traps, both measured: (a) `is_logical=true` marks **only
> the wrappers** (`Split`, `Concatenate`, `StaticReshape`, `Identity`) — all with
> `engine=None`; (b) the real multiplication goes the *other* way — `origin_nodes` is
> **many-to-one in both directions** (one origin node expands into 9 graph nodes, while a TPC
> node carries three origins), and **bundle slicing** turns one IR node into several physical
> engine tasks. **One IR node ≠ one engine task.** **MEASURED**

The rule is therefore ***"cannot be clustered"*, not *"is custom"*** — a **native** op that fails
the same validator splits identically. Verified on 24/24 arms, from both the trace and the live
graph. **MEASURED** ({doc}`07-overlap` develops what this does to concurrency.)

**For reference, the structure this measures:**

| op / pattern | engine |
|---|---|
| `DmaMemcpy`, `DmaBroadcast`, `DmaMemset`, `DmaTranspose`, `StridedDmaViaTranspose` | **DMA** |
| `fp4_dequant_fwd_gaudi2`, `gather_nd_mxnet_fwd_*`, `gather_fwd_*`, `gather_elements_fwd_*`, `scatter_nd_onnx_fwd_bf16`, `bitshift_fwd_*` | **TPC** |
| `fused_kernel_0x<HASH>_<IDX>_<dtype>` (the compiler's fused TPC nodes) | **TPC** |
| casts, reduces, softmax, `mult_*`, `add_*`, `sub_*`, `div_*`, `clamp_*`, `where*`, `exp/log/sqrt/rsqrt_*`, `constant_*`, `range_i32`, `memcpy_*`, `bitwise_*`, `generate_bitonic_chunks_*` | **TPC** |
| `GEMM` | **MME** |
| `synchronizeEvent`, `enqueueWithExternalEventsExt`, `compileGraph`, `eventRecord`, `streamWaitEvent`, `hcclAllReduce`, `allocateDeviceMemory` | **HOST — no engine** |

---

(ev-memory)=
## Memory, and its provenance

The basis for every row of the memory table, the SRAM and TPC-local-memory citations, and the note on an inherited number that survived checking.

| level | size | scope | basis |
|---|---|---|---|
| **HBM2E** | **96 GiB per HPU** | per card | **MEASURED** |
| **SRAM** | **48 MiB** (Gaudi 2) | on-die, **shared** — compiler-scheduled slicing of MME operands (**{doc}`01-hardware`**) | **source read** |
| **TPC local memory** | **16 KiB scalar + 80 KiB vector** (the compiler's `MAX_SLM 16384` / `MAX_VLM 81920`; the vendor guide says 1 KB scalar, the compiler is what allocates) | **per TPC core, private** | **DECODE** (`tpc-clang -dM`) |
| **TPC instruction cache** | **64 KiB** | **per TPC core, private** | **source read** (shipped 1.24.2 `libSynapse.so`: `Gaudi2HalReader::getTPCICacheSize` returns `0x10000`) |
| **TPC data cache** | **32 lines**; the line size is the 128 B alignment attribute, so **4 KiB if so** | **per TPC core, private** | **source read** (`getDCacheLineNr` = `0x20`) / **INFERRED** for the byte size |
| **L1 / L2 data cache** | — | **there is none between HBM and SRAM** | **ASSUMED** (vendor documentation) |

*(Rows tagged **ASSUMED** are taken from documentation or a vendor constant; where the number comes
from a **named source file with a path and line** it is tagged **source read** instead, as the SRAM
row is. Neither is a measurement on our hardware. Each is cited to a public source — a URL or an
upstream file path — so you can check it. See {numref}`sec-where-to-look-things-up-yourself`.)*

**HBM is 96 GiB per card**, with an idle baseline of ~768 MiB. **MEASURED**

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

---

(ev-bandwidth)=
## Bandwidth, measured

Every bandwidth figure with the size it is valid at, the DMA engine's two-regime curve, the corrected 512 MiB point and why it survived, the `torch.copy_` trap, and the compiler's own planning constants.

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

| size | DMA engine | vs the TPC stream envelope (2,147) |
|---|---|---|
| 16 MB | **1,775 GB/s** | −17.3 % |
| 64 MB | **1,777 GB/s** | −17.2 % |
| 256 MB | **2,021 GB/s** | −5.9 % |
| **512 MiB** | **2,023 GB/s** | −5.8 % |
| 1024 MB | **2,028 GB/s** | −5.5 % |

Every point is **DMA-engine**, measured as `2·bytes / device union`, and every point **passed its
precondition**. **MEASURED.**

> ### ⚠ RETRACTION — the 512 MiB point used to read 1,646 GB/s
>
> The 512 MiB row was **published as 1,646 GB/s** and has been **replaced by 2,023 GB/s**. The old
> figure was **wrong for two independent reasons** (both below). It is recorded here rather than
> silently swapped, because a corrected claim should show its history — see *"how a wrong curve
> point survives"* below.
>
> **What is unchanged:** every other point, the two-regime shape, and the direction of every
> comparison.

A blanket "routing bytes through the DMA engine costs 14–24 %" was written down during this work
and is **withdrawn** — it was neither size-scoped nor direction-scoped. **MEASURED**

> **An eager `y.copy_(x)` lowers to a TPC kernel (`memcpy_u8`), not to the DMA engine.** Measured:
> **768 TPC kernel events, zero `compute_edma` events.** Under `torch.compile` the same op *does*
> go to the engine. **MEASURED**

A row reading *"D2D copy (DMA engine) | 1,014 / 1,704 / 1,888 GB/s"* was carried in two of our
notes on the strength of its label. Those numbers are **TPC** numbers. Any "DMA engine" figure
taken from `torch.copy_` in eager mode is TPC data, and the error is invisible from the label
alone — which is exactly the failure mode {numref}`sec-markers-and-what-a-duration-actually-means`'s reading trap describes.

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

**source read** (shipped 1.24.2 `libSynapse.so`; each is a `mov $imm,%eax; ret` getter). These are
**planning constants, not measurements**: the 1945 sits *below* the 2,147 GB/s TPC stream envelope we
measured and *between* our two DMA points, and the 970 is per engine — so 10 × 970 says nothing about
what a card can move. Use them to understand what the compiler is optimising *for*, never as a
hardware figure.

**For reference, the structure this measures:**

| size | DMA engine | vs the TPC stream envelope (2,147) |
|---|---|---|
| 16 MB | **1,775 GB/s** | −17.3 % |
| 64 MB | **1,777 GB/s** | −17.2 % |
| 256 MB | **2,021 GB/s** | −5.9 % |
| **512 MiB** | **2,023 GB/s** | −5.8 % |
| 1024 MB | **2,028 GB/s** | −5.5 % |

| constant | value | scope |
|---|---:|---|
| `Gaudi2HalReader::getHbmBwGBps` | **1945 GB/s** | whole-card HBM — the GC's planning figure, 79.4 % of the 2,450 nominal |
| `Gaudi2HalReader::getSramBwGBps` | **6554 GB/s** | the **SRAM pool** (see {doc}`01-hardware`) |
| `Gaudi2HalReader::getDmaBwGBps` | **970 GB/s** | **per DMA engine**, not per card |
| `Gaudi2HalReader::getNumDmaEngines` | **10** | the compiler's DMA engine count — a third numbering alongside the trace's 8 tids and the 5 HBM↔SRAM lanes ({numref}`sec-the-dma-subsystem-eight-tids-four-cores-five-dram-sram-lanes`) |

---

(ev-cost-models)=
## The cost models, measured

The MME model's accuracy and the clock family behind it, the DMA model's optimism, and the TPC cost field's two-part gate and the census that says it is unobtainable here.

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

`dma_expected_duration` is a per-node **execution-time estimate** at an **assumed ~2,080 GB/s**
peak (85 % of the 2,450 nominal) plus a small per-node constant. It contains **no queue wait, no
contention, and no launch latency beyond that constant**. **MEASURED** (recovered from the field
across four recipes).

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

> **Two cost models, same field family, different error signs.** The MME model is **accurate
> (0.5 %)**; the DMA model is **optimistic, size-dependently (3–16 %)**; the TPC model's clock is
> **1800 MHz (cycles) against 1700 MHz (bytes) — 5.6 % apart on Gaudi 2, and the sign of the error
> depends on which term dominates.** **Neither may be used as a neutral reference without saying
> which one you mean.** **MEASURED / source read**

**For reference, the structure this measures:**

**How optimistic, measured:**

| size | model | measured | measured ÷ modelled |
|---|---|---|---|
| 64 MB | 65.111 µs | 75.55 µs | **1.160×** |
| 256 MB | 258.032 µs | 265.61 µs | **1.029×** |

---

(ev-device-identity)=
## Device identity, measured

The visibility variables, the exclusive-acquisition failure, the pinning rules with their instances, and what this section does not know.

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

**What this section does not know.** Whether the module-id table's own value also restricts the
candidate set the driver picks from when *nothing* is pinned is **not established** — the binary
analysis finds the PT-bridge's by-type function does not consult it (**INFERRED**), but the
driver/thunk level is not settled (`hpu_isolation` §10.2), and the two-process arm we *have*
(two unpinned processes, watching which modules they take) used the container's **full** table,
so it cannot separate the table from the container's `--device` cgroup. A **discriminating** arm
is still open. The deployment-named treatment, the numberings, and the per-rank rule are in
**{numref}`sec-multi-device-pinning-and-concurrent-processes`**.

---

(ev-where-to-look)=
## The introspection routes, and their traps

The gotchas — the directory that must exist, the dot-directory a glob skips, the two dump mechanisms, and the per-process read.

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

**For reference, the structure this measures:**

| route | what it gives | example |
|---|---|---|
| **`DUMP_POST_GRAPHS=<dir>`** | one JSON per compiled graph with a **literal per-node `"engine"` field**, plus `guid`, `type`, `is_logical`, `origin_nodes`, `exec_order_idx`, `bundle_index`, and the cost fields ({numref}`sec-the-cost-models-and-their-error-signs`) | [`dump_post_graphs.py`](../examples/01-hardware/dump_post_graphs.py) |
| **`LOG_LEVEL_ALL=2` alone** | per-recipe arc jobs naming the engines: `(for 0[TPC])`, `(for 1[MME])`, `(for 2[DMA])` — the cheapest independent confirmation | same example, second half |
| **the SynapseAI C++ API** | build and launch a graph yourself; enumerate the recipe's launch tensors; read the GC's own node-type GUID table | [`synapse_cpp_minimal.cpp`](../examples/01-hardware/synapse_cpp_minimal.cpp) |

**MEASURED on device (2026-12-24, Synapse 1.24.2 — `habanalabs-graph 1.24.2-481`, driver
`1.24.2-52a555d`, `synDriverGetVersion` `1.24.2.79e284b` — module 6): `synapse_cpp_minimal.cpp` runs and its
GEMM is bit-exact.** `max |C - A*B| = 0` for the non-square M=64, K=48, N=80 test (C[0,0] = 118.5),
with the CPU reference computed in the program. Two API details the run confirmed:

- **The tensor-creation pattern matters.** The older `synTensorDescriptor` + `synTensorCreate(&t,
  &d, sec, 0)` form compiles and the graph compiles, but `synLaunch` then fails with **synStatus 30
  (`synFailedSectionValidation`)**. The working sequence is `synTensorHandleCreate` →
  `synTensorSetGeometry` → `synTensorSetDeviceDataType` → per-tensor `synSectionCreate` +
  `synSectionSetPersistent(true)` + `synTensorAssignToSection`, and the launch binds by **tensor id**
  from `synTensorRetrieveIds` with flags `0` (not `SYN_FLAGS_TENSOR_NAME`). The example now uses
  this sequence.
- **The recipe's workspace must be allocated and passed.** `synWorkspaceGetSize` returns 256 bytes
  for this graph; `synLaunch` takes that workspace address.

Run it with `tools/run_examples.sh` (or compile the file per its header and run it on a module).
---

(ev-sram-aperture)=
## The 48 MiB aperture, measured

The attribute block and its arithmetic, the two DRAM-base numbers, the reservations, the compiler's own pool bandwidth, and the negative that moved by 1.4 %.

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

**Reserved low.** The HCL reservation (320 KiB) and the per-graph non-bundle reservation ({numref}`sec-the-budget-is-the-device-s-size-minus-a-graph-dependent-rese`) come off the top of
the budget. The 2 KiB SCAL reservation (`SCAL_RESERVED_SRAM_SIZE_H6 = 0x800`) is **inside** the
HAL's SRAM size rather than subtracted again — the measured budget identity in {numref}`sec-the-budget-is-the-device-s-size-minus-a-graph-dependent-rese` has no term
for it, which is how this was caught. In practice **the graph compiler places the first
tensor it puts in SRAM at `SRAM_BASE + 0x80000`** (512 KiB) — **MEASURED**, and stable across
unrelated graphs. **An address scan that finds values at exactly `SRAM_BASE + 0x80000` has found a
real placement, not a coincidence**; an audit that reports "SRAM is in use" from one such hit alone
has not distinguished a placed operand from this fixed first-allocation offset.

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

**For reference, the structure this measures:**

```
SRAM_BASE_ADDRESS      = 0x1000fffffd000000
SRAM_SIZE              = 50331648        (48 MiB, exactly)
TPC_ENABLED_MASK       = 0xffffff        (24 TPCs)
ADDRESS_ALIGNMENT_SIZE = 128
CLK_RATE               = 1650 MHz
MAX_RMW_SIZE           = 16777216
```

---

(ev-sram-slicer)=
## The slicer, its budget and its knobs

The dead optimizer, the live slicer's bundle classes, the byte-exact budget, the shipped knob help text, the control arm, and the recipe-cache scan.

**Nothing calls it.** Its only call site is inside its own file, and its header is included by no
other file in the tree. **The memory-strategy optimizer is orphaned dead code in the 1.16-era tree we read** — it was not
checked against the 1.24.2 binary. **source read.** Most likely the static-tensor *prefetch* path is
Gaudi 1-era and was never validated on Gaudi 2 — that is the source's own guess, and it is **open**.

`generateInitialBundles()` produces five typed bundle classes — `m_mmeBundles`,
`m_tpcScalarPipeBundles`, `m_tpcBundles`, `m_rmwSectionBundles`, `m_dmaTransposeBundles`.
**`m_mmeBundles` exists specifically to slice MME operands so they fit in SRAM and to bundle nodes so
data stays resident**, and `flatten_mme.cpp` carries the comment *"If operand is in sram, flattened
tensor should also be in sram"*. **The compiler is designed for the MME to read SRAM.** **source read**

Measured byte-exact on one graph: `maxRange.size = 49,805,312` = `50,331,648 − 526,336`, where
526,336 = 327,680 (HCL) + **198,656** (non-bundle). **The non-bundle reservation varies with the
graph**, so treat ~194 KiB as a floor, not a constant. The log line reads "available SRAM 47.25 MB";
**trust the byte value**, because the log's MB unit does not reconcile exactly against either decimal
or binary MB.

These are all present in the **1.24.2** `libSynapse.so` this manual was written against, with the
help text below — **source read**, checkable on any install with
`strings -a /usr/lib/habanalabs/libSynapse.so | rg GCFG_SRAM`:

**MEASURED:** with `=0`, `inSram: true` drops **3 → 0** on the same graph and the `EPOCH_ALLOC`
"Allocate N Tensors in Sram" lines drop 2 → 1. Note `synConfigurationSet` is **context-dependent**: **without** experimental flags it returns
`synInvalidArgument` and the env path is silently ignored; **with** them it works at runtime (rc = 0,
exact readback) — but the capacity is **latched before the first compile**, so a runtime change does
not affect a graph compiled afterwards in the same process ({numref}`sec-interleave-the-arms`). Set it in the environment, and
give each arm its own process.

An empirical scan of the engine's own recipe cache refutes it directly: **≥ 31 % of that port's decode
recipes already contain SRAM-window tensor addresses** (92 of 299, 13 distinct offsets, up to
`+25.31 MiB`). **MEASURED**, and the fraction is a **lower bound**: a serialized recipe stores **one** SRAM base at
a fixed offset and encodes per-node placement as base-relative patch data, so an absolute-address
scan of a recipe **under-reports**. The same class of evidence exists here — **32 of our own archived
post-graph dumps carry `"allocation": "SRAM"`** (plus 40 more in working scratch, which is
disposable and will not survive a cleanup). Re-runnable: `rg -l '"allocation"\s*:\s*"SRAM"'`.

**For reference, the structure this measures:**

| knob | help text in the shipped binary |
|---|---|
| `GCFG_SRAM_SLICER_MAX_CAPACITY_BYTES` | *"Maximal SRAM capacity to use when slicing operation to fit in SRAM **(0: Slicing disabled; -1: Use platform default)**"* |
| `GCFG_SET_SRAM_SIZE` | *"Set SRAM size in bytes **(0 == default)**"* |
| `GCFG_SCRATCHPAD_SRAM_MAX_SIZE` | *"This flag controls the max size for auxTensor without data to be in SRAM"* |
| `GCFG_SRAM_SLICER_COST_MODEL_ENABLED` | — |
| `GCFG_SRAM_SLICER_GRAPH_SIZE_OPTIMIZATION_ENABLED` | — |
| `GCFG_MIN_SLICE_SIZE_FOR_SRAM_FILLING` | *"Minimal slice size eligible for fill directive (fetch) from HBM to SRAM. Smaller slices will be read from HBM regardless of the solver directives."* |
| `GCFG_NON_BUNDLE_SRAM_ALLOCATION_FACTOR` | *"Factor to allocate non bundle tensors in SRAM — factor from max live capacity. <1 for disable"* |

```bash
ENABLE_EXPERIMENTAL_FLAGS=true SRAM_SLICER_MAX_CAPACITY_BYTES=0   # slicing OFF  <- the control
ENABLE_EXPERIMENTAL_FLAGS=true SRAM_SLICER_MAX_CAPACITY_BYTES=46137344   # 44 MiB cap
```

---

(ev-sram-routes)=
## The routes that do not work, measured

The 32-bit TPC pointer, the listing it compiles to, and the silent aliasing that makes it look like it worked.

`-0x2f00000` is the signed 32-bit reading of `0xFD100000` — the low half of the address. `0x1000ffff`
was **silently discarded**, and the emitted ops are **local-memory**, not global. Because TPC local
memory is 16 KiB scalar + 80 KiB vector (96 KiB = `0x18000`), the offset **aliases**
(`0xFD100000 mod 0x10000 == 0` → local offset 0, the kernel's own scalar state; the same is true
mod `0x20000`, the 128 KiB local aperture). **The round trip genuinely holds — at the wrong address.**
In the run behind this section the readback returned a value a *previous process* had left there, so
the probe reported success. It then faulted the engine asynchronously **while every Synapse call in
the run returned `synSuccess (0)`**. **MEASURED**

**For reference, the structure this measures:**

| route | result |
|---|---|
| `synDeviceMalloc` at a requested SRAM address | returns **`synSuccess`** and hands back a **DRAM** address. The header says the request is *"a hint"* and that malloc *"will succeed regardless"* — **the returned-address comparison is the only thing that catches it.** |
| `synTensorSetDeviceAddress` / `synSectionSetDeviceAddress` | **not declared in the shipped headers** — a search, not a proof of absence |
| `MEMORY_ATTRIBUTE_SRAM = 4` | **untried, not refuted** — the only support for this row is a header comment (`// currently not supported`), and a header comment is not evidence ({numref}`sec-using-sram-directly-the-two-routes-that-work`). Nobody has tried it. |
| a TPC kernel computing the address | **impossible, and silently wrong** — see below |
| `AuxTensor.sramAlloc` | **dead field** ({numref}`sec-using-sram-directly-the-two-routes-that-work`) |
| asking the orphaned memory-strategy optimizer | **dead code** ({numref}`sec-there-are-two-sram-subsystems-and-one-of-them-is-dead-code`) |

---

(ev-sram-worth)=
## What SRAM is worth, measured

The two arms, the workspace gate, the rate pairs and their distributions, the per-core comparison, the levers, and the scoring against the seven items a valid measurement must satisfy.

| arm | workspace | configuration | what it means |
|---|---|---|---|
| SRAM | **256 B** | **4 MB × 16 nodes** (observed) — and definitionally the value for *any* aux that lands in SRAM | nothing materialised; the buffer is in the aperture |
| DRAM | **92,274,944 B** (88 MiB + 256 B) | **4 MB × 16 nodes** | the compiler allocated a DRAM copy |

| configuration | SRAM | DRAM | ratio |
|---|---|---|---|
| **4 MB × 16 nodes = 64 MB read** | **1,141.7 GB/s** (1154.6 / 1123.7 / 1146.8) | **1,036.4 GB/s** (1046.1 / 1032.2 / 1031.0) | **+10.2 %** |
| **32 MB × 16 nodes = 512 MB read** (highest rate) | **2,338 GB/s** | **1,974 GB/s** | **1.18×** |

**MEASURED** — same box, one process per arm, gate read on every run. *(The DRAM value is the one observed
on the **4 MB × 16** arm. The **32 MB × 16** arm's DRAM workspace byte value is not in the record behind
this section, so that row's gate is the qualitative one: an SRAM arm at 256 B against a non-trivial DRAM
workspace.)*

**Why the gap is small — and the honest answer is that we can say where each arm lands, not fully
why.** `DUMP_POST_GRAPHS` reports **`tpc_working_engines: [24,24,24]` on all 16 nodes**: the full TPC
array is **engaged**, in both arms. **Engaged is not saturated** — that field counts working engines,
and it is not a bandwidth measurement.

| | aggregate | per core (÷ 24 TPCs) | against the measured ceilings |
|---|---|---|---|
| SRAM arm | 2,338 GB/s | **97.4 GB/s** | **+9 %** on {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`'s 89.5 GB/s-per-core stream envelope; **103 %** of {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s 2.26 TB/s floor |
| DRAM arm | 1,974 GB/s | **82.3 GB/s** | **−8 %** on {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`'s envelope; **87 %** of {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s 2.26 TB/s floor, i.e. **~13 % below** it; 81 % of the 2,450 GB/s spec |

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
That is {numref}`Evidence %s <sec-what-this-chapter-does-not-establish-4>` item 1, and it is the open half of the question.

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

**For reference, the structure this measures:**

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

(ev-sram-instruments)=
## The observation instruments, and how each fails

**The compiler is ASYNCHRONOUS, and the log is truncated twice — two independent ways to read
silence as a result.**

1. **`torch.hpu.synchronize()` returns while the graph compiler is still working.** Its placement
   lines land **seconds later** (measured: TPC-binary extraction at 04:32:54, `SRAM_SOL_GEN` at
   04:32:58, against a synchronise that returned in 0.2 s). Reading `graph_compiler.log` straight
   after the first call is therefore **a race, and it is usually lost**. **Poll until the log's
   delta contains `epoch size:`** — or the slicer's explicit give-up line `No slicing dims were
   found` — before reporting anything.
2. **The log is truncated at process start and again at exit**, so a shell `cp` taken after the
   process ends reliably captures **0 bytes**. That is the real mechanism behind "every log in this
   batch was empty", and it is **not** the same as "logging was off". **Read the log in-process**,
   and print its size in the harness so a failed capture is visible as a failed capture.

**Every placement reading in the campaign behind this chapter was exposed to (1)**, including
readings reported as facts. Treat any placement number not gated on a completed log delta as
provisional. GC may also write to a *separate* file (`GRAPH_COMPILER_SEPARATE_LOG_FILE`).

**MEASURED** — the ladder of instruments, each proving something different, with the trap on each:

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

---

(ev-safety)=
## Safety, measured

The DFA incident that motivates the bounds rule, and the four disagreeing device numberings on the box behind this chapter.

**MEASURED — we did this.** A read-only sweep that walked past `SRAM_BASE + SRAM_SIZE` into the
unmapped space above the aperture, plus a read of a raw DRAM-window address outside any allocation,
produced two DFAs.
Uncorrected events went **3 → 450**; the device dropped to 0 °C / 50 W / Perf N/A, then recovered to
Operational but **required a hard reset** (`hl-smi -r -i <pci-bus-id>`) to clear the counters.

| Module ID | PCI bus | accel node | hl-smi display row |
|---|---|---|---|
| 0 | `0000:43:00.0` | `accel2` | `[2]` |
| 1 | `0000:44:00.0` | `accel6` | `[6]` |
| 2 | `0000:19:00.0` | `accel0` | `[0]` |
| 3 | `0000:1a:00.0` | `accel3` | `[3]` |

---

(ev-sram-carry-forward)=
## The SRAM half, as carried forward

The SRAM carry-forward list as it stood, with its basis marks — the untagged version is in the main chapter.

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

---

(sec-what-this-chapter-leaves-unknown)=
## What this chapter leaves UNKNOWN

Stated here so the gaps are visible, and repeated inline above where they matter.

| # | UNKNOWN | status | what would settle it |
|---|---|---|---|
| ~~1~~ | ~~**The TPC cost model's clock**~~ | **CLOSED — RESOLVED 2026-11-07.** The TPC kernel cost model lives in **`libTpcElfReader.so`**, not `libSynapse.so`; `CostModelNodeValueFull::getClockFrequency(DeviceId)` returns **1800 MHz for GAUDI2** (1700 for GAUDI1 and the default, 1800 for GAUDI3). The earlier symbol lookups failed because they searched the wrong library. **source read** (`0x107030`). Full statement: {numref}`sec-the-cost-models-and-their-error-signs`. | — **done** |
| ~~2~~ | ~~**Whether the TPC cost model uses the 21 %-high general HAL reader**~~ | **CLOSED — RESOLVED 2026-11-07. NO — the cycle terms use 1800 MHz, not the 2000 MHz general reader.** The **bandwidth** getters (`getBWE`/`getLoadBWE`/`getStoreBWE`) are hard-wired at **1700 MHz** on every device, 5.6 % below the cycle clock on Gaudi 2 — a real internal inconsistency, now the caveat in {numref}`sec-the-cost-models-and-their-error-signs`. The **DMA** cost model remains excluded (no clock call at all). **source read.** | — **done** |
| 3 | **The DMA driver's exact round-robin queue-selection rule** | open — the queue *families* are now documented ({numref}`sec-the-dma-subsystem-eight-tids-four-cores-five-dram-sram-lanes`); the *rule* is not. Note the raw thunk path takes a **caller-supplied queue index**, so the round-robin we measured must be chosen **above** the driver | symbol access into the runtime library that assigns the queue |
| 4 | **Which queue family tids `4073/4082/4083` belong to** | **supported, not settled** — a third family (NIC) exists ({numref}`sec-the-dma-subsystem-eight-tids-four-cores-five-dram-sram-lanes`), which is consistent with our split; the **tid→queue mapping was not given** | the profiler's `thread_name` for those tids, against the queue-name table |
| 5 | **Are the per-TPC AXI rate limiters programmed?** — `mmDCORE0_TPC0_CFG_RD_RATE_LIMIT` `0x400BDA8` / `WR_RATE_LIMIT` `0x400BDAC` exist; likewise the QMAN `HBW_RD_RATE_LIM_CFG_0/1` and `LBW_WR_RATE_LIM_CFG_0/1`. We found **no programmed values**. *(Source for those names and addresses, public and checkable: the upstream Linux kernel's habanalabs driver — `drivers/accel/habanalabs/include/gaudi2/asic_reg/dcore0_tpc0_cfg_regs.h:185,187` and `drivers/accel/habanalabs/include/gaudi2/asic_reg/dcore0_tpc0_qm_regs.h:1031-1037`, in current upstream `master`; line numbers move between kernel releases, so check the symbol, not the line.)* | **NEW, open.** If they *are* programmed they would cap per-TPC bandwidth and could explain part of the **2,147 GB/s measured vs 2,450 GB/s nominal** gap | read the registers on a live device, or find the firmware init sequence that writes them |
| ~~6~~ | ~~**The 512 MiB C++ bench point (1,646 GB/s)** — outlier, two untested explanations.~~ | **CLOSED — RESOLVED 2026-10-11.** The figure was **wrong for two independent reasons**: a **per-repetition `launch → sync`** wall time read as a device time (bench median **622.1 µs** against a device union of **530.5 µs**, a ~90 µs per-rep overhead; the **union is identical** whether you sync once or per rep), **and** a **4.6 % arithmetic slip** (`1,073,741,824 / 0.6221 ms` = **1,726**, not 1,646). Corrected value: **2,023 GB/s**, and the curve is **monotone in size**. The 2-D-vs-1-D shape hypothesis is **refuted** (0.03 % apart). See {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`. | — **done.** *The remaining DMA gap is **below 16 MB**, where we have **no DMA-engine measurement** — and the TPC/GEMV cliff must not be substituted for it.* |
| 7 | **The MME rate's absolute value — a 2× unit ambiguity** | open | the artifact's own label reads "215 TFLOPS" where the arithmetic gives 430; settling the unit convention settles the number |
| 8 | **The MME rate at shapes other than the 4096³ family** | open | a rate sweep across shapes, each arm asserting `device_busy ≥ 80 %` |
| 9 | **`per_op_cost`** — the per-op fixed cost term | open; **we found no definition of one** | a direct measurement; four candidate meanings exist, three orders of magnitude apart |
| 10 | **Whether one process driving several devices keeps the tid windows** | open | one short run on a multi-device view, checking the three tid sets |
| 11 | **The measured graph count vs the O(N × buckets) prediction** — {numref}`sec-the-graph-count-multiplies-layer-constant-shape` states the arithmetic; we have not checked a real model's executed-graph count against it in this chapter's sources | open | count **distinct compiled graphs executed per step** on a real model and compare against `shapes × layer constants`. This is the check that turns {numref}`sec-the-graph-count-multiplies-layer-constant-shape` from an arithmetic into a diagnostic |
| 12 | **Whether the module-id table also restricts the driver's unpinned choice** ({numref}`sec-device-identity-and-pinning`). The binary analysis finds the PT-bridge's by-type function does not consult it, but that is **INFERRED**, not measured, the driver/thunk level is **not settled**, and the unset path is otherwise documented as "first free module". | open — the two-process arm we have (two unpinned processes, watching which modules they take) used the container's **full** table, so it cannot separate the table from the container's `--device` cgroup | a **discriminating** arm: a per-job `HABANA_VISIBLE_MODULES` that *excludes* a cgroup-exposed module, with **no** pin, watching which modules the two processes take (`hl-smi -Q index,module_id,memory.used -f csv,nounits`) |

**Two kinds of negative, and they are not the same.** Items **1** and **2** were *"we could not
complete the check"* — the lookup that would have answered them failed, so they carried **no
information either way** and could not be read as a vendor statement. **Both are now closed ({numref}`sec-the-cost-models-and-their-error-signs`),
and the lesson survives the closure:** what ended them was looking in a *different library* from the
one we had been searching, which is what "we could not complete the check" had been telling us. The
rest of the register is *"we looked, and the answer is not in the sources we have"*.

**Collapsing those two is how a tool outage becomes a false finding** — and it is the same class of
error as the UNKNOWN note at the top of this manual: a claim that was never checked acquires the
authority of one that was. When you record a negative, record **which kind** it is.

---

(sec-what-this-chapter-does-not-establish-4)=
## What this chapter does not establish

| # | open | what would settle it |
|---|---|---|
| 1 | **Whether the MME can read SRAM at the hardware level.** The compiler evidence is strong (`m_mmeBundles`, and `flatten_mme` propagating SRAM onto MME operands) — but a clean isolated MME-from-SRAM bandwidth test has not been run, and {numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small` is a **TPC** result that does not bear on it. What {numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small` does add is the compiler half: an MME operand marked `inSram: true` with `Num of slices: 1` does **not** shrink the workspace, so the placement adds a staging copy rather than replacing one. | A kernel pair differing only in operand placement, with `inSram: true` gated, at a size large enough to be bandwidth-bound — **and the workspace shrinking in the SRAM arm**, which is the part that has never been observed. |
| 2 | **Whether SRAM is faster than HBM for a compute engine, and by how much — PARTLY ANSWERED on the TPC path ({numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`).** **MEASURED:** **+10.2 %** at 4 MB × 16 with three reps per arm and **non-overlapping** distributions (SRAM min 1,123.7 above DRAM max 1,046.1), and **1.18×** at 32 MB × 16 (2,338 against 1,974 GB/s — **one SRAM rep against the best of three DRAM runs**, so best-vs-best), both gated on the graph's `workspace_size`. The old per-TPC figure (1.24 GB/s SRAM against 1.02 GB/s DRAM, 1.21×) came from a single TPC doing scalar accesses with index-space parallelism held at 1 — **not a bandwidth figure**, and superseded as a bandwidth statement. (Host DMA into SRAM is PCIe-bound at ~19 GB/s and says nothing about the pool either.) **Still open: (a) the MME path**, the only engine with the appetite to reach the pool's bandwidth, where the compiler adds a staging copy rather than replacing one (item 1); **and (b) which constraint binds above ~2.3–2.4 TB/s** — one SRAM point landing inside an HBM-fed band cannot separate "the array caps here" from "SRAM's supply to a TPC happens to be here" ({numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`), and 2,338 GB/s is where our instrument stopped, not where the pool stopped. | **(a)** an MME arm reading an SRAM-resident operand with the **workspace shrinking**; **(b)** the discriminating test for the binding constraint — a TPC kernel pushed **past** ~2.4 TB/s aggregate (which nothing in this project has reached), or an engine with more appetite per core, which is (a) again. |
| 3 | **Whether the orphaned memory-strategy optimizer works on Gaudi 2.** It has never executed in 1.24.2. If `STATIC_TENSORS_PREFETCHED_ACT_IN_SRAM` worked, **all activations** would leave DRAM — a much larger prize than any single tensor. | Call it behind a flag on a small graph and check `maxRange.size` and `inSram` counts against the slicer's. |
| 4 | **Whether production model weights actually land in SRAM.** They are persistent parameters ({numref}`sec-graph-structure-not-execution-mode`'s *run A*), but production MoE weights are **produced by the fp4→fp8 dequant**, which is arithmetic — so they are *structurally* placeable (a **derived** inference, not a measurement). {numref}`sec-graph-structure-not-execution-mode`'s construction finding then decides it: a single `bmm` places, per-expert GEMMs plus a `cat` does not. So this is **plausible but unproven**, and it depends on how the model builds the graph. | `inSram: true` gating on the **real** engine graph, per layer, with the construction named. |
| 5 | **How much of the 48 MiB a real decode step can hold.** The aux route caps at **~10 MiB per tensor at the default knob** (and is raiseable — {numref}`sec-using-sram-directly-the-two-routes-that-work` puts a 32 MB aux in SRAM), the slicer's budget is ~47.5 MB, and {numref}`sec-what-there-is-to-place-the-fp8-dequant-tile` shows the one tile class we can size fits with ~10 MB of headroom — but what fraction a *production* graph can use before fragmentation binds is unmeasured. | Sweep `SRAM_SLICER_MAX_CAPACITY_BYTES` on a real graph and read the placement the slicer achieves at each cap. |
| 6 | **Why the control arm is heavy-tailed.** CV 50 % against SRAM's 7 %, with two 2–3× outliers in 20 runs (the span A/Bs, {numref}`sec-what-it-is-worth-measured-and-why-the-gain-is-small`). If intrinsic, part of SRAM's value is **tail removal** rather than mean improvement — which is a different and possibly larger claim. | More control runs and a distribution test rather than a range comparison; then a **p99 step** measurement rather than min. |
| 7 | **The n256 dequant path is unmeasured — it is currently unrunnable in the harness.** Its signature is `(ids, q16, s16, lookup, bool normal)` with **no channel tensor**; after that argument was fixed it fails *"V4.1 prepared MXFP4 requires contiguous inference inputs with matching dtype/device"*, not yet diagnosed. Note the n256 tile, unlike `prepared`, **has a token dimension** and would scale with batch. | Diagnose that check, then measure the n256 tile at BS = 1 and 2. |
