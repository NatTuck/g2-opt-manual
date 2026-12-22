# TPC

**Kind: reference.** The TPC execution model and the workflow for writing a TPC kernel: the three
levels of concurrency, the VLIW bundle as the cost currency, vector registers and dtype rules, the
two artifacts a kernel needs, `tpc-clang`, the host glue and the GUID, `GC_KERNEL_PATH`, exposing
the kernel to PyTorch, and the bit-exact gate.

**Read {doc}`01-hardware` first** — it assumes the engine vocabulary (engines, recipes, regions,
the `MAX` rule).

**One naming trap, stated up front.** The word **"bundle"** is overloaded. A **VLIW bundle** (this
chapter) is one issue group of up to four instructions inside a TPC. A **`bundle_index`** in a
`DUMP_POST_GRAPHS` dump ({numref}`sec-the-op-engine-map`, {numref}`sec-the-instrument-dumppostgraphs`) is *graph* bundle slicing — a
grouping of IR nodes, unrelated to issue. Do not carry a fact from one to the other.

**Evidence:** {doc}`evidence/02-tpc` carries the measurements, provenance tables, source
reads and the UNKNOWN register this chapter cites.

Example code for this chapter lives in [`examples/09-tpc-kernel/`](examples/09-tpc-kernel/README.md).

(sec-three-levels-of-concurrency-each-with-its-own-unit)=
## Three levels of concurrency — each with its own unit

There are **three** independent kinds of concurrency in TPC code. They compose, they are easy to
confuse, and each has a different unit:

| level | the unit | the mechanism | where |
|---|---|---|---|
| **intra-instruction** | the **VLIW bundle** — 4 slots | up to 4 instructions issue in one cycle, one per slot | {numref}`sec-intra-instruction-is-a-4-slot-vliw-bundle` |
| **intra-TPC** | the **TPC** | the vector ALU pipe and the memory system drain **asynchronously** | {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n` |
| **inter-node** | the **recipe** | TPC ∥ MME ∥ DMA execution windows intersect | {numref}`sec-the-four-condition-overlap-law` — not restated here |

**Getting the level wrong is the classic mistake.** "It didn't overlap" at one level is not evidence
about another: a kernel can be perfectly packed at the bundle level and still be memory-bound, and a
recipe can carry a flawless bundle schedule and have zero cross-engine overlap.

**And there is no fourth level.** The concurrency inside a TPC is not "more work items per core" —
the TPC is a **single-context** core, so there is no wave, no warp and **no occupancy to tune**. The
negative is stated with its evidence in {numref}`sec-there-is-no-fourth-level-no-wave-no-warp-no-occupancy`, and it is load-bearing: it is what makes {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n` a
`MAX` rather than a `SUM`.

(sec-intra-instruction-is-a-4-slot-vliw-bundle)=
### Intra-instruction: `{...}` is a 4-slot VLIW bundle

A `{...}` group in a `tpc-clang -S` listing is **not a textual grouping — it is the machine's issue
group**, a VLIW bundle with exactly **four slots**, named **`load`, `scalar`, `vector`, `store`**.
The four slots and their names come out of the compiler's own interface, not off the device. The
evidence:

* `tpc-clang` has four asm formats. `-mllvm --tpc-asm-format=1` prints **one line per instruction, all
  slots**; `=2` prints **one line per bundle, four `;`-separated fields** in a fixed slot order
  (read off 134 lines of one kernel's `=2` listing: field 0 = loads/`set_indx`/`event`, field 1 =
  scalar ALU/branch, field 2 = the vector op, field 3 = stores).
* The compiler's own diagnostic vocabulary names the four slots verbatim — `load scalar vector store`,
  next to *"Too many slots"* — and its verifier messages are phrased in bundles: *"THREAD_SYNC must be
  scheduled alone in a bundle"*, *"Only one immediate field is allowed in a VLIW"*.
* The grouping is produced by the **packetizer**, not the printer: `-mno-packets`,
  `-disable-instruction-scheduling` (*"Disable instruction scheduling and bundling"*),
  `-mllvm --tpc-single-packets` and `-mllvm --disable-tpc-packetizer` each **change the listing**.

**`source read`** *(`/opt/habanalabs/bin/tpc-clang`, TPC C/C++ compiler **2.7.33**, clang 14.0.5: its
asm-format help, its slot vocabulary, its verifier strings, and the listings its own flags produce.)*

**The decisive identity, and the one to remember.** The *default* (`--tpc-asm-format=0`) listing prints
each bundle's **real** instructions, and **a single `NOP` for a bundle that has none**. So

> **instruction lines in a default listing == `Σ_bundles max(#real instructions in bundle, 1)`
> == `Σ_bundles #real instructions + #(empty bundles)`
> == bundles + `Σ_bundles max(#real − 1, 0)` — the *extra* lines from bundles carrying ≥2, not the
> count of them: a bundle with k ≥ 2 real instructions contributes k lines, so `bundles + #(r ≥ 2)`
> undercounts by `Σ_bundles max(#real − 2, 0)`.**

Exact on four kernels: `vecop_i8_copy` 94 = 94, `vecop_i8_wide7` 169 = 169, `vecop_i8_sel_K8`
225 = 225, `vecop_i8_decbody` 394 = 394. **MEASURED.** *(This identity is also a trap. An earlier fit
in this project regressed device time on the default listing's line count and concluded "the device
charges every emitted instruction, NOPs included". The regression was right; the mechanism it named
was wrong — it was regressing on the **bundle** count all along. NOPs inside an occupied bundle are
free. To count bundles exactly, use `--tpc-asm-format=2` ({numref}`sec-how-to-verify-any-of-this-yourself`).)*

**How many instructions ride in a bundle?** At most **4** — one per slot — and in the shipping build,
almost never more than one. Whole-kernel census over 2,815 default-build bundles:

| real instructions per bundle | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| bundles | 1192 | 1487 | 120 | 12 | **4** |

and **95.2 % of the shipping build's bundles carry 0 or 1 real instruction** — **2,679 of 2,815**
(`(1192+1487)/2815`). No bundle in the 8,483 censused across three builds ever exceeded 4.
**MEASURED.** *(The 4-wide case needs a load + a scalar op + a store + a register move. The compiler
**never packs two vector ops** — there is only one `vector` slot.)*

*(**Provenance note, 2026-10-13.** The source report's prose says **93 %** in three places (§0 item 2,
§9, §10 item 2) and its own census does not reproduce it — the histogram above *is* that census, and
it gives **95.2 %**. 93 % is derivable from no population this census names (occupied bundles only:
91.6 %; all three builds pooled: 94.1 %; default + `vliw-td` only: 91.2 %). The only `0.93` in that
report is a **different quantity** — the fp4 body's real-instructions-**per-bundle** ratio
`70.75/76.00 = 0.9309` (§3.1, §7), i.e. the achieved *co-issue rate*, not a bundle population share.
That report now carries a dated annotation at each site. **Do not restore 93 %.**)*

**Consequence — the arithmetic floor.** A vector op's floor is **one bundle**, so

> `bundles/iteration ≥ #vector ops/iteration`, and the best possible wall is `#vector ops × 0.556 ns`.

The fp4 `dec()` body is **61.5 vector ops**, so its floor is **61.5 bundles** — not 4× less. Co-issue
can hide *load/store/scalar* work behind vector work; it **cannot** multiply vector throughput.
**INFERRED** (the floor is arithmetic; the 0.556 ns is {numref}`sec-the-device-retires-one-bundle-per-cycle`).

(sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n)=
### Intra-TPC: the ALU pipe and the memory system overlap — a `MAX`, not a sum

The second level is *within* a single TPC and needs **no same-cycle issue at all**. The load/store
slots hand requests to the memory system, which drains them **asynchronously** while the vector pipe
keeps issuing. **This is the only overlap a TPC has** — the core is single-context, so there is no
second work item to fill the pipe while the memory drain proceeds ({numref}`sec-there-is-no-fourth-level-no-wave-no-warp-no-occupancy`) — which is why the
relation below is a `MAX` and not a sum. The measured relation is a **max**:

```
t_ALU = 6.436 + 0.8189 × (instr/iteration)   µs
t_mem = 15.334                               µs     (at the shape measured)
t     = MAX(t_ALU, t_mem)
```

**MEASURED.** *(Artifact: the four-arm device family at the production tile `[4096,2048]`, `span`
statistic — `Archive/by-date/2026-10-09/fp4_arith/README.md` {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`; the re-fit and the `max` form are
in `Archive/by-date/2026-10-12/arith_review/FINDINGS.md` §3 and restated in `tpc-coissue/REPORT.md`
§5. **`t_mem = 15.334 µs` is the `varc` arm's span at that tile, not a hardware floor** — the
`5.954 µs` floor is the *copy* arm's, at a different shape, and belongs to `tpc-issue-rate-ceiling/`.
The `6.436 + 0.8189` coefficients are the `span` re-fit; the archived fit reads `6.471 + 0.8183`.)*
The 0.81 µs-per-instruction slope is the same family as {doc}`11-quantization`'s "~0.81 µs per
instruction/iteration" — {numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free`.

**This is a different mechanism from {numref}`sec-intra-instruction-is-a-4-slot-vliw-bundle`'s co-issue, and one experiment separates them.** The
evidence is a **hard memory floor** that six different well-packed arms sit on exactly, at
`[16384,2048]`:

| arm (three of the six) | bundles/iter | real instr/iter | `dur med` | traffic | rate |
|---|---:|---:|---:|---:|---:|
| `sel_K1v` | 4.25 | 6.75 | 44.24 µs | 100.66 MB | **2.275 TB/s** |
| `sel_K8v` | 11.75 | 13.75 | 44.48 µs | 100.66 MB | 2.263 TB/s |
| `copyv` (2 tensors) | 2.75 | 4.75 | 27.60 µs | 67.11 MB | **2.431 TB/s** |

Six arms spanning **6.75–13.75 real instructions** all land at **44.2–44.5 µs** — dead flat — because
the memory system became the binding resource at **2.26–2.43 TB/s**. Arms **above** that floor
(`sel_K16v` 1.66 TB/s, `decbodyv` 0.52 TB/s) are **issue-bound**. **MEASURED.**

> **So: co-issue shrinks the issue term; memory overlap caps the total at the memory term.**
> Independent levers, additive where applicable. On the fp4 kernel the memory term is irrelevant
> (490–590 GB/s against a 2.3 TB/s floor — {numref}`sec-the-win-on-the-shipped-kernel-and-where-the-flag-goes`) and the issue term is everything.

(sec-inter-node-tpc-mme-dma)=
### Inter-node: TPC ∥ MME ∥ DMA

The third level is across engines, and the manual already has its law: the **four-condition overlap
law** — one Synapse submission, different engines, no dataflow edge, comparable durations; violating
any of the first three gives `CROSS` exactly `0.0000`, and the fourth is a **detectability** condition
whose violation gives a *small, non-discriminating* `CROSS` rather than zero
({numref}`sec-the-four-condition-overlap-law`). The reason it matters *here* is that it is a
**different kind of statement** from {numref}`sec-intra-instruction-is-a-4-slot-vliw-bundle`–{numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`: it is about **submission structure**, not
instruction scheduling. A perfectly packed kernel ({numref}`sec-the-cost-currency-is-the-bundle-not-the-instruction`) does nothing for it, and vice versa. For how
much overlap is *worth*, and the occupancy law that says the wall tracks the **union** and not the sum,
see {numref}`sec-the-max-rule-and-the-precondition-that-makes-it-true` and {doc}`00-tldr`.

(sec-there-is-no-fourth-level-no-wave-no-warp-no-occupancy)=
### There is no fourth level: no wave, no warp, no occupancy

The three levels above are all there is, and the negative is load-bearing enough to state with its
evidence: **the TPC is a single-context core.** There is no wave, no warp, no lockstep width below
the register, no work-item notion distinct from the index space — there is no lane id either: the
compiler's own string table carries `v_lane_id_8/16/32` and the call is **rejected**
(`Archive/by-date/2026-10-12/vector-op-throughput/` {numref}`sec-the-activity-mode-is-a-decision-with-three-answers`) — and **no occupancy to tune**.

**No lockstep width below the register.** A 256-lane `i8` kernel and a 64-lane `f32` kernel with the
**same skeleton, the same inner trip count and the same number of index-space points** take the
**same time** — because one instruction consumes the whole 256-byte register either way ({numref}`sec-one-register-256-bytes-one-native-lane-width-per-element-siz`).
Same kernel family (`dep`, `U = 4`), same shapes, `n = 15`, `warm = 4`, and the three rows below are
the ones where **both arms get the same `WE`** so the comparison is like for like:

| `P` | `i8` (256 lanes) `dur med` | `f32` (64 lanes) `dur med` | ratio | tids (`i8`/`f32`) | elements/point |
|---:|---:|---:|---:|---:|---:|
| 192 | 2.400 µs | 2.480 µs | 0.968 | 24 / 24 | 1024 / 256 |
| 2048 | 8.091 µs | 8.481 µs | 0.954 | 24 / 24 | 1024 / 256 |
| **8192** | **26.400 µs** | **28.480 µs** | **0.927** | 24 / 24 | 1024 / 256 |

The `i8` arm moves **4× the elements** per instruction and is the *faster* one at the largest shape.
If the machine had a narrower lockstep width — 64 lanes, say — the 256-lane op would have to issue
four times and would take ~4× as long. It does not. **MEASURED.**

**No occupancy.** The direct experiment is four `torch.compile` graphs, each containing **two
independent TPC nodes** — the compiler's own `blocking_nodes = []` on both, and
`tpc_working_engines = [24,24,24]` on both — i.e. every configuration in which two TPC work items
could be co-resident. On **every** TPC the two kernels run **strictly back to back**:
`cross_name_overlap_pairs = 0` in all four graphs, and a **running-max-end** interval census (a long
event containing two short ones is caught; adjacent-pair comparison is not enough) over **34,702
kernel events** finds **zero** overlapping intervals on any `tid`, anywhere. **MEASURED.**

**ROIs are waves, and they serialise too.** The stock `relu_fwd_bf16` node carries
`num_of_ROIs = 3` with `tpc_working_engines = [24,24,24]`; the trace shows **6 events per TPC per
iteration** (2 nodes × 3 ROIs) and still **zero** overlap. Every level of the hierarchy — points
within a TPC, ROIs within a node, nodes within a recipe — executes **one work item at a time**.
**MEASURED.**

**The consequence, stated once, because it is the whole reason this subsection exists:**

> **Because a TPC has no second context, nothing inside a TPC can hide anything else's latency.**
> The only overlap available inside a TPC is the **asynchronous memory drain** of {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n` — the load
> and store slots hand requests to the memory system and the vector pipe keeps issuing while they are
> *in flight*. That is a throughput overlap between two resources, not co-residency, and it is
> exactly why {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s relation is `t = MAX(t_ALU, t_mem)` rather than `t_ALU + t_mem`.

It also explains two results the chapter already carries, both of which were previously described
only as measurements: {numref}`sec-headroom-and-the-4-that-was-never-there`'s `vliw-td` win and {numref}`sec-structuring-independent-work-goes-inside-the-body`'s 1.47× restructuring win are **pure schedule
edits**, and they are worth exactly what they remove from the schedule — the machine has nothing else
to issue into the NOP slots. **And it is the reason the index space is the only work-division knob
there is**: more points per TPC is not parallelism, it is queue depth ({numref}`sec-how-long-does-a-node-take-the-index-space-is-the-work-divisi`).

*Artifact: `Archive/by-date/2026-10-13/tpc-wave/` — `REPORT.md` §1 and §3, `tools/overlapcheck.py`,
`json/dt_cmp.json`, `json/two_node.json`.*

---

(sec-the-cost-currency-is-the-bundle-not-the-instruction)=
## The cost currency is the **bundle**, not the instruction

This is the chapter's most actionable lesson, so it gets the most evidence.

(sec-the-device-retires-one-bundle-per-cycle)=
### The device retires one bundle per cycle

`hl-smi` reports `clocks.limit.tpc = 1800 MHz` — and **no** `clocks.current.tpc` key exists at all, so
the instantaneous TPC clock is not observable on this stack ({numref}`sec-what-this-chapter-leaves-unknown-2`). At 1.8 GHz one cycle is
**0.5556 ns**, and the model

```
t = (bundles per iteration) × (iterations per TPC) × 0.5556 ns
```

predicts five arms over four independent kernels to **0.6–1.7 %**:

| kernel | bundles/iter | iters/TPC | predicted | measured `dur med` | meas/pred |
|---|---:|---:|---:|---:|---:|
| `decbody` @16384 | 75.00 | 5504 | 229.35 µs | 231.20 µs | 1.008 |
| `decbodyv` @16384 | 63.00 | 5504 | 192.66 µs | 194.08 µs | 1.007 |
| `sel_K16` @16384 | 67.25 | 5504 | 205.65 µs | 206.96 µs | 1.006 |
| `sel_K16v` @16384 | 19.50 | 5504 | 59.63 µs | 60.64 µs | 1.017 |
| `sel_K8` @16384 | 35.25 | 5504 | 107.80 µs | 109.12 µs | 1.012 |

**MEASURED.** All four slots of a bundle issue in that one cycle — nothing else explains 1.008 at 75
bundles/iteration carrying 70.75 real instructions. *(A sixth arm at that shape, `sel_K8v`, is
**omitted from the table on purpose, and the omission is the point**: it sits on the memory floor of
{numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n` — 44.48 µs at 2.263 TB/s — so an issue-only model does not describe it, and its `meas/pred` is
**1.238**. The model is validated on the five arms that are issue-bound, not on all six.)*

**This also reconciles two figures that look like different constants.** An earlier measurement of this
same hardware reported **0.544–0.621 ns per *emitted slot*** (the fp4 band within it is
0.578–0.586); this one reports **0.5556 ns per *bundle***. They are the same measurement, because in
the shipping build the default listing's line count *is* the bundle count to within the small number
of bundles that carry ≥2 real instructions ({numref}`sec-intra-instruction-is-a-4-slot-vliw-bundle`). The correct statement to carry is:

> **0.556 ns per VLIW bundle per TPC at 1.8 GHz, with up to four instructions riding in it.**
> *(Source for the slot-rate figures: the issue-rate-ceiling study — 0.544 ns/slot marginal best,
> 0.578–0.586 ns/slot for the fp4 kernel, i.e. within 6–8 % of the best observed. Artifact:
> `Archive/by-date/2026-10-12/tpc-issue-rate-ceiling/`.)*

(sec-the-shipping-scheduler-leaves-most-of-the-bundle-count-on-th)=
### The shipping scheduler leaves most of the bundle count on the table

The compiler **can** pack — the fp4 prologue carries a genuine 4-wide bundle, `mov.i8 %V13, 0x0 |
add.i32 %S12, %S35, 0x1 | mov.i8 %V12, 0x0 | set_indx %I2, b00010, %S35` — but by default it does not.
**The default pre-RA scheduler for this target is `source`**: `--pre-RA-sched=source` is
**byte-identical in `.text`** to passing no flag at all, which is how "the default is `source`" is
properly proved ({numref}`sec-safety-and-two-traps`).

The lever is a **scheduler flag, not a source change**:

```
-mllvm --pre-RA-sched=vliw-td
```

On the ten kernels measured it cuts bundles **1.19×–3.45×** on **the nine that change** — the tenth,
`vecop_i8_copy`, is 1.000 because it has nothing to pack — at **constant or higher** instruction
count:

| kernel | bundles (default) | bundles (`vliw-td`) | ratio | real instr (def → vliw) |
|---|---:|---:|---:|---:|
| `vecop_i8_copy` | 2.75 | 2.75 | 1.000 | 3.75 → 4.75 |
| `vecop_i8_sel_K1` | 7.25 | 4.25 | 1.706 | 5.75 → 6.75 |
| `vecop_i8_mid7` | 16.25 | 8.00 | 2.031 | 9.75 → 10.75 |
| `vecop_i8_sel_K4` | 19.25 | 7.75 | 2.484 | 8.75 → 9.75 |
| `vecop_i8_wide7` | 21.25 | 10.00 | 2.125 | 11.75 → 12.75 |
| `vecop_i8_dep7` | 31.25 | 10.75 | 2.907 | 11.75 → 12.75 |
| `vecop_i8_sel_K8` | 35.25 | 11.75 | 3.000 | 12.75 → 13.75 |
| `vecop_i8_sel_K16` | 67.25 | 19.50 | **3.449** | 20.75 → 21.75 |
| `vecop_i8_decbody` (fp4 `dec()` verbatim) | 75.00 | 63.00 | **1.190** | 66.75 → **71.75** |
| `fp4_dequant_base`, **pre-guard revision** (today's shipped source compiles to **84.50 → 69.25**, {numref}`sec-the-win-on-the-shipped-kernel-and-where-the-flag-goes`) | 76.00 | 65.00 | 1.169 | 70.75 → **77.25** |

**MEASURED.** Read the last column: the packed build has **more** instructions. It is not winning by
doing less work.

(sec-the-decisive-controlled-pair)=
### The decisive controlled pair

Byte-identical source (copied to a different basename, nothing else changed), one process, interleaved,
`n = 60` launches, `warm = 5`, output verified **bitwise equal on device before any timing**:

| kernel | bundle ratio | instruction ratio | time ratio @4096 | time ratio @16384 |
|---|---:|---:|---:|---:|
| `decbody` (fp4 `dec()` verbatim) | 1.190 | 0.930 | **1.192** | **1.191** |

The faster build executes **7.5 % MORE instructions** and is **19.2 % faster**. The time ratio matches
the **bundle** ratio to **0.2 %**, and is **opposite in sign** to the instruction ratio. **Time is
charged per bundle.** **MEASURED.**

(sec-the-win-on-the-shipped-kernel-and-where-the-flag-goes)=
### The win on the shipped kernel, and where the flag goes

**Measured on the production fp4 decode kernel** — in-process interleaved pair, `n = 60`, `warm = 5`,
**3/3 repetitions identical**, bit-exact:

| shape | default | `vliw-td` | speedup |
|---|---:|---:|---:|
| `[4096,2048,128]` | 67.760 µs | **56.160 µs** | **1.2066** |
| `[8192,1024,64]` | 67.680 µs | **56.080 µs** | **1.2069** |

Bundle ratio **84.50/69.25 = 1.220**; the 1-bundle/cycle model predicts 1.220; measured 1.207.
Instruction count goes **up** (74.75 → 81.25 non-NOP per iteration). *(The earlier, pre-guard revision
of the same kernel, measured separately, gives 61.281 → 52.240 µs at `[4096,2048]` and 61.201 →
52.160 µs at `[8192,1024]` = **1.173×**, bundle ratio 76.00/65.00 = 1.169 — the same result on the
same kernel's previous revision.)* **MEASURED.**

**Not memory-bound, so this is not a free-memory-shape artefact:** at `[4096,2048]` the kernel moves
33.6 MB per launch; achieved **490 GB/s** default, **590 GB/s** packed, against this box's measured
streaming floor of **2.26–2.43 TB/s** — **20–26 % of it**, a 4× margin. Both builds are
issue/bundle-bound. **MEASURED.**

**Where the flag goes.** The TPC build is a **plain shell script** that calls `tpc-clang` directly —
there is no CMake/Make/ninja for the TPC step. In `src/custom_ops/fp4_dequant/build.sh` (run with cwd
`src/custom_ops/fp4_dequant`) the compile is one line per kernel:

```bash
/opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -c kernels/gaudi2/fp4_dequant_fwd_gaudi2.c \
    -o fp4_dequant_fwd_gaudi2.o
```

**The flag goes on that line** — and on the matching `-S` line, or the census disagrees with the
shipped object. A **zero-edit route** also works and produces the **identical `.text`**:

```bash
CCC_OVERRIDE_OPTIONS="+-mllvm +--pre-RA-sched=vliw-td" bash build.sh
```

`src/vllm/` and the vendored `vllm-gaudi` sources **do not call `tpc-clang`** at all — they consume
`GC_KERNEL_PATH` — so these `build.sh` files are the only place a TPC flag can be injected.
**MEASURED.**

(sec-safety-and-two-traps)=
### Safety, and two traps

**Bit-exactness, widened.** The flag was validated across **14 distinct kernel source revisions**,
each built twice from byte-identical sources and compared **on device**. They appear in **22
arm-comparisons** — a body is counted once per family it is exercised in, so the list below does not
sum to 14: the production fp4 kernel + the E3a stub (2), `fp4_dequant_arith` (5 arms),
`fp4_dequant_lut` (3), `fp4_dequant_clamp` (3), `lutprobe` (4), `kchain` (5) = **22**. The domain is
the **exhaustive per-cell sweep** — all 256 input bytes × 64 values of
`k ∈ [−16, 47]` — plus four real shapes at the production distribution: **0 mismatches**. And the flag
**changes every one of their objects** (12 of the 14 get fewer bundles; the two unchanged ones are
trivial copies with nothing to pack), so the pass is **not vacuous**. **MEASURED.**

> ⚠ **Model-level safety is NOT established.** Every one of those is a microbenchmark or a standalone
> build. The pre-RA scheduler changes register allocation and hence the whole schedule; a kernel with
> different pressure could spill differently. **A model re-run with output comparison is the deciding
> experiment, and it is NOT RUN.** Do not read the 14-kernel pass as covering the model.

**Trap 1 — `.o` md5 is not a "same code" test on this compiler.** The object embeds its **whole `-cc1`
command line**, so *any* flag change (even a no-op) changes the `.o` md5. Compare the machine code
instead:

```bash
objcopy -O binary --only-section=.text <obj> <obj>.text && md5sum <obj>.text
```

That is how "the shipping default is `source`" is properly proved, and it explains a fact that
otherwise looks alarming: the frozen `libfp4_dequant_kernels.so` is **not md5-reproducible** from any
source revision, while its **`.text` is byte-identical** to a fresh build of the current tree.
**MEASURED.**

**Trap 2 — the flag's reach is bounded.** `src/custom_ops/*/lib*_kernels.so` is a *wrapper*: it
`dlopen`s `/usr/lib/habanalabs/libtpc_kernels.so` and forwards everything that is not ours. The flag
reaches **only the kernels we compile**; every **stock** TPC kernel is prebuilt by the vendor and is
**untouched**. The model-level win is bounded by our custom ops' share of TPC time. **MEASURED /
structural.**

(sec-which-schedulers-pack-and-the-maintenance-hazard)=
### Which schedulers pack — and the maintenance hazard

* **The packed set is `{vliw-td, fast, linearize}`** — 3 of the 7 available. **`list-ilp` does NOT
  pack** on any of the three sources tested (it lands on the default's bundle count), and **`fast` ≡
  `linearize` byte-for-byte in `.text`**. *(This corrects an earlier statement in this project's record
  that `list-ilp` also reached the packed schedule.)* **MEASURED.**
* **Why** these three pack and the others do not is **UNKNOWN**. The hidden-option descriptions do not
  distinguish them — `fast` is "fast suboptimal list scheduling" and `linearize` is "Linearize DAG,
  *no* scheduling", yet they emit identical code — and `--disable-tpc-packetizer` does not remove the
  difference. We did not instrument the packetizer, and **we do not guess**.
* ⚠ **Maintenance hazard.** `--pre-RA-sched=vliw-td` is an **LLVM hidden option** (`-mllvm`), absent
  from the driver's own `--help-hidden`, with no vendor statement that it is a supported interface.
  Whether it survives a compiler or Synapse version bump is **UNKNOWN**. The failure mode is
  **loud, not silent**: an unknown `-mllvm` option is rejected and `tpc-clang` fails the build — so the
  pin is real, but a stale build cannot pass unnoticed.

(sec-headroom-and-the-4-that-was-never-there)=
### Headroom — and the 4× that was never there

| kernel | bundles/iter | **arithmetic floor** | vs floor |
|---|---:|---:|---:|
| fp4 `dec()` body, default build | 75.00 | **61.5** | 1.220× |
| fp4 `dec()` body, `vliw-td` | 63.00 | **61.5** | **1.024×** |
| `fp4_dequant_base`, **pre-guard revision** | 76.00 | **63.75** | 1.192× |
| `fp4_dequant_base`, **pre-guard revision**, `vliw-td` | 65.00 | **63.25** | **1.028×** |

**The available headroom on the fp4 stage is ≈1.19×, and `vliw-td` captures essentially all of it.**
The fp4 body is **VPU-bound** (61.5 vector ops in 63.00 bundles = 1.024× off its own floor), so **no
2–4× was ever available there** — co-issue can only hide non-vector work, and the fp4 kernel has little
of it. **Where co-issue *is* worth 2–3.4× is latency-bound serial chains** — the `sel_K*`/`dep7` arms,
which ship at 2.4–4.8× their own floor under the default scheduler. **Any kernel with a long serial
vector chain should be re-scheduled before it is believed to be at a ceiling.** **MEASURED.**

> **Cross-reference.** This is why {doc}`11-quantization`'s caveat about the fp4 clamp's marginal cost — "the chain
> story explains it, but register pressure or a VLIW bundling change would explain it equally"
> ({numref}`sec-fp4-fold-the-scale-and-the-layout-becomes-free`) — now has a cheap control: count **bundles** in both builds. If the bundle
> count moves with the added instructions, the cost is a scheduling effect; if it does not, it is a
> chain effect.

(sec-how-many-tpcs-does-a-node-get-we-is-derived-not-chosen)=
### How many TPCs does a node get? — `WE` is derived, not chosen

The model in {numref}`sec-the-device-retires-one-bundle-per-cycle` is **per TPC**, so its last term is the split: how many TPCs the node runs on —
`WE`, the `tpc_working_engines` field. **It is computed exactly, and it is predictable on the host
with no device. MEASURED: 1,579 device-measured `WE` values, 0 wrong** — and, independently, the
field equals the trace's own `tid` count in **14 of 14** dumped shapes. **Observed values over ~55
swept shapes are 4, 16, 22 and 24: "24 TPCs per launch" is shape-dependent, not a machine constant.**
Read `tpc_working_engines` out of the dump ({numref}`sec-the-instrument-dumppostgraphs`) before believing a kernel uses
all 24.

**The input is the index-space grid, in the graph compiler's own dim order — and the GC's dim 0 is the
*torch-last*, fastest-varying dim.** For a torch tensor `(d0, d1)` and a glue whose AP is
`a = (lanes, a1)`:

```
grid = [ ceil(d1 / lanes), ceil(d0 / a1), 1, 1, 1 ]    lanes = 256 (i8) / 128 (bf16) / 64 (f32)
```

**1-D closed form** (verified for all `G = 1 … 19 999`):

```
WE = 24                      if 24 | G
WE = ceil(G / ceil(G/24))    otherwise
```

**A 2-D grid is a genuine competition** between two trials on *box size* — a **GCD** trial and a
**naive** trial, over **one** dim-preference permutation, with `numTpcEngs = 24`. That competition
**is** the non-monotonicity: the GCD trial splits a dim by `gcd(24, dim)` and wins whenever its box is
smaller. The worked pair, `i8`, `grid = [g0, 64]`: **`g0 = 3` → 24** but **`g0 = 4` → 22**.

**Two controls, and they are the evidence** — both scored over the **1,556 rows of the six custom
sweeps** (the 23 stock observations are scored separately and are not in that denominator). Take the
GC's dim order away — use the torch order — and the model is wrong on **938 of 1,556** rows. Replace
the single permutation with the *full* permutation search and it is wrong on **167 of 1,556** — and
those 167 are *exactly* the rows where the two modes disagree, with the device agreeing with
single-permutation on **167/167** of them.

**`WE` is not requestable — but the glue's declared index space is the control.** There is no API:
`synUserProgrammability` carries only `userExecOrder` and `userBundling`, so
`synNodeSetUserProgrammability` cannot set a TPC count. The lever is the **grid** — the glue's
`TensorAccessPattern` `a = (lanes, a1)`, i.e. the per-dimension step it declares, together with the
tensor shape — because moving `a` moves the grid and hence both the point count *and* `WE`. A glue
that wants 24 engines can now choose them. *(In the GC's own dim order — the order the `grid` formula
above is written in — `a[0] = lanes` is the step on dim 0, the fastest-varying dim, i.e. torch `d1`,
and **in every glue and arm measured** it is the dtype's native lane count; `a[1] = a1` is the step
on dim 1, i.e. torch `d0`. So `a1` is the **second**-dimension step and `lanes` the **first**, and
those two are exactly the two terms of that formula.)*

**The kernel body does not matter at all** (three kernels at 2.75 / 31.25 / 20.0 bundles per iteration,
same grid → identical `WE`), and neither does the graph context. **The glue's `preferredSplitDim` is not
a lever either — a measured negative** (**22** device compiles — four shapes ×
`preferredSplitDim ∈ {0,1,2,3}`, plus three more shapes × `{0,2}` — give an identical
`WE`, including `(256,1024)` → 22 where a dim-0-first split would have given 24; the glue prints the
value it sets, so this is not a null test), which leaves the declared index space as the only `WE`
control found.

> ⚠ **The "fixed per-TPC cost" is not fixed — and the four figures this note used to carry are NOT
> measurements.** They read **1.26 / 1.80 / 4.12 / 16.4 µs** for `dep U = 1/4/16/64` and
> **0.62 / 2.38 µs** for `copy U = 4/64`. Those are the residue
> `dur − P × (31.25 bundles/iteration) × 0.556 ns / WE` — the **complement of a bundle model**, not a
> fitted intercept — so each is a measurement only where that model happens to be right.
> **Corrected 2026-10-13.** Re-derived with no device from the archived `psweep_dep.json`
> (`Archive/by-date/2026-10-13/tpc-launch-cost-vs-codesize/tools/archived_fit.py`, re-run for this
> text), the **model-free** `dur_med` intercept of that same `dep U=4` sweep is **1.7972 µs**
> (23 rows, x = 2.91–85.33 points/TPC, slope 75.124 ns/pt/TPC, R² 0.99825). It coincides with the
> `1.80` residue **only because at `U=4` the bundle model is nearly right** — its slope 75.1 ns/pt
> against the model's 69.45, a factor of 1.08. At `U = 1/16/64` the model's own slope grows with the
> body ({numref}`sec-the-per-launch-term-is-a-bundle-law-and-it-is-sublinear`), so those three are complements, not three more measurements of one quantity.
> **Do not quote the four as a measured curve.** **MEASURED** *(the re-derivation; the four residues
> themselves are **inherited from the source report's prose**).* The per-launch term is now measured
> directly, and it is a **bundle law** — {numref}`sec-the-per-launch-term-is-a-bundle-law-and-it-is-sublinear`.

*Artifact: `Archive/by-date/2026-10-13/we-rule/` — `REPORT.md` §2, and `we_model.py`, which predicts
`WE` for any shape with no device.*

(sec-how-long-does-a-node-take-the-index-space-is-the-work-divisi)=
### How long does a node take? — the index space is the work-division unit

{numref}`sec-how-many-tpcs-does-a-node-get-we-is-derived-not-chosen` says how many TPCs a node gets. This is the other half of the same model: **what a node's time
is denominated in.** It is the **index-space point** — not the byte, and not the tensor.

The graph compiler builds a 5-D index space for every TPC node (`indexSpaceGeometry`) and hands each
TPC a *slice* of it. The number of points is

```
P = ∏_d ceil( size_d / a_d )        a = the TensorAccessPattern's elements per index-space unit
```

and the per-TPC time is that slice's points times the per-point bundle cost, plus a fixed term:

```
per-TPC time ≈ (P / WE) × (bundles per point) × 0.556 ns   +   a per-TPC fixed term
```

**The decisive experiment sweeps `P` at fixed per-point work.** One binary
(`wave_i8_dep_U4`, whose inner loop is `#pragma unroll 4`, so one point is exactly 4 inner iterations
= **125 bundles**), shape `(256, 4P)`, `P = 1 … 131072`, only the shape changing. `n = 20`,
`warm = 5`; linear fit over the four largest `P` (2048, 8192, 32768, 131072):

```
dur_med (µs) = 1.9799 + 0.002983 · P          R² = 1.000000
slope × 24   = 71.60 ns per point per TPC     (bundle model 125 × 0.5556 = 69.45 ns → 1.031×)
```

| `P` | `WE` | `dur med` | `ns/point/TPC` (`span_med × 24 / P`) | per-TPC spread | one point is (`24/P`) |
|---:|---:|---:|---:|---:|---:|
| 512 | 24 | 3.5200 µs | 197.5 | 31.8 % | 4.7 % |
| 8192 | 24 | 26.4800 µs | 80.14 | 4.5 % | 0.29 % |
| 32768 | 24 | 99.681 µs | 73.68 | — | 0.07 % |
| 131072 | 24 | 393.041 µs | 72.10 | **0.33 %** | 0.02 % |

**The split is even, and the per-point cost is the bundle cost.** `ev/tid` is exactly `n` at every
`P` — one kernel event per TPC per launch, even at 5,461 points per TPC — and the spread of per-TPC
durations collapses from 31.8 % at `P = 512` to **0.33 %** at `P = 131072`, in step with the point's
shrinking share of the slice. The measured slope sits **3.1 %** above the bundle model's 69.45 ns —
the same small memory-system residual the co-issue study found ({numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`), and the reason the `copy`
control below does not follow this law at all. **MEASURED.**

**And the access pattern's `a` is a first-class knob, not cosmetics.** Same kernel binary, same 16 MB
tensor, only the glue's `a[1]` overridden: `a = 2` (`P = 4096`) → **14.24 µs**, `a = 32` (`P = 256`)
→ **2.72 µs** — **5.235×** from the access pattern alone, at a marginal 71–75 ns per point per TPC
against the same 69.45 ns model (`dur_med = 1.9667 + 0.002995·P`, R² = 0.999988). **MEASURED.**
*(Quote `a` with every throughput number — the earlier studies held it fixed and used "identical AP"
as a control, which is correct practice, but the value is part of the result.)*

**Two caveats, both load-bearing.**

* **This is an *issue-bound* law, and it does not describe a streaming kernel.** The `copy` arm
  (2 loads + 1 store, 2.75 bundles/iteration) at the same shapes goes `P = 1` → 0.642 µs and
  `P = 2048` → 1.360 µs, i.e. **28,438 → 23.0 ns per point per TPC** (a `span`-based rate — the two µs
  figures beside it are `dur_med`) against a 6.11 ns prediction: it sits on the memory floor instead.
  That is {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s `MAX` structure, not a failure of this one.
* **At small `P` you are measuring the fixed term, not the kernel — and the row the sweep labels
  `P = 1` is not one point.** That row is shape `(256, 4)`, whose real index-space grid is
  `[ceil(4/256), ceil(256/4)] = [1, 64]`: **64 points over 22 TPCs**, whose work term is **~0.2 µs** on
  top of a **1.8 µs** residue — measured `dur_med` **2.0 µs**. *(So it is not the 30× model error a
  literal `1 point × 125 bundles × 0.556 ns = 0.07 µs` would suggest; the same relabelling applies to
  the sweep's `P = 96` row, which is really 128 points. Artifact: `Archive/by-date/2026-10-13/we-rule/`
  — `REPORT.md` §3-Q6 and §4 correction 1.)* The fixed term is itself **not constant** — {numref}`sec-the-per-launch-term-is-a-bundle-law-and-it-is-sublinear`
  measures it directly as a **sublinear function of the emitted bundle count**, and {numref}`sec-how-many-tpcs-does-a-node-get-we-is-derived-not-chosen`'s ⚠ note
  records that the four residue figures it used to carry are **bundle-model complements, not
  measurements**. Any small-shape microbenchmark on this machine is measuring that residue.

*Artifact: `Archive/by-date/2026-10-13/tpc-wave/` — `REPORT.md` §2 and §5, `json/psweep_dep.json`,
`json/roi_sweep.json`, `json/confirm.json`, `json/drive.json`.*

(sec-the-per-launch-term-is-a-bundle-law-and-it-is-sublinear)=
### The per-launch term is a bundle law — and it is SUBLINEAR

{numref}`sec-how-long-does-a-node-take-the-index-space-is-the-work-divisi`'s model has a fixed term `a` that was previously only bounded. It is now measured directly:
**the per-launch intercept is a function of the kernel's emitted bundle count**, and that function is
**sublinear**.

**The measurement.** One GC kernel library of **71 TPC kernels**, one torch op per arm, each an
elementwise 2-in/1-out body on a 256-byte `i8` vector register with the convention
`grid (GC order) = [ceil(d_last/256), ceil(d_prev/U)]`. Each arm is swept over a ladder of shapes at
fixed per-point work; each point is 5 warm-up launches then a `torch.profiler` window of **n = 30**
launches, each launch its own single-node graph execution. Population: **425 measurement points over
71 kernels** (sweep 1, 345 points / 59 arms; sweep 2, 80 points / 12 arms), and every row's `WE` is
**read from a `DUMP_POST_GRAPHS` dump**, not assumed. Range covered: **61 → 3,984 bundles**,
**33 → 4,530 real slots**, `WE ∈ {16, 22, 24}`, **5.8 → 745 points/TPC**. Every arm's kernel was
numerically gated before timing. **MEASURED.**

Fitting `span_min = a + b × (points per TPC)` per arm, over the **65 of the 71 arms whose own fit
reaches R² > 0.995**:

```
a (µs) = 0.6706 + 8.8911 ns × bundles        R² = 0.9766   rms 0.498 µs
a (µs) = 0.0531 × bundles^0.736              R²(log-log) = 0.9434   ← SUBLINEAR
```

`a / bundles` **falls** from **15.7 ns at 64 bundles to 8.6 ns at 2,029** — the cost per bundle
*declines* with code size, which is why the exponent is 0.74 and not 1. **MEASURED.** *(Population
note: the regression is over **65 arm-level intercepts**, each itself fitted over its own `n = 30`
sweep. The 425 points are the campaign's size, not the regression's.)*

**The causal variable is the bundle count, not the instruction count.** Fifteen **matched pairs** —
*byte-identical source* built twice, once with `-mllvm --pre-RA-sched=vliw-td` ({numref}`sec-safety-and-two-traps`) — separate
the two, because **`WE` is identical within every pair** (verified 24/24, 22/22, 16/16), so the grid,
the point count and the work distribution are held fixed and only the code size moves:

| source (identical within the pair) | bundles default → `vliw-td` | ratio | real slots | `a` default → `vliw-td` (µs) | `a` ratio |
|---|---:|---:|---|---:|---:|
| `fs32_U1` (WE 24) | 157 → 156 | 1.01 | 66 → 66 | 2.2230 → 2.2245 | **0.999** |
| `fs256_U1` (WE 24) | 829 → 828 | 1.00 | 290 → 290 | 7.7599 → 7.7991 | **0.995** |
| `dep8_U8` (WE 16) | 270 → 145 | 1.86 | **133 → 142** | 3.1316 → 2.2742 | **1.377** |
| `dep16_U16` (WE 24) | 470 → 210 | 2.24 | **229 → 248** | 4.9427 → 2.6777 | 1.846 |
| `dep32_U32` (WE 24) | 915 → 352 | 2.60 | **437 → 491** | 8.6385 → 3.9245 | 2.201 |
| `dep128_U128` (WE 22) | 3,984 → 3,500 | 1.14 | **1,749 → 4,530** | 28.979 → 23.771 | 1.219 |

**Read the two `fs` rows against the four `dep` rows.** In the **thirteen pairs where the bundle count
moves by more than 1 %** the intercept moves with it, and in none of them does it stay put while
bundles move; the flagged arm carries **more** real instruction slots than its twin in **13 of the 15
pairs** and **equal** slots in the two no-change controls (`fs32_U1` **66 → 66**, `fs256_U1`
**290 → 290**), so the fall cannot be a fall in work. Where the scheduler changes *nothing* —
straight-line bodies it already packs — the intercept moves by **0.1 % and 0.5 %**. The sharpest
single case is `dep8_U8`: **270** bundles and 133 slots at
`a = 3.1316 µs` against `vtdep8_U8`'s **145** bundles and **142** slots at `a = 2.2742 µs` — **more**
slots, **fewer** bundles, **1.377× lower**. **MEASURED.** *(Artifact:
`Archive/by-date/2026-10-13/tpc-launch-cost-vs-codesize/` — `REPORT.md` {numref}`sec-the-compilation-model-static-shapes-specialized-integers`, `logs/extra.log` §A,
`json/verdict_span.json`.)*

> **The cause of the code-size dependence is UNKNOWN.** I-fetch, I-cache, loop setup, prologue cost
> and a per-bundle decode cost are all consistent with these data, and **none is tested here**. The
> *relationship* and the *causal variable* are measured; the **mechanism is not**, and it is not
> guessed. **UNKNOWN.**
>
> **One of those candidates now has a bound, and it does not close the question.** The TPC has a
> **64 KiB instruction cache** per core ({numref}`sec-memory`, source read). The measured bodies span
> **61 → 3,984 bundles**, which at the ~22 B/bundle this chapter measures is roughly **1.3 → 88 KB**
> of code — so the largest arms **exceed** a 64 KiB i-cache while the small ones sit comfortably
> inside it. That makes I-cache misses *possible* for the big bodies; it does not explain a smooth
> sublinear law across the whole range, because the small bodies cannot be missing in the cache at
> all. **INFERRED**; the cache's replacement policy and whether the TPC fetch path streams are both
> unmeasured, and the discriminating arm is still the one item 12 names.

**The trap this measurement had to get past: `dur_min` is not the node's cost.** Fitting the
per-TPC duration instead of the node's span gives **negative** intercepts on the large bodies,
because the TPC split is uneven at some grids and `min` over TPCs reports the *least*-loaded TPC
rather than the node. Re-derived here from the archived sweep rows (`json/sweep_all.json`, the same
6-point ladder per arm):

| arm | `dur_min` intercept | `span_min` intercept | `span_min` R² |
|---|---:|---:|---:|
| `fs64_U1` | **−0.974 µs** | +2.796 µs | 0.99998 |
| `fs128_U1` | **−2.494 µs** | +4.411 µs | 0.99999 |
| `fs256_U1` | **−5.474 µs** | +7.760 µs | 0.99999 |

The uneven split is visible in one row directly: **`fs16_U1` at 170.67 points/TPC** has a per-TPC
`dur_min` of **3.280 µs** against a node `span_min` of **8.633 µs** — **2.63×** — because the busiest
TPC carries much more than the mean. Switching the statistic to `span_min` moves **every** intercept
positive and takes those arms' R² from ≈0.968 to ≥0.9999. **`span_min` is the right quantity anyway:
the span is the node's device occupancy, which is what a launch term costs.** **MEASURED**
*(re-derived from `json/sweep_all.json` for this text).*

**And it is a per-launch cost, not a fresh-launch cost.** Over all 71 arms, `spans[0] / min(spans)` —
the first launch after warm-up against the best of the 30 — has **median 1.061, min 1.000, max
1.348**, i.e. inside the launch-to-launch spread. There is **no distinct first-launch penalty**.
**MEASURED.** *(Caveat: every recipe in this family holds **one** node, so what is measured is the
cost of a 1-node recipe. Whether the intercept is charged per node or per recipe is **UNKNOWN** here;
it is cheap to test on the archived multi-node path and it gates nothing.)*

**What the law is for.** It converts a **compile output** into a floor. A fused kernel of **six**
mixed-op stages at `U = 2` compiles to **147** bundles and fits `a = 1.7715 µs` (R² 0.99946); at its
own geometry (5.8 points/TPC) its measured span is **1.9131 µs**, which the plan's floor arithmetic —
`floor = 0.1260 + 0.043 × i + 0.0044 ms/step`, where `i` is the per-launch term in µs and `0.1260` is
R1's fp8 weight read — turns into a **0.2127 ms/step** floor over 43 layer-launches: **46.2×** against
the port's **9.8171 ms/step** attention span ({numref}`sec-the-largest-single-node-in-the-decode-step-is-a-kv-slab-mate`). *(Note it is **not** `43 × 1.9131 µs =
0.0823 ms`: the 43 launches contribute only the `0.043 × i` term, `0.0823` of the `0.2127`.)* *(The
plan has since **corrected the handoff term** — `0.0044` was `43 × 2.482 ÷ 24` under the retracted
`C_max = 24`, and `0.0213` is the corrected term — so **`0.2324 ms/step` / 42.2× governs** and
**`46.2×` must not be quoted as R's floor**.)* The same
source under `vliw-td` is **110** bundles at `a = 1.6972 µs`. So a fused body's floor is set by a
number you can **read off a listing** before you run anything — and it is the number to read, because
the plan's three candidate floors (0.2155 / 0.3076 / 0.8356 ms/step) are three **bundle counts**:
**≤147**, **≈388** and **≈1,769**. *(Artifact: the same report's §0 and §2.)*

---

(sec-vector-registers-and-dtype-rules)=
## Vector registers and dtype rules

(sec-one-register-256-bytes-one-native-lane-width-per-element-siz)=
### One register, 256 bytes — one native lane width per element size

A TPC **vector register is 256 bytes**, and there is exactly **one** native lane count per element size:

| element size | lanes per register | examples |
|---|---:|---|
| 8-bit | **256** | `i8`, `u8`, fp8 `e4m3` (`_Float8_143`), fp8 `e5m2` (`_Float8_152`) |
| 16-bit | **128** | `bf16`, `f16`, `i16` |
| 32-bit | **64** | `f32`, `i32` |

**MEASURED.** There are **no** 128- or 64-lane variants of the 8-bit ops and no 32-lane variants of the
16-bit ops — `v_i8_*` is always a 256-lane type. **The register is also the machine's SIMD width, and
there is no narrower lockstep unit below it**: a 256-lane `i8` op and a 64-lane `f32` op with the same
instruction count cost the same, because each consumes one whole register ({numref}`sec-there-is-no-fourth-level-no-wave-no-warp-no-occupancy`).

(sec-cost-is-per-register-not-per-element)=
### Cost is per **register**, not per element

Nine element types were timed on an identical skeleton (2 loads + 1 store per iteration, one 256-byte
vector on the contiguous dim, `#pragma unroll 4`), the **same shape in bytes**, the same process, the
same warm-up. **At every instruction count K the nine types are indistinguishable — worst spread
0.094 µs (0.79 %) at K=1, and ≤0.26 % for K ≥ 4.** **MEASURED.**

So the per-element ratios are exact:

> **per element: `i8 = fp8 : bf16 : f32 = 1 : 2 : 4`. per instruction: `1 : 1 : 1 : 1`.**
> **Only the per-element view is useful** — the per-instruction view says "int8 buys nothing", which is
> true and useless. int8/fp8 do **4×** the elements per unit time that f32 does, and **2×** what bf16
> does.

Per-element cost at K=8 (span ÷ iterations/TPC ÷ lanes):

| dtype | lanes | ns/element/TPC | Gelem/s per TPC | Gelem/s per card (24 TPC) |
|---|---:|---:|---:|---:|
| i8 / fp8 e4m3 | 256 | 0.0846 | 11.83 | **283.8** |
| fp8 e5m2 | 256 | 0.0844 | 11.85 | 284.4 |
| bf16 / f16 / i16 | 128 | 0.1688 | 5.93 | 142.2 |
| f32 | 64 | 0.3375 | 2.96 | 71.1 |
| i32 | 64 | 0.3382 | 2.96 | 71.0 |

**MEASURED.** *These are per-card **element** rates, not bandwidth: at K=8 the kernel is ALU-bound, not
memory-bound. Quoting the per-instruction ratio instead would say "int8 buys nothing"; the per-element
ratio says "int8 buys 4×". Both are true and only the second is useful.*

(sec-fp8-a-first-class-non-arithmetic-citizen-a-second-class-adde)=
### fp8: a first-class **non-arithmetic** citizen, a second-class adder

* **fp8 has a real native vector ALU for the non-arithmetic half.** `max`, `min`, `and`, `or`, `xor`,
  `sel_geq`, `cmp_*`, `brev`, `popcount`, `find_first`, `extract_exp` all lower to **one 256-lane fp8
  instruction** (`max.f8_143`, `sel_geq.f8_143`, …). The fp8 `sel` kernel times **identically to the
  i8 kernel** (29.554 vs 29.554 µs). **MEASURED.**
* **fp8 `+` is NOT native, and `*` is only half native.** An fp8 add runs through a **256-lane 32-bit
  accumulator**:
  ```
  convert.f8_143  all_lanes target_type=fp32   %A0, %V4
  add.f8_143                                   %A0, %A0, %V4
  convert.f32     all_lanes target_type=f8_143 %V0, %A0
  ```
  → **3 vector instructions per 256-lane fp8 add**; `*` is **2**. Measured **1.692×** the bf16 cost for
  the same source (`f8_mix_K8` 50.195 µs / 18 instr vs `bf16_mix_K8` 29.674 µs / 12 instr).
  **MEASURED.** *Practical: for an fp8 **add-heavy** inner loop, widening to bf16 and doing the add
  there is cheaper per element. Use fp8 freely for the non-arithmetic half.*
* `v_f8_add_b` / `v_h8_add_b` take **`float256`** (a 256-lane fp32 struct), **not** an fp8 vector —
  calling them with `_Float8_143 × 256` is a hard compile error. The working spelling for an fp8 add is
  the **C `+` operator** on the fp8 vector type. **MEASURED.**

(sec-source-form-two-spellings-one-listing-and-a-folding-hazard)=
### Source form: two spellings, one listing — and a folding hazard

* **`v_<dt>_<op>_b(a, b)` and the plain C operator emit byte-identical listings.** Use either.
* **A lane-wise scalar loop does not compile at all** — element access on a vector type is a hard error
  (`error: access to elements of type 'char256' … is not allowed`). **There is no source-level
  scalarisation case on this machine:** the classic "did it scalarise?" failure mode cannot occur,
  because the code will not build. The realistic hazards are the **opposite** — the compiler silently
  **reducing** the op count (folding) and silently **raising** the cost (an op that is not one
  instruction). **MEASURED.**

**The folding hazard — the op count you get is not the op count you wrote:**

| source | intended | emitted | what happened |
|---|---:|---:|---|
| `z = x + x` | 1 add | `shl.i8` | `x+x → x<<1` |
| `z = x & y` ×8 | 8 `and` | **1 `and.i8`** | `and` is idempotent |
| `max` chain ×8, **f32** | 8 `max` | **1 `max.f32`** | `maxnum` folds in InstCombine |
| `max` chain ×8, **bf16 / i8** | 8 `max` | **8** | the builtin is opaque — does **not** fold |
| `z = x+y; z = z+x; …` ×8, i8 | 8 `add` | `1 mul.i8` + 4 `and.u32` + 2 `shl.i8` | reassociation + strength reduction |

**MEASURED.** *The same source folds differently per dtype — `max` chains are fold-proof for bf16/i8
but not for f32; `and` chains fold for every dtype. This is why a listing must be read.*

**The fold-proof idiom** used to build the K-sweeps above — exactly K native ops for all nine dtypes:

```c
z = v_<dt>_sel_geq_<dt>_b(z, x, y, z);   /* (z >= x) ? y : z -- non-linear, cannot fold */
```

(sec-structuring-independent-work-goes-inside-the-body)=
### Structuring: independent work goes **inside** the body

* **4-way ILP inside the body is worth 1.47× at *identical* instruction count.** Two kernels with the
  same dtype, shape, non-NOP count (11) and process, differing only in dependency structure: `dep7`
  (one serial chain) emits **21 NOPs** and runs at **26.713 µs**; `wide7` (4 independent accumulators +
  a combine tree) emits **11 NOPs** and runs at **18.180 µs** — ratio **1.4694**, against an
  **emitted-slot ratio of 32/22 = 1.455**. It reproduces on all four dtypes. **MEASURED.** *This is the
  single biggest lever in this section: the latency spine `z = f(z, …)` costs the compiler ~3 NOPs per
  op; independent accumulators cost nothing extra.*
* **`#pragma unroll` is NOT the lever.** At fixed chain length, `unroll` 4 → 8 → 16 makes every kernel
  **slower** — up to **+10.7 %** (K=8: 29.554 → 30.873 → 32.713 µs). The unrolled bodies are
  independent, but the scheduler does not interleave them and the larger body costs index-space setup.
  **Independent work must be exposed *within* the loop body, not across unrolled iterations.**
  **MEASURED.**

(sec-pack-unpack)=
### Pack / unpack

* `pack.i8` and `unpack.i8` are **one instruction per 256-byte vector** each.
* A `pack` → 8-op ALU → `unpack` body costs **+3 instructions (+25 %)** and **+23.3 % time**
  (36.434 vs 29.554 µs) — i.e. the round trip is worth **about 2 ALU ops** on an 8-op body.
* **Chaining** pack ops costs an extra `mov` each: 4 chained packs = 4 `pack.i8` + **3 `mov`**. Chain
  them through registers rather than nesting if the `mov` matters.
* `unpack.i8`'s operand already carries the structure you usually want
  (`source_group=0 element_stride=2 group_half=0`) — a single instruction with a switch-selected
  window. That is why `pack`/`unpack` at one instruction each is the right primitive.

**MEASURED.**

---

(sec-shuffle-i8-a-correction-recorded-with-its-calibration)=
## `shuffle.i8` — a correction, recorded with its calibration

This is the chapter's **correction** entry, written the way a correction should be: what was claimed,
what was measured, what is now **refuted**, and what is still **open**.

**What was claimed.** A static reading of the vendor's index encoding plus a 2026-09-18 device sweep
said `shuffle.i8` implements `DEST[i] = a[b[i]]` for index bytes with bit 7 set, so a 16-element window
could be replicated across 256 lanes in **one instruction**.

**What was measured — a mapping-independent test.** A device probe with a **flat ruler**
(`a[L] = L`, so the source lane of every output value is directly readable) and a **constant index**
vector (so any `DEST[L] = f(b[L])` semantics must produce a constant output — and it does not):

```
out[L] = a[ (L & ~3) | (b[L] & 3) ]      if (b[L] & 0x3C) == 0 and bit 7 of b[L] is set
       = <the `income` operand, passed in>   otherwise   -- see the caveat below
```

**One clause of that rule is *not* measured, and it is the one a kernel writer would act on.** The
probe passes `income = BCAST(0)` — the call is `v_i8_shuffle_b(win, (uchar256)idx, 0, BCAST(0), 1, 0)`
in the `repl16` helper (`src/custom_ops/lutprobe/kernels/gaudi2/shuffle_repl_gaudi2.c`), with
`#define BCAST(x) v_i8_mov_b((char)(x))` defined just above it) — so **"the disabled lanes take
the `income` operand" and "the instruction writes zero" are indistinguishable in this probe.** What is
*measured* is that the disabled lanes come out **0**; that the value came from the operand is **not**
measured. The `= income` reading is the vendor header's *documented* semantics, not a device result.
*(Both source artifacts say so in as many words. The probe's own report, under "what I could not
determine": "`income` vs a literal zero: `income = BCAST(0)`, so … are indistinguishable in my probe" —
`Archive/by-date/2026-10-12/lut-build/` `REPORT.md` {numref}`sec-collect`. And the report that first published the rule,
in its own list of what stays open: "`income` vs a literal zero was not separated (`income` was
`BCAST(0)` in the probe)" — `Archive/by-date/2026-10-12/tpc-isa-inventory/` `REPORT.md` {numref}`sec-prefill-and-decode-bind-on-different-resources`.)*

i.e. it **permutes bytes only within each 4-byte-aligned group, and the source group is the
destination lane's own**. The load-bearing evidence is an **impulse** test: with `a` zero except
`a[4] = 1` and a **constant** index `b = 0x80`, the output is **nonzero at lanes 4,5,6,7** — which no
per-lane index map of the documented form can produce. The enabled index bytes are exactly
**`{0x80..0x83, 0xC0..0xC3}`** — bit 7 set **and** bits 2–5 clear; **bit 6 is ignored**; every other
byte yields the **`income` operand** (which this probe passed as `BCAST(0)` — see the caveat above).
A constant index of `0x80..0x83` gives **64 distinct values** in a 256-lane window — the signature of
a group size of **4** (64 = 256/4), not 32 and not 256. **MEASURED.**

**There is no escape hatch.** Compiling the identical probe with `-DSWITCHES=n` for **20 values of
`n` from 0 to 262144** (`{0,1,2,4,8,…,262144}`) emits a **byte-identical** `shuffle.i8` — unlike
`lookup_1c`, whose `switches` bit 3
(`SW_LUT_PTR`) selects the generic table form, `shuffle` has **no switch that changes its operand
form**. **MEASURED.**

**Refuted:** the documented cross-lane `DEST[i] = a[b[i]]` semantics, and therefore the
16-element-window replication premise that rested on it. **The 2026-09-18 sweep is not reproducible**
with this probe (its observed reach was 32 lanes; ours is 4), and its kernel source is not archived, so
the two measurements cannot be reconciled.

**What this is NOT.** It is **not** "`shuffle` is a 4-byte permute, full stop". **UNRESOLVED:** whether
this is an **ISA property** or **tpc-clang's lowering** — the listing shows the instruction emitted
correctly and only once, so nothing looks mis-lowered, but we did not disassemble the TPC ELF. And the
author's own **bare-kernel control was INCONCLUSIVE**: with the glue's `(256,4)` access pattern it
wrote only ~4 of 1024 output lanes, so it exercised 4 lanes and cannot separate structure from
semantics. **The honest statement is: the documented semantics do not hold under the tested call
structure, and the exact trigger is open.** **Two further items are open and belong in this list.**
(i) **`income` vs a literal zero** — the probe cannot separate them (see the caveat above); a probe
passing a **non-zero** `income` (`BCAST(7)`, or better a per-lane-varying third input tensor) and
reading the disabled lanes back settles it in **one run**: **7 ⇒** the operand is live and `= income`
is earned; **0 ⇒** the instruction writes zero and the clause stays weakened. (ii) **The `_vb`
(vector-predicate) form was never run**; with an all-ones predicate it *should* be identical to the
`_b` form, but that is an expectation, not a measurement. A purpose-built 1-D access pattern is what
would settle the *structural* question.

*(For completeness, the instruction is genuinely cheap: one `shuffle.i8` per 256 lanes, priced like one
ordinary ALU op — 12.034 µs against the 5.954 µs copy floor, the same +6.08 µs as one `sel`. **This
price is the dtype-sweep study's, not the `lut` studies':** `vector-op-throughput/REPORT.md` §Q4.)*

---

(sec-how-to-verify-any-of-this-yourself)=
## How to verify any of this yourself

Everything above comes out of a **listing**, and reading one is three steps.

**1. Compile it.** The production build uses `-c`; for the listing use `-S`:

```bash
/opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -S kernels/gaudi2/<kernel>.c
```

**2. Count *bundles*, not mnemonics.** The default listing's line count is `Σ_bundles max(real,1)`
({numref}`sec-intra-instruction-is-a-4-slot-vliw-bundle`), which is the bundle count to within the few bundles carrying ≥2 real instructions; multiply
by `0.556 ns × iterations/TPC` ({numref}`sec-the-device-retires-one-bundle-per-cycle`). To count bundles exactly, and to see the four slots
separately:

```bash
tpc-clang -march=gaudi2 -O2 -S -mllvm --tpc-asm-format=2 <kernel>.c   # 4 ';'-separated fields/line
```

**3. Check the *operands*, not just the count — because a count cannot distinguish a working op from a
dead one.** The canonical instance is in this project's own history: the broken W1 LUT variant and the
corrected LUT variant have **byte-identical instruction histograms** — both **22 instructions per
iteration** (`lookup_1c=4 unpack.i8=4 and.i8=2 ld_tnsr=2 or.i8=2 st_tnsr=2 add.i8=1 max.i8=1 min.i8=1
shl.i8=1 shr.i8=1 set_indx=1`). They differ **only** in the `lookup_1c` operand form:

```
broken:     lookup_1c  BV8_0 %V14, %V10, 0x0              <- ROM form, immediate 0x0
corrected:  lookup_1c  BV8_0 lut_ptr %V14, %V10, %S2     <- table fetched through BASE2_VA
```

plus the corrected kernel's tensor-2 base-address MMIO pair (`ld_l mmio %S2, 0xa0` / `0xa4`;
`st_l mmio 0xcd8, %S2` / `0xcdc`). The broken kernel's table load was **dead-code-eliminated**, so it
never read its input — and no instruction count could show that. **MEASURED.**

**The rule this generalises to, and it is the reason to read operands:**

> **An instruction count is not evidence that an operation happened.** When an input is consumed
> through a side channel (a base address in MMIO rather than an `ld_tnsr`), the only proof that the
> input is read is the **operand** of the instruction that uses it.

An operand-aware gate therefore checks **five** things, not one: **(a)** per-mnemonic emission counts
(catches both folding *down* and over-emission *up*), **(b)** required operand forms, **(c)**
forbidden forms, **(d)** **input reachability** — every declared input tensor must be read, either
as an `ld_tnsr …, 0x<id>` source or by fetching its base address, and **(e)** loads/stores per
iteration against the declared count (one load per element is the scalarisation signature). **(d) is
the check that fails the dead kernel.** **MEASURED.**

**And for builds, compare `.text`, never `.o` md5** ({numref}`sec-safety-and-two-traps`).

*(This chapter has no `examples/04-execution-model/`: the three steps above are the whole instrument,
and they run against any TPC kernel you already have.)*

> ⚠ **The instrument does not exist for the TPC clock.** `hl-smi` on `hl-1.24.0-fw-62.6.2.0` exposes
> **no** TPC engine/cycle/clock counter of any name. Its clock keys are `clocks.current.soc`
> (1650 MHz flat), `clocks.max.soc`, `clocks.limit.soc` and `clocks.limit.tpc` (1800 MHz); its
> utilisation keys are `utilization.aip` and `utilization.memory`. `hl-smi -Q tpc_tpc_cycles`
> and `-Q clocks.current.tpc` both return *"Invalid --query-aip parameter"*. This is **"no such key on
> this build" (the whole key list was enumerated), **not** "we could not look". **UNKNOWN** whether a
> newer or privileged build exposes them.
>
> ⚠ **And a hand-built C-API graph cannot be device-traced at all.** `synProfilerQueryRequiredMemory`
> and `synProfilerStart` return **`synUnsupported(18)`** for `synTraceDevice`, `synTraceAll` *and*
> `synTraceHost`, with `HABANA_PLUGINS_LIB_PATH` set — so the device trace is reachable only through
> the torch plugin path, and any C-API-only question needing execution windows is currently
> unanswerable by that route. **MEASURED.** *(Recorded so the next person does not re-try it.)*

---

## What to carry forward

1. **Three concurrency levels, three units** — the VLIW bundle (intra-instruction), the TPC's async
   memory drain (intra-TPC), the recipe (inter-node, {numref}`sec-the-four-condition-overlap-law`).
2. **The cost currency is the bundle, not the instruction.** `t ≈ bundles × 0.556 ns`; the default
   listing prints one line per real instruction, plus one `NOP` line per empty bundle.
3. **The shipping scheduler is `source` and packs ~1 instruction per bundle.**
   `-mllvm --pre-RA-sched=vliw-td` cuts bundles **1.19×–3.45×** on the nine of ten kernels that
   change and is worth **1.21×** on the shipped fp4 kernel at **more** instructions, bit-exact — **but
   model-level safety is NOT established (NOT RUN)**.
4. **A 256-byte register, one lane width per element size.** Cost is per register:
   `i8 = fp8 : bf16 : f32 = 1 : 2 : 4` per element.
5. **fp8 is native for the non-arithmetic half and 3 instructions for `+`.** Price fp8 adds.
6. **Expose independent work *inside* the body** (1.47× at zero cost); do **not** reach for a bigger
   `#pragma unroll`.
7. **Read the listing, count bundles, and check operands** — a count cannot tell a working op from a
   dead one (the 22 = 22 LUT case).
8. **`shuffle.i8` does not do a cross-lane gather under the tested call structure** — the 16-element
   replication is refuted; whether it is ISA or lowering is open.
9. **There is no wave, no warp, and no occupancy.** The TPC is single-context: a 256-lane and a
   64-lane kernel with the same instruction count cost the same, and two independent TPC nodes
   serialise on every TPC. Nothing inside a TPC hides anything else's latency — which is why the
   intra-TPC relation is a `MAX` and not a sum.
10. **Count index-space points, not bytes.** `P = ∏_d ceil(size_d / a_d)` spread over `WE` TPCs at the
    per-point bundle cost; the access pattern's `a` moved a fixed 16 MB tensor **5.235×** with an
    unchanged binary.
11. **The per-launch term is a bundle law, and it is sublinear.** `a(µs) = 0.6706 + 8.8911 ns ×
    bundles` over the 65 of 71 arms whose fit reaches R² > 0.995; `a = 0.0531 × bundles^0.736`. The
    causal variable is the **emitted bundle count**, not the instruction count — 15 matched scheduler
    pairs with `WE` held fixed inside every pair, and the flagged arm carrying **more** slots in **13
    of the 15 pairs** (equal in the two no-change controls). **The mechanism is UNKNOWN; do not invent
    one.** Fit **`span_min`**, never `dur_min`.

---

**Artifacts this chapter restates** (all under `Archive/by-date/<date>/<task>/` unless noted):

| what | artifact |
|---|---|
| the 4-slot bundle, the listing identity, the 1-bundle/cycle model, the scheduler lever, the decisive pair | `Archive/by-date/2026-10-12/tpc-coissue/` (`REPORT.md`, `tools/vliw.py`, `tools/bundles.py`) |
| the emitted-slot rate, the NOP-inclusive count, the *copy* arm's `5.954 µs` floor, the TPC-clock query absence | `Archive/by-date/2026-10-12/tpc-issue-rate-ceiling/` (`tools/slots.py`) |
| the `MAX(t_ALU, t_mem)` pipe-overlap model (the `t_ALU` fit, `t_mem = 15.334 µs`) | `Archive/by-date/2026-10-09/fp4_arith/` (`README.md` {numref}`sec-bandwidth-and-the-size-each-figure-is-valid-at`), re-fit in `Archive/by-date/2026-10-12/arith_review/` (`FINDINGS.md` §3); coefficients restated in `Archive/by-date/2026-10-12/tpc-coissue/` (`REPORT.md` §5) |
| the nine-dtype sweep, widths, folding, ILP, pack/unpack, the operand-aware gate | `Archive/by-date/2026-10-12/vector-op-throughput/` (`tools/isa_gate.py`, `listings2/`) |
| the `shuffle.i8` refutation, the constant-index rule, the `switches` sweep, the W1 22-instruction case | `Archive/by-date/2026-10-12/lut-build/` (`REPORT.md` §5) and `Archive/by-date/2026-10-12/lut-verify/` |
| the `+6.08 µs` shuffle/`sel` price over the copy floor | `Archive/by-date/2026-10-12/vector-op-throughput/` (`REPORT.md` §Q4) |
| no wave / no warp / no occupancy, the index-space point law and the `a` lever, the `WE`-is-not-24 set, the `tpc_working_engines` / `tpc_tpc_cycles` dump census | `Archive/by-date/2026-10-13/tpc-wave/` (`REPORT.md` §1–§5, `tools/overlapcheck.py`, `tools/dumpfields.py`, `json/`) |
| the per-launch bundle law, the 15 matched scheduler pairs, the `dur_min` trap, the model-free re-derivation of the `1.26/1.80/4.12/16.4` residues | `Archive/by-date/2026-10-13/tpc-launch-cost-vs-codesize/` (`REPORT.md` §0–§3, `logs/extra.log` §A, `json/verdict_span.json`, `json/sweep_all.json`, `tools/archived_fit.py`) |
| the build path, the zero-edit route, the 14-kernel bit-exactness, the scheduler set, the `.text`-not-`.o` rule | `Archive/by-date/2026-10-13/vliw-buildpath/` (`REPORT.md`) — archived 2026-10-13, **text only**: the `.o`/`.so`/`.pt` build outputs are excluded as regenerable (12.0 MB with them, 3.8 MB without) |

---

(sec-the-two-artifacts-you-must-produce)=
## The two artifacts you must produce

A TPC kernel reaches the device as **two** artifacts, built in this order, and they fail differently. A
third — the PyTorch extension — is optional for the device and required for the op.

| # | artifact | what it contains | failure if wrong |
|---|---|---|---|
| **1** | **device ELF** `add1_fwd_f32_gaudi2.o` | the TPC machine code: one `main`, one `tpc_metadata`, one `tpc_compiler` section | compile error (loud), or a wrong access in the listing (silent — {numref}`sec-what-goes-wrong`) |
| **2** | **host glue library** `libadd1_kernels.so` | the ELF **embedded as a byte array**, plus `GetKernelGuids` / `InstantiateTpcKernel` / `GetShapeInference` | links clean, runs with a generic error ({numref}`sec-tpc-clang-and-the-objcopy-i-binary-embed`, {numref}`sec-gckernelpath-and-the-sharp-edge-in-the-recipe-cache`) |
| **3** | **torch extension** `hpu_custom_add1…so` | the `TORCH_LIBRARY(custom_op, …)` registration and the call into the Habana op registry | import or dispatch error, at the Python layer |

**The dependency is one-way and total**: artifact 2 cannot exist without 1 (it embeds its bytes), and
artifact 3 is useless without 2 (it names a GUID only 2 can supply). **Nothing in the chain is checked by the
next link** — `g++` links a glue library whose embedded symbol is missing ({numref}`sec-tpc-clang-and-the-objcopy-i-binary-embed`), and Synapse accepts a GUID
whose kernel never runs ({numref}`sec-gckernelpath-and-the-sharp-edge-in-the-recipe-cache`).

In the example: artifact 1 is `tpc_kernel_lib/kernels/gaudi2/add1_fwd_f32_gaudi2.c` → `tpc_kernel_lib/build/`;
artifact 2 is `tpc_kernel_lib/src/` (entry points + glue) → the same `build/`; artifact 3 is
`hpu_custom_add1.cpp` + `setup.py` → `build/lib.linux-x86_64-cpython-312/`; `custom_add1.py` is the Python
face.

The sizes on this container: device ELF **14,480 bytes** (`0x3890`) from a 22-character working directory,
glue library **28,832 bytes**, torch extension **10,959,536 bytes**. **MEASURED** — {numref}`sec-tpc-clang-and-the-objcopy-i-binary-embed`'s build paste.

> **Two of those three sizes are not reproducible: they move with the checkout path.** The device ELF embeds
> its own `-cc1` command line, which carries the absolute working directory twice —
> `-fcoverage-compilation-dir=<cwd>` and `-fdebug-compilation-dir=<cwd>` — and the file grows in 16-byte
> steps as the path gets longer. Measured over nine builds of the identical source:
>
> | length of the working directory | ≤23 | 24–31 | 32–39 | 40–47 | 48–55 | 56–63 |
> |---|---|---|---|---|---|---|
> | device ELF, bytes | **14,480** (`0x3890`) | **14,496** (`0x38a0`) | **14,512** (`0x38b0`) | **14,528** (`0x38c0`) | **14,544** (`0x38d0`) | **14,560** (`0x38e0`) |
>
> **MEASURED** *(nine builds at path lengths 20–61; `strings <elf>` shows both `compilation-dir` fields, each
> padded to an 8-byte boundary)*. So a byte count here is only meaningful with the path that produced it — and
> **the 14,544 bytes an earlier draft of this chapter carried is not a different kernel: it is this same
> kernel built from a 48-to-55-character working directory.** **INFERRED** *(the step table is measured; the
> attribution is arithmetic on it)*. The extension's byte count moves with the build path for the same reason.

> **The glue library is not a library in the usual sense.** It has **3 entry points** — `GetKernelGuids`,
> `InstantiateTpcKernel`, `GetShapeInference` — and those are the only functions Synapse calls.
> `nm -D --defined-only` returns **14** defined dynamic symbols in total: the 3 entry points, the class's
> `GetKernelName` and `GetGcDefinitions`, its three destructor variants, its typeinfo, typeinfo name and
> vtable, and the 3 `_binary_*` embed symbols. **MEASURED** *({numref}`sec-the-embed-and-the-symbol-name-trap`'s `nm` for the embed's three; the rest
> are C++ artifacts of the one class, not callable by Synapse)*. Synapse `dlopen`s it, asks for its GUID
> list, and calls `InstantiateTpcKernel` per node.
> **There is no symbol per kernel: one library holds many kernels**, and the example's entry points are a
> one-element dispatch table you extend by adding a class and a `strcmp` branch.

---

(sec-the-device-side-annotated-from-the-vendored-kernel)=
## The device side, annotated from the vendored kernel

The kernel is 83 lines. This section walks it against what `tpc-clang` emits, because the correspondence
between the two is the thing that has to be learned once.

(sec-the-signature-and-what-a-tensor-argument-becomes)=
### The signature, and what a `tensor` argument becomes

```c
void main(tensor input, tensor output)
```

`tensor` is not a pointer — it is an **opaque handle resolved by index**, and the listing shows it: loads
name tensor **`0x0`**, stores name tensor **`0x1`**, which is the argument order.

```
	{
		mov  b11111 %I3, %I2
		ld_tnsr  %V1, 0x0, %I2      # input  == argument 0
	}
	{
		add.f32  %V5, %V0, %V1
		st_tnsr  0x1, %I2, %V5      # output == argument 1
	}
```

**MEASURED** *(listing, lines 95–133 of the 238-line `-S` output; the command is {numref}`sec-tpc-clang-and-the-objcopy-i-binary-embed`'s with `-c` replaced
by `-S`)*.

(sec-the-index-space-int5-offset-and-size)=
### The index space: `int5`, offset and size

```c
const int5 indexSpaceStart = get_index_space_offset();
const int5 indexSpaceEnd   = get_index_space_size() + indexSpaceStart;
```

Those two calls read the core's slice of the 5-D index space out of the **index register file**, and the
listing shows both the read and the arithmetic:

```
	add.i32  b11111 %I3, %I1, %I0        # %I1 + %I0  -> size + offset  == the end
	mov_irf_dim  0x0 %S0, %I0            # %I0 = offset, dim 0
	mov_irf_dim  0x0 %S1, %I3
	shl.i32  %S0, %S0, 0x6               # offset * 64  == depthStep
	shl.i32  %S1, %S1, 0x6
	cmp_geq.i32  %SP1, %S0, %S1
	jmpr .LBB0_13, %SP1                  # an empty slice skips the whole kernel
```

**MEASURED** *(listing, lines 27–39)*. `%I0` is the slice's **offset** and `%I1` its **size**, in
index-space units. The `shl.i32 … 0x6` is ×64 — `VECTOR_SIZE` for `f32`, i.e. the source's
`indexSpaceStart[depth] * depthStep` (`add1_fwd_f32_gaudi2.c:24–26`) folded to a shift. **That 64 is the same
64 as {numref}`sec-one-register-256-bytes-one-native-lane-width-per-element-siz`'s lane count**: one index-space step on dim 0 is one whole 256-byte
register.

**`int5` is the five dims, and the kernel names them:** `depth = 0`, `width = 1`, `height = 2`,
`batch = 3`, `fifthDim = 4` (`:12–16`). The five loops are nested in that order and each carries
`#pragma loop_taken`, which tells the compiler the trip count is unknown but the loop matters — without it
`-O2` may treat a zero-trip loop as dead. **Why the point, not the byte, is the unit is
{numref}`sec-how-long-does-a-node-take-the-index-space-is-the-work-divisi`'s result**; what matters *here* is that the number of points is decided by the
**glue**, not by the kernel.

(sec-the-steps-what-one-index-space-unit-means-per-dimension)=
### The steps: what one index-space unit means per dimension

```c
const int depthStep = VECTOR_SIZE;   // 64 floats
const int widthStep = 4;             // 4 vectors, i.e. 256 floats
const int heightStep = 1;  const int batchStep = 1;  const int fifthDimStep = 1;
```

(`:24–46`.) The steps are the *kernel's half* of a contract whose other half is the glue's
`TensorAccessPattern` `a` field ({numref}`sec-the-access-pattern-is-the-other-half-of-the-contract`): `depthStep = 64` must match `mapping[0].a = 64`, `widthStep = 4`
must match `mapping[1].a = 4`. **They agree because the same two constants are written twice**, once in C on
the device side and once in C++ on the host side, with nothing checking that they match — the most likely
silent bug in a kernel of this shape.

For a `1024 × 1024` `f32` tensor the grid is `[ceil(1024/64), ceil(1024/4), 1, 1, 1] = [16, 256, 1, 1, 1]`,
i.e. **4,096 points** of 4 × 64 = 256 floats each. **INFERRED** from the two constants and the shape, and
consistent with {numref}`sec-the-guid-is-the-device-event-s-name-read-it-do-not-infer-it`'s trace: 24 TPCs at 4,096/24 = 170.7 points per TPC.

(sec-the-body-and-the-four-instruction-unrolled-group)=
### The body, and the four-instruction unrolled group

```c
const VECTOR one = v_mov_s((SCALAR)1.0);      // :50
#pragma unroll 4
for (int w = widthStart; w < widthEnd; w += 1) {
    ifmCoords[width] = w;
    x00 = v_ld_tnsr_i(ifmCoords, input);      // :73
    x00 = v_add_v_v(x00, one, 0);             // :75
    st_tnsr_i_v(ifmCoords, output, x00);      // :77
}
```

The scalar broadcast is one prologue instruction — `mov.f32 %V0, 0x3f800000`, the constant `1.0f` in a vector
register, inside a three-instruction bundle:

```
// %bb.2:                               // %for.body.lr.ph
{
	mov_irf_dim  0x1 %S5, %I0
	set_indx  %I2, b11111, 0x0
	mov.f32  %V0, 0x3f800000
}
```

The loop is unrolled by four, so the inner body is four load/add/store triples in a tight bundle group with a
`loop %S10, %S6, 4, <, .LBB0_9` back-edge. **MEASURED** *(listing, lines 42–46, 115, 123–156)*. The unroll
does **not** reduce the bundle count per element — the add is one vector instruction either way, and
{numref}`sec-structuring-independent-work-goes-inside-the-body` measures a bigger `unroll` as a **loss**. It gives the load/store slots
something to overlap ({numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`); it saves no vector ops.

**The whole kernel is 96 bundles**, by both methods: the default listing's brace groups, and the line count
of `-mllvm --tpc-asm-format=2`. **MEASURED.** *(The two do **not** agree on the per-slot count — 82 non-NOP
lines against 94 — so no slot count is quoted. {numref}`sec-intra-instruction-is-a-4-slot-vliw-bundle` says why the default listing's line count is the wrong
thing to count; {numref}`sec-how-to-verify-any-of-this-yourself` gives the instrument.)*

---

(sec-tpc-clang-and-the-objcopy-i-binary-embed)=
## `tpc-clang` and the `objcopy -I binary` embed

(sec-the-compiler)=
### The compiler

```
$ tpc-clang --version
TPC C/C++ compiler version 2.7.33
Target: tpc
Thread model: posix
InstalledDir: /usr/bin
```

**MEASURED.** The compile is one line and a **plain shell invocation** — there is no CMake, Make or ninja
step for the TPC stage on this stack, the same finding as {numref}`sec-the-win-on-the-shipped-kernel-and-where-the-flag-goes`:

```sh
tpc-clang -Wall -Werror -march=gaudi2 -O2 \
    -I/usr/lib/habanatools/include -Itpc_kernel_lib/kernels/include \
    tpc_kernel_lib/kernels/gaudi2/add1_fwd_f32_gaudi2.c \
    -c -o tpc_kernel_lib/build/add1_fwd_f32_gaudi2.o
```

(`build.sh:29–32`.) The compiler supports **a single translation unit**, hence `-c`.

> **The kernel does not compile from the toolchain alone.** `#include "kernel_config.h"`
> (`add1_fwd_f32_gaudi2.c:8`) resolves to a header that is **not** in `habanatools` — that package ships
> `tpc_kernel_lib_interface.h`, `gc_interface.h` and the test-core headers, and nothing else
> (`ls /usr/lib/habanatools/include/`, **MEASURED**). Upstream's README pointed the `-I` at a path inside one
> developer's checkout of `Habana_Custom_Kernel`. The example vendors the header at
> `tpc_kernel_lib/kernels/include/kernel_config.h`, licence header intact: 92 lines of `#define` per dtype —
> `VECTOR_SIZE 64`, `typedef float SCALAR`, `v_mov_s(a) → v_f32_mov_b(a)`.

(sec-the-embed-and-the-symbol-name-trap)=
### The embed, and the symbol-name trap

The TPC ELF is not *loaded*; it is **copied into the glue library as bytes** and handed to Synapse at
instantiation. `objcopy -I binary` turns any file into an object with three symbols derived from the **input
filename**:

```sh
cp tpc_kernel_lib/build/add1_fwd_f32_gaudi2.o tpc_kernel_lib/build/__add1_fwd_f32_gaudi2.o
cd tpc_kernel_lib/build
objcopy -I binary -O elf64-x86-64 -B i386:x86-64 \
    --rename-section .data=.rodata,alloc,load,readonly,data,contents \
    __add1_fwd_f32_gaudi2.o __add1_fwd_f32_gaudi2_kernel.o
```

and the symbols that come out:

```
$ nm __add1_fwd_f32_gaudi2_kernel.o
0000000000003890 R _binary___add1_fwd_f32_gaudi2_o_end
0000000000003890 A _binary___add1_fwd_f32_gaudi2_o_size
0000000000000000 R _binary___add1_fwd_f32_gaudi2_o_start
```

**MEASURED.** Read the name: `_binary_` + `__add1_fwd_f32_gaudi2_o` + `_start`, because the input file is
`__add1_fwd_f32_gaudi2.o` and every non-alphanumeric becomes `_`. **That double underscore in the copy is the
whole reason the copy exists**: the glue declares `_binary___add1_fwd_f32_gaudi2_o_start` — three underscores
— at `gaudi2_src/add1_fwd_f32_gaudi2.cpp:13–14`.

(`_binary_…_o_size` is the input file's length, so it is not an independent measurement of the ELF size —
it is the same number `stat` gives, and it moves with the checkout path for the reason in {numref}`sec-the-two-artifacts-you-must-produce`.)

> ⚠ **Embed the file under its own name and the link still succeeds.** Measured: `objcopy` on
> `add1_fwd_f32_gaudi2.o` mints `_binary_add1_fwd_f32_gaudi2_o_start` (**two** underscores), and
> `g++ -shared` links the glue against it with **exit 0** — a shared library may carry undefined symbols.
> The `.so`'s dynamic table then contains `U _binary___add1_fwd_f32_gaudi2_o_start`, and the failure appears
> only at run time, as {numref}`sec-what-a-missing-kernel-looks-like-one-error-for-every-cause`'s generic graph-compile error. **The linker will not catch this.** Check with
> `nm -D libadd1_kernels.so | grep _binary_`: all three should be `R`, none `U`.

`--rename-section .data=.rodata,…` is not required — the shorter form in upstream's README also links and
runs — but it puts the kernel image in a read-only section, which is what it is. **MEASURED** *(both forms
link; `objdump -h` shows `.rodata … READONLY` with it and `.data … DATA` without)*.

(sec-the-link-and-the-whole-build)=
### The link, and the whole build

```sh
g++ -shared -fPIC -O2 -I/usr/lib/habanatools/include -Itpc_kernel_lib/src/gaudi2_src \
    -std=c++17 -Wall -Wl,--allow-multiple-definition \
    tpc_kernel_lib/src/entry_points.cpp \
    tpc_kernel_lib/src/gaudi2_src/add1_fwd_f32_gaudi2.cpp \
    tpc_kernel_lib/build/__add1_fwd_f32_gaudi2_kernel.o \
    -o tpc_kernel_lib/build/libadd1_kernels.so
```

`--allow-multiple-definition` is there because the embedded object and the two compilation units each pull
in the same inline definitions from `gc_interface.h`. The `missing .note.GNU-stack` warning is a property of
`objcopy`'s output.

**The real `build.sh` output, verbatim** (two `[…]` elisions, both long `-I`/`-L` lists; nothing else cut):

```
== 1/4  device ELF: tpc-clang -> tpc_kernel_lib/build/add1_fwd_f32_gaudi2.o
== 2/4  embed the ELF as a binary object
== 3/4  host glue: tpc_kernel_lib/build/libadd1_kernels.so
/usr/bin/ld: warning: tpc_kernel_lib/build/__add1_fwd_f32_gaudi2_kernel.o: missing .note.GNU-stack section implies executable stack
/usr/bin/ld: NOTE: This behaviour is deprecated and will be removed in a future version of the linker
== 4/4  PyTorch extension: setup.py build
running build
running build_ext
building 'hpu_custom_add1' extension
creating build/temp.linux-x86_64-cpython-312
[1/1] c++ -MMD -MF build/temp.linux-x86_64-cpython-312/hpu_custom_add1.o.d -fno-strict-overflow -Wsign-compare -DNDEBUG -g -O2 -Wall -fPIC -I/usr/local/lib/python3.12/dist-packages/torch/include […] -I/usr/include/python3.12 -c -c hpu_custom_add1.cpp -o build/temp.linux-x86_64-cpython-312/hpu_custom_add1.o -std=c++17 -DTORCH_API_INCLUDE_EXTENSION_H -DTORCH_EXTENSION_NAME=hpu_custom_add1
/usr/local/lib/python3.12/dist-packages/torch/include/c10/core/AutogradState.h:89:33: warning: default member initializers for bit-fields only available with '-std=c++20' or '-std=gnu++20' [-Wc++20-extensions]
/usr/local/lib/python3.12/dist-packages/torch/include/c10/core/AutogradState.h:90:45: warning: default member initializers for bit-fields only available with '-std=c++20' or '-std=gnu++20' [-Wc++20-extensions]
creating build/lib.linux-x86_64-cpython-312
x86_64-linux-gnu-g++ -fno-strict-overflow -Wsign-compare -DNDEBUG -g -O2 -Wall -shared -Wl,-O1 -Wl,-Bsymbolic-functions build/temp.linux-x86_64-cpython-312/hpu_custom_add1.o […] -lhabana_pytorch2_plugin -lc10 -ltorch -ltorch_cpu -ltorch_python -o build/lib.linux-x86_64-cpython-312/hpu_custom_add1.cpython-312-x86_64-linux-gnu.so

built:
-rwxr-xr-x 1 nat nat   28832 tpc_kernel_lib/build/libadd1_kernels.so
-rwxr-xr-x 1 nat nat 10959536 build/lib.linux-x86_64-cpython-312/hpu_custom_add1.cpython-312-x86_64-linux-gnu.so
```

**MEASURED**, from a clean tree — `./build.sh` in a checkout with no `build/` directories, exit 0. The two
`AutogradState.h` warnings are torch's own headers under `-std=c++17` and appear in every extension build on
this stack. (The extension's byte count moves with the build path too — see {numref}`sec-the-two-artifacts-you-must-produce`.)

**Two things to notice.** The compile line's `-I` list is **torch's**, not the example's — `setup.py` names
only `-std=c++17` and three include directories, and `cpp_extension` adds the rest. And the extension links
**`-lhabana_pytorch2_plugin`**, the *eager* plugin, chosen at `setup.py:23–26`: that is what makes
`habana::custom_op::registerUserCustomOp` resolvable at load time. Link the *lazy* plugin instead and the op
compiles and fails to load — and on this stack lazy mode is gone anyway (`PT_HPU_LAZY_MODE=0` is required,
and the lazy-only APIs warn that they do nothing).

---

(sec-the-host-side-entry-points-the-guid-and-how-synapse-resolves)=
## The host side: entry points, the GUID, and how Synapse resolves a node

(sec-three-functions-one-dispatch-table)=
### Three functions, one dispatch table

`entry_points.cpp` exports exactly the three symbols Synapse looks for, in `extern "C"`:

| function | called when | what the example does |
|---|---|---|
| `GetKernelGuids(deviceId, &count, guids)` | the library is registered | rejects any device but Gaudi 2 (`:22`), reports `count = 1`, writes `"add1_fwd_f32_gaudi2"` |
| `InstantiateTpcKernel(params, instance)` | **per node**, at graph compile | `strcmp(params->guid.name, …)` → `GetGcDefinitions(...)`, else `GLUE_NODE_NOT_FOUND` (`:48–51`) |
| `GetShapeInference(...)` | if the graph needs it | returns `GLUE_SUCCESS`, does nothing (`:54–60`) |

**The GUID string appears twice with no single source of truth**: in `GetKernelName`
(`gaudi2_src/add1_fwd_f32_gaudi2.cpp:19`) and as the second argument to `registerUserCustomOp`
(`hpu_custom_add1.cpp:36`). If they disagree the op registers, the library loads, and every launch fails
with {numref}`sec-what-a-missing-kernel-looks-like-one-error-for-every-cause`'s generic error.

(sec-what-getgcdefinitions-decides)=
### What `GetGcDefinitions` decides

It is the only substantive host function, and it does three things in order:

1. **Validate the node.** Input/output counts (`:30–39`), matching shapes across four dims (`:42–45`),
   `DATA_F32` only (`:51–57`). Each mismatch *rewrites the field it objected to* and returns
   `GLUE_INCOMPATIBLE_*` — a rejected node comes back corrected and is retried, not dropped.
2. **Declare the index space** (`:68–73`): `indexSpaceGeometry[0] = ceil(n0/64)`,
   `[1] = ceil(n1/4)`, `[2] = n2`, `[3] = n3`, `[4] = 1`, with `indexSpaceRank = 5`.
3. **Copy the ELF in** (`:117–126`), returning `GLUE_INSUFFICIENT_ELF_BUFFER` if Synapse's buffer is too
   small — and writing `elfSize` *before* the comparison, so the caller learns the size it needed.

(sec-the-access-pattern-is-the-other-half-of-the-contract)=
### The access pattern is the other half of the contract

```cpp
out_defs->inputTensorAccessPattern[0].mapping[0].a = elementsInVec;   // 64
out_defs->inputTensorAccessPattern[0].mapping[1].a = c_unrollCount;   // 4
```

(`:76–92` for the input, `:94–111` for the output, identical.) `a` is *elements per index-space unit* —
exactly the step the device kernel multiplies by ({numref}`sec-the-steps-what-one-index-space-unit-means-per-dimension`). **`a` is also a first-class performance knob**:
{numref}`sec-how-long-does-a-node-take-the-index-space-is-the-work-divisi` measures **5.235×** on a fixed 16 MB tensor from `a[1]` alone with the binary
unchanged, which is why it must be quoted with any throughput number and why the device and host constants
have to move together. **Nothing in the build complains if they disagree**; {numref}`sec-testing-bit-exact-and-a-gate-that-can-fail`'s gate is what catches it.

(sec-the-guid-is-the-device-event-s-name-read-it-do-not-infer-it)=
### The GUID is the device event's name — read it, do not infer it

`check_guid_in_trace.py` runs the op five times inside `torch.profiler` and greps the exported trace:

```
trace events: 524   events named 'add1_fwd_f32_gaudi2': 120
  event name      add1_fwd_f32_gaudi2
  category        kernel
  EventName       1/add1_fwd_f32_gaudi2/0
  HW event name   TPC_SPU_START_TO_SPU_HALT
  dataType        float32
  Device          accel5
  TPCs (distinct tids) 24  over 5 launches = 120 events
  distinct recipeId per launch: 5
  span per launch (us): [3.605, 3.993, 3.833, 3.615, 3.95]
  mean span: 3.799 us
  traffic: 8.39 MB over 3.799 us = 2.21 TB/s
```

**MEASURED** (`examples/09-tpc-kernel/check_guid_in_trace.py`, 1024 × 1024 `f32`). Five things are
load-bearing:

* **The event's `name` is the GUID** — the identity chain's first link. If it does not appear, the kernel did
  not run, whatever the Python call returned.
* **`EventName` is `1/add1_fwd_f32_gaudi2/0`**: the `1/…/0` wrapper is Synapse's, so filter on a substring.
* **`HW event name` is `TPC_SPU_START_TO_SPU_HALT`**, the only true start→halt span on this hardware
  ({numref}`sec-markers-and-what-a-duration-actually-means`, {numref}`sec-measurement-discipline-ten-rules-each-with-the-instance-that`): the duration is a device span, not a host guess.
* **24 distinct `tid`s per launch** — that is `tpc_working_engines`, and {numref}`sec-how-many-tpcs-does-a-node-get-we-is-derived-not-chosen` says
  to read it rather than assume 24 (the observed set is `{4, 16, 22, 24}`). Here 24, at 4,096 points, i.e.
  170.7 points per TPC.
* **Five launches, five distinct `recipeId`s.** With no recipe cache configured — the default here — each
  eager launch mints a new recipe. **Whether that is five recompiles or five identities over one recipe is
  UNKNOWN**: a `recipeId` count is not a compile count, and {numref}`sec-recipe-boundaries-are-placement-not-op-identity` records a `recipeHandle`
  count that varied 1–13 across runs with a stable per-step recipe count.

**A cross-check that lands where the manual says it should.** 1,048,576 `f32` in and out is 8.39 MB; over
3.799 µs that is **2.21 TB/s**, against {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s streaming floor of
**2.26–2.43 TB/s**. So this kernel is **memory-bound at ~92 % of the floor**, and its cost is not the
96-bundle body at all. **MEASURED** *(span and element count; the bandwidth is arithmetic on them and the
comparison to {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s floor is **INFERRED**)*. The example is therefore a poor vehicle for a *kernel-side*
optimisation story, and a good one for a *shipping* story.

---

(sec-gckernelpath-and-the-sharp-edge-in-the-recipe-cache)=
## `GC_KERNEL_PATH` — and the sharp edge in the recipe cache

(sec-the-list-and-which-entries-are-load-bearing)=
### The list, and which entries are load-bearing

`GC_KERNEL_PATH` is a **colon-separated list of `.so` files** that Synapse searches for kernel libraries.
Three measured configurations, all with `PT_HPU_LAZY_MODE=0`, plus a control that has no custom op in it at
all:

| `GC_KERNEL_PATH` | eager op | `torch.compile` op | `torch.compile` **plain** `x*2.0`, no custom op |
|---|---|---|---|
| `libadd1_kernels.so:/usr/lib/habanalabs/libtpc_kernels.so` | **works** | **works** | **works** |
| `/usr/lib/habanalabs/libtpc_kernels.so` (ours absent) | fails — {numref}`sec-what-a-missing-kernel-looks-like-one-error-for-every-cause` | fails | **works** |
| `libadd1_kernels.so` (stock absent) | **works** | **fails** | **fails** |

**MEASURED.** The third row is the trap, and **it is not about the op.** The stock library is not needed to
*run* a custom kernel — the eager column works with our library alone — but it is needed for **any
`torch.compile` region at all**, including one that contains no custom op and whose process never imports our
library. The last column is the control that proves it: a script that only does
`torch.compile(lambda t: t * 2.0, fullgraph=True, backend="hpu_backend")` and never mentions `custom_add1`
dies with

```
RuntimeError: [Rank:0] FATAL ERROR :: MODULE:PT_EAGER HabanaLaunchOpPT Run returned exception....
Graph compile failed. Recipe: .graph_dumps/graph_0000_fused_0_syn_1000000_1000000_1, synStatus=synStatus 26 [Generic failure].
Last synapse error: file: recipe_manager.cpp:304 function: compileGraph, scope: SYN_RECIPE,
failed condition: (ret == false), message: Can not compile graph. ...
```

when `GC_KERNEL_PATH` names only our library, and compiles bit-exact when it names only the stock one.
**MEASURED** *(three configurations × three programs; the failing arm reproduces on every run)*. The layer
is **Synapse**: the failure is `scope: SYN_RECIPE` in `recipe_manager.cpp:304`, below the bridge and above
the hardware, and it is the recipe compiler that wants the stock library — not our kernel, and not the
graph. **So the recipe compiler needs `libtpc_kernels.so` to compile anything on this stack, and it does not
say so** — which also means **{numref}`sec-what-a-missing-kernel-looks-like-one-error-for-every-cause`'s generic `synStatus 26` is the ordinary signature of a `torch.compile`
failure here, not a custom-kernel signature.** Ship the two-entry list. *(This container ships
`GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so` by default, which cost me a wrong conclusion once:
**a measurement on this path must state the variable's value, not just that it was "set".**)*

(sec-what-a-missing-kernel-looks-like-one-error-for-every-cause)=
### What a missing kernel looks like: one error for every cause

With our library absent, the demo dies at `torch.hpu.synchronize()`:

```
RuntimeError: Graph compile failed. Recipe: .graph_dumps/0, synStatus=synStatus 26 [Generic failure].
Last synapse error: file: syn_singleton_graph.cpp:735 function: compileGraph, scope: SYN_API,
failed condition: (graph == nullptr), message: Current graph is nullptr, graph name: .graph_dumps/0
```

**MEASURED.** Nothing in it names a kernel, a GUID or a path — and it is **not specific to a missing
library**: the *identical* text is produced by the embed-symbol mismatch of {numref}`sec-the-embed-and-the-symbol-name-trap`, by a GUID string that
disagrees between `GetKernelName` and `registerUserCustomOp`, and by any glue function returning `GLUE_*`.
The error says **the node could not be instantiated** and nothing about why. Diagnosis order: (1) `nm -D` the
glue library for `U _binary_*`; (2) print both GUID strings and compare; (3) only then suspect the kernel.

(sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library)=
### The sharp edge: the disk cache's key is blind to your library

The bridge's **disk** recipe cache names every entry `<hashCode>_<libs_env_hash>_syn<version>.recipe`. The
name looks like it keys on the *contents* of the kernel libraries plus the driver version. It does not: **the
middle field is a constant.** From `gaudi-pytorch-bridge` at tag `v1.24.2`:

```cpp
// backend/kernel/hpu_recipe_cache.cpp:293
cache_id_suffix_ = absl::StrCat("_", CacheVersion::libs_env_hash(), "_syn", versionStr.data());  // :305
recipe_cache_.store(hashCode + cache_id_suffix_, val.rl_->recipe_, ss);                          // :317
auto recipe = recipe_cache_.lookup(std::to_string(spec.hashCode()) + cache_id_suffix_, ss);        // :354
```

and `libs_env_hash()` (`pytorch_helpers/habana_helpers/habana_serialization/cache_version.cpp:174`):

```cpp
hash = at::hash_combine(hash, hash64_file_content(path_to_syn_helpers));    // :178  the bridge .so
hash = at::hash_combine(hash, hash64_file_content(get_synapse_lib_path())); // :179  libSynapse.so
if (IS_ENV_FLAG_DEFINED_NEW(GC_KERNEL_PATH)) {                              // :181
  std::string gc_kernel_path = GET_ENV_FLAG_NEW(GC_KERNEL_PATH);
  auto foundComma = gc_kernel_path.find(':');                               // :184
  if (foundComma != std::string::npos) {
    do { hash = at::hash_combine(hash, hash64_file_content(<path before ':'>));   // :193
         gc_kernel_path = <strip past the ':'>;
         foundComma = gc_kernel_path.find(',');                             // :198  <-- ','
    } while (foundComma != std::string::npos);
  }
  hash = at::hash_combine(hash, hash64_file_content(gc_kernel_path));        // :203
}
```

**source read** *(v1.24.2; the plugin here is the same stack; two statements are abridged to
`<angle brackets>` where the source builds a substring)*.

#### The hash is dead code, in two independent ways

`hash64_file_content` (`cache_version.cpp:100–139`) declares `size_t hashRes{0}` at `:107`, then declares a
**second, shadowing** `size_t hashRes{0}` at `:123` inside the `mmap` branch. The loop at `:126` fills the
inner variable; `:138` returns the outer one. **So the function returns 0 for every file, whatever its
contents.** The environment half is dead too: `hashed_env_vars` (`:143–168`) holds needles padded to a
column — `"ENABLE_RAGGED_SOFTMAX_OPT             "`, `"DISABLE_TENSORS_PINNING               "` — and they are
matched with `env_var.find(v)` (`:170`) against a string of the form `NAME=VALUE`. A padded needle can never
be a substring of an unpadded `NAME=VALUE`. **source read.**

That makes the middle field a constant, and it is reproducible from the source in three lines of arithmetic:
`hash_combine(hash_combine(hash_combine(0, 0), 0), 0)` — three files, each hashing to 0 — is
`0xa16fb581eee`, which is exactly the `a16fb581eee` on every recipe filename this manual has ever seen,
including the one from a **different container state** in [`experiments/`](experiments/README.md) rung 1
(`4169968267915495333_a16fb581eee_syn1.24.2.79e284b.recipe`). **INFERRED** *(from `:178–203` plus
`c10::hash_combine`'s definition; the arithmetic matches the observed field exactly)*.

#### Measured: the key does not see a kernel edit, or an environment change

With the disk cache enabled and a single-path `GC_KERNEL_PATH`, the same graph gives:

| what changed between runs | recipe filename |
|---|---|
| baseline | `1058408721741903309_a16fb581eee_syn1.24.2.79e284b.recipe` |
| **one byte appended to the 585,861,120-byte kernel library** | `1058408721741903309_a16fb581eee_syn1.24.2.79e284b.recipe` |
| **`DISABLE_TENSORS_PINNING=true`** (a name on `hashed_env_vars`) | `1058408721741903309_a16fb581eee_syn1.24.2.79e284b.recipe` |
| a **different graph** (`x*2.0+1.0` instead of `x*2.0`) | `14517805940679984190_a16fb581eee_syn1.24.2.79e284b.recipe` |

**MEASURED** *(four runs, each into a fresh cache directory; a copy of `libtpc_kernels.so` was used as the
single path so its bytes could be changed). Only the leading `hashCode` moves, and it moves for the graph,
not for the library.*

#### What follows, and it is the opposite of what the field name suggests

1. **⚠ The cache cannot see a kernel edit. Editing a TPC kernel, rebuilding, and re-running serves the
   *stale recipe*.** There is no miss to protect you. The recipe is keyed on the graph's shape and dtype
   spec, not on the machine code that implements it, so a fixed kernel runs the old binary until you clear
   the directory. **INFERRED** *(store and lookup use the same key expression — `hpu_recipe_cache.cpp:317`
   and `:354` — so an identical filename is a hit; the filename identity itself is measured above)*.
   **Why the last step is inferred rather than measured:** a graph that actually *contains* this kernel
   needs both libraries on `GC_KERNEL_PATH`, and an **enabled** disk cache rejects a colon list (consequence
   4 below, abort at device init). The end-to-end experiment is therefore blocked by the very defect that
   makes the hazard dangerous, not skipped for convenience. The cache *hit* itself has been measured with a
   single-path list (`delete_on_init=false`: runs 2 and 3 leave the recipe's mtime untouched).
   **Guidance: maintain your own key — one cache directory per *(build, configuration)* pair, or set the
   second field (`delete_on_init`) to `true` and pay the recompile.** The environment blindness compounds
   it: a cache directory shared between two configurations silently mixes recipes built under different
   compiler flags, and nothing in the filename records which.
2. **It is the disk cache's key, not the in-memory LRU's.** `RecipeArgumentSpec::hash_code`
   (`backend/kernel/hpu_habana_cache.h:201`, member of the struct at `:69`) is what the in-process LRU
   compares, and `libs_env_hash` is **not in it** — it enters only through `cache_id_suffix_`. Changing
   `GC_KERNEL_PATH` evicts nothing in a running process; it makes the *next* process miss. Since the suffix
   is constant anyway, it does not even do that.
3. **The `:`/`,` split bug is real but inert.** `:184` finds the first `:`, then `:198` looks for a
   **comma**, which is not the list separator — the comment at `:186` says *"comma separated"*. For three or
   more entries the remainder is passed to `hash64_file_content` as one path string, which fails to open and
   returns 0. That would key only the first entry's contents — except that every entry's contents hash to 0
   already, so the bug changes nothing. **source read**, and moot for the same reason as {numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library`'s first
   consequence.
4. **⚠ An *enabled* disk recipe cache and a colon-separated `GC_KERNEL_PATH` are mutually exclusive.**

   ```
   RuntimeError: [Rank:0] FATAL ERROR :: MODULE:PT_SYNHELPER Flag GC_KERNEL_PATH:
   Path is not a regular file: <our lib>:/usr/lib/habanalabs/libtpc_kernels.so
   terminate called without an active exception
   ```

   **MEASURED**, exit **134**. The condition is narrower than "the variable is set", and the distinction
   matters: `PT_HPU_RECIPE_CACHE_CONFIG` has a **default of `,false,1024,false`** (`scripts/env_flags.yaml:97`),
   whose first field — the cache directory — is empty, and an empty path *disables* the disk cache. Measured
   across six settings of the variable, with the same colon list:

   | `PT_HPU_RECIPE_CACHE_CONFIG` | result |
   |---|---|
   | unset | **works** |
   | `,false,1024,false` (the default; empty path, cache disabled) | **works** |
   | `<dir>,false,1024` | **abort, exit 134** |
   | `<dir>,true,1024` | **abort, exit 134** |
   | `<dir>,false,1024,false` | **abort, exit 134** |
   | `<dir>` | **abort, exit 134** |

   **MEASURED.** So `delete_on_init` makes no difference; **enabling the cache is what rejects the list.**

   The mechanism is a chain worth following, because it explains why the two features collide at all
   (**bridge** layer, all four links):

   * enabling the cache constructs `DiskCache`, whose constructor calls `CacheVersion::libs_env_hash()`
     (`hpu_recipe_cache.cpp:305`);
   * `libs_env_hash()` reads `GC_KERNEL_PATH` through `GET_ENV_FLAG_NEW` (`cache_version.cpp:181–183`) —
     **the only reader of that flag in the bridge**;
   * a first read of a flag runs its declared constraint (`env_flags_impl.h:453`), and
     `scripts/env_flags.yaml:43–47` declares `GC_KERNEL_PATH` as `type: filepath, value: is_file`;
   * `check_file_path` (`backend/synapse_helpers/env_flags_impl.cpp:350`) calls
     `std::filesystem::is_regular_file` on the **whole colon-joined string** (`:394–396`), which is false,
     and `validate_constraint_with_type` raises `PT_SYNHELPER_FATAL("Flag ", …)` (`:664`) — an abort, hence
     134.

   With the cache disabled nothing reads the flag through that accessor, so nothing validates it, and the
   list works. **The constraint contradicts the flag's own documented semantics** — `GC_KERNEL_PATH` *is* a
   colon list — so this reads as a bridge defect, not a Synapse limit. **INFERRED** *(the chain is
   `source read` at each link and the `only reader` step is a grep of the whole bridge tree; the six-config
   matrix above is the measurement)*. Consequence: **a custom TPC kernel can have the two-entry search path,
   or the disk recipe cache, but not both** — and since {numref}`sec-exposing-it-to-pytorch` needs `torch.compile`, the recipe cache is what
   goes.

#### The disk cache does populate

An earlier draft of this section reported that the cache never populated here, and that even a trivial
`x * 2.0` region failed to compile (`syn_singleton_graph.cpp:735`, `synStatus 26`) before any cache file was
written. **That conclusion was wrong, and the cause was {numref}`sec-the-list-and-which-entries-are-load-bearing`'s missing stock library**, not the cache.
With a **single-path** `GC_KERNEL_PATH` naming `libtpc_kernels.so`, an enabled cache, and the same trivial
region, the compile succeeds and a recipe is written:

```
$ find <cache-dir> -name '*.recipe'
1058408721741903309_a16fb581eee_syn1.24.2.79e284b.recipe
```

**MEASURED**, reproducibly, from a fresh cache directory each time. With our library as the single path and
no stock library, the *same* region fails with `synStatus 26 … recipe_manager.cpp:304 … Can not compile
graph` and writes nothing — which is {numref}`sec-the-list-and-which-entries-are-load-bearing`'s third row, not a cache problem. **So the cache works; the
colon list is what it cannot coexist with.**

---

(sec-exposing-it-to-pytorch)=
## Exposing it to PyTorch

(sec-the-c-op-four-parts-none-optional)=
### The C++ op: four parts, none optional

`hpu_custom_add1.cpp` is 73 lines and is the whole PyTorch face.

**1. An output-metadata callback** — the registry must know the output's dtype and shape before the kernel
runs (`:11–16`): `{c10::ScalarType::Float, inputs[0].toTensor().sizes().vec()}`.

**2. A parameters callback** (`:21–31`). The kernel has no scalar parameters and the descriptor still
requires a stub — hence the empty struct and `HPU_PARAMS_STUB`. A kernel with real parameters fills them
here; the returned size is what Synapse copies to the device.

**3. The registration**, at static-initialisation time (`:34–38`, `:73`):

```cpp
habana::custom_op::registerUserCustomOp(
    "custom_op::custom_add1", "add1_fwd_f32_gaudi2", output_meta, fill_params);
static const auto& KernelReg = register_custom_add1();
```

The first string is the **op name in a namespace**; the second is the **kernel GUID** — many op names may
point at one kernel, and the registry is what connects them.

**4. Two `TORCH_LIBRARY` blocks plus a Meta kernel** (`:55–70`):

```cpp
TORCH_LIBRARY(custom_op, m)            { m.def("custom_add1(Tensor self) -> Tensor"); }
TORCH_LIBRARY_IMPL(custom_op, HPU, m)  { m.impl("custom_add1", custom_add1); }
TORCH_LIBRARY_IMPL(custom_op, Meta, m) { m.impl("custom_add1", custom_add1_meta); }
```

> **The namespace is `custom_op`, and that is not cosmetic.** {numref}`sec-recipe-boundaries-are-placement-not-op-identity` measures that a node in
> the **`custom_op` namespace short-circuits the shared-layer validator** and is placed `hpu_cluster`
> **regardless** of what the validator would say — which is what makes it co-schedulable with MME and DMA in
> one submission. A new namespace (the `kchain` mistake) buys isolation and pays for it with the overlap.
> **That is {numref}`sec-the-performance-fact-that-matters-most-and-it-is-not-in-this`'s subject; it is why the `TORCH_LIBRARY` line matters more than the kernel body.**

The Meta implementation (`:64–66`) returns `input_a.new_empty(...)` so a tracing pass can run the op with no
device present: **measured, without it the op cannot be traced**.

(sec-loading-and-the-nn-module-wrapper)=
### Loading, and the `nn.Module` wrapper

`custom_add1.py` finds the built extension by glob and loads it (`custom_add1.py:12–16`):
`torch.ops.load_library(<path>)`,
where the path is `build/lib.linux-x86_64-*/hpu_custom_add1.cpython-*-x86_64-linux-gnu.so`. Two
consequences: **nothing is installed** — `setup.py build` is enough and `install --user` (upstream's route)
is not needed; and **the import has a side effect**, so `import custom_add1` is what makes
`torch.ops.custom_op.custom_add1` exist. Import it before anything that references the op. The `nn.Module`
wrapper (`:19–27`) is three lines that call the op.

(sec-under-torch-compile-measured-and-the-trap-in-the-measurement)=
### Under `torch.compile` — measured, and the trap in the measurement

```
  eager              op                  OK equal=True
  compile fullgraph  op                  OK equal=True
  compile fullgraph  control x*2.0       OK equal=True
```

**MEASURED** (`check_torch_compile.py`, each arm in its own process, 64-element `f32`, `fullgraph=True`,
`backend="hpu_backend"`). The op **composes**: it traces, the Meta kernel supplies the fake tensor, and the
compiled region runs bit-exactly.

> ⚠ **The same three arms, with `GC_KERNEL_PATH` set to our library alone, read `OK / FAIL / FAIL`** — and
> that is not an op defect. The cause is {numref}`sec-the-list-and-which-entries-are-load-bearing`'s missing stock library, and the control arm is what proves
> it: it contains no custom op at all, and it fails too. I first wrote this triple down the wrong way round
> (`FAIL / FAIL / OK`) before checking the control's environment. Three lessons, and the third is the one that
> cost the most: **a control must run in the same environment as the arm it controls**; **the first `FAIL`
> you see is a hypothesis**; and **once a compiled graph has failed in a process, a later compiled graph in
> the same process fails too**, so an in-process control reports the wrong thing. Hence the
> subprocess-per-arm structure. Run the arms against all three `GC_KERNEL_PATH` settings in {numref}`sec-the-list-and-which-entries-are-load-bearing`'s table
> before believing any of them: with our library alone the eager arm still passes, which is exactly what
> makes "the op is broken" a tempting and wrong reading.

---

(sec-the-performance-fact-that-matters-most-and-it-is-not-in-this)=
## The performance fact that matters most — and it is not in this chapter

A hand-written kernel's *shipping* win is not its instruction count. It is whether it lands in the same
Synapse submission as the engines around it — **placement**, which is decided by **namespace**:

* {numref}`sec-customness-is-not-the-discriminator-and-this-trap-is-worth-a` — "customness" is not the discriminator. Two custom ops with the same registration
  API differ only in submission count (1.00 vs 2.00 `Launch`/step), and `CROSS` goes 0.2217 → 0.0000.
* {numref}`sec-recipe-boundaries-are-placement-not-op-identity` — the mechanism: `shared_layer.py:273` returns
  `True, "Graph support for user's CustomOp"` for any node whose `target.namespace == "custom_op"`, **before**
  the shared-layer validator is consulted. So `custom_op::*` is placed `hpu_cluster` regardless, joins the
  clusterable run, and lands in the same recipe as the GEMM. {numref}`sec-recipe-boundaries-are-placement-not-op-identity`'s engineering recipe (register in the
  **existing** library, keep the body edge-free, duration-match, then **verify placement with a
  `PRE_PARTITIONER` pass that prints `node.meta["placement"]`**) is the procedure.

**None of that is re-derived here, and nothing in this chapter verifies it.** What this chapter adds is that
the example's `TORCH_LIBRARY(custom_op, m)` line is where the namespace is chosen — not the kernel body.

> **Placement is not overlap.** Whether a clustered node *overlaps* is {numref}`sec-the-four-condition-overlap-law`'s four-condition
> law, and a TPC node with no second context cannot hide anything inside itself
> ({numref}`sec-there-is-no-fourth-level-no-wave-no-warp-no-occupancy`). **Do not infer either from the namespace**; read the trace.

---

(sec-testing-bit-exact-and-a-gate-that-can-fail)=
## Testing: bit-exact, and a gate that can fail

(sec-the-demo-and-the-gate)=
### The demo and the gate

`./run.sh` is the demo, then the gate. The demo's verdict line, and the gate:

```
All 64 elements equal 6.0?  True
== gate: python3 gate_add1.py
  bit-exact  shape=(64,)        equal=True
  bit-exact  shape=(100,)       equal=True
  bit-exact  shape=(256,)       equal=True
  bit-exact  shape=(1024, 1024) equal=True
  dtype gate float16                    refused=True  (Input input_a expected to be Float tensor)
  PASS (0 failing arm(s))
```

**MEASURED** (`./run.sh`, exit 0; the demo's tensor prints are elided). Three deliberate choices in the gate:

* **The input is 5.0, not 0.0 or 1.0.** A kernel that adds 0, adds 1 twice, or writes the input through
  cannot pass by coincidence at 5.0 → 6.0 as it could at 0.0 → 1.0.
* **`torch.equal`, not `allclose`.** `+1.0f` is exact for every float below 2²³, so there is no tolerance to
  grant.
* **A dtype the op does not implement must be *refused*, not reinterpreted**: a silent reinterpretation of
  `float16` bits as `float32` would pass every shape check and be wrong by construction. The `TORCH_CHECK` at
  `hpu_custom_add1.cpp:42` is the thing under test.

`test_add1_op.py` is upstream's pytest test and is kept as upstream wrote it. **`pytest` is not installed in
this container** and `pip` cannot run here (`PermissionError: [Errno 13] Permission denied: '/root'`), hence
the framework-free gate. **MEASURED** *(both facts)*.

(sec-a-gate-that-cannot-fail-is-decoration)=
### A gate that cannot fail is decoration

{numref}`sec-a-green-gate-is-evidence-about-its-case-matrix-not-about-the`'s rule: a gate is strengthened by **a case the bug would fail**, not by more
assertions on the same inputs, and the cheap way to find one is to write the negative control first. So: same
tree, one constant changed — `v_mov_s((SCALAR)1.0)` → `(SCALAR)2.0` at `add1_fwd_f32_gaudi2.c:50`, rebuild:

```
  bit-exact  shape=(64,)        equal=False
  bit-exact  shape=(100,)       equal=False
  bit-exact  shape=(256,)       equal=False
  bit-exact  shape=(1024, 1024) equal=False
  dtype gate float16                    refused=True  (Input input_a expected to be Float tensor)
  FAIL (4 failing arm(s))
```

exit **1**. **MEASURED.** The dtype arm still passes, because a wrong constant has nothing to do with dtype
validation. A gate with only that arm would be decoration; this one separates the two failure classes. It still cannot tell you the kernel ran **once** (use {numref}`sec-the-guid-is-the-device-event-s-name-read-it-do-not-infer-it`'s trace) or that no partial block
wrote past the tensor's end ({numref}`sec-what-this-chapter-leaves-unknown-4` item 3).

---

(sec-what-goes-wrong)=
## What goes wrong

Every row is something this chapter hit or read. **Almost nothing fails loudly at the layer that caused it.**

| # | cause | what you see | basis |
|---|---|---|---|
| 1 | kernel library not on `GC_KERNEL_PATH` | `Graph compile failed … synStatus 26 [Generic failure] … Current graph is nullptr` | MEASURED |
| 2 | embed symbol name mismatch ({numref}`sec-the-embed-and-the-symbol-name-trap`) — **links clean** | the *same* text as row 1 | MEASURED |
| 3 | GUID string differs between `GetKernelName` and `registerUserCustomOp` | the *same* text again | **INFERRED** from rows 1–2 (one error for every `GLUE_*` failure); not separately built |
| 4 | colon list + an **enabled** disk recipe cache ({numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library`) | `FATAL ERROR … Flag GC_KERNEL_PATH: Path is not a regular file: <whole string>`, then abort, exit 134 | MEASURED |
| 5 | stock library absent, `torch.compile` in use — **even with no custom op in the graph** ({numref}`sec-the-list-and-which-entries-are-load-bearing`) | `MODULE:PT_EAGER HabanaLaunchOpPT Run returned exception … recipe_manager.cpp:304 … Can not compile graph` — blames the graph | MEASURED |
| 6 | `#include "kernel_config.h"` with no `-I` | `fatal error: 'kernel_config.h' file not found` — the one loud failure | MEASURED |
| 7 | `import pytest` without pytest | `ModuleNotFoundError: No module named 'pytest'` at import, not at test time | MEASURED |
| 8 | `prof.export_chrome_trace(path)` | `TypeError: … takes 2 positional arguments but 3 were given` — a monkey-patch out of step with torch 2.13; use `prof.profiler.export_chrome_trace(path)` | MEASURED |
| 9 | a wrong access that compiles cleanly | nothing — see below | {numref}`sec-the-routes-that-do-not-work-and-one-nobody-has-tried`, {numref}`sec-how-to-verify-any-of-this-yourself` |

**Row 9 is the one that matters, and it is why the listing is the ground truth.** Two instances already in
this manual:

* **{numref}`sec-the-routes-that-do-not-work-and-one-nobody-has-tried` — the 32-bit pointer.** `tpc-clang -march=gaudi2` has no 64-bit integer type and
  reports `__SIZEOF_POINTER__ 4`. Writing `*(volatile uint*)0x1000fffffd100000 = x` compiles to
  `ld_l %S0, -0x2f00000` / `st_l` — **local** memory, not global — because the high half of the address is
  discarded and the low half is a signed 32-bit offset into an 80 KiB local space. The round trip holds, at
  the wrong address, and the failure is an asynchronous engine fault later.
* **{numref}`sec-how-to-verify-any-of-this-yourself` — an instruction count cannot tell a live op from a dead one.** The broken
  and corrected LUT kernels have byte-identical instruction histograms (22 instructions per iteration, same
  mnemonics) and differ only in the `lookup_1c` **operand form**; the broken one's table load had been
  dead-code-eliminated, so it never read its input.

So the check, before you believe anything, is one `grep` on the `-S` listing —
`grep -E 'ld_tnsr|st_tnsr|ld_g|st_g|ld_l|st_l'`: every input as an `ld_tnsr …, 0x<id>` with the **right id**
(0 for the first argument), every store as `st_tnsr 0x<id>`, and **no** `ld_l`/`st_l` outside the prologue's
MMIO pair. `ld_g`/`st_g` is a global access through a tensor descriptor; `ld_l`/`st_l` is local.

---

## What to carry forward

1. **Two artifacts, built in order, and neither checks the other.** The device ELF is compiled by
   `tpc-clang`; the host glue library embeds its **bytes** with `objcopy -I binary` and exports
   `GetKernelGuids` / `InstantiateTpcKernel` / `GetShapeInference`. The torch extension is a third artifact
   and only names a GUID.
2. **The embed's symbol name comes from the input filename**, so the copy to `__<name>.o` is what makes
   `_binary___<name>_o_start` match the glue's `extern`. Get it wrong and **the link succeeds**; the failure
   is a runtime graph-compile error.
3. **`GC_KERNEL_PATH` is a colon list and both entries are load-bearing** — ours for the GUID, the stock
   library for **any** `torch.compile` region at all, including one that contains no custom op. A missing
   entry produces the same uninformative error as a wrong symbol, a wrong GUID string, or a bad glue return.
   An **enabled** disk recipe cache and a colon list are **mutually exclusive** (exit 134), so if you need
   `torch.compile`, the recipe cache is what goes. And do **not** expect the cache to protect you from a
   stale kernel: its key is a constant per Synapse version, so a rebuilt kernel is served the **old** recipe
   ({numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library`). Key your own directory per build, or set `delete_on_init`.
4. **Register in the existing `custom_op` namespace**, and know that the namespace is a *placement* decision
   made by `shared_layer.py`'s short-circuit ({numref}`sec-recipe-boundaries-are-placement-not-op-identity`) — not by anything in your kernel.
   Verify placement; never infer it from the name.
5. **The GUID is the device event's name.** `EventName` is `1/<guid>/0`, `HW event name` is
   `TPC_SPU_START_TO_SPU_HALT`, and the `tid` count is `tpc_working_engines` — read it, do not assume 24.
6. **Gate bit-exactly, on a value that is not 0 or 1, and prove the gate fails.** A `+2.0` kernel turns four
   arms red and leaves the dtype arm green, which is what a gate with more than one arm buys you.
7. **The error message is the least informative part of the system.** Four distinct causes in {numref}`sec-what-goes-wrong` share one
   text; the diagnosis order is `nm -D` the glue, compare both GUID strings, then read the listing.
8. **The listing is the ground truth, and it is cheap**: `-S` for the code, `--tpc-asm-format=2` to count
   bundles, `grep ld_tnsr|st_tnsr` to prove the inputs are read and the outputs written, and `ld_g`/`st_g`
   versus `ld_l`/`st_l` to prove a global access is global.
