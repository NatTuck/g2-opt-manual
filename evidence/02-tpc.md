# Evidence — TPC

This is the evidence file for {doc}`02-tpc`. It carries the measurements, provenance tables,
source reads, experiment narratives, and the UNKNOWN / dead-end registers that the main chapter
cites. Every number in the main chapter has a pointer here.

---

(ev-vliw-slots)=
## The 4-slot VLIW bundle, measured

**`source read`** *(`/opt/habanalabs/bin/tpc-clang`, TPC C/C++ compiler **2.7.33**, clang 14.0.5: its
asm-format help, its slot vocabulary, its verifier strings, and the listings its own flags produce.)*

Exact on four kernels: `vecop_i8_copy` 94 = 94, `vecop_i8_wide7` 169 = 169, `vecop_i8_sel_K8`
225 = 225, `vecop_i8_decbody` 394 = 394. **MEASURED.** *(This identity is also a trap. An earlier fit
in this project regressed device time on the default listing's line count and concluded "the device
charges every emitted instruction, NOPs included". The regression was right; the mechanism it named
was wrong — it was regressing on the **bundle** count all along. NOPs inside an occupied bundle are
free. To count bundles exactly, use `--tpc-asm-format=2` ({numref}`sec-how-to-verify-any-of-this-yourself`).)*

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

The fp4 `dec()` body is **61.5 vector ops**, so its floor is **61.5 bundles** — not 4× less. Co-issue
can hide *load/store/scalar* work behind vector work; it **cannot** multiply vector throughput.
**INFERRED** (the floor is arithmetic; the 0.556 ns is {numref}`sec-the-device-retires-one-bundle-per-cycle`).

---

(ev-intra-tpc-max)=
## The intra-TPC `MAX` relation, measured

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

| arm (three of the six) | bundles/iter | real instr/iter | `dur med` | traffic | rate |
|---|---:|---:|---:|---:|---:|
| `sel_K1v` | 4.25 | 6.75 | 44.24 µs | 100.66 MB | **2.275 TB/s** |
| `sel_K8v` | 11.75 | 13.75 | 44.48 µs | 100.66 MB | 2.263 TB/s |
| `copyv` (2 tensors) | 2.75 | 4.75 | 27.60 µs | 67.11 MB | **2.431 TB/s** |

Six arms spanning **6.75–13.75 real instructions** all land at **44.2–44.5 µs** — dead flat — because
the memory system became the binding resource at **2.26–2.43 TB/s**. Arms **above** that floor
(`sel_K16v` 1.66 TB/s, `decbodyv` 0.52 TB/s) are **issue-bound**. **MEASURED.**

---

(ev-no-fourth-level)=
## No wave, no warp, no occupancy, measured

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

*Artifact: `Archive/by-date/2026-10-13/tpc-wave/` — `REPORT.md` §1 and §3, `tools/overlapcheck.py`,
`json/dt_cmp.json`, `json/two_node.json`.*

---

(ev-lane-id)=
## The lane id, the load cache hint, and the compiler's own limits

**source read** — the compiler's own output, and a compile run in this container:

- `tpc-clang -march=gaudi2 -dM -E -x c /dev/null` defines:
  ```
  #define MAX_SLM 16384
  #define MAX_VLM 81920
  #define V_LANE_ID_16 read_lane_id_2b_b()
  #define V_LANE_ID_32 read_lane_id_4b_b()
  #define V_LANE_ID_8 read_lane_id_1b_b()
  ```
- A kernel using `read_lane_id_4b_b()` and `v_u8_ld_tnsr_b(..., SW_L0CS)` compiles and the `-S`
  listing contains `READ %V0, V_LANE_ID_32` and `ld_tnsr l0cs %V1, 0x0, %I2` — **verified in this
  container** by `examples/02-tpc/run_lane_probe.sh` (CPU-only: compiles `lane_probe.c` and greps
  the listing).
- `SW_L0CS` / `SW_L0CD` are `0x1 << 5` and `SW_EV_HINT` is `0x1 << 6` (the compiler's preprocessor
  output).
- **MEASURED on device (2026-12-24, Synapse 1.24.2 — `habanalabs-graph 1.24.2-481`, driver
  `1.24.2-52a555d` — module 6):** `examples/02-tpc/lane_id_kernel.c`
  stores `read_lane_id_4b_b()` lane by lane into a 64-element i32 tensor, and
  `examples/02-tpc/lane_device.cpp` launches it **directly through SCAL** (no graph compiler, no
  glue library, no GUID) via `run_lane_device.sh`. The output reads back **`out[i] == i` for all 64
  lanes** — the lane id is 0..63 in a 64-lane f32/i32 vector register, verified on hardware, not
  only inferred from the listing. (The same launch also confirms the anchor requirement and the
  direct-SCAL TPC path — see {doc}`/evidence/04-scal` {numref}`Evidence %s <ev-scal-anchor>`.)

**How pervasive the two features are** — counts re-derived at `NatTuck/GaudiRun` @ `29d84a0`
(`rg` over `tpc/kernels/`, 181 kernel `.c` files):

| feature | files | occurrences |
|---|---|---|
| `read_lane_id_4b_b` | 83 | — |
| `read_lane_id_2b_b` | 3 | — |
| `SW_L0CS` | — | **1312** |
| `__local__` declarations | 72 | — |

**The earlier "no lane id" claim was about the spelling.** `v_lane_id_8/16/32` is rejected;
`read_lane_id_{1,2,4}b_b()` is the working intrinsic.

**The local-memory limit the compiler itself defines** is `MAX_SLM 16384` (16 KiB scalar) and
`MAX_VLM 81920` (80 KiB vector). The "small VLM" 16 KiB regime is the `small_vlm` descriptor bit,
not a separate macro — see {doc}`/evidence/04-scal` {numref}`Evidence %s <ev-scal-descriptor>`.

(ev-cache-hint)=
### The load cache hint — the evidence

**source read** — the compiler's preprocessor output and the `-S` listing:

- `SW_L0CS = 0x1 << 5` and `SW_L0CD = 0x1 << 5` (the same bit for load vs store), `SW_EV_HINT =
  0x1 << 6`.
- `v_u8_ld_tnsr_b(c, t, SW_L0CS)` emits `ld_tnsr l0cs %V1, 0x0, %I2` — **verified in this
  container** by `examples/02-tpc/run_lane_probe.sh`.
- 1312 occurrences of `SW_L0CS` across the 181 kernels of `NatTuck/GaudiRun` @ `29d84a0`.

**Not measured:** what the hint buys on a streaming load (same kernel with and without it) —
{numref}`Evidence %s <ev-scal-unknown>` (in {doc}`/evidence/04-scal`) item 9.

---

(ev-bundle-per-cycle)=
## One bundle per cycle, measured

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

---

(ev-scheduler-bundles)=
## The scheduler lever's bundle table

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

---

(ev-vliw-td-win)=
## The `vliw-td` win, measured

| kernel | bundle ratio | instruction ratio | time ratio @4096 | time ratio @16384 |
|---|---:|---:|---:|---:|
| `decbody` (fp4 `dec()` verbatim) | 1.190 | 0.930 | **1.192** | **1.191** |

The faster build executes **7.5 % MORE instructions** and is **19.2 % faster**. The time ratio matches
the **bundle** ratio to **0.2 %**, and is **opposite in sign** to the instruction ratio. **Time is
charged per bundle.** **MEASURED.**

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

`src/vllm/` and the vendored `vllm-gaudi` sources **do not call `tpc-clang`** at all — they consume
`GC_KERNEL_PATH` — so these `build.sh` files are the only place a TPC flag can be injected.
**MEASURED.**

---

(ev-vliw-safety)=
## Bit-exactness and the `.text` rule, measured

**Bit-exactness, widened.** The flag was validated across **14 distinct kernel source revisions**,
each built twice from byte-identical sources and compared **on device**. They appear in **22
arm-comparisons** — a body is counted once per family it is exercised in, so the list below does not
sum to 14: the production fp4 kernel + the E3a stub (2), `fp4_dequant_arith` (5 arms),
`fp4_dequant_lut` (3), `fp4_dequant_clamp` (3), `lutprobe` (4), `kchain` (5) = **22**. The domain is
the **exhaustive per-cell sweep** — all 256 input bytes × 64 values of
`k ∈ [−16, 47]` — plus four real shapes at the production distribution: **0 mismatches**. And the flag
**changes every one of their objects** (12 of the 14 get fewer bundles; the two unchanged ones are
trivial copies with nothing to pack), so the pass is **not vacuous**. **MEASURED.**

That is how "the shipping default is `source`" is properly proved, and it explains a fact that
otherwise looks alarming: the frozen `libfp4_dequant_kernels.so` is **not md5-reproducible** from any
source revision, while its **`.text` is byte-identical** to a fresh build of the current tree.
**MEASURED.**

**Trap 2 — the flag's reach is bounded.** `src/custom_ops/*/lib*_kernels.so` is a *wrapper*: it
`dlopen`s `/usr/lib/habanalabs/libtpc_kernels.so` and forwards everything that is not ours. The flag
reaches **only the kernels we compile**; every **stock** TPC kernel is prebuilt by the vendor and is
**untouched**. The model-level win is bounded by our custom ops' share of TPC time. **MEASURED /
structural.**

---

(ev-scheduler-set)=
## Which schedulers pack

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

---

(ev-fp4-headroom)=
## The fp4 arithmetic floor and the headroom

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

---

(ev-we-rule)=
## `WE` is derived, not chosen — the measurements

The model in {numref}`sec-the-device-retires-one-bundle-per-cycle` is **per TPC**, so its last term is the split: how many TPCs the node runs on —
`WE`, the `tpc_working_engines` field. **It is computed exactly, and it is predictable on the host
with no device. MEASURED: 1,579 device-measured `WE` values, 0 wrong** — and, independently, the
field equals the trace's own `tid` count in **14 of 14** dumped shapes. **Observed values over ~55
swept shapes are 4, 16, 22 and 24: "24 TPCs per launch" is shape-dependent, not a machine constant.**
Read `tpc_working_engines` out of the dump ({numref}`sec-the-instrument-dumppostgraphs`) before believing a kernel uses
all 24.

**Two controls, and they are the evidence** — both scored over the **1,556 rows of the six custom
sweeps** (the 23 stock observations are scored separately and are not in that denominator). Take the
GC's dim order away — use the torch order — and the model is wrong on **938 of 1,556** rows. Replace
the single permutation with the *full* permutation search and it is wrong on **167 of 1,556** — and
those 167 are *exactly* the rows where the two modes disagree, with the device agreeing with
single-permutation on **167/167** of them.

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

---

(ev-index-space)=
## The index-space point law, measured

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

*Artifact: `Archive/by-date/2026-10-13/tpc-wave/` — `REPORT.md` §2 and §5, `json/psweep_dep.json`,
`json/roi_sweep.json`, `json/confirm.json`, `json/drive.json`.*

---

(ev-launch-bundle-law)=
## The per-launch bundle law, measured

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

(ev-register-widths)=
## Register widths and per-element cost, measured

**MEASURED.** There are **no** 128- or 64-lane variants of the 8-bit ops and no 32-lane variants of the
16-bit ops — `v_i8_*` is always a 256-lane type. **The register is also the machine's SIMD width, and
there is no narrower lockstep unit below it**: a 256-lane `i8` op and a 64-lane `f32` op with the same
instruction count cost the same, because each consumes one whole register ({numref}`sec-there-is-no-fourth-level-no-wave-no-warp-no-occupancy`).

Nine element types were timed on an identical skeleton (2 loads + 1 store per iteration, one 256-byte
vector on the contiguous dim, `#pragma unroll 4`), the **same shape in bytes**, the same process, the
same warm-up. **At every instruction count K the nine types are indistinguishable — worst spread
0.094 µs (0.79 %) at K=1, and ≤0.26 % for K ≥ 4.** **MEASURED.**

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

---

(ev-fp8-alu)=
## fp8 arithmetic: what is native and what is not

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

---

(ev-source-form)=
## Source form and the folding hazard, measured

* **`v_<dt>_<op>_b(a, b)` and the plain C operator emit byte-identical listings.** Use either.
* **A lane-wise scalar loop does not compile at all** — element access on a vector type is a hard error
  (`error: access to elements of type 'char256' … is not allowed`). **There is no source-level
  scalarisation case on this machine:** the classic "did it scalarise?" failure mode cannot occur,
  because the code will not build. The realistic hazards are the **opposite** — the compiler silently
  **reducing** the op count (folding) and silently **raising** the cost (an op that is not one
  instruction). **MEASURED.**

**MEASURED.** *The same source folds differently per dtype — `max` chains are fold-proof for bf16/i8
but not for f32; `and` chains fold for every dtype. This is why a listing must be read.*

---

(ev-body-structuring)=
## ILP inside the body, measured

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

---

(ev-pack-unpack)=
## Pack / unpack, measured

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

(ev-shuffle-i8)=
## `shuffle.i8`, measured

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

---

(ev-verify-instrument)=
## The listing instrument and what it cannot reach

plus the corrected kernel's tensor-2 base-address MMIO pair (`ld_l mmio %S2, 0xa0` / `0xa4`;
`st_l mmio 0xcd8, %S2` / `0xcdc`). The broken kernel's table load was **dead-code-eliminated**, so it
never read its input — and no instruction count could show that. **MEASURED.**

An operand-aware gate therefore checks **five** things, not one: **(a)** per-mnemonic emission counts
(catches both folding *down* and over-emission *up*), **(b)** required operand forms, **(c)**
forbidden forms, **(d)** **input reachability** — every declared input tensor must be read, either
as an `ld_tnsr …, 0x<id>` source or by fetching its base address, and **(e)** loads/stores per
iteration against the declared count (one load per element is the scalarisation signature). **(d) is
the check that fails the dead kernel.** **MEASURED.**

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

(ev-artifact-sizes)=
## The artifacts' sizes, and the glue library's symbol list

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

(ev-device-listing)=
## The device-side listing, line by line

**MEASURED** *(listing, lines 95–133 of the 238-line `-S` output; the command is {numref}`sec-tpc-clang-and-the-objcopy-i-binary-embed`'s with `-c` replaced
by `-S`)*.

**MEASURED** *(listing, lines 27–39)*. `%I0` is the slice's **offset** and `%I1` its **size**, in
index-space units. The `shl.i32 … 0x6` is ×64 — `VECTOR_SIZE` for `f32`, i.e. the source's
`indexSpaceStart[depth] * depthStep` (`add1_fwd_f32_gaudi2.c:24–26`) folded to a shift. **That 64 is the same
64 as {numref}`sec-one-register-256-bytes-one-native-lane-width-per-element-siz`'s lane count**: one index-space step on dim 0 is one whole 256-byte
register.

For a `1024 × 1024` `f32` tensor the grid is `[ceil(1024/64), ceil(1024/4), 1, 1, 1] = [16, 256, 1, 1, 1]`,
i.e. **4,096 points** of 4 × 64 = 256 floats each. **INFERRED** from the two constants and the shape, and
consistent with {numref}`sec-the-guid-is-the-device-event-s-name-read-it-do-not-infer-it`'s trace: 24 TPCs at 4,096/24 = 170.7 points per TPC.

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

(ev-compiler)=
## The compiler and the vendored header

**MEASURED.** The compile is one line and a **plain shell invocation** — there is no CMake, Make or ninja
step for the TPC stage on this stack, the same finding as {numref}`sec-the-win-on-the-shipped-kernel-and-where-the-flag-goes`:

> **The kernel does not compile from the toolchain alone.** `#include "kernel_config.h"`
> (`add1_fwd_f32_gaudi2.c:8`) resolves to a header that is **not** in `habanatools` — that package ships
> `tpc_kernel_lib_interface.h`, `gc_interface.h` and the test-core headers, and nothing else
> (`ls /usr/lib/habanatools/include/`, **MEASURED**). Upstream's README pointed the `-I` at a path inside one
> developer's checkout of `Habana_Custom_Kernel`. The example vendors the header at
> `tpc_kernel_lib/kernels/include/kernel_config.h`, licence header intact: 92 lines of `#define` per dtype —
> `VECTOR_SIZE 64`, `typedef float SCALAR`, `v_mov_s(a) → v_f32_mov_b(a)`.

---

(ev-embed)=
## The embed's symbols and sections

**MEASURED.** Read the name: `_binary_` + `__add1_fwd_f32_gaudi2_o` + `_start`, because the input file is
`__add1_fwd_f32_gaudi2.o` and every non-alphanumeric becomes `_`. **That double underscore in the copy is the
whole reason the copy exists**: the glue declares `_binary___add1_fwd_f32_gaudi2_o_start` — three underscores
— at `gaudi2_src/add1_fwd_f32_gaudi2.cpp:13–14`.

`--rename-section .data=.rodata,…` is not required — the shorter form in upstream's README also links and
runs — but it puts the kernel image in a read-only section, which is what it is. **MEASURED** *(both forms
link; `objdump -h` shows `.rodata … READONLY` with it and `.data … DATA` without)*.

---

(ev-build)=
## The build, verbatim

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

---

(ev-guid-trace)=
## The GUID in the trace, measured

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

**MEASURED** (`examples/02-tpc/check_guid_in_trace.py`, 1024 × 1024 `f32`). Five things are
load-bearing:

**A cross-check that lands where the manual says it should.** 1,048,576 `f32` in and out is 8.39 MB; over
3.799 µs that is **2.21 TB/s**, against {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s streaming floor of
**2.26–2.43 TB/s**. So this kernel is **memory-bound at ~92 % of the floor**, and its cost is not the
96-bundle body at all. **MEASURED** *(span and element count; the bandwidth is arithmetic on them and the
comparison to {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s floor is **INFERRED**)*. The example is therefore a poor vehicle for a *kernel-side*
optimisation story, and a good one for a *shipping* story.

---

(ev-kernel-path)=
## `GC_KERNEL_PATH` configurations, measured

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

when `GC_KERNEL_PATH` names only our library, and compiles bit-exact when it names only the stock one.
**MEASURED** *(three configurations × three programs; the failing arm reproduces on every run)*. The layer
is **Synapse**: the failure is `scope: SYN_RECIPE` in `recipe_manager.cpp:304`, below the bridge and above
the hardware, and it is the recipe compiler that wants the stock library — not our kernel, and not the
graph. **So the recipe compiler needs `libtpc_kernels.so` to compile anything on this stack, and it does not
say so** — which also means **{numref}`sec-what-a-missing-kernel-looks-like-one-error-for-every-cause`'s generic `synStatus 26` is the ordinary signature of a `torch.compile`
failure here, not a custom-kernel signature.** Ship the two-entry list. *(This container ships
`GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so` by default, which cost me a wrong conclusion once:
**a measurement on this path must state the variable's value, not just that it was "set".**)*

**MEASURED.** Nothing in it names a kernel, a GUID or a path — and it is **not specific to a missing
library**: the *identical* text is produced by the embed-symbol mismatch of {numref}`sec-the-embed-and-the-symbol-name-trap`, by a GUID string that
disagrees between `GetKernelName` and `registerUserCustomOp`, and by any glue function returning `GLUE_*`.
The error says **the node could not be instantiated** and nothing about why. Diagnosis order: (1) `nm -D` the
glue library for `U _binary_*`; (2) print both GUID strings and compare; (3) only then suspect the kernel.

---

(ev-recipe-cache-key)=
## The disk recipe cache's key, read and measured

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

### The hash is dead code, in two independent ways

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
including the one from a **different container state** in [`experiments/`](../experiments/README.md) rung 1
(`4169968267915495333_a16fb581eee_syn1.24.2.79e284b.recipe`). **INFERRED** *(from `:178–203` plus
`c10::hash_combine`'s definition; the arithmetic matches the observed field exactly)*.

### Measured: the key does not see a kernel edit, or an environment change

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

(ev-torch-compile)=
## Under `torch.compile`, measured

```
  eager              op                  OK equal=True
  compile fullgraph  op                  OK equal=True
  compile fullgraph  control x*2.0       OK equal=True
```

**MEASURED** (`check_torch_compile.py`, each arm in its own process, 64-element `f32`, `fullgraph=True`,
`backend="hpu_backend"`). The op **composes**: it traces, the Meta kernel supplies the fake tensor, and the
compiled region runs bit-exactly.

---

(ev-gate)=
## The gate and its negative control, measured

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

*(The three deliberate choices the gate makes are stated in the main chapter.)*

`test_add1_op.py` is upstream's pytest test and is kept as upstream wrote it. **`pytest` is not installed in
this container** and `pip` cannot run here (`PermissionError: [Errno 13] Permission denied: '/root'`), hence
the framework-free gate. **MEASURED** *(both facts)*.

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
wrote past the tensor's end ({numref}`Evidence %s <sec-what-this-chapter-leaves-unknown-4>` item 3).

---

(ev-artifacts-restated)=
## The artifacts this chapter restates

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

(ev-what-goes-wrong)=
## What goes wrong — the register with its basis column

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
| 10 | same-tensor `st_tnsr` before/with `ld_tnsr` in the same BB (Pitfall #24A) | silent wrong result | source read — `tools/check_direct_kernels.sh` (GaudiRun @ `29d84a0`) |
| 11 | uninitialised `%SP*` predicate on a store (Pitfall #24B) | silent wrong result — nested if-diamond miscompile | source read — same gate |
| 12 | same-tensor intra-kernel `st_tnsr` → `ld_g` (Pitfall #23.1) | stale cache | source read — same gate |
| 13 | 256B row/stream not respected for scalar stores (Pitfall #25) | lost writes across TPCs | source read — same gate |
| 14 | scalar `st_g` in a multi-TPC kernel | lost writes — non-coherent 256B scalar-L1 false sharing; only 1-TPC kernels allowed | source read — same gate |
| 15 | VLM spill regression vs baseline | silent perf loss | source read — `tools/tpc_vlm_spill_baseline.txt` |
| 16 | MME operand base address not 128B-aligned (Pitfall #12) | guard rejects (`validate_mme_addr_128b`) | source read — `include/g2m/direct_mme.hpp:55-66` |

(ev-direct-pitfalls)=
### The direct-path pitfalls — source reads

**source read** — `NatTuck/GaudiRun` @ `29d84a0`, `tools/check_direct_kernels.sh`: the gate's own
comments name the checks: Pitfall #24A (same-tensor `st_tnsr` before/with `ld_tnsr` in the same
BB), #24B (uninitialised `%SP*` predicate on a store — nested if-diamond miscompile), #23.1
(same-tensor intra-kernel `st_tnsr` → `ld_g` stale-cache hazard), #25 (256B row/stream for scalar
stores), scalar `st_g` forbidden in multi-TPC kernels ("Gaudi2 non-coherent 256B scalar-L1 false
sharing; only strictly 1-TPC kernels allowed"), and the VLM spill baseline
(`tools/tpc_vlm_spill_baseline.txt`). The disjoint-row contract is a comment in
`tpc/kernels/dsv41_kv_row_copy_gaudi2.c:34` (vector loads do not forward from prior vector
stores on overlapping physical rows).

**Not measured here:** a kernel that exhibits each of these and observes the wrong result is the
survey's proposed experiment ({doc}`/evidence/04-scal` {numref}`Evidence %s <ev-scal-unknown>`),
**NOT RUN**.

---

(sec-what-this-chapter-leaves-unknown-2)=
## What this chapter leaves UNKNOWN

Stated rather than omitted, per the manual's convention. Each entry says what would settle it.

| # | UNKNOWN | status | what would settle it |
|---|---|---|---|
| 1 | **Whether 4 slots is architectural or a compiler maximum** | every one of 8,483 censused bundles has ≤4 real instructions and the compiler names exactly four slots — so 4 is *at least* the compiler's maximum; whether the silicon has a fifth resource (e.g. a second scalar pipe) is unchecked | a TPC disassembly, or a vendor statement |
| 2 | **Why `{vliw-td, fast, linearize}` pack and the others do not** | open — `fast` ≡ `linearize` byte-for-byte is unexplained by their descriptions | compiler instrumentation (`-print-after`, a debug build) |
| 3 | **The TPC clock in Hz** | **unobservable** on this build — no counter of any name. Every figure above is in ns; any cycle figure is **INFERRED**. A cross-check that inverts a measured duration at the assumed rate gives **0.577–0.603 ns/bundle** against {numref}`sec-the-device-retires-one-bundle-per-cycle`'s 0.5556 — but **inverting a duration by an assumed rate cannot validate the rate**, so this is **INDETERMINATE** and neither corroborates nor contradicts {numref}`sec-the-device-retires-one-bundle-per-cycle`. **The clock stays UNKNOWN** | a newer/privileged `hl-smi`, or a firmware route |
| 4 | **Whether `vliw-td` is safe for the whole model** | **NOT RUN** — bit-exact on 14 kernel bodies over the exhaustive domain plus four real shapes, but **no model run** | a model run with output comparison |
| 5 | **`shuffle.i8`: ISA or lowering?** — and does it return the `income` **operand** or a literal zero? | **UNRESOLVED** — the bare-kernel control was **INCONCLUSIVE**, and the probe passed `income = BCAST(0)`, so it cannot separate "returns `income`" from "writes zero" | a probe with a purpose-built 1-D access pattern; **and a probe with a non-zero `income`** (one compile, one launch, read the disabled lanes back); the `_vb` predicate form is **not run** |
| 6 | **Whether `--pre-RA-sched=vliw-td` survives a compiler/Synapse bump** | **UNKNOWN** — it is an LLVM hidden option with no vendor statement. The failure mode is loud (an unknown `-mllvm` option fails the build), so a stale build cannot pass unnoticed | a vendor statement, or the next compiler release |
| 7 | **The exact fixed per-launch term** | it is **not a constant**: {numref}`sec-the-per-launch-term-is-a-bundle-law-and-it-is-sublinear` measures it as a **sublinear function of the emitted bundle count** — `a = 0.6706 + 8.8911 ns × bundles` over 65 arms, R² 0.9766; `a = 0.0531 × bundles^0.736`. The **1.26–16.4 µs** range this row used to carry, "at one point per TPC", was a **bundle-model complement, not a measurement** ({numref}`sec-how-many-tpcs-does-a-node-get-we-is-derived-not-chosen`). The cross-arm fit and the per-kernel size fits still disagree on the marginal slot rate (0.580 vs 0.544 ns) at the ~6 % level. **What stays open is the *mechanism*** — item 12 | a fit that identifies the second-order term (outer-loop / first-touch), a clock that can be pinned, or a disassembly that names the per-TPC overhead |
| 8 | **Whether the bundle win generalises in wall time to the other kernel families** | **NOT MEASURED** — bundle ratios exist for 12 more kernels (up to 1.84×); only the fp4 kernel was timed | time the `lutptr` / `lut` arms |
| 9 | **The TPC ELF encoding** | no `tpc-objdump`/`llvm-objdump` in the image. `.text` bytes per bundle are 21.3–23.1 across seven kernels (~22), consistent with a fixed-width bundle word plus a variable-length immediate extension — but that is **INFERRED** from byte counts | a disassembler |
| 10 | **Whether the *silicon* can host two TPC contexts** | **INFERRED: no — but only the scheduler was tested directly.** What is MEASURED is that the runtime never co-schedules two independent TPC nodes, both wanting all 24 TPCs (34,702 kernel events, 0 overlapping intervals on any `tid`); whether the hardware could interleave two SPU contexts if a runtime asked it to is not observable from Python, and we found no way to force a second task onto a TPC. **NARROWED at the descriptor level:** the direct-SCAL path's emitter (`src/direct_mme_emit.cpp:888-891`, `NatTuck/GaudiRun` @ `29d84a0`) says idle TPCs in a partitioned stage skip `tpc_cmd` and `eng_barrier` "so concurrent kernels on disjoint TPC partitions run in full hardware parallelism without draining each other" — a **source read**, and the scheduler's behaviour is a property of the GC's dispatch, not necessarily the silicon. **NOT MEASURED** on our hardware | a Synapse C++ recipe with two TPC nodes whose `tpc_working_engines` overlap — the archived multi-node recipe harness (`Archive/by-date/2026-10-11/synapse_cpp/`) is the starting point. If it still serialises, "single-context" is a statement about the hardware; if it overlaps, about the GC's scheduler. Or a direct plan with two `add_tpc_grid` calls (`tpc_start=0,tpcs=12` and `tpc_start=12,tpcs=12`) measuring union vs sum ({doc}`/evidence/04-scal` {numref}`Evidence %s <ev-scal-unknown>` item 3) |
| 11 | **The split pattern — is a TPC's index-space slice contiguous or strided?** | **UNKNOWN** — not observable from the trace, which gives per-TPC durations and not addresses | a kernel that writes its slice's first index-space offset into a per-TPC output element, then reads the 24 values back |
| 12 | **Why the per-launch term scales with the emitted bundle count at all** | **UNKNOWN** — {numref}`sec-the-per-launch-term-is-a-bundle-law-and-it-is-sublinear` measures the *relationship* (sublinear, exponent 0.736) and the *causal variable* (bundles, by 15 matched scheduler pairs with `WE` fixed), but **not** the mechanism. I-fetch, I-cache, loop setup, prologue cost and a per-bundle decode cost are all consistent with the data; none is tested | a counter or a disassembly that separates fetch from issue, or an arm that moves the bundle count at constant `.text` bytes |

---

(sec-what-this-chapter-leaves-unknown-4)=
## What this chapter leaves UNKNOWN — the TPC kernel workflow

**Three questions an earlier draft carried are now answered and have left this register:** the recipe-cache
key **cannot** change when a kernel library is rebuilt or a hashed environment variable changes — it is a
constant per Synapse version ({numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library`, **MEASURED** and **source read**); the disk cache **does** populate on
this stack ({numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library`, **MEASURED**); and the `:`/`,` split in `libs_env_hash` is inert because every content
hash it feeds in is 0 ({numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library`).

| # | UNKNOWN | status | what would settle it |
|---|---|---|---|
| 1 | **Whether an enabled disk recipe cache can be combined with a colon-separated `GC_KERNEL_PATH`** | **answered: no, on this stack** — exit 134, and the trigger is a bridge-side `is_file` constraint (`scripts/env_flags.yaml:43–47` → `env_flags_impl.cpp:394–396`) that contradicts the flag's own documented meaning. Whether that is a defect fixed in a later release is **UNKNOWN** | a later bridge build, or a build with `GC_KERNEL_PATH`'s constraint relaxed, then the {numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library` matrix re-run |
| 2 | **What MMIO `0x538` controls** — the kernel prologue's `ld_l mmio %S0, 0x538` / `or.i32 %S0, %S0, 0x1000000` / `st_l mmio 0x538, %S0` (listing lines 8–21) | **ANSWERED — it is `kernel_config`.** The register table in the vendored `tpc_regs.h:1457` has `{ 0x538, 0x1040482, 1 }, // kernel_config`, and the bit fields are in `tpc_non_tensor_descriptor_regs.h:187-200`: bit 0 `small_vlm`, bit 1 `aso_evict_l0`, bits 2–7 `num_valid_srfs`, bits 8–15 `rd_rate_limit_rst_token`, bits 16–23 `wr_rate_limit_rst_token`, bit 24 `irf_32bit_compatibility`. The reset value `0x1040482` decodes to `small_vlm=0 aso_evict_l0=1 num_valid_srfs=32 rd=4 wr=4 irf_32bit_compatibility=1`; the prologue's `or 0x1000000` sets bit 24. **Header decode, not a device measurement** — `examples/04-scal/01_descriptor_layout.cpp` prints the decode and `examples/02-tpc/run_lane_probe.sh` greps the listing for `0x538`. See {doc}`/04-scal` {numref}`sec-scal-the-descriptor-layer` and {doc}`/evidence/04-scal` {numref}`Evidence %s <ev-scal-descriptor>` | — **answered** (header decode) |
| 3 | **Whether a partial block writes past the tensor** ({numref}`sec-a-gate-that-cannot-fail-is-decoration`) | **UNKNOWN** — outputs are right for 64/100/256/1000/1048576, and the glue has no tail guard; `maxSizes` was not read back | a `maxSizes` dump at a length that is not a multiple of 256, or a canary element after the tensor |
| 4 | **Whether five `recipeId`s over five identical eager launches mean five compiles** ({numref}`sec-the-guid-is-the-device-event-s-name-read-it-do-not-infer-it`) | **UNKNOWN** — a `recipeId` count is not a compile count. Note that the disk cache does **not** help here: it is not written on the eager path at all (a gate run with the cache enabled and populated-capable wrote zero recipes), so a "populated cache" is not the instrument | a compile counter, or a lazy-mode run where a single region recipe is reused |
| 5 | **Whether one library can hold several kernels end to end** (and whether `--rename-section .data=.rodata` matters) | **not investigated** — the entry points are a dispatch table, so the shape says yes, but this chapter built one kernel; both section forms link and run | a second kernel in the same library and namespace, then {numref}`sec-the-guid-is-the-device-event-s-name-read-it-do-not-infer-it`'s trace check on both |

---

## Provenance of every figure

Paths without a leading `examples/` are files in `examples/02-tpc/`. "measured" means run in this
container, with the command given.

| figure(s) | value | provenance |
|---|---|---|
| compiler and stack versions | `tpc-clang` 2.7.33 (clang 14.0.5); `torch` 2.13.0a0+git2469d18; driver `1.24.2-52a555d`; fw `hl-gaudi2-1.24.0-fw-62.6.2-sec-11`; 2 × `HL-225` | measured — `tpc-clang --version`, `torch.__version__`, `hl-smi -L`, {numref}`sec-the-compiler` |
| three artifact sizes | ELF 14,480 B (`0x3890`); glue `.so` 28,832 B; extension 10,959,536 B | measured — `./build.sh` from a clean tree, {numref}`sec-the-link-and-the-whole-build`. **Both path-dependent**: the ELF steps by 16 B every 8 characters of cwd, {numref}`sec-the-two-artifacts-you-must-produce` |
| exported glue symbols | **3 entry points** (14 defined dynamic symbols in total) | measured — `nm -D --defined-only`; entry points declared at `tpc_kernel_lib/src/entry_points.cpp:17,39,54`; the other 11 are the one class's methods, destructors, typeinfo and vtable, plus the 3 `_binary_*` |
| ELF size path dependence | `-fcoverage-compilation-dir=` and `-fdebug-compilation-dir=` both carry the absolute cwd; cwd len ≤23/24–31/32–39/40–47/48–55/56–63 → ELF 14,480/14,496/14,512/14,528/14,544/14,560 B | measured — nine builds of the same source, `strings <elf>`, {numref}`sec-the-two-artifacts-you-must-produce` |
| kernel bundle count | **96** | measured — default `-S` listing parsed by brace groups **and** `-mllvm --tpc-asm-format=2` line count, which agree; {numref}`sec-the-body-and-the-four-instruction-unrolled-group` |
| per-slot count | **not quoted** (82 vs 94 disagree) | measured — deliberately withheld, {numref}`sec-the-body-and-the-four-instruction-unrolled-group` |
| `VECTOR_SIZE` for f32 | 64 | source read — `tpc_kernel_lib/kernels/include/kernel_config.h:19`; cross-ref {numref}`sec-one-register-256-bytes-one-native-lane-width-per-element-siz` |
| index-space step constants | `depthStep = VECTOR_SIZE`; `widthStep = 4` | source read — `add1_fwd_f32_gaudi2.c:24,29` |
| host-side `a` values | `elementsInVec = 64`; `c_unrollCount = 4` | source read — `gaudi2_src/add1_fwd_f32_gaudi2.cpp:28,60,78,83` |
| `shl.i32 … 0x6` is ×64 | the `depthStep` fold | measured — listing lines 32–33; INFERRED as the fold of `:25–26` |
| tensor ids in the listing | `0x0` load, `0x1` store | measured — listing lines 97, 101, 130 |
| grid for 1024×1024 f32 | `[16, 256, 1, 1, 1]` = 4,096 points | INFERRED — from the two constants and the shape; consistent with {numref}`sec-the-guid-is-the-device-event-s-name-read-it-do-not-infer-it`'s 24 TPCs × 170.7 points |
| `habanatools` headers | 5 files, **no** `kernel_config.h` | measured — `ls /usr/lib/habanatools/include/`, {numref}`sec-the-compiler` |
| `kernel_config.h` provenance | `HabanaAI/Habana_Custom_Kernel` @ `06e73bba`, BSD header intact | source read — the vendored file's own header, lines 1–15 |
| embed symbol names | `_binary___add1_fwd_f32_gaudi2_o_{start,end,size}` | measured — `nm` on the embedded object, {numref}`sec-the-embed-and-the-symbol-name-trap` |
| the two-underscore trap | link exit 0; `U _binary___add1_fwd_f32_gaudi2_o_start` in `nm -D` | measured — {numref}`sec-the-embed-and-the-symbol-name-trap` |
| section with/without `--rename-section` | `.rodata … READONLY` vs `.data … DATA` | measured — `objdump -h`, {numref}`sec-the-embed-and-the-symbol-name-trap` |
| demo, gate, and the `+2.0` negative control | demo `True`; gate 4/4 `equal=True` + float16 refused + `PASS (0 failing arm(s))`; `+2.0` kernel 4/4 `equal=False`, dtype arm `True`, `FAIL (4 failing arm(s))`, exit 1; lengths 64/100/256/1000/1048576 all bit-exact | measured — `./run.sh` and {numref}`sec-a-gate-that-cannot-fail-is-decoration`'s rebuilt variant |
| trace: census, event fields, span | 120 of 524 events named by the GUID; 5 launches; 24 distinct `tid`s; 5 distinct `recipeId`s; `EventName` `1/add1_fwd_f32_gaudi2/0`; `HW event name` `TPC_SPU_START_TO_SPU_HALT`; `dataType` `float32`; `Device` `accel5`; span 3.605–3.993 µs, mean 3.799 µs | measured — `check_guid_in_trace.py`, {numref}`sec-the-guid-is-the-device-event-s-name-read-it-do-not-infer-it` |
| achieved bandwidth | 8.39 MB / 3.799 µs = 2.21 TB/s | arithmetic on the row above; the comparison to 2.26–2.43 TB/s is {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s floor, INFERRED |
| `torch.compile` arms | eager OK, compiled op OK, control OK (colon list) | measured — `check_torch_compile.py`, {numref}`sec-under-torch-compile-measured-and-the-trap-in-the-measurement` |
| the same arms, our library alone | **OK / FAIL / FAIL** | measured — and identified as {numref}`sec-the-list-and-which-entries-are-load-bearing`'s missing stock library, not an op defect, {numref}`sec-under-torch-compile-measured-and-the-trap-in-the-measurement` |
| plain `x*2.0` region, no custom op imported | ours alone **fails** `synStatus 26 … recipe_manager.cpp:304 … Can not compile graph`; stock alone **OK equal=True**; colon list **OK equal=True** | measured — a 10-line script that never mentions `custom_add1`, {numref}`sec-the-list-and-which-entries-are-load-bearing` |
| in-process contamination | a later compiled graph fails after the op's recipe fails | measured — {numref}`sec-under-torch-compile-measured-and-the-trap-in-the-measurement` |
| error texts | `synStatus 26 … Current graph is nullptr`; `Path is not a regular file: <whole string>` + abort, exit 134; `recipe_manager.cpp:304 … Can not compile graph` | measured — {numref}`sec-what-a-missing-kernel-looks-like-one-error-for-every-cause`, {numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library`, {numref}`sec-the-list-and-which-entries-are-load-bearing` |
| colon list + **enabled** recipe cache | aborted, exit 134, for every non-empty cache path (`<dir>`, `<dir>,false,1024`, `<dir>,true,1024`, `<dir>,false,1024,false`); unset and the default `,false,1024,false` (empty path) both **work** | measured — six-configuration matrix, {numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library` |
| the abort's origin | `GC_KERNEL_PATH` carries `type: filepath, value: is_file` (`scripts/env_flags.yaml:43–47`) → `check_file_path` (`env_flags_impl.cpp:350`) → `std::filesystem::is_regular_file` on the whole colon string (`:394–396`) → `PT_SYNHELPER_FATAL("Flag ", …)` (`:664`); reached only via `libs_env_hash`'s `GET_ENV_FLAG_NEW(GC_KERNEL_PATH)` (`cache_version.cpp:181–183`), the bridge's only reader | source read + INFERRED (the chain is `source read`; "only reader" is a grep of the bridge tree) |
| disk cache populates | `1058408721741903309_a16fb581eee_syn1.24.2.79e284b.recipe`, reproducibly, from a fresh directory | measured — single-path `GC_KERNEL_PATH=libtpc_kernels.so`, `PT_HPU_RECIPE_CACHE_CONFIG=<dir>,false,1024`, {numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library` |
| the cache key is blind to the library | one byte appended to a 585,861,120-byte kernel library → **identical** filename; `DISABLE_TENSORS_PINNING=true` → **identical**; `x*2.0+1.0` instead of `x*2.0` → prefix `14517805940679984190`, same suffix | measured — four runs, fresh cache directory each, {numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library` |
| `libs_env_hash` is constant | `hash_combine(hash_combine(hash_combine(0,0),0),0)` = `0xa16fb581eee` = the observed middle field | INFERRED — arithmetic on `cache_version.cpp:178–203` with `c10::hash_combine` (`c10/util/hash.h:47–49`); matches the observed field exactly |
| `libs_env_hash` definition | `cache_version.cpp:174`; libs `:178–179`; `GC_KERNEL_PATH` `:181`; first split `:184`; content hash `:193`; second split `:198`; tail `:203` | source read — `gaudi-pytorch-bridge` v1.24.2 |
| `hash64_file_content` is dead | function `:100–139`; outer `size_t hashRes{0}` `:107`; shadowing inner `:123`; loop fills inner `:126`; `return hashRes` returns the outer `:138` | source read — same tag |
| the env half is dead | `hashed_env_vars` `:143–168`, needles space-padded to a column; matched with `env_var.find(v)` `:170` against `NAME=VALUE` | source read — same tag |
| cache key construction | `cache_id_suffix_` `hpu_recipe_cache.cpp:305`; store `:317`; lookup `:354` | source read — same tag |
| `RecipeArgumentSpec::hash_code` | `backend/kernel/hpu_habana_cache.h:201` (struct at `:69`); does **not** include `libs_env_hash` | source read — same tag |
| `PT_HPU_RECIPE_CACHE_CONFIG` default | `",false,1024,false"` — first field empty, which disables the disk cache | source read — `scripts/env_flags.yaml:96–97`; `recipe_cache_config.cpp:41–55` |
| recipe filename shape | `4169968267915495333_a16fb581eee_syn1.24.2.79e284b.recipe` | [experiments/README.md](../experiments/README.md) rung 1 — **a different container state**, cited for shape only; the suffix is identical to the one measured here, which is the point |
| container's default `GC_KERNEL_PATH` | `/usr/lib/habanalabs/libtpc_kernels.so` | measured — `env`, {numref}`sec-the-list-and-which-entries-are-load-bearing` |
| `pip` and profiler failures | `PermissionError: [Errno 13] Permission denied: '/root'`; `takes 2 positional arguments but 3 were given` | measured — {numref}`sec-the-demo-and-the-gate`, {numref}`sec-what-goes-wrong` rows 7–8 |
| cross-referenced, not re-measured | 32-bit pointers and `ld_l`/`st_l` vs `ld_g`/`st_g` ({numref}`sec-the-routes-that-do-not-work-and-one-nobody-has-tried`); the 22 = 22 dead-LUT case and the operand rule ({numref}`sec-how-to-verify-any-of-this-yourself`); the `custom_op` short-circuit at `shared_layer.py:273` ({numref}`sec-recipe-boundaries-are-placement-not-op-identity`); `a` as a knob, 5.235× ({numref}`sec-how-long-does-a-node-take-the-index-space-is-the-work-divisi`); `tpc_working_engines` ∈ {4, 16, 22, 24} ({numref}`sec-how-many-tpcs-does-a-node-get-we-is-derived-not-chosen`); the 2.26–2.43 TB/s streaming floor ({numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`) | those sections, as cited |
