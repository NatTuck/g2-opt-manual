# Gaudi 2 HPU Optimization Manual

**Status: DRAFT.** The manual is organised as a **layer stack** (Part I — Reference) plus a
**method** part (Part II — Method), with a separate **evidence** file per chapter. Gaps are marked
explicitly rather than left blank or guessed — each chapter carries its own **UNKNOWN register**,
and the porting chapter also carries a **dead-end register**.

This manual explains how to write code that executes on Gaudi 2 HPUs and runs fast. It is
intended to be sufficient for a human **or an LLM** to get up to speed on programming
Gaudi 2 without access to the source project it was distilled from.

## How to read this manual

Every non-obvious claim is tagged with its **basis**. The tags live in the **evidence files**
(`evidence/NN-topic.md`): a main chapter carries no basis tag, and points at its evidence with
`{numref}`Evidence %s <ev-…>``. This is the manual's most valuable
property — a number whose provenance is unknown is worse than no number, because it gets
built on.

| tag | meaning |
|---|---|
| **MEASURED** | observed on real Gaudi 2 hardware by an instrument we can point at |
| **source read** | read directly out of a named source file or binary — vendor or our own — with the path and line given. **Not executed, so not a measurement** — and not an assumption either: the artifact is quotable |
| **ASSUMED** | taken from documentation, a vendor constant, or a model's own assumption — **not** independently verified |
| **INFERRED** | derived by reasoning from measurements; the derivation is stated |
| **UNKNOWN** | we looked and did not find out. **Stated, not omitted** — see the note below |

**Numbers are quoted with the conditions they are valid under.** Bandwidth in particular is
size-dependent on this hardware; a figure without its size is not a figure. Where a number
has a known regime boundary, the boundary is given.

**Every figure names its population and its denominator, inline.** "938 of 1,556" is not a
statement; "938 of 1,556 rows of the six custom sweeps, with the 23 stock observations scored
separately" is. The chapters already carry the pattern — {numref}`sec-how-many-tpcs-does-a-node-get-we-is-derived-not-chosen`'s two
controls, {numref}`sec-safety-and-two-traps`'s "22 arm-comparisons", {numref}`sec-the-four-condition-overlap-law`'s "13 arms"
(of the harness's 33 arm-runs).

**A figure carried in from another document is re-derived from that document's data — its table,
JSON, log or listing — not from its prose.** Where only the prose carries it, the figure is
**marked as inherited** (e.g. *(inherited from the source report's prose)*). A description and the
table beneath it can disagree, and the sentence is usually the one that is wrong.

**Every citation names its source** — a URL, an upstream file path, or a named artifact from our
measurement campaign, archived in the source project. **It is not a promise that every source is one
you can open:** the archived artifacts live in a project that is not published, so they are
provenance pointers rather than checkable citations. A claim whose *only* support is a collection you
cannot open is an assertion, not a citation: mark it as such, or drop it.

**A note on UNKNOWN.** Three separate errors during the work behind this manual came from
claims inherited from a summary and never checked — a clock, an engine label, and a
throughput label, two of them wrong by a clean factor of 2 or a sign flip. Where we did not
measure something, this manual says **UNKNOWN** and says what would settle it. **Do not fill
those in from general knowledge.**

## The three kinds of content

The manual separates three kinds of material, and says which each chapter is:

| kind | what it is | where it lives |
|---|---|---|
| **Reference** | factual platform and API docs: hardware constants, engine models, API signatures, knobs, error codes | Part I chapters |
| **Method** | debatable recommendations and workflows | Part II chapters |
| **Evidence** | measurements, provenance tables, source reads, experiment narratives, UNKNOWN and dead-end registers | `evidence/` |

Each chapter's preamble carries its kind tag and points at its evidence file. A **main chapter**
carries no basis tag: the measurements live in its evidence file, and the main chapter points there
with `{numref}`Evidence %s <ev-…>`` (which renders "Evidence 8.1").

## Chapters

### Part I — Reference (bottom-up)

| # | chapter | kind | what it covers |
|---|---|---|---|
| 1 | {doc}`01-hardware` | reference | the hardware model · the three engines · the op → engine map · memory · bandwidth-with-its-size · the cost models · device identity and pinning · the on-die SRAM (the 48 MiB pool, what decides placement, the closed routes, how to observe it, what it is worth, how to brick a card) |
| 2 | {doc}`02-tpc` | reference | the TPC execution model · the three concurrency levels · the VLIW bundle as the cost currency · vector registers and dtype rules · the workflow for writing a TPC kernel (`tpc-clang`, the `objcopy` embed, the host glue, the GUID, `GC_KERNEL_PATH`, exposing it to PyTorch, the bit-exact gate) |
| 3 | {doc}`03-mme-dma` | reference | the DMA subsystem (eight tids, four cores, five DRAM/SRAM lanes) and the MME's cost model |
| 4 | {doc}`04-scal` | reference | SCAL, the layer below Synapse: the handle and the config file as a resource partition · streams, pools and the command ring · the raw MME/TPC descriptor formats (`kernel_config` at MMIO `0x538`) · TPC ELF upload without the graph compiler · the SOB/monitor budget and the auditor · PDMA and HCL chaining · the anchor requirement · the tick profiler |
| 5 | {doc}`05-synapse` | reference | what `@torch.compile` actually produces · the AOT-Autograd-plus-partitioner backend · what a recipe is and where it lives · what every submission costs · the memory budget · the four caches · where each constraint lives · the objects a region is made of · the dump instrument |
| 6 | {doc}`06-pytorch` | reference | the compilation model (static shapes, specialized integers) · why a new shape or a new `int` is a new program · lazy, eager, compiled |

### Part II — Method (top-down)

| # | chapter | kind | what it covers |
|---|---|---|---|
| 7 | {doc}`07-overlap` | method | the four-condition overlap law · why "customness" is not the discriminator · region strategy · the `MAX` rule · the co-residency effect · the validity gate · measurement discipline · the checklist |
| 8 | {doc}`08-profiling` | method | **read before taking a profile you intend to act on** — the identity chain from a trace event to a source line, the identity knobs that must be set before the run, the activity mode, the clip, how to collect, the traps that cost runs, the worked example |
| 9 | {doc}`09-iteration` | method | **how optimisation actually gets done** — one attributable profile, then spans cut at recipe boundaries, harnessed against captured bytes in seconds instead of minutes, gated on correctness, rewritten from scratch against an estimated hardware ceiling, and confirmed in situ once per span |
| 10 | {doc}`10-porting` | method | the porting order · prefill and decode bind on different resources · the M = 1 GEMV ceiling · the MoE path · what actually bounds a decode step · the porting checklist |
| 11 | {doc}`11-quantization` | method | quantization formats and their hazards · the conversion and the wrapper · the order-criticality · the e8m0 expert-scale bug · fp4 · the materialised traffic model · the vendor MXFP4 fused op · promoting a custom kernel variant |
| 12 | {doc}`12-multi-device` | method | the four numberings of one card · `HABANA_VISIBLE_DEVICES` inside a container · pinning a process · concurrent processes · worker-process hygiene |

### Evidence

Each chapter has an evidence file carrying the measurements, provenance, source reads, experiment
narratives and the UNKNOWN / dead-end registers it cites:

| evidence file | for |
|---|---|
| {doc}`evidence/01-hardware` | {doc}`01-hardware` |
| {doc}`evidence/02-tpc` | {doc}`02-tpc` |
| {doc}`evidence/03-mme-dma` | {doc}`03-mme-dma` |
| {doc}`evidence/04-scal` | {doc}`04-scal` |
| {doc}`evidence/05-synapse` | {doc}`05-synapse` |
| {doc}`evidence/06-pytorch` | {doc}`06-pytorch` |
| {doc}`evidence/07-overlap` | {doc}`07-overlap` |
| {doc}`evidence/08-profiling` | {doc}`08-profiling` |
| {doc}`evidence/09-iteration` | {doc}`09-iteration` |
| {doc}`evidence/10-porting` | {doc}`10-porting` |
| {doc}`evidence/11-quantization` | {doc}`11-quantization` |
| {doc}`evidence/12-multi-device` | {doc}`12-multi-device` |

### Start here

| | |
|---|---|
| {doc}`00-tldr` | **read this first** — terms, the five facts, the measurement rule, and the rulebook for overlap, bandwidth, TPC kernels, quantization, porting, profiling, iteration, and SRAM |

Example code lives in [`examples/`](examples/01-hardware/README.md), organized by chapter — **57
files** (plus the vendored headers under `examples/04-scal/headers/`), and a selection of them is
run and checked by one command:

```sh
tools/run_examples.sh                 # CPU-only + on-device checks; exits non-zero on drift
tools/run_examples.sh --no-device     # the CPU-only checks only
tools/run_examples.sh --module 7      # pick the physical AIP module
```

It runs eight CPU-only checks (the chapter-4 CPU programs, `examples/02-tpc/run_lane_probe.sh`, the
`--selftest`/`--demo` controls in chapters 1, 7, 8 and 9, and `examples/10-porting/fp8_scale_adjustment.py`)
and, when a device is present, three on-device demos: `synapse_cpp_minimal.cpp` (a GEMM graph with a
CPU-reference check), `examples/04-scal/run_device.sh` (the SCAL device probe, the minimal ring
submission, the PDMA round trip, and a hand-built MME GEMM), and
`examples/02-tpc/run_lane_device.sh` (a direct-SCAL TPC lane-id kernel). Each
program exits non-zero when its own check fails, so a red run means an example drifted. The rest are
**annotated sketches** that need a device; each says so in its header. **Chapter 2's example also
needs a device and has been run on one**: its 24 files build both artifacts and pass the gate on a
real Gaudi 2 ({numref}`sec-testing-bit-exact-and-a-gate-that-can-fail`), and its *failing* variant
is a measurement too ({numref}`sec-a-gate-that-cannot-fail-is-decoration`).

Chapter 8's three programs were **run on a real Gaudi 2 on 2026-10-21** and their outputs are
archived, so the worked example in {numref}`sec-the-worked-example` is a measurement rather than a
description; `attribute_chain.py --selftest` is the CPU-only control.

## Timings and field reports

[`timings/`](timings/ds41-flash-1cat/README.md) holds end-to-end measurements of real serving stacks,
kept separate from the chapters because they are reports rather than teaching material. Each
directory carries its own provenance and says what it does not cover.

| report | what it is |
|---|---|
| [`timings/ds41-flash-1cat/`](timings/ds41-flash-1cat/README.md) | DeepSeek-V4.1-Flash on 4×Gaudi2 through the 1Cat vLLM fork: a measurement report and a from-scratch replication procedure, including two defects found on the way (a TP4 halo-tail crash for mid-length prompts, and an out-of-bounds fused decode kernel) |

## What this draft does not yet cover

The outline in `AGENTS.md` is broader than what is written. Known gaps, so they are not
mistaken for omissions:

- **SCAL is an interface chapter, not a measurement chapter.** {doc}`04-scal` documents the
  layer below Synapse from source reads and header decodes; the direct-SCAL survey's 26
  experiments are mostly **not run** (five are answered: the anchor, the 2 KiB SRAM reservation,
  the SOB credit, a PDMA round trip, and a hand-built MME GEMM) — the register is in {doc}`evidence/04-scal`.
- **No prefill code example.** {doc}`10-porting` gives the prefill *structure* (co-schedule MME
  with TPC, budget DMA for MME staging) but the evidence base is decode-heavy, so there is no
  worked prefill arm.
- **No firm prefill saturation target.** The MME rate is measured at 430 TFLOP/s but carries a 2×
  unit ambiguity in its source artifact, so the target is stated as pending.
- **All workload-specific numbers are from one model** — DeepSeek V4 Flash, tagged `[DSv4F]`
  where they appear. No per-chapter figures exist for any other model.
- **The SRAM measurements are from a parallel port, not from this project's own arms.** Its
  archived artifacts are not published, so its figures are provenance pointers rather than
  checkable citations; where a claim could instead be grounded in something a reader *can* open —
  the runtime device attributes, the public driver header, the shipped `libSynapse.so` — it is.
- **No engine-scale worked overlap verdict.** {doc}`07-overlap`'s numbers are all from synthetic
  harness arms; the project's one engine-scale figure is recorded as UNRESOLVED.
- **The shared-layer op-support table** (what decides `hpu_cluster` vs `eager`) is measured as
  a *mechanism* but its contents are not enumerated.

Each chapter's evidence file carries its own closing register of gaps with **what would settle each
one**. Those registers are the intended starting point for continuing this work.

## Where this material came from

Distilled from a **DeepSeek V4 Flash** port on a **4-AIP Gaudi 2 container** (TP4), over a
sustained measurement campaign. Most hardware facts here are general to Gaudi 2; the
workload-specific numbers are from that model and are labelled as such.

The measured evidence behind each claim is archived in the source project under
`Archive/by-date/<date>/<task>/`. This manual cites it by name so a reader can go deeper,
but **nothing here requires that archive to be readable.**
