#!/usr/bin/env python3
"""Insert the chapter preambles (kind tag, scope, evidence pointer).

The reorg moved sections verbatim and dropped the old chapter preambles.
This script writes a new preamble for each main chapter and evidence file,
right after the `<!-- kind: ... -->` line.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chapter_map as cm

PREAMBLES = {
    1: """\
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

Example code for this chapter lives in [`examples/01-basics/`](examples/01-basics/README.md).
""",
    2: """\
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
""",
    3: """\
**Kind: reference.** The MME and the DMA subsystem: the eight DMA tids and the five DRAM/SRAM
lanes, the vendor's queue taxonomy, and the MME's cost model.

**Evidence:** {doc}`evidence/03-mme-dma` carries the measurements and provenance this chapter
cites.
""",
    4: """\
**Kind: reference.** SCAL — the layer below Synapse.

**This chapter is a stub.** The content is a separate task; the seed material is
[`notes/gaudirun-scout-report.md`](notes/gaudirun-scout-report.md), which surveys a direct-SCAL
engine (Engine Command Buffers, command rings, raw MME descriptors, TPC ELF upload, SM2/SM3 sync
objects) and what it implies for the manual.

**Evidence:** {doc}`evidence/04-scal`.
""",
    5: """\
**Kind: reference.** Synapse: what `@torch.compile` actually produces, the AOT-Autograd-plus-
partitioner backend, what a recipe is and where it lives, what every submission costs, the memory
budget, the four caches, where each constraint lives, and the objects a region is made of.

**Evidence:** {doc}`evidence/05-synapse` carries the measurements, provenance tables, source
reads and the UNKNOWN register this chapter cites.
""",
    6: """\
**Kind: reference.** PyTorch on HPU: the compilation model (static shapes, specialized integers),
what `@torch.compile` produces, why a new shape or a new `int` is a new program, and lazy / eager /
compiled as three different things.

**Evidence:** {doc}`evidence/06-pytorch` carries the measurements and provenance this chapter
cites.
""",
    7: """\
**Kind: method.** Overlap and submission structure: the four-condition overlap law, why "customness"
is not the discriminator, region strategy, the `MAX` rule, the co-residency effect, the validity
gate, measurement discipline, and the checklist.

**This chapter assumes {doc}`01-hardware`** — the engines and their tid windows, the DMA queues,
memory, bandwidth-with-its-size, the cost models and their error signs, markers, and device
pinning. Where this chapter needs one of those facts it restates only what the argument requires
and points at {doc}`01-hardware` for the full treatment.

**The short version:** **overlap on Gaudi 2 is not a hardware property you get for free, and it is
not a property of the *ops*. It is a property of the *submission structure* your compiler
produced.** Most "it didn't overlap" outcomes are structural and fixable; most "it overlapped"
claims are measurement artefacts until proven otherwise.

**Evidence:** {doc}`evidence/07-overlap` carries the measurements, provenance tables, source
reads and the register of what this chapter does not establish.

Example code for this chapter lives in [`examples/02-regions/`](examples/02-regions/README.md).
""",
    8: """\
**Kind: method.** Profiling: the identity chain from a trace event to a source line, the identity
knobs that must be set before the run, the activity mode, the clip, how to collect, the traps that
cost runs, and the worked example.

**Read this before you take a profile you intend to act on.** A trace that cannot be joined to
recipes and then to code is a *timing* instrument, not a *diagnostic* one — and the join is decided
**before the run**, not during analysis.

**Evidence:** {doc}`evidence/08-profiling` carries the measurements, provenance tables, source
reads and the register of what this chapter does not establish.

Example code for this chapter lives in [`examples/05-profiling/`](examples/05-profiling/README.md).
""",
    9: """\
**Kind: method.** The fast iteration workflow: cut at a recipe boundary, get one fully attributed
profile, pick a span, compute the ceiling, capture the inputs, build the correctness gate, check the
harness is a proxy, iterate, and confirm in situ.

**The loop this chapter describes is how optimisation actually gets done on this hardware.** A full
run of a ported model costs minutes to hours; a span harness costs seconds. Everything else here
follows from that ratio.

**Evidence:** {doc}`evidence/09-iteration` carries the measurements, provenance tables, source
reads and the register of what this chapter does not establish.

Example code for this chapter lives in [`examples/06-workflow/`](examples/06-workflow/README.md).
""",
    10: """\
**Kind: method.** Porting a large language model to HPU: the porting order, prefill and decode
binding on different resources, the M = 1 GEMV ceiling, the MoE path, what actually bounds a decode
step, and the porting checklist.

**What this chapter is.** A porting guide: what to do, in what order, and what will bite you. It is
written for someone who has a model that runs on another accelerator and wants it to run *fast* on
Gaudi 2.

**What it is not.** It is **not general Gaudi 2 expertise.** Almost every number below was measured
on **one workload on one box**: DeepSeek V4 Flash, TP4, a single 4-AIP Gaudi 2 container. Numbers
that are workload-specific are labelled **[DSv4F]** every time. The *shapes* of the arguments are
general; the *values* are not.

**The one-line thesis.** **Prefill and decode bind on different resources, and the doctrine inverts
between them.** A port that is tuned for one will be mistuned for the other. Get the binding
resource right for each phase before optimising anything inside it.

**Evidence:** {doc}`evidence/10-porting` carries the measurements, provenance tables, source
reads, the dead-end register, the UNKNOWN register, and what this chapter deliberately does not
claim.

Example code for this chapter lives in [`examples/03-porting/`](examples/03-porting/README.md).
""",
    11: """\
**Kind: method.** Quantization formats and their hazards: what the device's fp8 actually is, the
conversion and the wrapper, the order-criticality, the e8m0 expert-scale bug, fp4, the materialised
traffic model, the vendor MXFP4 fused op, and promoting a custom kernel variant.

**This is the section most likely to cost you a week.** Format bugs here are silent, and one class
is unrecoverable.

**Evidence:** {doc}`evidence/11-quantization` carries the measurements and provenance this chapter
cites.
""",
    12: """\
**Kind: method.** Multi-device, pinning, and concurrent processes: the four numberings of one card,
`HABANA_VISIBLE_DEVICES` inside a container, pinning a process, concurrent processes, and
worker-process hygiene.

**Evidence:** {doc}`evidence/12-multi-device` carries the measurements and provenance this chapter
cites.
""",
}

EVIDENCE_PREAMBLE = """\
This is the evidence file for {doc}`%(main)s`. It carries the measurements, provenance tables,
source reads, experiment narratives, and the UNKNOWN / dead-end registers that the main chapter
cites. Every number in the main chapter has a pointer here.
"""


def insert_after_kind(path, text):
    lines = open(path).read().splitlines()
    out = []
    inserted = False
    for i, l in enumerate(lines):
        out.append(l)
        if not inserted and l.startswith("<!-- kind:"):
            out.append("")
            out.append(text.rstrip())
            inserted = True
    if not inserted:
        raise RuntimeError(f"no kind tag in {path}")
    open(path, "w").write("\n".join(out) + "\n")


def main():
    for num, slug, title, kind in cm.CHAPTERS:
        main = cm.main_filename(num)
        ev = cm.evidence_filename(num)
        pre = PREAMBLES[num]
        insert_after_kind(main, pre)
        insert_after_kind(ev, EVIDENCE_PREAMBLE % {"main": main})
        print(f"wrote preambles for {main} and {ev}")


if __name__ == "__main__":
    main()
