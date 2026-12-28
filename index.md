# Gaudi 2 HPU Optimization Manual

```{toctree}
:maxdepth: 2
:caption: Start here

00-tldr
```

```{toctree}
:maxdepth: 2
:numbered:
:caption: Chapters

01-hardware
02-tpc
03-mme-dma
04-scal
05-synapse
06-pytorch
07-overlap
08-profiling
09-iteration
10-porting
11-quantization
12-multi-device
```

The manual has two parts.

- **Part I — Reference** (chapters 1–6) is the layer stack, bottom-up: hardware → TPC → MME/DMA →
  SCAL → Synapse → PyTorch.
- **Part II — Method** (chapters 7–12) is top-down: overlap → profiling → iteration → porting →
  quantization → multi-device.

Each chapter has an evidence file in the Evidence list below, carrying the measurements and
provenance it cites.

<!-- Maintainer note: keep ONE :numbered: toctree for the chapters. Sphinx resets its
     chapter counter for each numbered toctree, so splitting Part I and Part II into two
     toctrees would render Part II as chapters 1–6 and make every {numref} "Section N.M"
     ambiguous between a Part I and a Part II page. -->

```{toctree}
:maxdepth: 2
:numbered:
:caption: Evidence

evidence/01-hardware
evidence/02-tpc
evidence/03-mme-dma
evidence/04-scal
evidence/05-synapse
evidence/06-pytorch
evidence/07-overlap
evidence/08-profiling
evidence/09-iteration
evidence/10-porting
evidence/11-quantization
evidence/12-multi-device
```

```{toctree}
:hidden:
:caption: Front matter

README
```

```{toctree}
:hidden:
:caption: Notes

notes/aaron-hardware-model
notes/bridge-and-cache-notes
notes/fp4-cm-major-route
notes/gaudi-cookbook
notes/gaudirun-scout-report
notes/int64-on-hpu
notes/intentional-specialization-params
notes/interval-census
notes/josephur-softmax-bug
notes/manual-handoff1
notes/numeric-acceptance
notes/picking-hpus
notes/recipe-launch-notes
notes/recipe-residency-and-memory-budget
notes/single-card-strata
notes/specialization-and-compile
notes/tier1-verification-2026-11-07
notes/wall-bound
```

```{toctree}
:hidden:
:caption: Examples

examples/01-hardware/README
examples/07-overlap/README
examples/10-porting/README
examples/08-profiling/README
examples/09-iteration/README
examples/02-tpc/README
examples/04-scal/README
experiments/README
```

```{toctree}
:hidden:
:caption: Timings

timings/ds41-flash-1cat/README
timings/ds41-flash-1cat/report
timings/ds41-flash-1cat/replication
```
