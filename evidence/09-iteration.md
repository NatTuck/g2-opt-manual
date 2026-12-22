# Evidence — Iteration

This is the evidence file for {doc}`09-iteration`. It carries the measurements, provenance tables,
source reads, experiment narratives, and the UNKNOWN / dead-end registers that the main chapter
cites. Every number in the main chapter has a pointer here.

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

**Tagging convention** as throughout: **MEASURED** / **source read** / **ASSUMED** / **INFERRED** / **UNKNOWN** — see
`README.md`. The load-time figure is from one run on one box; the seriality and wall-fit figures are
{doc}`10-porting`'s, quoted with their caveats.
