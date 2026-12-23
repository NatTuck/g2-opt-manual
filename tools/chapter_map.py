"""The chapter map for the manual refactor (HISTORICAL: the reorg has been run).

This maps each PRE-REORG `##` section to its owner in the 6+6 structure. It is
the record of the move; tools/reorg.py consumed it once and the old files are
gone. Kept because it is the only place that records where each old section went.

The chapter map for the manual refactor.

This is the single source of truth for the 6+6 reorganisation: every top-level
section (a `##` heading, with its `###` subsections) has exactly one owner.

Owner values:
  int      -> main chapter number (1..12)
  "ev-NN"  -> the evidence file for chapter NN (evidence/NN-slug.md)

The map is at `##` granularity. A `###` subsection moves with its parent `##`.
"""

# (number, slug, title, kind)
CHAPTERS = [
    (1, "hardware", "Hardware", "reference"),
    (2, "tpc", "TPC", "reference"),
    (3, "mme-dma", "MME and DMA", "reference"),
    (4, "scal", "SCAL", "reference"),
    (5, "synapse", "Synapse", "reference"),
    (6, "pytorch", "PyTorch", "reference"),
    (7, "overlap", "Overlap and submission structure", "method"),
    (8, "profiling", "Profiling", "method"),
    (9, "iteration", "Iteration", "method"),
    (10, "porting", "Porting", "method"),
    (11, "quantization", "Quantization", "method"),
    (12, "multi-device", "Multi-device", "method"),
]

# label -> owner
SECTION_OWNER = {
    # ---- 01-basics.md ----
    "sec-the-three-engines": 1,
    "sec-the-dma-subsystem-eight-tids-four-cores-five-dram-sram-lanes": 3,
    "sec-the-op-engine-map": 1,
    "sec-the-compilation-model-static-shapes-specialized-integers": 6,
    "sec-memory": 1,
    "sec-bandwidth-and-the-size-each-figure-is-valid-at": 1,
    "sec-the-cost-models-and-their-error-signs": 1,
    "sec-markers-and-what-a-duration-actually-means": 8,
    "sec-profiling-setup": 8,
    "sec-device-identity-and-pinning": 1,
    "sec-where-to-look-things-up-yourself": 1,
    "sec-what-this-chapter-leaves-unknown": "ev-01",

    # ---- 02-regions.md ----
    "sec-the-objects-and-the-one-word-that-matters": 5,
    "sec-the-four-condition-overlap-law": 7,
    "sec-customness-is-not-the-discriminator-and-this-trap-is-worth-a": 7,
    "sec-recipe-boundaries-are-placement-not-op-identity": 5,
    "sec-region-strategy-breaks-coalescing-and-the-specialization-cou": 7,
    "sec-the-max-rule-and-the-precondition-that-makes-it-true": 7,
    "sec-the-co-residency-effect-the-most-useful-worked-example-in-th": 7,
    "sec-the-validity-gate-precondition-or-inconclusive-never-negativ": 7,
    "sec-measurement-discipline-ten-rules-each-with-the-instance-that": 7,
    "sec-the-instrument-dumppostgraphs": 5,
    "sec-a-checklist-you-can-apply": 7,
    "sec-what-this-chapter-does-not-establish": "ev-07",
    "sec-examples": 7,

    # ---- 03-porting.md ----
    "sec-the-porting-order": 10,
    "sec-prefill-and-decode-bind-on-different-resources": 10,
    "sec-the-m-1-gemv-ceiling-is-hbm-and-it-has-a-cliff": 10,
    "sec-the-moe-path-is-six-materialising-stages-not-four": 10,
    "sec-quantization-formats-and-their-hazards": 11,
    "sec-specialization-and-graph-count-what-it-means-for-a-deep-mode": 6,
    "sec-what-actually-bounds-a-decode-step": 10,
    "sec-multi-device-pinning-and-concurrent-processes": 12,
    "sec-the-dead-end-register": "ev-10",
    "sec-the-unknown-register": "ev-10",
    "sec-the-porting-checklist": 10,
    "sec-what-this-chapter-deliberately-does-not-claim": "ev-10",

    # ---- 04-execution-model.md ----
    "sec-three-levels-of-concurrency-each-with-its-own-unit": 2,
    "sec-the-cost-currency-is-the-bundle-not-the-instruction": 2,
    "sec-vector-registers-and-dtype-rules": 2,
    "sec-shuffle-i8-a-correction-recorded-with-its-calibration": 2,
    "sec-how-to-verify-any-of-this-yourself": 2,
    "sec-what-this-chapter-leaves-unknown-2": "ev-02",

    # ---- 05-profiling.md ----
    "sec-the-failure-measured": 8,
    "sec-the-chain-and-which-legs-are-keys": 8,
    "sec-the-identity-knobs-set-before-the-run": 8,
    "sec-the-activity-mode-is-a-decision-with-three-answers": 8,
    "sec-the-clip-you-must-declare": 8,
    "sec-collect": 8,
    "sec-four-traps-that-cost-runs": 8,
    "sec-the-worked-example": 8,
    "sec-what-this-chapter-does-not-establish-2": "ev-08",

    # ---- 06-fast-iteration.md ----
    "sec-why-cutting-at-a-recipe-boundary-works": 9,
    "sec-step-1-get-one-high-quality-fully-attributed-profile": 9,
    "sec-step-2-pick-a-span": 9,
    "sec-the-conceptual-task-an-optimal-rewrite-against-a-ceiling": 9,
    "sec-step-3-capture-the-inputs-and-outputs": 9,
    "sec-step-3b-build-the-correctness-gate": 9,
    "sec-step-4-check-the-harness-is-a-proxy": 9,
    "sec-step-5-iterate": 9,
    "sec-step-6-confirm-in-situ": 9,
    "sec-anti-patterns": 9,
    "sec-what-this-chapter-does-not-establish-3": "ev-09",

    # ---- 07-sram.md ----
    "sec-what-it-is-one-48-mib-pool-immediately-below-dram": 1,
    "sec-the-compiler-already-slices-into-it": 1,
    "sec-what-decides-placement": 5,
    "sec-the-routes-that-do-not-work-and-one-nobody-has-tried": 1,
    "sec-how-to-observe-it": 1,
    "sec-what-it-is-worth-measured-and-why-the-gain-is-small": 1,
    "sec-safety-how-to-brick-a-card-and-how-not-to": 1,
    "sec-what-this-chapter-does-not-establish-4": "ev-01",

    # ---- 08-compilation.md ----
    "sec-the-chain-in-one-page": 5,
    "sec-what-torch-compile-actually-produces-frames-graphs-breaks": 6,
    "sec-the-backend-is-aot-autograd-with-a-partitioner": 6,
    "sec-what-a-recipe-is-and-where-it-lives": 5,
    "sec-what-every-submission-costs": 5,
    "sec-the-memory-budget": 5,
    "sec-the-four-caches-and-which-one-people-confuse": 5,
    "sec-why-a-new-shape-or-a-new-int-is-a-new-program-and-where-that": 6,
    "sec-where-each-constraint-lives": 5,
    "sec-lazy-eager-compiled-what-each-is-and-which-one-is-a-target": 6,
    "sec-how-to-see-it-yourself": 5,
    "sec-what-this-chapter-leaves-unknown-3": "ev-05",
    "sec-examples-2": 5,

    # ---- 09-tpc-kernels.md ----
    "sec-the-two-artifacts-you-must-produce": 2,
    "sec-the-device-side-annotated-from-the-vendored-kernel": 2,
    "sec-tpc-clang-and-the-objcopy-i-binary-embed": 2,
    "sec-the-host-side-entry-points-the-guid-and-how-synapse-resolves": 2,
    "sec-gckernelpath-and-the-sharp-edge-in-the-recipe-cache": 2,
    "sec-exposing-it-to-pytorch": 2,
    "sec-the-performance-fact-that-matters-most-and-it-is-not-in-this": 2,
    "sec-testing-bit-exact-and-a-gate-that-can-fail": 2,
    "sec-what-goes-wrong": 2,
    "sec-what-this-chapter-leaves-unknown-4": "ev-02",
}

# Unlabeled `##` sections (no `(sec-...)=` label) are keyed by
# "<old-file>::<heading text>" so the reorg script can place them too.
UNLABELED_OWNER = {
    "01-basics.md::What to carry forward": 1,
    "04-execution-model.md::What to carry forward": 2,
    "07-sram.md::What to carry forward": 1,
    "08-compilation.md::What to carry forward": 5,
    "08-compilation.md::Provenance of every figure": "ev-05",
    "09-tpc-kernels.md::What to carry forward": 2,
    "09-tpc-kernels.md::Provenance of every figure": "ev-02",
}


def chapter_slug(n):
    for num, slug, _title, _kind in CHAPTERS:
        if num == n:
            return slug
    raise KeyError(n)


def chapter_title(n):
    for num, _slug, title, _kind in CHAPTERS:
        if num == n:
            return title
    raise KeyError(n)


def chapter_kind(n):
    for num, _slug, _title, kind in CHAPTERS:
        if num == n:
            return kind
    raise KeyError(n)


def main_filename(n):
    return f"{n:02d}-{chapter_slug(n)}.md"


def evidence_filename(n):
    return f"evidence/{n:02d}-{chapter_slug(n)}.md"
