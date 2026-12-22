# The split spec

How to split one chapter into a main chapter and an evidence file. The pilot
(`08-profiling.md` + `evidence/08-profiling.md`, commit `a88188a`) is the worked
example — read it alongside this.

## What the two files are

**Main chapter** (`NN-slug.md`) — the *reference* or *method* content: concept,
model, rules, API signatures, knobs, error messages, a sparse pointer to the
evidence. **No basis tags.**

**Evidence file** (`evidence/NN-slug.md`) — the *evidence*: measurements,
provenance tables, source reads, experiment narratives, UNKNOWN and dead-end
registers. Every number the main chapter cites appears here.

## The rules

1. **Main chapter carries no basis tag.** `MEASURED`, `source read`, `ASSUMED`,
   `INFERRED`, `UNKNOWN` — none of them, anywhere in the main chapter. (The
   checker enforces this; the tag legend in a preamble is written without bold
   tags, e.g. "the manual's basis tags", or in prose.)

2. **Evidence sections are labelled `(ev-...)` and live only in the evidence
   file.** They are `##` or `###` headings. A main chapter points at one with:

   ```
   **Measurements:** the self-overlap factors and the per-tid seriality
   numbers — {numref}`Evidence %s <ev-marker-duration>`.
   ```

   The custom format `Evidence %s` makes it render "Evidence 8.1" rather than
   "Section 8.1", so it does not collide with the chapter's own numbering.

3. **A `sec-` label stays in the main chapter.** External refs from other
   chapters target `sec-` labels; if a `sec-` label moves to the evidence file,
   every external `{numref}` to it still resolves (labels are global) — but a
   reader following it lands in the evidence. Keep the `sec-` label on the
   main-chapter heading; put a *different* `(ev-...)` label on the evidence
   section. Do not duplicate a label across the two files — `sphinx-build -W`
   fails on a duplicate label.

4. **No claim lost.** Every tagged paragraph in the pre-split file must appear
   in the main chapter or the evidence file. The checker compares against the
   post-reorg commit, so it measures the split only. Moving a paragraph
   verbatim into the evidence file satisfies it; rewriting it does not.

5. **Every `##` section of the pre-split file ends up somewhere.** The evidence
   sections are new; the main chapter keeps its structure. A `##` section that
   was mostly measurement (the UNKNOWN register, a "what this chapter does not
   establish", a provenance table) moves to the evidence file wholesale.

6. **Relative links in an evidence file need `../`.** Evidence files are one
   directory deeper: `../examples/...`, `../notes/...`, `../timings/...`.

7. **The main chapter's preamble** keeps its kind tag and evidence pointer:
   `**Evidence:** {doc}`evidence/NN-slug``.

## The checks

```bash
# from the repo root
python3 tools/check_split.py     # the split gate (4 checks)
bash /tmp/build.sh               # sphinx-build -W (zero warnings)
```

`check_split.py` reports per chapter. A chapter is done when:

- `[OK] no evidence in main` has no line naming your chapter
- `[OK] evidence referenced`
- `[OK] no claim lost`
- `[OK] pointers resolve`

## A worked example

`08-profiling.md` had 15 basis tags and 542 lines. The split produced:

- `evidence/08-profiling.md` — 10 `(ev-...)` sections, 491 lines: the marker and
  duration measurements, the profiling-setup measurements, the identity-failure
  table, the chain's legs, the region→recipe measurements, the ordinal-name
  mappings, the activity-mode table, the worked example, the traps, the backend
  metrics keys, and the "what this chapter does not establish" register.
- `08-profiling.md` — 542 lines, 0 basis tags, 10 `{numref}`Evidence %s <ev-...>``
  pointers in place of the measurements, and every `sec-` label kept.

## What to keep in the main chapter

The rules and the model, stated in prose without the measurement that produced
them — e.g. "the overlap is **between** the four MME tids, not within one, so the
MME global union is a defensible duration" stays; the 4.14× / 1.04× numbers move.

The API signatures, the env-var names, the error-message text, the tables that
are *structure* (the chain's legs, the hole-width classes, the activity-mode
decision) stay. The tables that are *measurements* (the achieved-rate table, the
activity comparison table) move.

A pointer is one line: `**Measurements:** … — {numref}`Evidence %s <ev-...>`.`.
Do not leave a tag on a pointer line.

## A trap: `{doc}` from inside `evidence/`

`{doc}` targets resolve relative to the current document. From inside `evidence/`, a
`{doc}`evidence/01-hardware`` resolves to `evidence/evidence/01-hardware` and fails the build with
`unknown document`. Use a **root-relative** target: `{doc}`/evidence/01-hardware``. (A `{numref}`
to a label has no such problem — labels are global.)

## Registers keep their `sec-` label in the evidence file

The UNKNOWN / dead-end registers are `##` sections that moved to the evidence file
wholesale, and they keep their `sec-` label there (labels are global, so the
references from other chapters and the TLDR still resolve). This is the one case
where a `sec-` label lives in an evidence file; a reviewer should not flag it.

## Review checklist

- `python3 tools/check_split.py` → 4/4 OK
- `bash tools/build_manual.sh main` → exit 0
- no duplicate labels anywhere (392 labels, 0 duplicates)
- every `ev-` label is referenced from a main chapter (0 orphans)
- the TLDR stays under 10,000 tokens and carries no sourced numbers
- `python3 tools/report_unpointed.py` → the advisory list of numeric paragraphs
  in main chapters with no pointer (structural numbers are expected there)
