# Manual refactor — handoff 1

> **HISTORICAL — superseded.** This note records the state *before* the refactor ran and
> describes the old 10-chapter layout (`01-basics` … `09-tpc-kernels`). The reorganisation,
> the split and the renumbering have since been done; see the commits on
> `refactor/manual-structure` and the current `README.md` / `index.md` for the live structure.
> Kept for the record of what was decided and why. Do not follow its file names.

**State as of 2026-12-22.** The manual is mid-refactor: the Sphinx/MyST tooling is in place and
the cross-reference migration has been run, but the **content split (main chapter vs evidence) and
the chapter reorganisation have not started**. Everything below is uncommitted working-tree state
on `main` at `8616645`.

---

## 1. What the refactor is for

Two goals, agreed with @nat:

1. **Separate conceptual/factual information from measurements and references.** Each topic gets a
   *main chapter* (concept, model, rules, API signatures, sparse pointers) and an *evidence file*
   (`evidence/NN-topic.md`: measurements, provenance tables, source reads, experiment narratives,
   UNKNOWN/dead-end registers).
2. **Reorganise the book into a layer stack + a method part**, and stop hand-maintaining section
   numbers.

### Agreed structure (6 layer + 6 method)

**Part I — Reference (bottom-up)**

| # | chapter | source material |
|---|---|---|
| 01 | Hardware | `01-basics` §1.1, §1.2, §1.5–§1.8, §1.10, §1.11; `07-sram` §7.1, §7.2, §7.4, §7.5, §7.7 |
| 02 | TPC | `04-execution-model` (all); `09-tpc-kernels` device side, `tpc-clang`, shipping; `01-basics` §1.1 TPC |
| 03 | MME + DMA | `01-basics` §1.1, §1.2, §1.6, §1.7; `03-porting` §3.3, §3.4 |
| 04 | SCAL | **stub** — pointer to `notes/gaudirun-scout-report.md`; seed from `01-basics` §1.2/§1.8, `08-compilation` §8.5 |
| 05 | Synapse | `08-compilation` §8.1–§8.7, §8.9; `01-basics` §1.4; `02-regions` §2.4 |
| 06 | PyTorch | `08-compilation` §8.2, §8.3, §8.8, §8.10; `01-basics` §1.4; `02-regions` §2.5 |

**Part II — Method (top-down)**

| # | chapter | source material |
|---|---|---|
| 07 | Overlap and submission structure | `02-regions` (the method core: overlap law, placement, recipe boundaries, the MAX rule, region strategy, validity gate, measurement discipline) |
| 08 | Profiling | `05-profiling` (workflow) + a profiler-API reference subsection |
| 09 | Iteration | `06-fast-iteration` |
| 10 | Porting | `03-porting` minus §3.4, §3.7 |
| 11 | Quantization | `03-porting` §3.4 |
| 12 | Multi-device | `03-porting` §3.7 + an HCCL reference subsection |

**Three kinds of content, not two** — @nat's refinement: *Reference* (factual platform/API docs:
hardware constants, engine models, API signatures, knobs, error codes), *Method* (debatable
recommendations and workflows), *Evidence* (measurements, provenance, source reads, experiments,
UNKNOWN/dead-end registers). Each chapter carries a kind tag in the README and its header. HCCL and
the profiler API are **reference**, not method.

**"Regions" is a misnomer.** The old ch 2 is four things: definitions (→ PyTorch/Synapse reference),
scheduler facts (→ Synapse reference), method (→ ch 07), evidence/tooling (→ `evidence/`). The
region itself is just a dynamo FX graph and does not need a chapter.

### Decisions already made

- **Renumber freely.** The "the manual appends; it does not renumber" policy is dropped (it appears
  in `04-execution-model.md:23`, `08-compilation.md:34`, `09-tpc-kernels.md:16` — remove those
  paragraphs when the renumber happens).
- **SCAL chapter is a stub** pointing at `notes/gaudirun-scout-report.md`; content is a separate
  task after the structure lands.
- **Tooling: Sphinx + MyST-Parser** (chosen over Quarto/mdBook/MkDocs because `sphinx-build -W`
  fails hard on a broken ref and `{numref}` renders the section number automatically).

---

## 2. What is done (uncommitted, on `main`)

### 2.1 Sphinx scaffolding

- **`conf.py`** — MyST parser, `numfig = True`, `numfig_secnum_depth = 2`, `root_doc = "index"`,
  excludes `_build`, `AGENTS.md`, `**/__pycache__`.
- **`index.md`** — the toctree: `00-tldr` unnumbered under "Start here"; `01-basics` …
  `09-tpc-kernels` under `:numbered:` "Chapters"; hidden toctrees for README, notes, examples,
  timings.
- **`.gitignore`** — added `_build/`.

### 2.2 Cross-reference migration (done)

- **`tools/migrate_refs.py`** — the one-off migration script. It:
  - emits `(sec-slug)=` before every numbered heading and strips the number from the heading text;
  - rewrites `[§2.2](02-regions.md)` → `{numref}`sec-slug``, `[Chapter 4](04-…md)` → `{doc}`04-…``,
    bare `§2.2` → `{numref}`sec-slug``, `§2.5.1b` → `{numref}`sec-slug` (b)`;
  - leaves **external** `§` refs alone (a `§` whose preceding context is a backticked path/filename,
    a `notes/` or `timings/` link, or a bare name like `hpu_isolation`), resetting that context at a
    sentence boundary or a `Chapter N` / `ch N` phrase; never touches inline code spans.
- **Result**: 238 section labels; ~755 `{numref}`; ~50 `{doc}`; 154 external `§` refs left intact.
  The only remaining manual-looking `§` is the intentional meta-reference in `03-porting.md`
  ("a bare `§7` or `§4.4` … false-fails").
- **H1s** stripped of chapter numbers (`# Chapter 1 — Gaudi/HPU Basics` → `# Gaudi/HPU Basics`).
- **`ch N` / `Chapter N`** prose refs rewritten to `{doc}`NN-name`` (or dropped when followed by a
  `{numref}`).
- **`README.md`** refs migrated too.
- **Build**: `sphinx-build -b html -W --keep-going . /tmp/_build` → **exit 0, zero warnings**.

### 2.3 Small fixes made along the way

- `notes/aaron-hardware-model.md` and `notes/josephur-softmax-bug.md` got an H1 (they started at H2
  / with no heading, which Sphinx warns about).
- `05-profiling.md` and `timings/ds41-flash-1cat/replication.md`: two code fences mislabelled
  `python`/`json` → `text` (Sphinx highlighting warnings).
- `01-basics.md`, `02-regions.md`, `03-porting.md`, `09-tpc-kernels.md`, `README.md`: directory
  links `examples/01-basics/` → `examples/01-basics/README.md` (Sphinx cannot link a directory).
- `03-porting.md` and `05-profiling.md`: two `§` refs inside code fences replaced with prose
  ("see the bandwidth section" / "see the export-bug section").
- `04-execution-model.md`: `({numref}`…`, §7)` → `(§3.1, §7)` (an external report ref).
- `07-sram.md`: `§4's VLIW-bundle point` → `{numref}`sec-the-cost-currency-is-the-bundle-not-the-instruction`'s`.

### 2.4 How to build

```bash
# one-time
export UV_CACHE_DIR=/tmp/uvcache
uv venv /tmp/sphinxvenv
uv pip install --python /tmp/sphinxvenv/bin/python sphinx myst-parser

# build (fails on any broken ref)
cd /home/nat/Documents/g2-opt-manual
/tmp/sphinxvenv/bin/sphinx-build -b html -W --keep-going . /tmp/_build
```

`/tmp/build.sh` wraps that and prints the warnings. **Note**: the venv lives in `/tmp` and does not
survive a space reset — recreate it with the two `uv` commands above.

---

## 3. What is NOT done

### 3.1 The content split (the main remaining work)

Nothing has been moved yet. The chapters are still the old 10, with their old content, just with
labels and `{numref}`s. The next step is the per-chapter split:

1. Create `evidence/NN-topic.md` with the measurements, provenance tables, source reads, experiment
   narratives, UNKNOWN/dead-end registers.
2. Rewrite `NN-topic.md` as the main chapter: concept, model, rules, API signatures, sparse
   `(E1.6)` pointers.
3. Move `## Provenance of every figure` to the evidence file.
4. Rename `examples/NN-*` to the new chapter number and update its README.

**Acceptance per chapter**: `sphinx-build -W` passes; no `MEASURED`/`source read` tag left in the
main chapter except a one-line pointer; every number in the main chapter has an `(E…)` pointer; the
evidence file contains every number the main chapter cites.

### 3.2 The reorganisation

The 6+6 structure above has not been applied. The old chapters still exist under their old names
and numbers. The renumber is now cheap (labels, not numbers), but the *content* moves are not.

### 3.3 The claim inventory

A per-section tag-count table was generated once (to `/tmp/colorful-wolf-root/claim-inventory.md`,
now lost with the `/tmp` reset) — regenerate it with a small script over the current files: for each
`(sec-…)=` label, count `MEASURED` / `source read` / `ASSUMED` / `INFERRED` / `UNKNOWN` in the
section body. It is the map the split follows.

### 3.4 Known pre-existing issues to fix during the refactor

- **7 notes referenced in chapters are missing from `notes/`**: `fp4-cm-major-route`,
  `intentional-specialization-params`, `interval-census`, `numeric-acceptance`, `picking-hpus`,
  `specialization-and-compile`, `wall-bound`. Either create them or drop the refs.
- **`notes/gaudirun-scout-report.md`** and **`notes/int64-on-hpu.md`** are untracked (new).
- **`tools/__pycache__/`** is untracked — add to `.gitignore` or remove.
- **`README.md`** still describes the old 10-chapter structure and the old "~lines" table; it needs
  rewriting for the new structure.
- **`00-tldr.md`** still points at the old chapter numbers via `{doc}`/`{numref}` (which now resolve
  correctly, but the prose says "ch 1", "ch 2" in places — check after the renumber).
- **`AGENTS.md`** says the TLDR must stay under 10,000 tokens and carry no sourced numbers — keep
  that when rewriting it.

---

## 4. Suggested next steps

1. **Commit the tooling + migration** as one commit on a branch (`refactor/manual-structure`), so
   the mechanical part is safe before the content moves.
2. **Regenerate the claim inventory** and use it to plan the split per chapter.
3. **Do the split chapter by chapter** (parallelisable across programmer minions): one minion per
   chapter, each producing `evidence/NN-topic.md` + the rewritten main chapter, gated on
   `sphinx-build -W`.
4. **Apply the 6+6 reorganisation** (move sections to the new chapters, rename files, update
   `index.md` toctree, rename `examples/` dirs).
5. **Rewrite `README.md` and `00-tldr.md`** for the new structure.
6. **Independent review** (reviewer minion): link integrity, no orphaned claims, no number in a main
   chapter without an evidence pointer, TLDR token budget, evidence files actually contain the
   provenance.

---

## 5. File map (current working tree)

| path | state |
|---|---|
| `conf.py`, `index.md` | new, untracked — Sphinx config + toctree |
| `tools/migrate_refs.py` | new, untracked — the migration script (keep for reference; do not re-run on migrated files) |
| `00-tldr.md` … `09-tpc-kernels.md` | modified — labels + `{numref}`/`{doc}`, H1s stripped |
| `README.md` | modified — refs migrated |
| `notes/aaron-hardware-model.md`, `notes/josephur-softmax-bug.md` | modified — H1 added |
| `timings/ds41-flash-1cat/replication.md` | modified — code fence label |
| `notes/gaudirun-scout-report.md`, `notes/int64-on-hpu.md` | new, untracked |
| `.gitignore` | modified — `_build/` |
| `examples/`, `experiments/`, `timings/` | unchanged |
