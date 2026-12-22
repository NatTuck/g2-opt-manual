#!/usr/bin/env python3
"""Check the main-chapter / evidence split.

`sphinx-build -W` catches broken refs; it does not catch a bad split. This
does. Four checks:

  1. NO EVIDENCE IN MAIN — a main chapter must not carry a basis tag
     (MEASURED / source read / ASSUMED / INFERRED / UNKNOWN) except on a
     line that is a pointer to the evidence file.
  2. EVERY EVIDENCE FILE IS REFERENCED — the main chapter must point at its
     evidence file.
  3. NO CLAIM LOST — every tagged paragraph in the pre-split chapter appears
     in either the new main chapter or the new evidence file.
  4. POINTERS RESOLVE — every {numref} in a main chapter that targets an
     evidence label is a real label in that chapter's evidence file.

Run from the repo root. Exit 0 = the split is clean.
"""
import re
import os
import sys
import glob
import subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chapter_map as cm

TAGS = ["MEASURED", "source read", "ASSUMED", "INFERRED", "UNKNOWN"]
TAG_RE = re.compile(r"\*\*(MEASURED|source read|ASSUMED|INFERRED|UNKNOWN)\b")
# A number with a unit — the signal that a paragraph carries a measurement.
NUM_RE = re.compile(
    r"\d[\d,]*\.?\d*\s*(%|ms|µs|us|ns|GB/s|MB/s|TB/s|TFLOP|GB|MB|MiB|GiB|KB|KiB|×)"
    r"|\d+(\.\d+)?\s*×"
)

# The post-reorg commit: the state the split starts from. The claim-lost check
# compares the current main+evidence against this, so it measures the *split*
# and not the reorg (which was verified lossless separately).
#
# NOTE: this ref must be reachable in the clone — CI uses `fetch-depth: 0`.
# In a shallow clone the check would silently skip every paragraph; it raises
# instead (see _require_ref).
POST_REORG_REF = "8301d0b"
OLD_FILES = [
    "01-basics.md", "02-regions.md", "03-porting.md", "04-execution-model.md",
    "05-profiling.md", "06-fast-iteration.md", "07-sram.md", "08-compilation.md",
    "09-tpc-kernels.md",
]


def read(path):
    return open(path).read()


def _require_ref():
    """Fail loudly if POST_REORG_REF is unreachable (e.g. a shallow clone).

    Without this, the claim-lost check would silently skip every paragraph and
    report OK — a green check that checked nothing.
    """
    try:
        subprocess.check_output(
            ["git", "rev-parse", "--verify", f"{POST_REORG_REF}^{{commit}}"],
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        raise SystemExit(
            f"check_split: cannot resolve {POST_REORG_REF}. The clone is shallow — "
            f"fetch full history (CI: actions/checkout with fetch-depth: 0)."
        )


def labels_in(text):
    return set(re.findall(r"^\((sec-[^)]+|ev-[^)]+)\)=$", text, re.M))


def numrefs_in(text):
    """Return the target labels of every {numref}, stripping any custom text.

    `{numref}`Evidence %s <ev-foo>`` targets `ev-foo`; `{numref}`sec-bar``
    targets `sec-bar`.
    """
    out = []
    for raw in re.findall(r"\{numref\}`([^`]+)`", text):
        m = re.search(r"<([^>]+)>\s*$", raw)
        out.append(m.group(1) if m else raw)
    return out


def paragraphs(text):
    """Split into blank-line-separated paragraphs."""
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def norm(s):
    """Normalise a paragraph for comparison.

    Refs are replaced by a placeholder so that rewriting a {doc}/{numref}
    (which the reorg and the prose-ref pass both do) does not read as a lost
    claim. Whitespace is collapsed.
    """
    s = re.sub(r"\{doc\}`[^`]+`", "{REF}", s)
    s = re.sub(r"\{numref\}`[^`]+`", "{REF}", s)
    s = re.sub(r"\{ref\}`[^`]+`", "{REF}", s)
    # normalise examples/ paths: the directory was renamed by chapter number
    s = re.sub(r"examples/[0-9]+-[a-z-]+", "examples/DIR", s)
    s = re.sub(r"\[([^\]]*)\]\(([^)]*)\)", r"[\1](PATH)", s)
    return re.sub(r"\s+", " ", s).strip()


def check_no_evidence_in_main():
    """Rule 1: no basis tag in a main chapter except on a pointer line."""
    problems = []
    for num, slug, title, kind in cm.CHAPTERS:
        path = cm.main_filename(num)
        if not os.path.exists(path):
            continue
        text = read(path)
        ev_labels = labels_in(read(cm.evidence_filename(num))) if os.path.exists(cm.evidence_filename(num)) else set()
        for i, line in enumerate(text.splitlines(), 1):
            m = TAG_RE.search(line)
            if not m:
                continue
            # a pointer line: it references an evidence label
            refs = numrefs_in(line)
            is_pointer = any(r in ev_labels for r in refs)
            if not is_pointer:
                problems.append(
                    f"{path}:{i}: tag **{m.group(1)}** in a main chapter "
                    f"(not a pointer to evidence): {line.strip()[:100]}"
                )
    return problems


def check_evidence_referenced():
    """Rule 2: the main chapter points at its evidence file."""
    problems = []
    for num, slug, title, kind in cm.CHAPTERS:
        main = cm.main_filename(num)
        ev = cm.evidence_filename(num)
        if not os.path.exists(main) or not os.path.exists(ev):
            continue
        text = read(main)
        ev_doc = ev[:-3]  # strip .md
        if f"{{doc}}`{ev_doc}`" not in text and f"{{doc}}`{ev}`" not in text:
            problems.append(f"{main}: does not reference its evidence file {ev}")
    return problems


def check_no_claim_lost():
    """Rule 3: every tagged paragraph in the post-reorg state survives the split.

    Compares the current main+evidence files against the same files at
    POST_REORG_REF (the pure-move commit), so it measures the *split* and not
    the reorg. A paragraph that moved from main to evidence still matches,
    because both files are concatenated.

    Matching is on a normalised prefix (the first 80 characters), so a prose
    edit later in the paragraph — a ref rewritten to a {doc} link, say — does
    not read as a lost claim. A paragraph that was actually dropped fails.

    A paragraph is checked if it carries a bold basis tag OR a number with a
    unit (the untagged-measurement case — main chapters carry no bold tags, so
    a tag-only rule would check almost nothing).

    For a *tagged* paragraph the whole prefix must survive (it is the claim).
    For an *untagged numeric* paragraph the test is token-based: every number
    it carried must still appear somewhere in main+evidence, so a reworded
    paragraph passes as long as its figures survive — but a deleted figure
    fails.
    """
    problems = []
    new_text = ""
    for num, slug, title, kind in cm.CHAPTERS:
        for p in (cm.main_filename(num), cm.evidence_filename(num)):
            if os.path.exists(p):
                new_text += "\n\n" + read(p)
    new_norm = norm(new_text)

    for num, slug, title, kind in cm.CHAPTERS:
        for p in (cm.main_filename(num), cm.evidence_filename(num)):
            try:
                old_text = subprocess.check_output(
                    ["git", "show", f"{POST_REORG_REF}:{p}"], text=True
                )
            except subprocess.CalledProcessError:
                continue
            for para in paragraphs(old_text):
                if TAG_RE.search(para):
                    key = norm(para)[:80]
                    if key not in new_norm:
                        problems.append(
                            f"CLAIM LOST from {p}: {norm(para)[:120]}"
                        )
                elif NUM_RE.search(para):
                    # token test: every number-with-unit must survive somewhere
                    toks = [m.group(0) for m in NUM_RE.finditer(para)]
                    flat_new = re.sub(r"\s+", " ", new_text)
                    gone = [t for t in toks
                            if re.sub(r"\s+", " ", t) not in flat_new]
                    if gone:
                        problems.append(
                            f"NUMBER LOST from {p}: {gone[:5]} in "
                            f"{norm(para)[:100]}"
                        )
    return problems


def check_pointers_resolve():
    """Rule 4: every {numref} in a main chapter targets a real label somewhere.

    A main chapter may reference any chapter's section, so the check is against
    the union of all labels in the manual. What it catches is a pointer to a
    label that no longer exists (e.g. one that was renamed or dropped).
    """
    problems = []
    all_labels = set()
    for num, slug, title, kind in cm.CHAPTERS:
        for p in (cm.main_filename(num), cm.evidence_filename(num)):
            if os.path.exists(p):
                all_labels |= labels_in(read(p))
    for num, slug, title, kind in cm.CHAPTERS:
        main = cm.main_filename(num)
        if not os.path.exists(main):
            continue
        for ref in numrefs_in(read(main)):
            if ref not in all_labels:
                problems.append(
                    f"{main}: {{numref}}`{ref}` targets no label in the manual"
                )
    return problems


def main():
    _require_ref()
    checks = [
        ("no evidence in main", check_no_evidence_in_main),
        ("evidence referenced", check_evidence_referenced),
        ("no claim lost", check_no_claim_lost),
        ("pointers resolve", check_pointers_resolve),
    ]
    total = 0
    for name, fn in checks:
        problems = fn()
        total += len(problems)
        status = "OK" if not problems else f"{len(problems)} problem(s)"
        print(f"[{status}] {name}")
        for p in problems[:20]:
            print("    " + p)
        if len(problems) > 20:
            print(f"    ... and {len(problems) - 20} more")
    print()
    if total:
        print(f"FAIL — {total} problem(s)")
        return 1
    print("PASS — the split is clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
