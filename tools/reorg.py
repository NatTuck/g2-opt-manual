#!/usr/bin/env python3
"""Reorganise the manual into the 6+6 structure.

A PURE MOVE: every `##` section (with its `###` subsections) is copied verbatim
to the file its owner in tools/chapter_map.py names. No prose is edited here.

Outputs:
  NN-slug.md            main chapter (sections owned by int N)
  evidence/NN-slug.md   evidence file (sections owned by "ev-NN")
  /tmp/.../preambles.md the old chapter preambles, for writing new ones by hand

Run from the repo root. Idempotent: re-running overwrites the outputs.
"""
import re
import os
import sys
import glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chapter_map as cm

OLD_FILES = [
    "01-basics.md",
    "02-regions.md",
    "03-porting.md",
    "04-execution-model.md",
    "05-profiling.md",
    "06-fast-iteration.md",
    "07-sram.md",
    "08-compilation.md",
    "09-tpc-kernels.md",
]


def parse_file(path):
    """Return (preamble_lines, [section_dict, ...]).

    A section starts at its `(sec-...)=` label line if present, else at its
    `## ` heading. It runs to the line before the next section's start.
    """
    lines = open(path).read().splitlines()
    starts = []
    for i, l in enumerate(lines):
        if l.startswith("## "):
            label = None
            start = i
            if i > 0:
                m = re.match(r"^\((sec-[^)]+)\)=$", lines[i - 1])
                if m:
                    label = m.group(1)
                    start = i - 1
            starts.append((start, label, l[3:].strip()))

    if not starts:
        return lines, []

    preamble = lines[: starts[0][0]]
    sections = []
    for idx, (start, label, heading) in enumerate(starts):
        end = starts[idx + 1][0] if idx + 1 < len(starts) else len(lines)
        body = lines[start:end]
        # strip trailing blank lines and a trailing `---` separator
        while body and body[-1].strip() in ("", "---"):
            body.pop()
        sections.append(
            {
                "label": label,
                "heading": heading,
                "lines": body,
                "source": path,
            }
        )
    return preamble, sections


def owner_of(sec):
    if sec["label"]:
        return cm.SECTION_OWNER[sec["label"]]
    key = f"{sec['source']}::{sec['heading']}"
    return cm.UNLABELED_OWNER[key]


def main():
    os.makedirs("evidence", exist_ok=True)

    # collect sections per owner, preserving source order
    by_owner = {}
    preambles = {}
    for path in OLD_FILES:
        preamble, sections = parse_file(path)
        preambles[path] = preamble
        for sec in sections:
            owner = owner_of(sec)
            by_owner.setdefault(owner, []).append(sec)

    # write the preambles to a scratch file for reference
    scratch = "/tmp/strong-cod-root/preambles.md"
    with open(scratch, "w") as fh:
        for path in OLD_FILES:
            fh.write(f"\n\n===== {path} =====\n\n")
            fh.write("\n".join(preambles[path]))

    # write main chapters and evidence files
    for num, slug, title, kind in cm.CHAPTERS:
        main_secs = by_owner.get(num, [])
        ev_secs = by_owner.get(f"ev-{num:02d}", [])

        # main chapter
        out = [f"# {title}", ""]
        out.append(f"<!-- kind: {kind} -->")
        out.append("")
        for sec in main_secs:
            out.extend(sec["lines"])
            out.append("")
            out.append("---")
            out.append("")
        # drop the trailing separator
        while out and out[-1] in ("", "---"):
            out.pop()
        out.append("")
        with open(cm.main_filename(num), "w") as fh:
            fh.write("\n".join(out))

        # evidence file
        ev_out = [f"# Evidence — {title}", ""]
        ev_out.append("<!-- kind: evidence -->")
        ev_out.append("")
        if not ev_secs:
            ev_out.append(
                "No evidence has been split out for this chapter yet."
            )
            ev_out.append("")
        for sec in ev_secs:
            ev_out.extend(sec["lines"])
            ev_out.append("")
            ev_out.append("---")
            ev_out.append("")
        while ev_out and ev_out[-1] in ("", "---"):
            ev_out.pop()
        ev_out.append("")
        with open(cm.evidence_filename(num), "w") as fh:
            fh.write("\n".join(ev_out))

    # report
    total = 0
    for num, slug, title, kind in cm.CHAPTERS:
        m = len(by_owner.get(num, []))
        e = len(by_owner.get(f"ev-{num:02d}", []))
        total += m + e
        print(f"ch {num:2d} {slug:14s} main={m:2d}  evidence={e:2d}")
    print(f"total sections written: {total}")
    print(f"preambles saved to {scratch}")


if __name__ == "__main__":
    main()
