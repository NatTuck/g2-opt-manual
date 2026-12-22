#!/usr/bin/env python3
"""HISTORICAL — validates the map against the PRE-REORG 10-chapter files.

The reorg (tools/reorg.py) has been run and the old files are gone, so this
script now reports every map entry as "stale". It is kept for the record: the
map itself (tools/chapter_map.py) is still the authoritative record of which
old section went to which new chapter.

Validate that tools/chapter_map.py assigns every section exactly one owner.

Walks the current 0*.md files, finds every `##` heading (with its optional
`(sec-...)=` label), and checks it appears in the map. Reports:
  - sections in the files but not in the map (unassigned)
  - labels in the map but not in the files (stale)
  - duplicate assignments
"""
import re
import sys
import glob
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chapter_map as cm


def scan():
    """Return list of (file, label_or_None, heading_text)."""
    out = []
    for f in sorted(glob.glob("0*.md")):
        if f == "00-tldr.md":
            continue  # the TLDR is rewritten separately, not reorganised
        lines = open(f).read().splitlines()
        for i, l in enumerate(lines):
            if not l.startswith("## "):
                continue
            label = None
            if i > 0:
                m = re.match(r"^\((sec-[^)]+)\)=$", lines[i - 1])
                if m:
                    label = m.group(1)
            out.append((f, label, l[3:].strip()))
    return out


def main():
    sections = scan()
    errors = []
    seen_labels = set()
    seen_unlabeled = set()

    for f, label, heading in sections:
        if label:
            seen_labels.add(label)
            if label not in cm.SECTION_OWNER:
                errors.append(f"UNASSIGNED label: {label}  ({f} :: {heading})")
        else:
            key = f"{f}::{heading}"
            seen_unlabeled.add(key)
            if key not in cm.UNLABELED_OWNER:
                errors.append(f"UNASSIGNED unlabeled: {key}")

    for label in cm.SECTION_OWNER:
        if label not in seen_labels:
            errors.append(f"STALE label in map (not in files): {label}")
    for key in cm.UNLABELED_OWNER:
        if key not in seen_unlabeled:
            errors.append(f"STALE unlabeled in map (not in files): {key}")

    # duplicate check: a label can only appear once in the files
    from collections import Counter
    c = Counter(l for _f, l, _h in sections if l)
    for label, n in c.items():
        if n > 1:
            errors.append(f"DUPLICATE label in files: {label} x{n}")

    print(f"sections scanned: {len(sections)}")
    print(f"labeled: {len(seen_labels)}  unlabeled: {len(seen_unlabeled)}")
    print(f"map entries: {len(cm.SECTION_OWNER)} labeled + {len(cm.UNLABELED_OWNER)} unlabeled")
    if errors:
        print(f"\n{len(errors)} problem(s):")
        for e in errors:
            print("  " + e)
        return 1
    print("\nOK — every section has exactly one owner.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
