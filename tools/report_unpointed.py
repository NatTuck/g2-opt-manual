#!/usr/bin/env python3
"""Report numeric claims in a main chapter that carry no evidence pointer.

This is advisory, not a gate: a main chapter legitimately contains structural
numbers (a table of hole-width classes, an API constant, a worked example's
own arithmetic). What it catches is a *measurement* that was left behind in the
main chapter with no pointer to the evidence that owns it.

Run from the repo root. Prints one line per unpointed paragraph per chapter.
"""
import re
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chapter_map as cm

# a number with a unit is the signal: a bare integer is usually structural
NUM = re.compile(
    r"\d[\d,]*\.?\d*\s*"
    r"(%|ms|µs|us|ns|GB/s|MB/s|TB/s|TFLOP|GB|MB|MiB|GiB|KB|KiB|B\b|×)"
)

POINTER = re.compile(r"\{numref\}|\{doc\}")


def paragraphs(text):
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def main():
    total = 0
    for num, slug, title, kind in cm.CHAPTERS:
        path = cm.main_filename(num)
        if not os.path.exists(path):
            continue
        text = open(path).read()
        hits = []
        for p in paragraphs(text):
            if not NUM.search(p):
                continue
            if POINTER.search(p):
                continue
            # skip code blocks and headings
            first = p.splitlines()[0]
            if first.startswith(("```", "#", "|")):
                continue
            hits.append(p)
        if hits:
            print(f"=== {path}: {len(hits)} numeric paragraph(s) with no pointer ===")
            for p in hits:
                print("   " + " ".join(p.split())[:160])
            total += len(hits)
    print(f"\n{total} numeric paragraph(s) with no pointer, across the manual")
    return 0


if __name__ == "__main__":
    sys.exit(main())
