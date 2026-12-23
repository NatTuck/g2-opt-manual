#!/usr/bin/env python3
"""Rewrite {doc}`old-name` refs to the new chapter filenames.

The old chapters split across the new ones, so each old name maps to the new
chapter that now owns the material the ref was pointing at. The mapping is
per-old-name; the few refs that pointed at a *different* new chapter are
handled by the OVERRIDES table (keyed by the new file + the old name).
"""
import re
import glob
import os

# old doc name -> new doc name (the primary new home of that material)
DOC_MAP = {
    "00-tldr": "00-tldr",
    "01-basics": "01-hardware",
    "02-regions": "07-overlap",
    "03-porting": "10-porting",
    "04-execution-model": "02-tpc",
    "05-profiling": "08-profiling",
    "06-fast-iteration": "09-iteration",
    "07-sram": "01-hardware",
    "08-compilation": "05-synapse",
    "09-tpc-kernels": "02-tpc",
}

# (new_file, old_name) -> new_name, for refs that point at a different new chapter
OVERRIDES = {
    # 06-pytorch: "the bridge's behaviour ... {doc}`08-compilation` develops this"
    # -> the dynamic-shapes material is in 06-pytorch
    ("06-pytorch.md", "08-compilation"): "06-pytorch",
}

FILES = sorted(glob.glob("0*.md")) + sorted(glob.glob("1*.md")) + sorted(glob.glob("evidence/*.md")) + ["README.md"]


def main():
    changed = 0
    for path in FILES:
        if not os.path.exists(path):
            continue
        text = open(path).read()
        orig = text

        def repl(m):
            old = m.group(1)
            new = OVERRIDES.get((path, old), DOC_MAP.get(old, old))
            return "{doc}`" + new + "`"

        text = re.sub(r"\{doc\}`([^`]+)`", repl, text)
        if text != orig:
            open(path, "w").write(text)
            changed += 1
            print(f"rewrote {path}")
    print(f"{changed} files changed")


if __name__ == "__main__":
    main()
