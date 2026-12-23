#!/usr/bin/env python3
"""One-off migration: numbered headings -> MyST labels, §N.M refs -> {numref}.

For every numbered heading (`## 2.2 Title`) emit a MyST label `(sec-slug)=`
and strip the number from the heading text (Sphinx numbers sections).

Then rewrite cross-references:
  [§2.2](02-regions.md)              -> {numref}`sec-slug`
  [Chapter 4 §4.2.8](04-...md)       -> {numref}`sec-slug`
  [§7](07-sram.md)                   -> {doc}`07-sram`
  [Chapter 4](04-execution-model.md) -> {doc}`04-execution-model`
  bare §2.2                          -> {numref}`sec-slug`
  bare §2.5.1b                       -> {numref}`sec-slug` (b)

A § ref is *external* (left alone) when the nearest preceding context on the
same line is an external document token — a backticked path/filename, a
markdown link into notes/ or timings/, or a bare name like `hpu_isolation`.
That context is reset by a sentence boundary or a `Chapter N` / `ch N`
phrase. Refs inside inline code spans are never rewritten.
"""
import re
import glob
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHAPTERS = sorted(glob.glob(os.path.join(ROOT, "0[0-9]-*.md")))

HEAD_RE = re.compile(r"^(#{2,4})\s+(\d+(?:\.\d+)*[a-z]?)\s+(.*)$")


def slugify(text):
    t = text.lower()
    t = re.sub(r"[`*_]", "", t)
    t = re.sub(r"[^a-z0-9]+", "-", t)
    t = t.strip("-")
    return t[:60].strip("-")


def build_section_map():
    secs, used = {}, set()
    for path in CHAPTERS:
        fname = os.path.basename(path)
        for ln in open(path, encoding="utf-8"):
            m = HEAD_RE.match(ln.rstrip("\n"))
            if not m:
                continue
            num, title = m.group(2), m.group(3).strip()
            base = "sec-" + slugify(title)
            label, i = base, 2
            while label in used:
                label = f"{base}-{i}"
                i += 1
            used.add(label)
            secs[num] = (fname, label, title)
    return secs


# An external document token: something that names another document.
EXT_TOKEN_RE = re.compile(
    r"""
    (`[^`]*?\.md`                    # `notes/foo.md`, `REPORT.md`
     |`[^`]*?/`                      # `Archive/.../task/`
     |`[^`]*?\.py`                   # `scale_hist.py`
     |\[[^\]]*\]\(notes/[^)]*\)      # [note](notes/x.md)
     |\[[^\]]*\]\(timings/[^)]*\)    # [timings](timings/...)
     |\bnotes\s+§                    # "notes §2b"
     |\b(?:hpu_isolation|hls_module_id|1cat|OCP|specification|VERDICT|AUDIT)\b
    )
    """,
    re.X,
)

# A sentence boundary: punctuation followed by whitespace then a capital or
# formatting char. Resets the external context.
SENT_BREAK_RE = re.compile(r"[.!?;]\s+(?=[A-Z*_\[\(|#>])")

# A phrase that re-anchors to the manual.
MANUAL_RE = re.compile(r"\b(?:Chapter|chapter|ch)\s+\d+\b")

LINK_RE = re.compile(r"\[([^\]]*)\]\(([0-9][0-9]-[a-z-]*\.md)(#[^)]*)?\)")
REF_RE = re.compile(r"§(\d+(?:\.\d+)*[a-z]?)")


def rewrite_line(line, secs, unresolved, fname):
    """Rewrite one non-code line. Returns the new line."""
    parts = re.split(r"(`[^`]*`)", line)
    out = []
    ext_ctx = False

    for part in parts:
        if part.startswith("`") and part.endswith("`") and len(part) >= 2:
            # inline code span: never rewritten; may set external context
            if EXT_TOKEN_RE.search(part) or ".md" in part or "/" in part:
                ext_ctx = True
            out.append(part)
            continue

        # markdown links to chapter files -> {numref} or {doc}
        def link_sub(m):
            label_text, target = m.group(1), m.group(2)
            sm = re.search(r"§(\d+(?:\.\d+)*[a-z]?)", label_text)
            if sm:
                num = sm.group(1)
                if num in secs:
                    return "{numref}`%s`" % secs[num][1]
                if num.isdigit():
                    return "{doc}`%s`" % target[:-3]
                unresolved.append((fname, target, num, label_text))
                return m.group(0)
            return "{doc}`%s`" % target[:-3]

        part = LINK_RE.sub(link_sub, part)

        # walk the segment, tracking external context
        buf = []
        i = 0
        while i < len(part):
            m = EXT_TOKEN_RE.match(part, i)
            if m:
                ext_ctx = True
                buf.append(m.group(0))
                i = m.end()
                continue
            m = SENT_BREAK_RE.match(part, i)
            if m:
                ext_ctx = False
                buf.append(m.group(0))
                i = m.end()
                continue
            m = MANUAL_RE.match(part, i)
            if m:
                ext_ctx = False
                buf.append(m.group(0))
                i = m.end()
                continue
            if part[i] == "§":
                m = REF_RE.match(part, i)
                if m:
                    num = m.group(1)
                    if num in secs:
                        buf.append("{numref}`%s`" % secs[num][1])
                        i = m.end()
                        continue
                    if len(num) > 1 and num[-1].isalpha() and num[:-1] in secs:
                        buf.append("{numref}`%s` (%s)" % (secs[num[:-1]][1], num[-1]))
                        i = m.end()
                        continue
                    if not ext_ctx:
                        unresolved.append((fname, "bare", num,
                                           part[max(0, i - 60):i + m.end() + 30]))
            buf.append(part[i])
            i += 1
        out.append("".join(buf))
    return "".join(out)


def main():
    secs = build_section_map()
    print(f"sections: {len(secs)}")
    unresolved = []

    for path in CHAPTERS:
        fname = os.path.basename(path)
        lines = open(path, encoding="utf-8").read().split("\n")
        out = []
        in_code = False
        for ln in lines:
            if ln.startswith("```"):
                in_code = not in_code
                out.append(ln)
                continue
            if in_code:
                out.append(ln)
                continue
            m = HEAD_RE.match(ln)
            if m:
                num, title = m.group(2), m.group(3).strip()
                out.append(f"({secs[num][1]})=")
                out.append(f"{m.group(1)} {title}")
                continue
            out.append(rewrite_line(ln, secs, unresolved, fname))
        open(path, "w", encoding="utf-8").write("\n".join(out))
        print("rewrote", fname)

    print(f"\nunresolved: {len(unresolved)}")
    for u in unresolved:
        print("  ", u)


if __name__ == "__main__":
    main()
