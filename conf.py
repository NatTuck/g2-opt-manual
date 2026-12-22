# Sphinx configuration for the Gaudi 2 HPU Optimization Manual.
#
# The manual's source stays plain markdown (MyST). Cross-references are
# label-based so that chapters and sections can be renumbered or moved
# without editing a single reference:
#
#   (sec-overlap-law)=
#   ## The four-condition overlap law
#
#   ... see {numref}`sec-overlap-law` ...
#
# `sphinx-build -W` fails the build on any unresolved reference.

project = "Gaudi 2 HPU Optimization Manual"
author = "Nat Tuck"
copyright = "2026, Nat Tuck"
release = "draft"

extensions = [
    "myst_parser",
]

# MyST: enable the syntax the manual uses (tables, footnotes, etc.) and
# auto-generated heading anchors for in-page links.
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
    "tasklist",
    "attrs_inline",
    "attrs_block",
]
myst_heading_anchors = 3

source_suffix = {".md": "markdown"}
root_doc = "index"
exclude_patterns = [
    "_build",
    "AGENTS.md",
    "**/__pycache__",
    "tools",
]

# Section numbering: chapters are numbered by the toctree, sections by
# their heading level. `{numref}` renders the number, not the label.
numfig = True
numfig_secnum_depth = 2

html_theme = "alabaster"
html_title = project
html_static_path = []

nitpicky = False
suppress_warnings = []
