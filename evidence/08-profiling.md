# Evidence — Profiling

This is the evidence file for {doc}`08-profiling`. It carries the measurements, provenance tables,
source reads, experiment narratives, and the UNKNOWN / dead-end registers that the main chapter
cites. Every number in the main chapter has a pointer here.

(sec-what-this-chapter-does-not-establish-2)=
## What this chapter does not establish

| # | open | what would settle it |
|---|---|---|
| 1 | ~~**A key for region → recipe.**~~ **CLOSED on a patched bridge, OPEN on stock.** Two small edits make it a key join — verified on a three-block program **and on a 40-layer MoE** ({numref}`sec-the-real-model-40-layers-256-experts-89-4-attributed`). On a stock installation it is still a pairing that fails on a real model. | — **done** on the patched bridge. The stock path stays open, and is why the fallbacks remain in the tool. |
| ~~1a~~ | ~~**The one-to-many case is untested on a real model.** {numref}`sec-the-real-model-40-layers-256-experts-89-4-attributed`'s run was 1:1.~~ **CLOSED — RESOLVED 2026-10-24, and the 1:1 run was the unrepresentative one.** On a parallel port's DSv4.1-Flash at **bs = 1 / 2 / 3**: **70 / 70 / 63 compile ids**, of which **3 / 2 / 1 compile ids carried more than one recipe**, and **1 / 1 / 0 recipes were shared by more than one compile id**. So the mapping is **not 1:1**, it **varies with batch size**, and Qwen's 23-ids-to-23-recipes ({numref}`sec-the-real-model-40-layers-256-experts-89-4-attributed`) is a property of that run, not of the chain. **The tool handles both directions — but quote the shape of the mapping with every result**, because a 1:1 run cannot distinguish *handled* from *hidden*. | — **done.** What remains open is 1c (the chain on this model, from our own arm). |
| 1b | **33 compile ids, 23 mapped** in {numref}`sec-the-real-model-40-layers-256-experts-89-4-attributed` — the other 10 launched no recipe the tool matched. | Per-compile-id inspection of those 10: the compile metric ({numref}`sec-two-more-keys-available-from-the-backend-metrics`) plus the dump set should say whether they compiled nothing, compiled to a recipe the dumper missed, or ran only eager work. |
| 1c | **The chain has not been run on DeepSeek V4 Flash** — the port this manual is mostly about. Qwen proves the mechanism; it does not prove it on the model that matters here. | The same run shape as {numref}`sec-the-real-model-40-layers-256-experts-89-4-attributed`, on DSv4, at a batch size where its 121 compile ids and 110 recipes actually diverge. |
| 2 | **Whether the compile-time metric can carry the compile id.** `graph_compilation.recipe` carries the graph name and duration, not the compile id. | Read the metric per compile — reset and re-read around a single region — and check whether a compile id is derivable; or ask the vendor. |
| 3 | **`recipeId` == `recipe_debug_id` in general.** Established for this build and one run (three recipes, all matching). | A run where the two disagree, or the header documented. |
| 4 | **Attribution of eager-placed nodes.** A node placed `eager` runs outside every recipe and emits no `LaunchRecipe` ({numref}`sec-the-objects-and-the-one-word-that-matters`), so it has a device event and no recipe. | Count them explicitly and report the residual rather than folding it into a recipe. |
| 5 | **The cost of `TORCH_TRACE` in wall time** (as opposed to the ~450 MB/arm of disk). | A timed A/B with and without it on the same arm. |

---

**Tagging convention** as throughout: **MEASURED** / **ASSUMED** / **INFERRED** / **UNKNOWN**, see
`README.md`. The figures in this chapter are from one 4-AIP Gaudi 2 container, torch 2.13.0 /
Habana 1.24.2, driver 1.24.2 — and the export bug in {numref}`sec-an-export-bug-on-this-build-and-a-second-one-that-we-suspect` is **version-specific** (reported
upstream as `HabanaAI/gaudi-pytorch-bridge` issue 23); check it before assuming the workaround is
still needed. {numref}`sec-an-export-bug-on-this-build-and-a-second-one-that-we-suspect` also records a **retracted** claim, deliberately kept visible.
