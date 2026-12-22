# Evidence — Synapse

This is the evidence file for {doc}`05-synapse`. It carries the measurements, provenance tables,
source reads, experiment narratives, and the UNKNOWN / dead-end registers that the main chapter
cites. Every number in the main chapter has a pointer here.

(sec-what-this-chapter-leaves-unknown-3)=
## What this chapter leaves UNKNOWN

Stated rather than omitted, per the manual's convention. Each entry says what would settle it.

| # | UNKNOWN | status | what would settle it |
|---|---|---|---|
| 1 | **Whether `NUM_BUFF` is 64 in 1.24.2** | **INFERRED** — 64 is one method at three settings of `HBM_GLOBAL_MEM_SIZE_MEGAS` on the **global** window (192/3, 768/12, 3072/48 MiB all give 64); 1.16 is `16`; the constant itself was not read in a 1.24.2 source drop | a 1.24.2 source drop, or disassembly of `getChunkSize` |
| 2 | **What sizes the *arc* window (127.5 MiB), and where its 1.5 MiB goes** | **UNKNOWN** — unaffected by `HBM_GLOBAL_MEM_SIZE_MEGAS`; no key found that moves it; 64 × `0x1F8000` = 126 MiB against a 127.5 MiB window, and the 1.16 terms that could explain the shortfall (`round_down(chunkSize, ALIGN)`; `m_size = size - (m_addr - addr)`) are not distinguishable from the log, which prints the *given* size in both fields | a 1.24.2 source drop, or a log line that prints `m_size` |
| 3 | **Whether the per-stream and total split of the logged sizes is exactly `Size × 3`** | **INFERRED** from the source's `Size × MaxNumOfComputeStreams` and the measured 3× scaling of the global window; not measured with a single compute stream | one probe restricted to one compute stream |
| 4 | **`synUpdateMemoryConsumption` (new in 1.24.2)** | **UNKNOWN** — absent from the 1.16 source; could be the missing per-recipe attribution hook | a 1.24.2 header, or a probe that calls it and reads the device total |
| 5 | **Steady-state launch cost for a multi-MB program** | **UNKNOWN** — every measured program is small enough that the fixed path dominates (103.6 ms first call, ~0.5–0.7 ms steady state, size-independent at 1 K vs 1 M elements) | one probe with a program large enough for PDMA bytes to show |
| 6 | **Whether MME descriptors have their own device allocation** | **INFERRED** that they ride the ECB/dynamic-blob path into ARC HBM: the only program-data registrations in 1.16 are TPC kernels, the TPC printf buffer and H2D/static tensors | a 1.24.2 source read, or a launch of an MME-heavy graph with the device total sampled before and after |
| 7 | **Whether `DeviceGaudi::releaseRecipeMemory` is reached at all** | **UNKNOWN** — the 1.16 tree has its definition and no caller; either it is reached through an interface not in that tree, or the Gaudi1 path leaks per-recipe memory until device teardown | a 1.24.2 source read, or a compile/launch/destroy loop watching the device total |
| 8 | **Whether a rebuilt kernel is served the *old* bytes** ({numref}`sec-the-disk-cache-s-key-cannot-see-your-build`) | **INFERRED** — the key is provably constant and the cache provably hits ({numref}`sec-there-is-an-escape-hatch-and-it-is-a-0-d-tensor`), but nobody has rebuilt a kernel and inspected which recipe came back. The earlier "the cache does not hit" reading was an artifact of `delete_on_init=true`, which wipes the directory at every process start ({numref}`sec-two-more-traps-in-the-same-configuration-string`) | rebuild the kernel with `delete_on_init=false`, launch the same graph, and inspect which `.recipe` is used and whether its bytes match the pre-rebuild file |
| 9 | **The bucketing rule for a structural `int`** ({numref}`sec-structural-ints-cannot-be-escaped`) | **UNKNOWN** — `x[:n] * 2` gave 3 recipes for `n = 1,2,3` and 4 for `n = 1…7`, with `n = 4,5,6` reusing `n = 3`; growth is real and not one-per-value | a sweep over a wide contiguous value range, recording which recipe each value lands on |
| 10 | **Whether a dynamic recipe is re-tiled, or only re-parameterised at the compiled maximum** ({numref}`sec-where-each-constraint-lives`) | **UNKNOWN** — and it is the question that decides usability: a 64×64×64 GEMM run at a 512×512×512 tiling would be exact and slow | per-size efficiency of a dynamic recipe against static-per-shape |
| 11 | **Whether an *unbounded* dynamic maximum is possible** | **expected no** — the compiler must size descriptors, the index space, data chunks and the workspace for the largest shape (8448 B dynamic against 256 B static) | a source read of the descriptor sizing, or a probe that omits `max` |

---

## Provenance of every figure

Every number in this chapter, with its source. "notes §n" is
[`notes/recipe-residency-and-memory-budget.md`](../notes/recipe-residency-and-memory-budget.md), whose
numbering this table tracks; "notes *Provenance*" is that file's unnumbered preamble. `file:line` is a
source read of the bridge source tree at 1.24.2 — the version the running process loads; Python paths
are the installed `python_packages/habana_frameworks`, C++ paths are relative to the bridge source root
— or of the clean 1.16 Synapse extraction (base `6de1f66`), flagged as 1.16 where it matters. Rows
whose source is another chapter are cross-references, not restatements.

| figure | source |
|---|---|
| A–D table: graphs / breaks / ops / recipes — A 1/0/1/1, B 1/0/3/1, C 2/1/3/2, D 1/0/3/1 | MEASURED — notes §7 |
| recipe filename `<graph hash>_<libs_env_hash>_syn1.24.2.79e284b`; middle field the constant `_a16fb581eee_` | MEASURED — notes §8.1; the three arms below |
| `hash64_file_content()` returns 0 for every file (shadowed `hashRes`) | source read — `cache_version.cpp:107,123,126-127,138` |
| `check_env_fo_hashing()` never matches (space-padded needles vs `NAME=VALUE`) | source read — `cache_version.cpp:141-172,150,165,170,208-215` |
| `libs_env_hash()` is `hash_combine` over 0; colon-list branch unreachable (exit 134) | source read — `cache_version.cpp:174-222`, `:184-198` |
| filename is the cache key; `PT_RECIPE_CACHE_IGNORE_VERSION` drops the suffix | source read — `hpu_recipe_cache.cpp:294-308,317,299-301` |
| three arms (stock lib / one byte appended / `DISABLE_TENSORS_PINNING=true`) → one identical filename | MEASURED — notes §8.1 |
| same filename and size (26,270 B), different md5 (`1ca32f92…` vs `a76dd872…`) | MEASURED — `md5sum` over two fresh runs' `.recipe` files (2026-11-13) |
| 8 recipes compiled+launched → 0.0 MiB device change | MEASURED — notes §2b |
| 24 recipes: device 96889.7 → 96889.7 MiB; host RSS 2104.6 → 2215.2 MiB (+110.6); ~4.6 MiB/recipe | MEASURED — notes §2c |
| disk 0 → 0.4 MiB / 9 files | MEASURED — notes §2c |
| `PT_HPU_RECIPE_CACHE_CONFIG` fields `path, delete_on_init, max_size_MB, allow_NFS`; default `",false,1024,false"` — an empty path, so the disk cache is **off** until you name a directory | source read — `bridge_config.py:71-86` (the four fields); `scripts/env_flags.yaml:96-97` (the default; `1024` at `:114` is a doc-comment example, not the default) |
| card HBM 98304 MiB (driver) / 97376 MiB = 95.09 GiB (Synapse) / 96895.2 MiB = 94.62 GiB (torch) / 768 MiB used at idle | MEASURED — notes §2b, re-run for this chapter with `hl-smi` and `torch.hpu.mem_get_info()` on 2026-11-13 |
| `torch.hpu.mem_get_info()` returns **bytes** (101601996800 = 96895.2 MiB) | MEASURED — re-run for this chapter |
| idle baseline ~768 MiB | MEASURED — `01-basics.md:394` |
| global window 192 MiB = 3 × 64; arc window 127.5 MiB (`0x7F80000`); ~161 MiB remainder; ~481 MiB total | MEASURED — notes §2b |
| chunk sizes `0x1F8000`, `0x300000`; **64** chunks, **global window only** | MEASURED + INFERRED — notes §2, §2a |
| 64 × `0x1F8000` = `0x7E00000` = 126 MiB against `0x7F80000`; 1.5 MiB never handed out | MEASURED arithmetic — notes §2a |
| `round_down(chunkSize, ALIGN = 128)`; `m_size = size - (m_addr - addr)` | source read, 1.16 — `arc_hbm_mem_mgr.cpp:44-48`, `arc_hbm_mem_mgr.hpp:36`, `hbm_global_mem_mgr.cpp:24-27` |
| `NUM_BUFF = 16` (1.16) | source read, 1.16 — `nbuff_allocator.hpp:28`; chunk `size / NUM_BUFF` at `hbm_global_mem_mgr.cpp:39-43` |
| `HBM_GLOBAL_MEM_SIZE_MEGAS` default 64 | source read, 1.16 — `habana_global_conf.cpp:594-598` |
| key ignored without `ENABLE_EXPERIMENTAL_FLAGS`; 256→768 MiB, total 96319.2 (−576); 1024→3072 MiB, total 91359.2 (−5536 ≠ 2880) | MEASURED — notes §2 |
| 4 GB-alignment workaround | source read, 1.16 — `device_scal.cpp:266-290` |
| `MaxNumOfComputeStreams = 3`; pools allocated `Size × 3` | source read, 1.16 — `scal_dev.hpp:58`, `device_scal.cpp:242-247` |
| `hbmSharedSize = 32 MiB` (1.16) | source read, 1.16 — `device_scal.hpp:126` |
| 103.6 ms first call (size-independent at 1 K and 1 M elements); ~0.5–0.7 ms steady state | MEASURED — notes §5 |
| ~50 ms dynamo + ~52 ms bridge ≈ 100 ms per new recipe; ~28 hours for a million | MEASURED — notes §2c |
| eager 29 ms vs compiled 0.356 ms = **81×** | MEASURED — {numref}`sec-the-gate-must-run-the-region-the-engine-runs` |
| one eager `y.copy_(x)` → 768 TPC kernel events, zero DMA events | MEASURED — `02-regions.md:1198` |
| eager mode still compiles each op: `synGraphCompile` is unconditional; `eager_mode_` only picks `synGraphCreateEager` and the recipe name | source read — `backend/synapse_helpers/graph.cpp:140-146,643,646,685` |
| `HABANA_PGM_LRU_MAX` 100 000 eager / 30 000 lazy | source read — notes §1 (bridge) |
| host threshold: gcfg default 0 disables the check; the bridge substitutes 90 at the first dynamic bucket | source read — `scripts/env_flags.yaml:428-430`, `misc_utils.cpp:32-34`, `hpu_recipe_cache.h:130` |
| eviction in 512 MiB chunks (`512LL * 1024 * 1024`) | source read — `hpu_habana_launch_op_pt.cpp:4211` |
| `RECIPE_CACHE_SIZE` 500 MiB / `RECIPE_CACHE_BLOCK_SIZE` 128 KiB; device HBM; Gaudi1 only | source read, 1.16 — `habana_global_conf.cpp:1121-1133`, `device_recipe_addresses_generator.cpp:139-160,219-260`, `recipe_cache_manager.cpp:40` |
| SCAL/Gaudi2 references the recipe cache nowhere; `RECIPE_CACHE_SIZE=262144` changes nothing | source read + MEASURED — notes §4 |
| `synGraphCompile` allocates no device memory; `madvise(MADV_DONTFORK)` rationale | source read, 1.16 — `recipe_allocator.cpp:15-30`, `memory_allocator_utils.cpp:12-40` |
| `synRecipeDestroy` frees host memory only | source read, 1.16 — `recipe_handle_impl.cpp:18-24` |
| workspace is a caller argument (`pWorkspace`) | source read, 1.16 — `include/synapse_api.h:612-617` |
| `synRecipeGetAttribute` attribute set; `synRecipeSectionGetProp` const-only, host pointer | source read, 1.16 — `device_agnostic_recipe_processor.cpp:252-338`, `syn_singleton_section.cpp:206-270` |
| vendor "assuming no caching … to avoid the pdma" | source read, 1.16 — `arc_hbm_mem_mgr.hpp`, `hbm_global_mem_mgr.hpp` |
| `hpu_backend` → `aot_autograd(..., partition_fn=hpu_partition)` | source read — `backends.py:52-79` (lines 62, 66-71, 78) |
| `hpu_compiler_inner` four phases in order | source read — `compilers.py:132-181` (168, 171, 174, 177) |
| `hpu_inference_compiler` passthrough / freezing branch | source read — `compilers.py:205-214` |
| `hpu_partition` → `default_partition`, fallback `min_cut_rematerialization_partition` | source read — `partition_fn.py:253-291` (282, 291) |
| cluster membership = `placement == "hpu_cluster"` | source read — `partitioner.py:27-29` |
| `HabanaPartitioner(CapabilityBasedPartitioner)`, `allows_single_node_partition=True` | source read — `partitioner.py:32-38` |
| placement written by the pass; mismatch raises | source read — `passes.py:1592-1596` |
| one fused submodule → `get_callable_recipe`; `subgraph_cnt`; "Number of subgraphs created" | source read — `cluster_compiler.py:132,142-145,158` |
| `get_callable_recipe` docstring: "…or just returns unchanged module to run it eagerly…" | source read — `recipe_compiler.py:361-372` |
| the bridge's dynamic path: `get_dynamic_config_value()` reads `assume_static_by_default`; the DS/SIF gate; `force_static_compile` short-circuits both | source read — `passes.py:543-556` (read at `:554`), `:2260,2282`, `:523,2278` |
| `hl_logger` levels inverted `TRACE=0 … OFF=6` | source read, 1.16 — `hllog_core.hpp:27-33` |
| patched tree's `synNativeComputeGraph*`: 210 occurrences in 14 files, 29 identifiers; absent from the clean tree and from 1.24.2 symbols | MEASURED — notes *Provenance*, trap 1 |
| patched tree: 80 modified files (+4211/−863), 17 untracked | MEASURED — notes *Provenance* |
| `synDeviceGetMemoryInfo()` returns `free = 0`; measure the total | MEASURED — notes §2b |
| 145 public entry points in `synapse/include/synapse_api.h` / 155 exported `syn*` symbols; no residency API | source read + MEASURED — notes §3 |
| DSD: exact M, N **and K** down to 1; `synStatus 35` outside `[min,max]`; static control wrote 262,144 elements at M=64 | MEASURED — notes §9.1 |
| `m_mappedSizePatch` 263,264 B (87 %) dynamic vs 208 B (0.07 %) static; 10/112 blobs patched | MEASURED — notes §9.1 |
| DSD is a kernel-library declaration: `supportsDynamicShapes`, non-zero `nameHash`, real `GetShapeInference` | MEASURED — notes §9.4 |
| `ENABLE_WIDE_BUCKET` + experimental flags writes 138 elements at N=1 | MEASURED — notes §9.4 |
| workspace 8448 B dynamic vs 256 B static | MEASURED — notes §9.4 |
| a user-section intermediate → `Failed to perform DSD SIF patching` / status 35 | MEASURED — notes §9.3 |
| 0-d `int64` tensor, `n = 1…10`: 1 graph, 1 recipe; signature `L_k_: "i64[][]hpu:0"`; 142 ms first, 0.3–0.5 ms after | MEASURED — the `ints.py` listing in {numref}`sec-examples-2` |
| 0-d tensor across processes: 151.3 ms / 1 recipe, then 83.7 ms / **0 new recipes** at `n = 42` | MEASURED — the `ints.py` listing in {numref}`sec-examples-2` |
| Python int: 2 recipes at `dynamic=None` (flat to 10 values) and at `dynamic=True`; 3 for `dynamic=False` and for `specialize_int=True` | MEASURED — the `ints.py` listing in {numref}`sec-examples-2` |
| Python-int mechanism: first graph `add = l_x_ + 1`, second `L_k_: "Sym(s16)"` | MEASURED — `TORCH_LOGS=graph_code` |
| cold process at `n = 42` after a Python int: 186 ms, 2 recipes | MEASURED — the `ints.py` listing in {numref}`sec-examples-2` |
| structural int `x[:n] * 2`: 3 recipes for `n = 1,2,3`, 4 for `n = 1…7` | MEASURED — the `ints.py` listing in {numref}`sec-examples-2` |
| "one recipe per maximal contiguous run of `hpu_cluster` nodes"; 24/24 arms | MEASURED — {numref}`sec-recipe-boundaries-are-placement-not-op-identity` (cross-referenced, not restated) |
| specialisation count as a first-class metric; thrash signature | {numref}`sec-the-specialization-count-is-a-first-class-metric` (cross-referenced) |
| O(layers × constants × buckets) is expected | {numref}`sec-the-graph-count-multiplies-layer-constant-shape` (cross-referenced) |
| "`dynamic=True` is forced to static compilation" (ASSUMED, vendor) | {numref}`sec-there-are-no-dynamic-shapes` (cross-referenced) |
| `DUMP_POST_GRAPHS` reading; the dot-directory trap | {numref}`sec-the-instrument-dumppostgraphs` (cross-referenced) |
