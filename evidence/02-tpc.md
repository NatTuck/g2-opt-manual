# Evidence — TPC

This is the evidence file for {doc}`02-tpc`. It carries the measurements, provenance tables,
source reads, experiment narratives, and the UNKNOWN / dead-end registers that the main chapter
cites. Every number in the main chapter has a pointer here.

(sec-what-this-chapter-leaves-unknown-2)=
## What this chapter leaves UNKNOWN

Stated rather than omitted, per the manual's convention. Each entry says what would settle it.

| # | UNKNOWN | status | what would settle it |
|---|---|---|---|
| 1 | **Whether 4 slots is architectural or a compiler maximum** | every one of 8,483 censused bundles has ≤4 real instructions and the compiler names exactly four slots — so 4 is *at least* the compiler's maximum; whether the silicon has a fifth resource (e.g. a second scalar pipe) is unchecked | a TPC disassembly, or a vendor statement |
| 2 | **Why `{vliw-td, fast, linearize}` pack and the others do not** | open — `fast` ≡ `linearize` byte-for-byte is unexplained by their descriptions | compiler instrumentation (`-print-after`, a debug build) |
| 3 | **The TPC clock in Hz** | **unobservable** on this build — no counter of any name. Every figure above is in ns; any cycle figure is **INFERRED**. A cross-check that inverts a measured duration at the assumed rate gives **0.577–0.603 ns/bundle** against {numref}`sec-the-device-retires-one-bundle-per-cycle`'s 0.5556 — but **inverting a duration by an assumed rate cannot validate the rate**, so this is **INDETERMINATE** and neither corroborates nor contradicts {numref}`sec-the-device-retires-one-bundle-per-cycle`. **The clock stays UNKNOWN** | a newer/privileged `hl-smi`, or a firmware route |
| 4 | **Whether `vliw-td` is safe for the whole model** | **NOT RUN** — bit-exact on 14 kernel bodies over the exhaustive domain plus four real shapes, but **no model run** | a model run with output comparison |
| 5 | **`shuffle.i8`: ISA or lowering?** — and does it return the `income` **operand** or a literal zero? | **UNRESOLVED** — the bare-kernel control was **INCONCLUSIVE**, and the probe passed `income = BCAST(0)`, so it cannot separate "returns `income`" from "writes zero" | a probe with a purpose-built 1-D access pattern; **and a probe with a non-zero `income`** (one compile, one launch, read the disabled lanes back); the `_vb` predicate form is **not run** |
| 6 | **Whether `--pre-RA-sched=vliw-td` survives a compiler/Synapse bump** | **UNKNOWN** — it is an LLVM hidden option with no vendor statement. The failure mode is loud (an unknown `-mllvm` option fails the build), so a stale build cannot pass unnoticed | a vendor statement, or the next compiler release |
| 7 | **The exact fixed per-launch term** | it is **not a constant**: {numref}`sec-the-per-launch-term-is-a-bundle-law-and-it-is-sublinear` measures it as a **sublinear function of the emitted bundle count** — `a = 0.6706 + 8.8911 ns × bundles` over 65 arms, R² 0.9766; `a = 0.0531 × bundles^0.736`. The **1.26–16.4 µs** range this row used to carry, "at one point per TPC", was a **bundle-model complement, not a measurement** ({numref}`sec-how-many-tpcs-does-a-node-get-we-is-derived-not-chosen`). The cross-arm fit and the per-kernel size fits still disagree on the marginal slot rate (0.580 vs 0.544 ns) at the ~6 % level. **What stays open is the *mechanism*** — item 12 | a fit that identifies the second-order term (outer-loop / first-touch), a clock that can be pinned, or a disassembly that names the per-TPC overhead |
| 8 | **Whether the bundle win generalises in wall time to the other kernel families** | **NOT MEASURED** — bundle ratios exist for 12 more kernels (up to 1.84×); only the fp4 kernel was timed | time the `lutptr` / `lut` arms |
| 9 | **The TPC ELF encoding** | no `tpc-objdump`/`llvm-objdump` in the image. `.text` bytes per bundle are 21.3–23.1 across seven kernels (~22), consistent with a fixed-width bundle word plus a variable-length immediate extension — but that is **INFERRED** from byte counts | a disassembler |
| 10 | **Whether the *silicon* can host two TPC contexts** | **INFERRED: no — but only the scheduler was tested directly.** What is MEASURED is that the runtime never co-schedules two independent TPC nodes, both wanting all 24 TPCs (34,702 kernel events, 0 overlapping intervals on any `tid`); whether the hardware could interleave two SPU contexts if a runtime asked it to is not observable from Python, and we found no way to force a second task onto a TPC | a Synapse C++ recipe with two TPC nodes whose `tpc_working_engines` overlap — the archived multi-node recipe harness (`Archive/by-date/2026-10-11/synapse_cpp/`) is the starting point. If it still serialises, "single-context" is a statement about the hardware; if it overlaps, about the GC's scheduler |
| 11 | **The split pattern — is a TPC's index-space slice contiguous or strided?** | **UNKNOWN** — not observable from the trace, which gives per-TPC durations and not addresses | a kernel that writes its slice's first index-space offset into a per-TPC output element, then reads the 24 values back |
| 12 | **Why the per-launch term scales with the emitted bundle count at all** | **UNKNOWN** — {numref}`sec-the-per-launch-term-is-a-bundle-law-and-it-is-sublinear` measures the *relationship* (sublinear, exponent 0.736) and the *causal variable* (bundles, by 15 matched scheduler pairs with `WE` fixed), but **not** the mechanism. I-fetch, I-cache, loop setup, prologue cost and a per-bundle decode cost are all consistent with the data; none is tested | a counter or a disassembly that separates fetch from issue, or an arm that moves the bundle count at constant `.text` bytes |

---

(sec-what-this-chapter-leaves-unknown-4)=
## What this chapter leaves UNKNOWN

**Three questions an earlier draft carried are now answered and have left this register:** the recipe-cache
key **cannot** change when a kernel library is rebuilt or a hashed environment variable changes — it is a
constant per Synapse version ({numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library`, **MEASURED** and **source read**); the disk cache **does** populate on
this stack ({numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library`, **MEASURED**); and the `:`/`,` split in `libs_env_hash` is inert because every content
hash it feeds in is 0 ({numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library`).

| # | UNKNOWN | status | what would settle it |
|---|---|---|---|
| 1 | **Whether an enabled disk recipe cache can be combined with a colon-separated `GC_KERNEL_PATH`** | **answered: no, on this stack** — exit 134, and the trigger is a bridge-side `is_file` constraint (`scripts/env_flags.yaml:43–47` → `env_flags_impl.cpp:394–396`) that contradicts the flag's own documented meaning. Whether that is a defect fixed in a later release is **UNKNOWN** | a later bridge build, or a build with `GC_KERNEL_PATH`'s constraint relaxed, then the {numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library` matrix re-run |
| 2 | **What MMIO `0x538` controls** — the kernel prologue's `ld_l mmio %S0, 0x538` / `or.i32 %S0, %S0, 0x1000000` / `st_l mmio 0x538, %S0` (listing lines 8–21) | **UNKNOWN** — no header, no vendor statement found; it is compiler-generated, not source-generated | a TPC ISA document, or a disassembly that names the register |
| 3 | **Whether a partial block writes past the tensor** ({numref}`sec-a-gate-that-cannot-fail-is-decoration`) | **UNKNOWN** — outputs are right for 64/100/256/1000/1048576, and the glue has no tail guard; `maxSizes` was not read back | a `maxSizes` dump at a length that is not a multiple of 256, or a canary element after the tensor |
| 4 | **Whether five `recipeId`s over five identical eager launches mean five compiles** ({numref}`sec-the-guid-is-the-device-event-s-name-read-it-do-not-infer-it`) | **UNKNOWN** — a `recipeId` count is not a compile count. Note that the disk cache does **not** help here: it is not written on the eager path at all (a gate run with the cache enabled and populated-capable wrote zero recipes), so a "populated cache" is not the instrument | a compile counter, or a lazy-mode run where a single region recipe is reused |
| 5 | **Whether one library can hold several kernels end to end** (and whether `--rename-section .data=.rodata` matters) | **not investigated** — the entry points are a dispatch table, so the shape says yes, but this chapter built one kernel; both section forms link and run | a second kernel in the same library and namespace, then {numref}`sec-the-guid-is-the-device-event-s-name-read-it-do-not-infer-it`'s trace check on both |

---

## Provenance of every figure

Paths without a leading `examples/` are files in `examples/09-tpc-kernel/`. "measured" means run in this
container, with the command given.

| figure(s) | value | provenance |
|---|---|---|
| compiler and stack versions | `tpc-clang` 2.7.33 (clang 14.0.5); `torch` 2.13.0a0+git2469d18; driver `1.24.2-52a555d`; fw `hl-gaudi2-1.24.0-fw-62.6.2-sec-11`; 2 × `HL-225` | measured — `tpc-clang --version`, `torch.__version__`, `hl-smi -L`, {numref}`sec-the-compiler` |
| three artifact sizes | ELF 14,480 B (`0x3890`); glue `.so` 28,832 B; extension 10,959,536 B | measured — `./build.sh` from a clean tree, {numref}`sec-the-link-and-the-whole-build`. **Both path-dependent**: the ELF steps by 16 B every 8 characters of cwd, {numref}`sec-the-two-artifacts-you-must-produce` |
| exported glue symbols | **3 entry points** (14 defined dynamic symbols in total) | measured — `nm -D --defined-only`; entry points declared at `tpc_kernel_lib/src/entry_points.cpp:17,39,54`; the other 11 are the one class's methods, destructors, typeinfo and vtable, plus the 3 `_binary_*` |
| ELF size path dependence | `-fcoverage-compilation-dir=` and `-fdebug-compilation-dir=` both carry the absolute cwd; cwd len ≤23/24–31/32–39/40–47/48–55/56–63 → ELF 14,480/14,496/14,512/14,528/14,544/14,560 B | measured — nine builds of the same source, `strings <elf>`, {numref}`sec-the-two-artifacts-you-must-produce` |
| kernel bundle count | **96** | measured — default `-S` listing parsed by brace groups **and** `-mllvm --tpc-asm-format=2` line count, which agree; {numref}`sec-the-body-and-the-four-instruction-unrolled-group` |
| per-slot count | **not quoted** (82 vs 94 disagree) | measured — deliberately withheld, {numref}`sec-the-body-and-the-four-instruction-unrolled-group` |
| `VECTOR_SIZE` for f32 | 64 | source read — `tpc_kernel_lib/kernels/include/kernel_config.h:19`; cross-ref {numref}`sec-one-register-256-bytes-one-native-lane-width-per-element-siz` |
| index-space step constants | `depthStep = VECTOR_SIZE`; `widthStep = 4` | source read — `add1_fwd_f32_gaudi2.c:24,29` |
| host-side `a` values | `elementsInVec = 64`; `c_unrollCount = 4` | source read — `gaudi2_src/add1_fwd_f32_gaudi2.cpp:28,60,78,83` |
| `shl.i32 … 0x6` is ×64 | the `depthStep` fold | measured — listing lines 32–33; INFERRED as the fold of `:25–26` |
| tensor ids in the listing | `0x0` load, `0x1` store | measured — listing lines 97, 101, 130 |
| grid for 1024×1024 f32 | `[16, 256, 1, 1, 1]` = 4,096 points | INFERRED — from the two constants and the shape; consistent with {numref}`sec-the-guid-is-the-device-event-s-name-read-it-do-not-infer-it`'s 24 TPCs × 170.7 points |
| `habanatools` headers | 5 files, **no** `kernel_config.h` | measured — `ls /usr/lib/habanatools/include/`, {numref}`sec-the-compiler` |
| `kernel_config.h` provenance | `HabanaAI/Habana_Custom_Kernel` @ `06e73bba`, BSD header intact | source read — the vendored file's own header, lines 1–15 |
| embed symbol names | `_binary___add1_fwd_f32_gaudi2_o_{start,end,size}` | measured — `nm` on the embedded object, {numref}`sec-the-embed-and-the-symbol-name-trap` |
| the two-underscore trap | link exit 0; `U _binary___add1_fwd_f32_gaudi2_o_start` in `nm -D` | measured — {numref}`sec-the-embed-and-the-symbol-name-trap` |
| section with/without `--rename-section` | `.rodata … READONLY` vs `.data … DATA` | measured — `objdump -h`, {numref}`sec-the-embed-and-the-symbol-name-trap` |
| demo, gate, and the `+2.0` negative control | demo `True`; gate 4/4 `equal=True` + float16 refused + `PASS (0 failing arm(s))`; `+2.0` kernel 4/4 `equal=False`, dtype arm `True`, `FAIL (4 failing arm(s))`, exit 1; lengths 64/100/256/1000/1048576 all bit-exact | measured — `./run.sh` and {numref}`sec-a-gate-that-cannot-fail-is-decoration`'s rebuilt variant |
| trace: census, event fields, span | 120 of 524 events named by the GUID; 5 launches; 24 distinct `tid`s; 5 distinct `recipeId`s; `EventName` `1/add1_fwd_f32_gaudi2/0`; `HW event name` `TPC_SPU_START_TO_SPU_HALT`; `dataType` `float32`; `Device` `accel5`; span 3.605–3.993 µs, mean 3.799 µs | measured — `check_guid_in_trace.py`, {numref}`sec-the-guid-is-the-device-event-s-name-read-it-do-not-infer-it` |
| achieved bandwidth | 8.39 MB / 3.799 µs = 2.21 TB/s | arithmetic on the row above; the comparison to 2.26–2.43 TB/s is {numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`'s floor, INFERRED |
| `torch.compile` arms | eager OK, compiled op OK, control OK (colon list) | measured — `check_torch_compile.py`, {numref}`sec-under-torch-compile-measured-and-the-trap-in-the-measurement` |
| the same arms, our library alone | **OK / FAIL / FAIL** | measured — and identified as {numref}`sec-the-list-and-which-entries-are-load-bearing`'s missing stock library, not an op defect, {numref}`sec-under-torch-compile-measured-and-the-trap-in-the-measurement` |
| plain `x*2.0` region, no custom op imported | ours alone **fails** `synStatus 26 … recipe_manager.cpp:304 … Can not compile graph`; stock alone **OK equal=True**; colon list **OK equal=True** | measured — a 10-line script that never mentions `custom_add1`, {numref}`sec-the-list-and-which-entries-are-load-bearing` |
| in-process contamination | a later compiled graph fails after the op's recipe fails | measured — {numref}`sec-under-torch-compile-measured-and-the-trap-in-the-measurement` |
| error texts | `synStatus 26 … Current graph is nullptr`; `Path is not a regular file: <whole string>` + abort, exit 134; `recipe_manager.cpp:304 … Can not compile graph` | measured — {numref}`sec-what-a-missing-kernel-looks-like-one-error-for-every-cause`, {numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library`, {numref}`sec-the-list-and-which-entries-are-load-bearing` |
| colon list + **enabled** recipe cache | aborted, exit 134, for every non-empty cache path (`<dir>`, `<dir>,false,1024`, `<dir>,true,1024`, `<dir>,false,1024,false`); unset and the default `,false,1024,false` (empty path) both **work** | measured — six-configuration matrix, {numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library` |
| the abort's origin | `GC_KERNEL_PATH` carries `type: filepath, value: is_file` (`scripts/env_flags.yaml:43–47`) → `check_file_path` (`env_flags_impl.cpp:350`) → `std::filesystem::is_regular_file` on the whole colon string (`:394–396`) → `PT_SYNHELPER_FATAL("Flag ", …)` (`:664`); reached only via `libs_env_hash`'s `GET_ENV_FLAG_NEW(GC_KERNEL_PATH)` (`cache_version.cpp:181–183`), the bridge's only reader | source read + INFERRED (the chain is `source read`; "only reader" is a grep of the bridge tree) |
| disk cache populates | `1058408721741903309_a16fb581eee_syn1.24.2.79e284b.recipe`, reproducibly, from a fresh directory | measured — single-path `GC_KERNEL_PATH=libtpc_kernels.so`, `PT_HPU_RECIPE_CACHE_CONFIG=<dir>,false,1024`, {numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library` |
| the cache key is blind to the library | one byte appended to a 585,861,120-byte kernel library → **identical** filename; `DISABLE_TENSORS_PINNING=true` → **identical**; `x*2.0+1.0` instead of `x*2.0` → prefix `14517805940679984190`, same suffix | measured — four runs, fresh cache directory each, {numref}`sec-the-sharp-edge-the-disk-cache-s-key-is-blind-to-your-library` |
| `libs_env_hash` is constant | `hash_combine(hash_combine(hash_combine(0,0),0),0)` = `0xa16fb581eee` = the observed middle field | INFERRED — arithmetic on `cache_version.cpp:178–203` with `c10::hash_combine` (`c10/util/hash.h:47–49`); matches the observed field exactly |
| `libs_env_hash` definition | `cache_version.cpp:174`; libs `:178–179`; `GC_KERNEL_PATH` `:181`; first split `:184`; content hash `:193`; second split `:198`; tail `:203` | source read — `gaudi-pytorch-bridge` v1.24.2 |
| `hash64_file_content` is dead | function `:100–139`; outer `size_t hashRes{0}` `:107`; shadowing inner `:123`; loop fills inner `:126`; `return hashRes` returns the outer `:138` | source read — same tag |
| the env half is dead | `hashed_env_vars` `:143–168`, needles space-padded to a column; matched with `env_var.find(v)` `:170` against `NAME=VALUE` | source read — same tag |
| cache key construction | `cache_id_suffix_` `hpu_recipe_cache.cpp:305`; store `:317`; lookup `:354` | source read — same tag |
| `RecipeArgumentSpec::hash_code` | `backend/kernel/hpu_habana_cache.h:201` (struct at `:69`); does **not** include `libs_env_hash` | source read — same tag |
| `PT_HPU_RECIPE_CACHE_CONFIG` default | `",false,1024,false"` — first field empty, which disables the disk cache | source read — `scripts/env_flags.yaml:96–97`; `recipe_cache_config.cpp:41–55` |
| recipe filename shape | `4169968267915495333_a16fb581eee_syn1.24.2.79e284b.recipe` | [experiments/README.md](../experiments/README.md) rung 1 — **a different container state**, cited for shape only; the suffix is identical to the one measured here, which is the point |
| container's default `GC_KERNEL_PATH` | `/usr/lib/habanalabs/libtpc_kernels.so` | measured — `env`, {numref}`sec-the-list-and-which-entries-are-load-bearing` |
| `pip` and profiler failures | `PermissionError: [Errno 13] Permission denied: '/root'`; `takes 2 positional arguments but 3 were given` | measured — {numref}`sec-the-demo-and-the-gate`, {numref}`sec-what-goes-wrong` rows 7–8 |
| cross-referenced, not re-measured | 32-bit pointers and `ld_l`/`st_l` vs `ld_g`/`st_g` ({numref}`sec-the-routes-that-do-not-work-and-one-nobody-has-tried`); the 22 = 22 dead-LUT case and the operand rule ({numref}`sec-how-to-verify-any-of-this-yourself`); the `custom_op` short-circuit at `shared_layer.py:273` ({numref}`sec-recipe-boundaries-are-placement-not-op-identity`); `a` as a knob, 5.235× ({numref}`sec-how-long-does-a-node-take-the-index-space-is-the-work-divisi`); `tpc_working_engines` ∈ {4, 16, 22, 24} ({numref}`sec-how-many-tpcs-does-a-node-get-we-is-derived-not-chosen`); the 2.26–2.43 TB/s streaming floor ({numref}`sec-intra-tpc-the-alu-pipe-and-the-memory-system-overlap-a-max-n`) | those sections, as cited |
