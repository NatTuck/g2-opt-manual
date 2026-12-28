# GaudiRun scout report — HPU interfacing & kernel logic, and what it implies for the manual

> **HISTORICAL — integrated.** This survey is the seed material for {doc}`/04-scal` and the
> cross-chapter corrections applied from it. Its findings are now in the manual:
> `04-scal.md` + `evidence/04-scal.md` (the SCAL layer, descriptors, config, sync budget, anchor,
> tick profiler), and the corrections in `01-hardware.md` (MME engines, local memory 16 KiB,
> 2 KiB SRAM reservation), `02-tpc.md` (lane id, `SW_L0CS`, `kernel_config`/`0x538`, the direct
> pitfalls), `05-synapse.md` (code-pool regime, program download), `07-overlap.md` (SOB credit
> encoding), `00-tldr.md` (graph-compile rule scope, SRAM placement).
>
> **Numbers here are from the survey's checkout and are stale against `NatTuck/GaudiRun` @
> `29d84a0`** — the manual re-derived every count at the pinned commit (`evidence/04-scal.md`
> has the table: 181 kernels, 83 lane-id files, 1312 `SW_L0CS`, `tpc_regs.h:1457`). Do not cite
> a count from this file; cite the evidence file.

Read-only survey of `/home/nat/DeepseekFlash/GaudiRun` against `/home/nat/Documents/g2-opt-manual`.
Every claim below cites a file/symbol; numbers are quoted from the source that produced them.

---

## 1. How GaudiRun interfaces with the HPU

GaudiRun is a **direct-SCAL** engine: it bypasses Synapse graph compilation on the hot path and
submits pre-built Engine Command Buffers (ECBs) into SCAL command rings. The Synapse graph API is
used only for (a) a one-time **anchor** graph and (b) MME descriptor **capture**.

### 1.1 What it does directly

| layer | mechanism | evidence |
|---|---|---|
| **SCAL handle** | `scal_get_handle_from_fd(info.fd)` from `synDeviceGetInfoV2`; requires `SCAL_CONFIG_FILE_PATH` / `SCAL_CFG_FILE_PATH` set **before** `Device` construction | `src/direct_mme.cpp:665-731`, `include/g2m/direct_mme.hpp:1-3` |
| **SCAL config** | `tools/scal-g2m.json` — a modified copy of `src/scal/configs/gaudi2/default.json` | diff of the two files (see §4.4) |
| **stream** | `scal_get_stream_handle_by_name(scal, "mme_attention0")`; `scal_stream_set_commands_buffer`; `scal_stream_submit(stream, pi & (kOwnRing-1), sub_align)` | `src/direct_mme.cpp:719-731`, `src/direct_mme_internal.hpp:600` |
| **command ring** | own 64 KiB ring in `host_shared` (`kOwnRing = 65536`, `kOwnBudget = kOwnRing - 512`); overflow throws | `src/direct_mme_internal.hpp:43-44,485-489` |
| **pools** | `host_shared`, `hbm_shared`, `hbm_binary` from the SCAL config | `src/direct_mme.cpp:721-723` |
| **MME** | raw 182-dword descriptors (`MmeDesc.words[182]`), parsed from captured text (`parse_mme_desc_text`) or synthesized (`make_attn_pv_4w1h_single`, `make_fp8_balanced_w13_tb`, `make_fp8_w2_4w1h`); `with_outer_loop` (hardware OUTER_LOOP batch 1..256); `with_cout_row_stride_mult` | `include/g2m/direct_mme.hpp:19-53`, `src/direct_mme.cpp:225-600` |
| **MME engines** | `engine = 0: DCORE0_MME_0`, `1: DCORE2_MME_0`; `engine_mask` 2 bits; `add_mme_pair` for odd/even batching | `include/g2m/direct_mme.hpp:22`, `src/direct_mme_emit.cpp:622` |
| **MME descriptor regs** | base addresses at `0x08` (C1), `0x10` (C0), `0x18` (A), `0x20` (B), sync object at `0x14c`; register block at `0xb008`, 182 words; `push_reg(0xb004, 0x3ff)` execute; `mme_diff` re-emits only changed words | `src/direct_mme_emit.cpp:579-620` |
| **MME alignment** | 128-byte base-address guard (`validate_mme_addr_128b`, "Pitfall #12") | `include/g2m/direct_mme.hpp:55-66` |
| **TPC** | raw `Gaudi2TpcDesc` (16 tensors, 32 SRFs, 5-D index space); `add_tpc_grid(..., tpc_start, tpcs)`; `tpc_cmd = 0xa`; `kernel_config`: `aso_evict_l0=1`, `num_valid_srfs=32`, `rd_rate_limit_rst_token=32`, `wr_rate_limit_rst_token=6`, `irf_32bit_compatibility=1` | `src/direct_mme_emit.cpp:742-910` |
| **TPC ELF** | `.text` extracted from the `.o` and uploaded into SCAL `hbm_binary` (`load_tpc_elf`); **no glue library, no GUID, no GC** | `src/direct_mme.cpp:924-951` |
| **sync** | SM2 SOB/monitor pools from SCAL config (`mme_attention_sos` 256 → 254 usable, `mme_attention_monitors` 1424 → 1413 usable); `mmDCORE2_SYNC_MNGR_OBJS_BASE`; fences 2 and 3 (`fence_reg = fence3_addr - (3-id)*0x14`); fence 63 for chain; `PACKET_MSG_LONG` with `0x80000001` for +1 credit; `lbw` writes to SOB | `src/direct_mme.cpp:750-760`, `src/direct_mme_internal.hpp:48-54,127-138,517-540` |
| **sync audit** | static auditor `audit_sync_stages` checks pool bounds, producer/consumer credit pairing, same-fence credit-stealing race; `DirectPlan::prepare()` throws on failure | `src/sync_audit.cpp`, `include/g2m/sync_audit.hpp`, `src/direct_mme_emit.cpp:1056-1063` |
| **PDMA** | `pdma_h2d_sync`, `pdma_d2h_sync`, scatter/gather, zero-copy dev-VA scatter via `hlthunk_host_memory_map` PCIe VAs, fence-63 pipelines, `flush_patches_fence63` | `include/g2m/direct_mme.hpp:180-230`, `src/direct_mme_submit.cpp:1543-1630` |
| **Tier-2 HCL** | `EpCommunicator` dlsym's `synStreamGetHclStreamHandle`, `hcl::HclPublicStreams::streamWaitEvent/eventRecord`; SM2 monitor → SM3 LongSO (`mme_attention_long_sos`, `mme_attention_sm3_monitors`, `sos_pool_long_monitor_wa` SW-67146 WA); `submit_overlap_then_join_hcl` etc. | `src/ep_comm.cpp:50-80`, `include/g2m/ep_comm.hpp`, `src/direct_mme.cpp:842-890` |
| **tick profiler** | `PACKET_MSG_LONG op=1` writes a 32-bit 50 MHz timestamp to HBM; zero-fence; per-engine slots (2 MME, 24 TPC); `collect_device_ticks`; default `mhz = 49.97681` | `src/direct_mme.cpp:1215-1360`, `src/direct_mme_internal.hpp:127-138` |
| **SRAM** | `rt_.sram_base()` from `synDeviceGetInfoV2` (`info.sramBaseAddress`); `sram_usable = min(info.sramSize, scal_get_sram_size)`; raw addresses passed as MME operand base addresses and TPC tensor base addresses | `src/direct_mme.cpp:711-718`, `src/dsv41_decode.cpp:166,251`, `src/dsv41_dfly2.cpp:130-140` |
| **SRAM audit** | `SramBumpAllocator` (48 MiB, overlap/overflow guards) + `tools/test_sram_layout.cpp` | `include/g2m/sram_layout.hpp` |
| **KV** | 544 KiB frames, 8192 rows/page, 3855 frames max per bank (`irf_32bit_compatibility=1` single-tensor < 2 GiB ceiling) | `include/g2m/kv_pages.hpp:10-30` |
| **code_pool** | `hbm_shared` pool, 85 MiB hard cap, `CodePoolHysteresis` trigger 84 MiB / target 78 MiB, eviction | `include/g2m/phase4a_control_laws.hpp:180-182`, `src/dsv41_dspark_plans.cpp:7-80` |
| **graph API** | `GraphBuilder`/`Recipe` used only for `run_direct_anchor` (one tiny Synapse graph with `gemm` + `add_fwd_bf16` "so both MME and TPC engines initialize their ARC static recipe state before Direct execution") and `g2m_direct_tool capture` | `src/graph.cpp:356-378`, `apps/g2m_direct_tool.cpp:540` |

### 1.2 What it delegates to the runtime

- `synDeviceGetInfoV2` (fd, `sramBaseAddress`, `sramSize`), `synDeviceMalloc` (tick buffer),
  `synHostMalloc`/`synMemCopyAsync`/`synStreamSynchronize` (TPC ELF upload), `synStreamCreateGeneric`
  (copy stream), `synDeviceSynchronize`/`synDeviceRelease`/`synDestroy` (lifecycle).
- `hccl*` (via `libhcl.so`) for collectives; `hlthunk_host_memory_map` for PCIe VAs.
- `scal_*` for the ring, pools, SOB/monitor pools, host fence counter, stream info.

### 1.3 The anchor requirement

Every app calls `run_direct_anchor(dev, syn_st)` before direct execution
(`apps/g2m_server.cpp:89`, `apps/g2m_dsv41_test.cpp:137`, `apps/g2m_direct_tool.cpp:670,1213`,
`apps/g2m_comm_bench.cpp:90`). The comment says it is needed so both engines initialize their ARC
static recipe state. **The manual does not mention this.**

---

## 2. Kernel logic

- **182 TPC kernels** in `tpc/kernels/` (`tpc/CMakeLists.txt`, `docs/architecture.md:35`), compiled
  with `tpc-clang -Wall -Werror -O2 -march=gaudi2` — **no `--pre-RA-sched=vliw-td`** — producing
  both `.o` and `.s` (181 `.s` files in `build/tpc/`).
- **Table-free**: `tools/check_direct_kernels.sh` fails on any `lookup` / `calc_fp_special`
  instruction. `tpc/kernels/g2m_math_gaudi2.h` implements `g2m_srecip`, `g2m_rsqrt`, `g2m_sqrt`,
  `g2m_recip`, `g2m_exp`, `g2m_sigmoid`, `g2m_softplus` with bit tricks + Newton + polynomial.
- **Lane id**: `read_lane_id_4b_b()` in 86 kernels, `read_lane_id_2b_b()` in 3; `tpc-clang -dM`
  shows `#define V_LANE_ID_32 read_lane_id_4b_b()`, `V_LANE_ID_16 read_lane_id_2b_b()`,
  `V_LANE_ID_8 read_lane_id_1b_b()`; the listing shows `READ %V0, V_LANE_ID_32`.
- **Cache hint**: 1298 `v_*_ld_tnsr_b(..., SW_L0CS)` calls; `tpc-clang -E` shows
  `SW_L0CS = 0x1 << 5`, `SW_L0CD = 0x1 << 5`, `SW_EV_HINT = 0x1 << 6`; the listing shows
  `ld_tnsr l0cs %V0, 0x0, %I2`.
- **Local memory**: 72 kernels declare `__local__` arrays (SLM/VLM), e.g. 1.5 KiB SLM hash table
  (`dsv41_attn_union_build_gaudi2.c:14`), 12 KiB VLM buffer (`dsv41_bf16_to_f8_hilo_gaudi2.c:13`).
  `tpc-clang -march=gaudi2 -dM -E` defines **`MAX_SLM 16384`** and **`MAX_VLM 81920`** — the
  compiler's own numbers: 16 KiB scalar local memory, 80 KiB vector local memory. (The manual's
  §1.5 row says "1 KB scalar + 80 KB vector" — the scalar figure is 16 KiB in the compiler's macro,
  and the 16 KiB "small VLM" regime is the `small_vlm` descriptor bit, not a separate macro.)
- **Pitfalls encoded in the gate** (`tools/check_direct_kernels.sh`):
  - **#24A** same-tensor `st_tnsr` before/with `ld_tnsr` in the same BB;
  - **#24B** uninitialized `%SP*` predicate on a store (nested if-diamond miscompile);
  - **#23.1** same-tensor intra-kernel `st_tnsr` → `ld_g` stale-cache hazard;
  - **#25** 256B row/stream for scalar stores;
  - **scalar `st_g` forbidden in multi-TPC kernels** ("Gaudi2 non-coherent 256B scalar-L1 false
    sharing; only strictly 1-TPC kernels allowed");
  - **VLM spill baseline** (`st_l_v`/`ld_l_v` vs `tools/tpc_vlm_spill_baseline.txt`).
- **Disjoint-row contract**: `dsv41_kv_row_copy_gaudi2.c:34` — "Gaudi2 TPC vector loads
  (`v_i32_ld_tnsr_b`) do NOT provide intra-kernel store-to-load forwarding from prior
  `v_i32_st_tnsr` writes on overlapping physical rows."
- **256B cacheline-disjoint stores** across TPCs (`dsv41_idx_page_scatter_gaudi2.c:7`,
  `dsv41_moe_gather_flat_f8_gaudi2.c:14`, `dsv41_c1_sram_tp4_pack_gaudi2.c:6`).
- **Prologue** (every `.s`, lines 8-21): `event vpu 0xff`, `cache_invalidate lu`,
  `ld_l mmio %S0, 0x538` / `or.i32 %S0, %S0, 0x1000000` / `st_l mmio 0x538, %S0`.
- **TPC kernel writing MME command buffers**: `dsv41_c1_zb_gather_qman_gaudi2.c` writes QMAN ECB
  packets (`kNopW0/W1`, `kBulkW0/W1`, `kExecW0/W1`) directly into RW HBM (`code_u32`).
- **Dynamic MME stages**: `DirectDynMmeSet::init_device_stage` puts a zero-bounce device-chain MME
  stage in normal RW HBM (0 B code_pool); a TPC kernel patches 64B slots before FENCE63
  (`src/direct_mme_emit.cpp:32-150`, `src/dsv41_dspark_plans_c1.cpp:88-103`).
- **`opt_mask` / `opt_id`**: stages with `opt_id` not in the mask are skipped at emit time
  (`compute_skip_sig` adjusts credits); one plan serves multiple shapes (16 indexer tiles,
  `dsv41_decode.cpp:155-186`).
- **TPC partitioning**: `add_tpc_grid(..., tpc_start, tpcs)`; idle TPCs skip `tpc_cmd` and
  `eng_barrier` "so concurrent kernels on disjoint TPC partitions run in full hardware parallelism
  without draining each other" (`src/direct_mme_emit.cpp:888-891`). Used in
  `dsv41_dspark.cpp:1236-1370` (TPC 12..23 fence=2 in parallel with TPC 0..11 fence=3) and
  `dsv41_dspark.cpp:2246` (pack_kv on TPC 0..17 || d_wqb+rope on TPC 18..23).

---

## 3. Ranked investigation areas for the manual

Ranked by value to a reader trying to write fast Gaudi 2 code.

### 3.1 ⭐ The TPC descriptor's `kernel_config` word (0x538) — answers manual UNKNOWN 09 §9.10 #2, and explains the 80 KB vs 16 KB VLM boundary and the 2 GiB tensor ceiling

- **Chapter**: ch 9 §9.10 (UNKNOWN #2), ch 4 §4.3, ch 1 §1.5, ch 7.
- **Evidence**: `tpc_regs.h:1458` `{ 0x538, 0x1040482, 1 } // kernel_config`;
  `tpc_non_tensor_descriptor_regs.h:187-200` `reg_kernel_config` (bit 0 `small_vlm`, bit 1
  `aso_evict_l0`, bits 2-7 `num_valid_srfs`, bits 8-15 `rd_rate_limit_rst_token`, bits 16-23
  `wr_rate_limit_rst_token`, bit 24 `irf_32bit_compatibility`); `tpc_descriptor_generator.cpp:202-210`
  (GC sets `aso_evict_l0=1`, `num_valid_srfs=nSRF`, `rd=0x20`, `wr=0x6`,
  `irf_32bit_compatibility = isIRF44 ? 0 : 1`); `tpc_node.cpp:198-235` `isSmallVLMRequired()`
  (`specialFunctionUsed && (feature unsupported || version < 16 || !unsetSmallVLM)`);
  `tpc_elf_api.hpp:103,137,160` (`specialFunctionUsed` byte 4, `irf32Mode` byte 41,
  `unsetSmallVLM` byte 46); GaudiRun `direct_mme_emit.cpp:846-851`; `kv_pages.hpp:23-24`;
  every `.s` prologue `ld_l mmio 0x538 / or 0x1000000 / st_l mmio 0x538`.
- **Claim/lesson**: `small_vlm` is a **descriptor bit** set by the GC from the ELF header's
  `specialFunctionUsed` — not a compile-time property. `irf_32bit_compatibility` is a descriptor bit
  that caps a single tensor at < 2 GiB and can be turned off (IRF44 mode, `hal.h:96`
  `isIRF44ModeSupported = true`). The prologue's `or 0x1000000` sets bit 24.
- **Experiment**: compile a kernel with `v_sigmoid_f32` and read ELF header byte 4; declare
  12/14/16/17 KB `__local__` arrays with and without a special function and see which fail — the
  boundary is the `small_vlm` bit, not the source. A >2 GiB tensor with `irf_32bit_compatibility=0`.

### 3.2 ⭐ TPC∥TPC overlap on disjoint TPC partitions — contradicts manual §4.1.4 "no occupancy" and answers §4.6 UNKNOWN 10

- **Chapter**: ch 4 §4.1.4, ch 4 §4.6 UNKNOWN 10, ch 2 §2.2 (overlap law condition 2).
- **Evidence**: `direct_mme_emit.cpp:742-910` (`tpc_start`, `tpcs`, idle TPCs skip `tpc_cmd` and
  `eng_barrier`); `dsv41_dspark.cpp:1236-1370` (TPC 12..23 fence=2 in parallel with TPC 0..11
  fence=3); `dsv41_dspark.cpp:2246` (pack_kv on TPC 0..17 || d_wqb+rope on TPC 18..23).
- **Claim/lesson**: the manual's "two independent TPC nodes run strictly back to back" is a property
  of the GC's scheduler (it gives every node all 24 TPCs and sets `eng_barrier`), not the silicon.
  With direct submission and disjoint partitions, two TPC kernels overlap. The manual's own §4.6
  UNKNOWN 10 asks for exactly this experiment.
- **Experiment**: a Synapse C++ recipe with two TPC nodes whose `tpc_working_engines` are disjoint
  (12 each) and check for overlap in the trace; or a direct plan with two `add_tpc_grid` calls
  (`tpc_start=0,tpcs=12` and `tpc_start=12,tpcs=12`) and measure union vs sum.

### 3.3 ⭐ Direct-SCAL submission: bypassing the graph compiler entirely

- **Chapter**: ch 8 §8.5, ch 0 non-negotiables, ch 9.
- **Evidence**: `src/direct_mme.cpp` (SCAL handle from fd, 64 KiB ring, `scal_stream_submit`),
  `src/direct_mme_emit.cpp` (raw MME/TPC descriptors), `src/direct_mme_submit.cpp` (fence-63
  chaining, PDMA patch flush), `src/graph.cpp:356` `run_direct_anchor`.
- **Claim/lesson**: "all device work must be graph-compiled" is a statement about the PyTorch/vLLM
  path, not a hardware requirement. A pre-built static command buffer with a few patched bytes per
  step achieves sub-50 µs host launch and zero compiles. It requires: SCAL config, an anchor graph
  first, raw descriptor construction, and a sync-manager audit.
- **Experiment**: measure host launch overhead of a direct plan vs a one-node recipe; measure the
  anchor requirement (does direct submission work without `run_direct_anchor`?).

### 3.4 ⭐ The SCAL config file as a resource partition — and `tpc_barrier_in_sram` changing the usable SRAM

- **Chapter**: ch 7 §7.1/§7.2.2, ch 1 §1.5, ch 8.
- **Evidence**: `tools/scal-g2m.json` vs `src/scal/configs/gaudi2/default.json` (diff:
  `tpc_barrier_in_sram` true→false, `hbm_shared` 128→256, added `mme_attention` stream set,
  `mme_attention_sos` 256, `mme_attention_monitors` 1424, `mme_attention_long_sos` 16,
  `mme_attention_sm3_monitors` 16, `sos_pool_long_monitor_wa` 1, `enable_isr: false`);
  `scal_init_gaudi2.cpp:1959` `getSRAMSize() = sram_size - (tpcBarrierInSram ? 0x800 : 0)`;
  `direct_mme.cpp:717` `sram_usable = min(info.sramSize, scal_get_sram_size)`.
- **Claim/lesson**: the 2 KiB SCAL reservation in manual §7.1 is conditional on
  `tpc_barrier_in_sram` (default true), and the SCAL config is where the SOB/monitor/stream/pool
  budget is decided.
- **Experiment**: set `tpc_barrier_in_sram: false` and read `scal_get_sram_size` /
  `synDeviceGetInfoV2` sramSize; check whether the 2 KiB comes back.

### 3.5 ⭐ The sync-manager budget and the static auditor

- **Chapter**: ch 2 §2.2, ch 4.
- **Evidence**: `src/sync_audit.cpp` / `include/g2m/sync_audit.hpp` (254 SOBs, 1413 monitors, 112
  MME monitors, 11 reserved chain monitors, producer/consumer credit pairing, same-fence
  credit-stealing race), `tools/check_sync_manager.py`, `direct_mme.cpp:750-760` (pool geometry from
  SCAL config), `direct_mme_internal.hpp:1085-1102` (monitor allocation, fence 2/3 split).
- **Claim/lesson**: the SOB/monitor pools are finite and shared; a plan that exceeds them throws at
  `prepare()`. The manual mentions SOBs only in passing (ch 2 §2.2 "a monotonic per-logical-engine
  counter", 15-bit wrap).
- **Experiment**: build a plan with N stages and find the SOB/monitor ceiling; measure the cost of a
  monitor wait vs a fence.

### 3.6 ⭐ The 50 MHz hardware tick profiler — a zero-fence timestamp instrument that works where the profiler doesn't

- **Chapter**: ch 5 (profiling), ch 4 §4.5.
- **Evidence**: `src/direct_mme.cpp:1215-1360` (`enable_device_tick_profiler`,
  `collect_device_ticks`), `src/direct_mme_internal.hpp:127-138` (`push_timestamp`,
  `PACKET_MSG_LONG op=1`, `weakly_ordered=1`), `src/direct_mme_emit.cpp:875-885` (emitted after
  `tpc_cmd` with `msg_barrier=0`), `docs/architecture.md:82-84` (`< 1%` ratio distortion claim).
- **Claim/lesson**: manual ch 4 §4.5 says "a hand-built C-API graph cannot be device-traced at all"
  (`synProfilerStart` returns `synUnsupported(18)`). GaudiRun's tick profiler is a way to get
  per-stage, per-engine timestamps without the profiler — by writing a timestamp packet into the
  command stream.
- **Experiment**: enable it on a direct plan and compare per-stage durations against the profiler's
  trace on the same work; measure the overhead (claim: <1%).

### 3.7 ⭐ The TPC kernel pitfalls the manual doesn't have: #23.1, #24A, #24B, #25, scalar-L1 false sharing, VLM spill baseline

- **Chapter**: ch 9 §9.9, ch 4 §4.3.
- **Evidence**: `tools/check_direct_kernels.sh` (the checks and their comments),
  `tpc/kernels/dsv41_kv_row_copy_gaudi2.c:34` (disjoint-row contract: no store-to-load forwarding
  from `v_i32_st_tnsr` to `v_i32_ld_tnsr_b` on overlapping rows),
  `dsv41_tree_build_batch_gaudi2.c:7-14` (256B row/stream for scalar stores),
  `dsv41_markov_sample_top192_gaudi2.c:53` (hoist scalar global loads before any `st_tnsr`),
  `dsv41_idx_page_scatter_gaudi2.c:7` (disjoint 256B HBM lines per TPC).
- **Claim/lesson**: these are silent-wrong-result class hazards. The manual's ch 9 §9.9 has 9 rows;
  these are 5 more.
- **Experiment**: a kernel that does `st_tnsr` then `ld_g` on the same tensor and reads back stale
  data; a multi-TPC kernel with scalar `st_g` to adjacent 4-byte slots and observe the lost writes.

### 3.8 ⭐ `read_lane_id_4b_b()` — the lane id exists, and the manual's §4.1.4 is too strong

- **Chapter**: ch 4 §4.1.4.
- **Evidence**: 86 kernels use `read_lane_id_4b_b()`, 3 use `read_lane_id_2b_b()`; `tpc-clang -dM`
  shows `#define V_LANE_ID_32 read_lane_id_4b_b()`, `V_LANE_ID_16 read_lane_id_2b_b()`,
  `V_LANE_ID_8 read_lane_id_1b_b()`; the listing shows `READ %V0, V_LANE_ID_32`.
- **Claim/lesson**: the manual says "there is no lane id either: the compiler's own string table
  carries `v_lane_id_8/16/32` and the call is rejected". The `v_lane_id_*` spelling is rejected;
  `read_lane_id_*b_b()` works and is used pervasively. Already in `notes/gaudi-cookbook.md`
  §2.6/§4.2 but not in the chapter.
- **Experiment**: none needed — the listing is the evidence.

### 3.9 ⭐ `SW_L0CS` on loads — an L0 cache streaming hint the manual never mentions

- **Chapter**: ch 4 §4.3, ch 1 §1.5.
- **Evidence**: 1298 `v_*_ld_tnsr_b(..., SW_L0CS)` calls; `tpc-clang -E` shows `SW_L0CS = 0x1 << 5`,
  `SW_L0CD = 0x1 << 5` (same bit, load vs store), `SW_EV_HINT = 0x1 << 6`; the listing shows
  `ld_tnsr l0cs %V0, 0x0, %I2`.
- **Claim/lesson**: there is a per-load cache hint operand; the manual's ch 4 §4.3.4 covers source
  form and folding but not the cache hint. Also sharpens the "no cache" claim: there is an L0 cache
  with a hint bit, and `aso_evict_l0` in `kernel_config`.
- **Experiment**: same kernel with and without `SW_L0CS` on a streaming load; measure.

### 3.10 ⭐ `irf_32bit_compatibility` and the 2 GiB single-tensor ceiling

- **Chapter**: ch 1 §1.5, ch 4 §4.2.9, ch 7.
- **Evidence**: `kv_pages.hpp:23-24` (`kMaxSingleBankFrames = 3855`, `3855 * 557056 =
  2,147,450,880 B < 2 GiB`), `direct_mme_emit.cpp:851` sets `irf_32bit_compatibility = 1`,
  `tpc_descriptor_generator.cpp:210` `isIRF44 ? 0 : 1`, `tpc_node.cpp:234` `is44bitMode() =
  !irf32Mode`, `hal.h:96` `isIRF44ModeSupported = true`.
- **Claim/lesson**: the 32-bit index mode is a descriptor bit; IRF44 mode exists and lifts the 2 GiB
  ceiling. The manual doesn't mention this at all.
- **Experiment**: a TPC kernel with a >2 GiB tensor in IRF44 mode.

### 3.11 Dual-MME and the MME descriptor's structure

- **Chapter**: ch 1 §1.1, ch 2 §2.2, ch 4.
- **Evidence**: `direct_mme.cpp:417-540` (`make_fp8_balanced_w13_tb`, `make_fp8_w2_4w1h`),
  `direct_mme.hpp:22` (engine 0 = DCORE0_MME_0, engine 1 = DCORE2_MME_0),
  `direct_mme_emit.cpp:622` (`add_mme_pair`), `docs/architecture.md:77-79` (balanced dual-MME
  eliminates MoE straggler skew, -94.3% max-of-8 skew).
- **Claim/lesson**: the manual says "4 MME" and "MME ∥ TPC overlaps well" but never says the two MME
  engines can be driven independently with balanced work, or that a single descriptor can carry an
  OUTER_LOOP batch of up to 256.
- **Experiment**: a dual-MME balanced GEMM vs a single-MME one; an OUTER_LOOP batched GEMM vs N
  separate descriptors.

### 3.12 `opt_mask` / `opt_id` — one compiled plan, runtime-selected stage subsets

- **Chapter**: ch 1 §1.4, ch 8 §8.8.
- **Evidence**: `direct_mme_emit.cpp:410-415`, `direct_mme_internal.hpp:1163-1178`
  (`compute_skip_sig`), `dsv41_decode.cpp:155-186` (16 indexer tiles with `set_opt_id(ti)` and
  dynamic `opt_mask` 1..16), `dsv41_decode.cpp:1458`.
- **Claim/lesson**: a way to serve multiple shapes from one plan without recompiling — relevant to
  the manual's specialization-count problem.
- **Experiment**: a plan with 16 optional stages, run with masks 1, 4, 16, and check the emitted
  command bytes and the timing.

### 3.13 `mme_diff` incremental descriptor patching and PDMA patch flush

- **Chapter**: ch 8 §8.5.
- **Evidence**: `direct_mme_emit.cpp:588-610` (only changed words re-emitted),
  `direct_mme_submit.cpp:1543-1630` (`flush_patches_fence63`), `direct_mme.hpp:290`
  (`flush_patches_and_upload`).
- **Claim/lesson**: the per-launch cost of a direct plan is a few patched bytes, not a program
  download.
- **Experiment**: measure the bytes uploaded per step and the host time.

### 3.14 The anchor graph requirement

- **Chapter**: ch 8, ch 9.
- **Evidence**: `graph.cpp:356-378` `run_direct_anchor`, called from every app.
- **Claim/lesson**: direct submission needs one tiny Synapse graph with an MME node and a TPC node
  first. The manual doesn't mention this.
- **Experiment**: skip the anchor and see what fails.

### 3.15 The `hbm_shared` code_pool and its 85 MiB cap / hysteresis

- **Chapter**: ch 8 §8.6, ch 2 §2.5.
- **Evidence**: `phase4a_control_laws.hpp:180-182` (`kTriggerBytes = 84 MiB`, `kTargetBytes = 78
  MiB`, `kHardLimitB = 85 MiB`), `dsv41_dspark_plans.cpp:7-80` (`ensure_code_pool_headroom`,
  `evict_code_pool_if_needed`), `logs/g2m_server.log` (`total=... / 85.00 MiB`).
- **Claim/lesson**: the manual's ch 8 §8.6 says "do not subtract a per-recipe term" and "a recipe
  count HBM problem is almost certainly a host-memory problem". GaudiRun shows a different regime: a
  fixed 85 MiB device-side code pool that *does* fill with plan count and must be evicted with
  hysteresis. On the direct path, compiled plans DO occupy device HBM (in `hbm_shared`).
- **Experiment**: measure `code_pool_used_bytes` vs plan count.

### 3.16 The 544 KiB KV frame and the 8192-row page

- **Chapter**: ch 3 §3.6.5, ch 7.
- **Evidence**: `kv_pages.hpp:10-30` (`kPageRows=8192`, `kPageDataB=512 KiB`, `kPageScB=32 KiB`,
  `kFrameB=544 KiB`, `kMaxPages=129`, `kMaxSingleBankFrames=3855`), `kv_cache.cpp`,
  `dsv41_decode.cpp`.
- **Claim/lesson**: a concrete paged-KV geometry with a 32-bit AGU ceiling.
- **Experiment**: none needed; it's a design example.

### 3.17 The `PACKET_MSG_LONG` +2 credit trick and the `0x80000001` SOB value

- **Chapter**: ch 2 §2.2.
- **Evidence**: `direct_mme_emit.cpp:109-112` (`ml.value = 0x80000001u`, `ml.opcode =
  PACKET_MSG_LONG`, `ml.eng_barrier = 1`), `direct_mme_internal.hpp:127-138`,
  `direct_mme.cpp:786` (`mk->src_data = 0x80000001u`).
- **Claim/lesson**: the SOB increment is encoded in the top bit + count; a `PACKET_MSG_LONG` with
  `0x80000001` adds 1 credit. The manual's ch 2 §2.2 mentions the 15-bit counter but not the
  encoding.
- **Experiment**: read the SOB value after a signal.

### 3.18 `enable_isr: false` and spin sync

- **Chapter**: ch 2, ch 5.
- **Evidence**: `tools/scal-g2m.json` (many `enable_isr: false`), `ep_comm.hpp:5` ("Tier-1
  low-latency spin sync with enable_isr:false"), `direct_mme_internal.hpp:620` (`spin_wait` 50 ms
  spin then sleep).
- **Claim/lesson**: the completion path can be configured to spin rather than take an interrupt.
- **Experiment**: measure host wake latency with `enable_isr` true vs false.

### 3.19 Tier-2 HCL LongSO chaining

- **Chapter**: ch 2 §2.2, ch 3 §3.7.
- **Evidence**: `ep_comm.cpp:50-80` (dlsym of `synStreamGetHclStreamHandle`, `streamWaitEvent`,
  `eventRecord`; probe `long_so_index % 8 == 0 && in [1408,2048)`), `direct_mme.hpp:230-280`
  (`submit_plan_signal_hcl`, `submit_plan_after_hcl`, `submit_overlap_then_join_hcl`),
  `direct_mme.cpp:842-890` (SM3 pools, `sos_pool_long_monitor_wa` SW-67146 WA), `scal-g2m.json`
  (`mme_attention_long_sos` 16, `mme_attention_sm3_monitors` 16).
- **Claim/lesson**: compute can signal HCCL via a hardware monitor without a CPU round-trip, and
  HCCL can signal compute back. The manual's ch 2 §2.2 says cross-engine overlap needs one
  submission; this is a way to overlap compute with a collective across submissions.
- **Experiment**: measure the host round-trip saved.

### 3.20 The `tpc_cmd = 0xa` cache-invalidate bits and the `cache_invalidate lu` prologue

- **Chapter**: ch 9 §9.10, ch 4.
- **Evidence**: `direct_mme_emit.cpp:873` (`push_reg(..., tpc_cmd, ...)` default 0xa),
  `tpc_regs.h:800-810` (`reg_tpc_cmd`: icache bit 0, dcache bit 1, lcache bit 2, tcache bit 3,
  icache_prefetch_64kb bit 4, icache_prefetch_32kb bit 5, qman_stop bit 6),
  `queue_command.cpp:1409-1412` (GC's `InvalidateTPCCaches` sets all four), every `.s` has
  `cache_invalidate lu` at line 9.
- **Claim/lesson**: 0xa = dcache_invalidate | tcache_invalidate; the GC sets all four.
- **Experiment**: none.

### 3.21 `num_valid_srfs = 32` and the SRF patch mechanism

- **Chapter**: ch 9 §9.2.1.
- **Evidence**: `direct_mme_emit.cpp:847` (`num_valid_srfs = 32`), `direct_mme_emit.cpp:860-870`
  (SRF patch tags), `direct_mme.hpp:337` (`srfs` span).
- **Claim/lesson**: scalar parameters are passed in 32 SRF registers; the GC sets
  `num_valid_srfs = nSRF`.
- **Experiment**: none.

### 3.22 `DirectDynMmeSet` and device-chain MME stages

- **Chapter**: ch 8 §8.6, ch 9.
- **Evidence**: `direct_mme_emit.cpp:32-150` (`init_device_stage`),
  `dsv41_dspark_plans_c1.cpp:88-103` (4 stages w13_a, w13_b, w2_a, w2_b),
  `dsv41_c1_zb_gather_qman_gaudi2.c` (TPC kernel writes QMAN ECB packets into RW HBM).
- **Claim/lesson**: a TPC kernel can patch MME descriptors in HBM, and a dynamic MME stage can live
  in normal RW HBM with 0 B code_pool.
- **Experiment**: measure the code_pool saving.

### 3.23 The `host_shared` 64 KiB ring and `kOwnBudget = kOwnRing - 512`

- **Chapter**: ch 8 §8.5.
- **Evidence**: `direct_mme_internal.hpp:43-44`, `direct_mme.cpp:725-731`.
- **Claim/lesson**: the command ring is 64 KiB and a plan that exceeds it throws.
- **Experiment**: measure the max plan size.

---

## 4. Contradictions / sharpenings against the manual

### 4.1 "4 MME engines" — the evidence says 2 engines × 2 cores

- Manual `01-basics.md:35-39` says `getNumMmeEnginesOnDcore()` returns 1 → four DCOREs → **4 MME
  engines**, and "`getNumMmeEngines()` and `getNumMmeCoresPerEngine()` both return 2, i.e. two cores
  per engine (eight cores in total)".
- GaudiRun evidence: `hal.h:65-66` `numMmeEngines = 2`, `numMmeCoresPerEngine = 2`;
  `hal.h:90` `numMmeEnginesOnDcore = 1`; `scal-g2m.json` `mme` cluster = `[DCORE0_MME_0,
  DCORE2_MME_0]` (2 engines); `direct_mme.hpp:22` `engine = 0: DCORE0_MME_0, 1: DCORE2_MME_0`;
  `hal_reader.cpp:24` `getNumMmeEnginesWithSlaves() = getNumMmeEngines() * 2 = 4`.
- **Reading**: 2 engines × 2 cores = 4 cores = the 4 MME tids. The manual's "4 MME engines" and
  "eight cores in total" are both off; the 4 tids are cores, not engines. Worth a correction in
  §1.1.

### 4.2 "No lane id" — contradicted

- Manual `04-execution-model.md:175-176` says "there is no lane id either: the compiler's own string
  table carries `v_lane_id_8/16/32` and the call is rejected".
- GaudiRun: 86 kernels use `read_lane_id_4b_b()`, 3 use `read_lane_id_2b_b()`; `tpc-clang -dM`
  shows `V_LANE_ID_32 = read_lane_id_4b_b()`; the listing shows `READ %V0, V_LANE_ID_32`.
- Already in `notes/gaudi-cookbook.md` §2.6/§4.2; the chapter has not been updated.

### 4.3 "No occupancy / two TPC nodes run strictly back to back" — contradicted at the descriptor level

- Manual `04-execution-model.md:171-226` and §4.6 UNKNOWN 10.
- GaudiRun: `direct_mme_emit.cpp:888-891` (idle TPCs skip `tpc_cmd` and `eng_barrier` so concurrent
  kernels on disjoint TPC partitions run in full hardware parallelism); `dsv41_dspark.cpp:1236-1370`
  and `:2246` use it.
- The manual's own UNKNOWN 10 asks for exactly this experiment; GaudiRun is the answer.

### 4.4 "The 2 KiB SCAL reservation is inside the HAL's SRAM size rather than subtracted again" — sharpened

- Manual `07-sram.md:76-78`.
- GaudiRun: `scal_init_gaudi2.cpp:1959` `getSRAMSize() = sram_size - (tpcBarrierInSram ? 0x800 : 0)`;
  `tools/scal-g2m.json:383` sets `tpc_barrier_in_sram: false` (default `true` in
  `src/scal/configs/gaudi2/default.json`); `direct_mme.cpp:717` takes the min.
- So the 2 KiB is subtracted when `tpc_barrier_in_sram` is true (the default), and the SCAL config
  can turn it off.

### 4.5 "You cannot place a tensor in SRAM from your own code" — true for the graph API, false at the descriptor level

- Manual `07-sram.md:5-8, 402-417` says placement is the compiler's decision and the only route that
  can serve an MME is a graph tensor.
- GaudiRun: `rt_.sram_base()` + raw addresses in MME operand base addresses (`add_mme(..., s_d, 0)`)
  and TPC tensor base addresses (`t3(sram_addr, ...)`), e.g. `dsv41_decode.cpp:166-186` (16 disjoint
  1 MiB SRAM buffers), `dsv41_dfly2.cpp:130-140` (`compute_ac_sram`), `dsv41_engine.hpp:134-150`
  (`sram_route_addrs`, `kW13Pair = 45 MiB`).
- The manual's claim is scoped to the Synapse graph API; at the descriptor level SRAM is just an
  address. This is a third route the manual doesn't have (beyond host DMA and aux tensor), and it is
  the one that serves the MME.

### 4.6 "Every launch downloads the program again" — sharpened

- Manual `08-compilation.md:282-320`.
- GaudiRun: direct plans are pre-uploaded and only patched (`mme_diff`, `flush_patches_fence63`);
  the per-launch cost is a few bytes, not a program download.

### 4.7 "Do not subtract a per-recipe term" / "a recipe count HBM problem is almost certainly a host-memory problem" — different regime

- Manual `08-compilation.md:380-390`.
- GaudiRun: `hbm_shared` code_pool is a device-side 85 MiB pool that fills with plan count and is
  evicted with hysteresis (`phase4a_control_laws.hpp:180-182`, `dsv41_dspark_plans.cpp:7-80`).
  Different regime (direct plans vs recipes), but worth noting.

### 4.8 "All device work must be graph-compiled" — scoped to the PyTorch path

- Manual `00-tldr.md:90`, `AGENTS.md:27`.
- GaudiRun bypasses the graph compiler entirely on the hot path. The rule is about the PyTorch/vLLM
  path; at the SCAL level, pre-built command buffers are the alternative.

### 4.10 "TPC local memory: 1 KB scalar + 80 KB vector" — the compiler's own macros say 16 KiB scalar

- Manual `01-basics.md:400` (ASSUMED, vendor doc) and `00-tldr.md:134` say "1 KB scalar + 80 KB
  vector per core".
- `tpc-clang -march=gaudi2 -dM -E` defines **`MAX_SLM 16384`** and **`MAX_VLM 81920`** — 16 KiB
  scalar local memory, 80 KiB vector local memory. The 16 KiB "small VLM" regime is the
  `small_vlm` descriptor bit (`tpc_non_tensor_descriptor_regs.h:190`), not a separate macro.
- Worth a correction in §1.5: the scalar figure is 16 KiB, not 1 KB.

### 4.9 Confirmations (not contradictions)

- `hal.h:68-69` `numDmaEngines = 10` (8 internal + 2 external), `numInternalDmaEngines = 5` —
  confirms manual §1.2's "10 is a third numbering" and "5 DRAM/SRAM lanes".
- `hal.h:62` `tpcICacheSize = 64 * 1024` — confirms manual §1.5.
- `hal.h:78-80` `clockFreqMHz = 2000`, `hbmBwGBps = 1945`, `sramBwGBps = 6554`, `dmaBwGBps = 970` —
  confirms manual §1.6/§1.7/§7.1.
- `hal.h:99` `numUploadKernelEbPad = 13` — "As a workaround for HW bug H6-3374 we have WA adding
  Wreg32 before use of Engine Barrier" — a hardware bug workaround the manual doesn't mention.
- `hal.h:96` `isIRF44ModeSupported = true` — new.
- `hal.h:81` `mmeAccumulatorH = 256` — new.
- `hal.h:97` `mmeMaxInterleavedSpatialPortsNr = 16` — new.
- `hal.h:95` `baseRegistersCacheSize = 16` — new.

---

## 5. Gaps: things GaudiRun does that the manual doesn't explain

1. **SCAL config as a user-editable resource partition** (`tools/scal-g2m.json`): streams, pools,
   SOB/monitor pools, `enable_isr`, `tpc_barrier_in_sram`. The manual mentions SCAL only in passing
   (`07-sram.md:76`, `08-compilation.md:477`).
2. **The anchor graph** (`run_direct_anchor`) required before direct execution.
3. **The `kernel_config` word** (0x538) and its bits: `small_vlm`, `aso_evict_l0`,
   `num_valid_srfs`, `rd/wr_rate_limit_rst_token`, `irf_32bit_compatibility`.
4. **`irf_32bit_compatibility` / IRF44 mode** and the 2 GiB single-tensor ceiling.
5. **`SW_L0CS` / `SW_L0CD` / `SW_EV_HINT`** load/store cache hints.
6. **`read_lane_id_*b_b()`** (already in notes, not in the chapter).
7. **TPC∥TPC overlap on disjoint partitions** and `eng_barrier` semantics.
8. **The 50 MHz tick profiler** (`PACKET_MSG_LONG op=1`) as an alternative to the profiler.
9. **The sync-manager budget** (254 SOBs, 1413 monitors, 112 MME monitors, 11 reserved chain
   monitors) and the static auditor.
10. **The `PACKET_MSG_LONG` `0x80000001` credit encoding**.
11. **`opt_mask` / `opt_id`** runtime stage selection.
12. **`mme_diff` incremental descriptor patching** and PDMA patch flush.
13. **Dual-MME balanced work** and **OUTER_LOOP** hardware batching.
14. **Tier-2 HCL LongSO chaining** (SM2 monitor → SM3 LongSO, SW-67146 WA).
15. **`enable_isr: false` spin sync**.
16. **The `hbm_shared` code_pool** (85 MiB cap, hysteresis).
17. **The 544 KiB KV frame / 8192-row page** geometry.
18. **The TPC kernel pitfalls** #23.1, #24A, #24B, #25, scalar-L1 false sharing, VLM spill baseline.
19. **The `tpc_cmd` cache-invalidate bits** (0xa vs GC's 0xf).
20. **`num_valid_srfs = 32`** and SRF patching.
21. **`DirectDynMmeSet` / device-chain MME stages** and TPC kernels writing QMAN ECB packets.
22. **The 64 KiB command ring** and `kOwnBudget`.
23. **`hal.h` constants**: `numUploadKernelEbPad = 13` (HW bug H6-3374 WA), `mmeAccumulatorH = 256`,
   `mmeMaxInterleavedSpatialPortsNr = 16`, `baseRegistersCacheSize = 16`.

---

## 6. What the manual claims that GaudiRun can confirm or refute

| manual claim | GaudiRun evidence | verdict |
|---|---|---|
| 4 MME engines (`01-basics.md:35-39`) | `hal.h:65-66` 2 engines × 2 cores; `scal-g2m.json` 2 MME engines | **refute** (4 cores, 2 engines) |
| no lane id (`04-execution-model.md:175-176`) | 86 kernels use `read_lane_id_4b_b()`; `V_LANE_ID_32` macro | **refute** |
| no occupancy / TPC nodes serialise (`04-execution-model.md:171-226`) | `direct_mme_emit.cpp:888-891`; `dsv41_dspark.cpp:1236-1370` | **refute at descriptor level** |
| 2 KiB SCAL reservation inside HAL size (`07-sram.md:76-78`) | `scal_init_gaudi2.cpp:1959`; `scal-g2m.json:383` | **sharpen** (conditional on `tpc_barrier_in_sram`) |
| cannot place a tensor in SRAM (`07-sram.md:5-8`) | raw SRAM addresses in MME/TPC descriptors | **sharpen** (true for graph API, false at descriptor level) |
| every launch downloads the program (`08-compilation.md:282-320`) | `mme_diff`, `flush_patches_fence63` | **sharpen** (direct plans patch a few bytes) |
| do not subtract a per-recipe term (`08-compilation.md:380-390`) | `hbm_shared` 85 MiB code_pool | **different regime** |
| all device work must be graph-compiled (`00-tldr.md:90`) | direct-SCAL path | **scope to PyTorch path** |
| 10 DMA engines / 5 internal (`01-basics.md:657`) | `hal.h:68-69` | **confirm** |
| 64 KiB TPC i-cache (`01-basics.md:401`) | `hal.h:62` | **confirm** |
| 2000 MHz general HAL, 1945 HBM, 6554 SRAM, 970 DMA (`01-basics.md:677`, `07-sram.md:100`) | `hal.h:78-80` | **confirm** |
| 15-bit SOB counter (`02-regions.md:277-284`) | `PACKET_MSG_LONG 0x80000001` encoding | **confirm + add encoding** |
| `synProfilerStart` unsupported for C-API (`04-execution-model.md:945-950`) | tick profiler `PACKET_MSG_LONG op=1` | **confirm + add alternative** |
| 9 rows in §9.9 | 5 more pitfalls in `check_direct_kernels.sh` | **extend** |
| UNKNOWN 09 §9.10 #2 (MMIO 0x538) | `tpc_regs.h:1458` `kernel_config` | **answer** |
| UNKNOWN 04 §4.6 #10 (two TPC contexts) | `direct_mme_emit.cpp:888-891` | **answer** |
| UNKNOWN 01 §1.12 #5 (rate limiters) | `tpc_descriptor_generator.cpp:205-206` `rd=0x20`, `wr=0x6` | **partial answer** (descriptor reset tokens, not the CFG registers) |
