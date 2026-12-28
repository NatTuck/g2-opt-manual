# Evidence — SCAL

This is the evidence file for {doc}`04-scal`. It carries the measurements, provenance tables,
source reads, experiment narratives, and the UNKNOWN / dead-end registers that the main chapter
cites. Every number in the main chapter has a pointer here.

**What this chapter is.** A *reference* chapter seeded from the direct-SCAL survey
([`notes/gaudirun-scout-report.md`](../notes/gaudirun-scout-report.md)) and the GaudiRun project
it surveys. Most of it is a **source read** or a **header decode** — a read out of a named file.
A first set of on-device probes has since been run on a real Gaudi 2 (2026-12-24, Synapse 1.24.2,
`habanalabs-graph 1.24.2-481`, driver `1.24.2-52a555d`,
module 6, and 2026-12-28): the device probe, the minimal ring submission, a direct-SCAL TPC
launch, a PDMA round trip, and a hand-built MME GEMM — which **answered five of the survey's 26
experiments** (#5 anchor, #10 the 2 KiB SRAM reservation, #20 the SOB credit, #24 PDMA, #26 the
hand-built MME descriptor). The remaining experiments are still **not run** and are recorded in
{numref}`Evidence %s <ev-scal-unknown>`.

**Provenance policy for this file.** Source reads into the GaudiRun runtime cite
`NatTuck/GaudiRun` at commit **`29d84a0`** (public, Apache-2.0). Source reads into the Synapse
1.16 tree cite the 1.16 source (as {doc}`/evidence/05-synapse` does). The vendored headers in
`examples/04-scal/headers/` are byte-identical to their public upstreams (hashes in
`examples/04-scal/headers/SHA256SUMS`) and their licences are recorded in
[`examples/04-scal/README.md`](../examples/04-scal/README.md).
Counts were re-derived at the pinned commit, not copied from the survey's prose.

---

(ev-scal-config)=
## The SCAL config as a resource partition — source reads and the diff

**source read** — the direct-SCAL config is `NatTuck/GaudiRun` @ `29d84a0`:
`tools/scal-g2m.json` (36 KB, 1200 lines), vendored at
`examples/04-scal/headers/scal-g2m.json`. The config is loaded by `DirectRuntime::ensure_scal_config`
(`src/direct_mme.cpp:665-701`), which sets `SCAL_CONFIG_FILE_PATH` and `SCAL_CFG_FILE_PATH`
**before** the `Device` is constructed and searches a list of candidate paths.

**The config is a resource partition.** It is the SCAL config `scal_get_handle_from_fd` reads at
init; the settings that matter to a direct plan:

| setting | value in `scal-g2m.json` | in the 1.16 `default.json` |
|---|---|---|
| `memory.tpc_barrier_in_sram` | **false** | **true** |
| `memory.control_cores_memory_pools` → `host_shared` | 128 | 128 |
| → `hbm_shared` | **256** | **128** |
| → `hbm_binary` | 32 | 32 |
| → `global_hbm` | 0 (all) | 0 |
| `streams_sets` | 11 sets, incl. `mme_attention` ×1 | 10 sets, no `mme_attention` |
| `sync.sync_managers[].completion_queues[].enable_isr` | `false` on 13 queues | `false` on 4 |

**source read** — the 1.16 default is
`synapse/scal/configs/gaudi2/default.json` in the archived 1.16 tree; the diff above was
computed from both files (98 differences, most of them the added `mme_attention` stream set and
its sync pools).

**`scal_get_sram_size()` and `tpc_barrier_in_sram`.** The 1.16 source has:

```cpp
uint32_t Scal_Gaudi2::getSRAMSize() const
{
    return m_hw_ip.sram_size - (m_tpcBarrierInSram ? SCAL_RESERVED_SRAM_SIZE_H6 : 0);
}
```

— `scal_init_gaudi2.cpp:1959`, and `SCAL_RESERVED_SRAM_SIZE_H6 = 0x800` is in the vendored
`headers/hcl/scal.h`. The direct path takes the minimum of the two sizes
(`src/direct_mme.cpp:716-718`):

```cpp
s.sram_usable = s.sram_size;
if (const uint32_t scal_sram = scal_get_sram_size(s.scal); scal_sram > 0 && scal_sram < s.sram_size)
    s.sram_usable = scal_sram;
```

**The measured budget identity in {doc}`/01-hardware` has no term for the 2 KiB reservation** —
that is because the reservation is *inside* the HAL's SRAM size by default, and the config can
turn it off. The two facts are consistent: the reservation exists when `tpc_barrier_in_sram` is
true, and is 0 when it is false.

**Measured on device (2026-12-24, Synapse 1.24.2 — `habanalabs-graph 1.24.2-481`, driver
`1.24.2-52a555d` — module 6).** `examples/04-scal/05_scal_device_info.cpp`
(CPU-only `03_scal_config.cpp`'s on-device sibling) reports, with `SCAL_CONFIG_FILE_PATH` pointing at
the vendored `scal-g2m.json` (`tpc_barrier_in_sram=false`):

| what | measured |
|---|---|
| `synDeviceGetInfoV2` `sramBase` / `sramSize` | `0x1000fffffd000000` / `0x3000000` (48 MiB) |
| `dramSize` | `0x17bdffef20` (94 GiB) |
| `tpcEnabledMask` | `0xffffff` (24 TPCs) |
| `scal_get_sram_size()` with `tpc_barrier_in_sram=false` | `0x3000000` (= `info.sramSize`) |
| `scal_get_sram_size()` with the default (`true`) | `0x2fff800` (= `info.sramSize` − 2 KiB) |
| pools: `host_shared` / `hbm_shared` / `hbm_binary` | 128 / 256 / 32 MiB total |
| `mme_attention_sos` | size 256, baseIdx 335, smIndex 2, smBase `0x1000007ffc500000` |
| `mme_attention_monitors` | size 1424, baseIdx 621, smIndex 2 |
| `mme_attention0` stream | index 15, `submission_alignment` 1, `command_alignment` 256 |
| `mme_attention_fence0` | sm 2, `so_index` 334, `isr_enabled` false |

The 2 KiB delta is **measured**: the same device returns `0x3000000` with the vendored config and
`0x2fff800` with `tpc_barrier_in_sram` true (or unset), confirming the source-read formula above.
**`scal_stream_get_info` returns −1 before `scal_stream_set_commands_buffer`** — the alignment
fields are only valid after the buffer is set (matches the comment in the vendored `scal.h`).

The inspectable proof. `examples/04-scal/03_scal_config.cpp` reads `scal-g2m.json` and
prints `tpc_barrier_in_sram = false`, the pool sizes, the stream sets, and the `enable_isr`
count. Run it: `./examples/04-scal/run.sh`. The device-side probe is `05_scal_device_info.cpp`,
run by `./examples/04-scal/run_device.sh` (and by `tools/run_examples.sh`).

---

(ev-scal-ring)=
## The command ring — source reads

**source read** — `NatTuck/GaudiRun` @ `29d84a0`:

| what | value | where |
|---|---|---|
| ring size | **64 KiB** (`kOwnRing = 65536`) | `src/direct_mme_internal.hpp:43` |
| usable budget | `ring − 512` (`kOwnBudget = kOwnRing - 512`) | `src/direct_mme_internal.hpp:44` |
| the ring buffer | allocated from `host_shared` | `src/direct_mme.cpp:725-731` |
| submit | `scal_stream_submit(stream, pi & (kOwnRing - 1), sub_align)` | `src/direct_mme_internal.hpp:600` |
| overflow | throws (`pi - run_start + pad + bytes > kOwnBudget`) | `src/direct_mme_internal.hpp:488` |

**MEASURED on device (2026-12-24, Synapse 1.24.2 — `habanalabs-graph 1.24.2-481`, driver
`1.24.2-52a555d` — module 6).** `examples/04-scal/06_ring_submit.cpp`
builds the two-instruction ring (NOP + `LBW_WRITE` of `0x80000001` to the host fence SOB
`smBaseAddr + so_index*4 = 0x1000007ffc500538`), submits 256 bytes (`cmd_align` 256, `sub_align` 1)
with `scal_stream_submit`, and waits: `scal_stream_submit -> 0`, `scal_host_fence_counter_wait -> 0`,
and the host fence counter advances **0 → 1**. This closes the survey's #20 ("does the `0x80000001`
SOB write add 1 credit as read?") — **answered: yes**.

**The ring-budget boundary (MEASURED 2026-12-28, module 6).** `06_ring_submit.cpp` also probes
the ring's limits with three fresh-ring submissions (each `set_commands_buffer` resets
`current_pi` to 0, printed):

- a submission of `ring − 512` bytes (`pi = 65024`) advances the counter — the direct path's
  `ring − 512` budget is usable;
- a submission of `ring − 256` bytes (`pi = 65280`) also advances it — the 512 is a software
  margin, not a hardware limit;
- `pi = 2 * ring` (`131072`) **does not fire** — consistent with `pi` being masked to the ring.

`scal_stream_submit` returns 0 for all three; the distinction is whether the hardware counter
advances. (The exact `pi = ring` case is not asserted: in isolation it does not fire, in a
sequence it can, so the demo asserts only the reproducible facts above.)

**`scal_host_fence_counter_wait` is a delta wait** (MEASURED 2026-12-28, module 6): each call adds
`num_credits` to the fence's `request_counter` and blocks until `ctr >= request_counter`. A second
`wait(1)` with no new submission therefore times out (`rc −2`, `ctr` unchanged), and a
`wait(1)` after a second submission succeeds. So `wait(f, 1, …)` really does wait for one new
credit; it is not an absolute threshold.

The handle and the pool lookups (`src/direct_mme.cpp:714-723`): `scal_get_handle_from_fd`,
`scal_get_stream_handle_by_name(scal, "mme_attention0", &stream)`,
`scal_get_pool_handle_by_name` for `host_shared`, `hbm_shared`, `hbm_binary`. Each failure is a
`throw` at construction — a startup error, not a runtime one.

---

(ev-scal-descriptor)=
## The descriptor layer — header decodes and source reads

**Header decode** (the vendored, byte-identical headers; `examples/04-scal/01_descriptor_layout.cpp`
prints all of this):

| quantity | value |
|---|---|
| `sizeof(Gaudi2TpcDesc)` | **1500** |
| `sizeof(block_tpc_tensor)` | 80 |
| `sizeof(block_sync_object)` | 8 |
| `sizeof(block_tpc_non_tensor_descriptor)` | 212 |
| `sizeof(block_tpc)` (full register window) | 4096 |
| `kernel_config` offset in the non-tensor descriptor | **48** |
| `srf` offset | 60 |
| `tpc_cmd` offset in `block_tpc` | **3476** |
| `tpc_execute` offset | 3480 |
| `kernel_config` reset value | `0x1040482` → `small_vlm=0 aso_evict_l0=1 num_valid_srfs=32 rd=4 wr=4 irf_32bit_compatibility=1` |
| `tpc_cmd` for `dcache_invalidate|tcache_invalidate` | `0xa` |
| `tpc_cmd` for all four invalidates | `0xf` |
| `sizeof(block_mme_ctrl_lo)` | 4096 |
| MME descriptor span (`arch_base_addr` offset 8 .. end of `arch_non_tensor_end` at 640+96) | **728 B = 182 words** |
| `sizeof(block_axuser)` / `sizeof(block_dma_core_ctx)` | 80 / 144 |
| `block_dma_core.ctx` offset (MMIO) | `0x860` (`0xB860`) |
| `block_dma_core.ctx.commit` offset (MMIO) | `0x8EC` (`0xB8EC`) |
| `block_dma_core.ctx.dst_tsize_0` offset (MMIO) | `0x8E8` (`0xB8E8`) |
| `block_dma_core.ctx.wr_comp_wdata` offset | `0x8C4` |
| `block_dma_core.ctx.src_base_lo` / `dst_base_lo` offset | `0x8D8` / `0x8E0` |

All of the above are **asserted** by `examples/04-scal/01_descriptor_layout.cpp` (a header
change fails the run).

**`kernel_config` at MMIO `0x538`.** The register table in the vendored
`tpc_regs.h:1457` has `{ 0x538, 0x1040482, 1 }, // kernel_config`. The bit fields are in the
vendored `tpc_non_tensor_descriptor_regs.h:187-200`:

```c
typedef struct reg_kernel_config {
    union {
        struct {
            uint32_t small_vlm : 1,
                aso_evict_l0 : 1,
                num_valid_srfs : 6,
                rd_rate_limit_rst_token : 8,
                wr_rate_limit_rst_token : 8,
                irf_32bit_compatibility : 1,
                _reserved25 : 7;
        };
        uint32_t _raw;
    };
} reg_kernel_config;
```

This **answers the manual's open UNKNOWN**: {doc}`/evidence/02-tpc`
{numref}`Evidence %s <sec-what-this-chapter-leaves-unknown-4>` item 2 ("what MMIO 0x538
controls") is no longer unknown — it is `kernel_config`. See the update in that register.

**The prologue.** Every `tpc-clang -march=gaudi2` kernel opens with the MMIO read-modify-write of
`0x538` that sets bit 24 (`or.i32 %S0, %S0, 0x1000000`) — see
`examples/02-tpc/lane_probe.c` and its `run_lane_probe.sh`, which compiles a kernel and greps
the `-S` listing for `0x538`.

**The compiler's own `kernel_config` fill** — **source read**, 1.16
`synapse/src/platform/gaudi2/graph_compiler/tpc_descriptor_generator.cpp:202-210`:

```cpp
desc.m_desc.kernel_config.aso_evict_l0            = 1;
desc.m_desc.kernel_config.small_vlm               = tpcNode.isSmallVLMRequired();
desc.m_desc.kernel_config.num_valid_srfs          = nSRF;
desc.m_desc.kernel_config.rd_rate_limit_rst_token = 0x20;
desc.m_desc.kernel_config.wr_rate_limit_rst_token = 0x6;
const bool isIRF44 = tpcNode.is44bitMode();
desc.m_desc.kernel_config.irf_32bit_compatibility = isIRF44 ? 0 : 1;
```

and the direct path's own fill — **source read**, `src/direct_mme_emit.cpp:846-851`: `aso_evict_l0=1`,
`num_valid_srfs=32`, `rd=32`, `wr=6`, `irf_32bit_compatibility=1`.

**`small_vlm` is a descriptor bit, not a compile-time property.** It comes from the ELF header's
`specialFunctionUsed` byte — **source read**, 1.16
`synapse/src/graph_compiler/habana_nodes/tpc_node.cpp:198-212`
(`isSmallVLMRequired() = specialFunctionUsed && (...)`) and
`tpc_elf_api.hpp:103` (`bool specialFunctionUsed; // byte 4`). The 16 KiB "small VLM" regime
is the `small_vlm` descriptor bit.

**`irf_32bit_compatibility` and the 2 GiB ceiling.** `is44bitMode()` (`tpc_node.cpp:227-234`) is
`!irf32Mode` (ELF header byte 41, `tpc_elf_api.hpp:137`). The 1.16 `hal.h:96` has
`isIRF44ModeSupported = true`. The direct path's KV geometry caps a single tensor below 2 GiB
because of this bit: `kMaxSingleBankFrames = 3855` (`3855 × 557056 = 2,147,450,880 B < 2 GiB`),
**source read**, `include/g2m/kv_pages.hpp:23-24`.

**The MME descriptor** — **source read**, `include/g2m/direct_mme.hpp:19-25`:

```cpp
struct MmeDesc {
    uint32_t act = 0;
    uint32_t engine = 0;  // 0: DCORE0_MME_0, 1: DCORE2_MME_0
    std::array<uint32_t, 182> words{};
    ...
};
```

and `engine_mask` (`bit 0: engine 0, bit 1: engine 1`). `with_outer_loop(batch_count, ...)`
transforms a single-activation template into an `OUTER_LOOP` batch (1..256).

**`tpc_cmd`.** `tpc_regs.h:799-813`:

```c
typedef struct reg_tpc_cmd {
    union {
        struct {
            uint32_t icache_invalidate : 1,
                dcache_invalidate : 1,
                lcache_invalidate : 1,
                tcache_invalidate : 1,
                icache_prefetch_64kb : 1,
                icache_prefetch_32kb : 1,
                qman_stop : 1,
                _reserved7 : 25;
        };
        uint32_t _raw;
    };
} reg_tpc_cmd;
```

The direct path's default `tpc_cmd = 0xa` is `include/g2m/direct_mme.hpp:337,344`. The graph
compiler's `InvalidateTPCCaches::calcTpcCmdVal()` (1.16 `queue_command.cpp:1405-1412`) sets all
four.

**The packets** — header decode from the vendored `gaudi2_packets.h`, printed by
`examples/04-scal/02_packets_layout.cpp`:

| packet | id | size |
|---|---|---|
| `PACKET_WREG_32` | `0x1` | 8 B |
| `PACKET_WREG_BULK` | `0x2` | 8 B |
| `PACKET_MSG_LONG` | `0x3` | **16 B** (value 0, ctl 4, addr 8) |
| `PACKET_MSG_SHORT` | `0x4` | 8 B |
| `PACKET_FENCE` | `0x8` | 8 B |
| `PACKET_NOP` | `0xa` | — |

`packet_msg_long`'s `op` is a 2-bit field in `ctl` (`0` write a value, `1` write a timestamp),
with `eng_barrier`, `msg_barrier` and `weakly_ordered` as single bits.

**The direct path's descriptor emission** — **source read**, `src/direct_mme_emit.cpp:873`
(`push_reg(progs[i], 0xb000 + offsetof(gaudi2::block_tpc, tpc_cmd), tpc_cmd, true, tpc_mb)`),
`:880` (`tpc_execute` = 1), and `:888` (idle TPCs in a partitioned stage skip `tpc_cmd` and
`eng_barrier` "so concurrent kernels on disjoint TPC partitions run in full hardware
parallelism without draining each other").

**The descriptor's own 128-byte alignment guard** — **source read**,
`include/g2m/direct_mme.hpp:55-66` (`validate_mme_addr_128b`, "Pitfall #12": MME operand base
addresses must be 128-byte aligned).

---

(ev-scal-elf)=
## TPC ELF upload without the graph compiler — source reads

**source read** — `NatTuck/GaudiRun` @ `29d84a0`: `src/direct_mme.cpp:24-50` (`extract_elf_text`)
reads the ELF, finds the `.text` section, and returns its bytes; `load_tpc_elf` uploads them
into the `hbm_binary` pool. There is **no glue library, no GUID, and no graph compile** on this
path. The 181 kernel `.c` files in `tpc/kernels/` are compiled with `tpc-clang -Wall -Werror -O2
-march=gaudi2` (no `--pre-RA-sched=vliw-td`), producing `.o` and `.s` per kernel
(`tpc/CMakeLists.txt` lists 181 kernels).

**Counts re-derived at `29d84a0`** (the survey's prose had older figures):

| count | survey said | re-derived at `29d84a0` |
|---|---|---|
| kernel `.c` files | 182 | **181** (CMake lists 181; `tpc/CMakeLists.txt`) |
| files using `read_lane_id_4b_b` | 86 | **83** |
| files using `read_lane_id_2b_b` | 3 | **3** |
| `SW_L0CS` occurrences | 1298 | **1312** |
| files with `__local__` | 72 | **72** |
| `tpc_regs.h` `kernel_config` line | 1458 | **1457** |

**Why the numbers differ.** The survey was written against an earlier checkout; the manual's
rule is that a figure is re-derived from the artifact, not the prose. The counts above are from
`rg` over the `29d84a0` tree.

---

(ev-scal-sync)=
## The sync-object budget — source reads

**source read** — `NatTuck/GaudiRun` @ `29d84a0`, `include/g2m/sync_audit.hpp:27-40` and
`src/sync_audit.cpp`:

| resource | budget | where |
|---|---|---|
| SM2 SOBs | **254** (`256` in the config minus 2 reserved: gather + chain) | `sob_pool_cap = 254` |
| per-plan SOB limit | 254 (64 when lane > 0) | `max_sob_per_plan` |
| MME monitors | **112** | `mme_mon_end = 112` |
| TPC monitors | **1413** (`1424` minus 11 reserved chain monitors) | `tpc_mon_end = 1413` |
| host/chain SOB | `-1`; gather SOB `-2` | `SyncSigEvent::sob_rel` |

The auditor (`audit_sync_stages`) checks: pool bounds, producer/consumer credit pairing, a
causal-DAG cycle check (deadlock), and the same-fence credit-stealing race (two stages on the
same engine queue sharing a `fence_id` with no causal order between their producers). A failing
plan throws at `DirectPlan::prepare()`. The CPU-only condensed copy is
`examples/04-scal/04_sync_audit.cpp`; it runs a good plan, an overflow, and a race.

**The SOB credit encoding** — header decode from the vendored
`dcore0_sync_mngr_objs_masks.h`:

| mask | value |
|---|---|
| `DCORE0_SYNC_MNGR_OBJS_SOB_OBJ_VAL_MASK` | **`0x7fff`** (15-bit counter) |
| `DCORE0_SYNC_MNGR_OBJS_SOB_OBJ_INC_MASK` | **`0x80000000`** |
| `DCORE0_SYNC_MNGR_OBJS_SOB_OBJ_LONG_SOB_MASK` | **`0x1000000`** |

**Writing `0x80000001` to an SOB adds one credit** (top bit = increment flag, low bits = value).
**source read** — `src/direct_mme_submit.cpp:87,347,455,768,847` (`s.lbw(sm2 + s.host_sob * 4,
0x80000001u)`) and `src/direct_mme_internal.hpp:700,708`.

**The fence geometry** — **source read**, `src/direct_mme_internal.hpp:47-53`: fence 2 and
fence 3 (`fence_reg(fence3_addr, id) = fence3_addr − (3−id)×0x14`), fence 63 for chaining.

**The sync-manager pool geometry** comes from the SCAL config's `sync` section:
`mme_attention_sos` 256, `mme_attention_monitors` 1424, `mme_attention_long_sos` 16,
`mme_attention_sm3_monitors` 16, `sos_pool_long_monitor_wa` 1 — all in
`headers/scal-g2m.json` and printed by `03_scal_config.cpp`.

---

(ev-scal-pdma-hcl)=
## PDMA and HCL chaining — source reads

**source read** — `NatTuck/GaudiRun` @ `29d84a0`:

- **PDMA**: `include/g2m/direct_mme.hpp:180-230` (`pdma_h2d_sync`, `pdma_d2h_sync`,
  scatter/gather, zero-copy dev-VA scatter via `hlthunk_host_memory_map`, fence-63 pipelines,
  `flush_patches_fence63`); `src/direct_mme_submit.cpp:1543-1630`.
- **Tier-2 HCL**: `src/ep_comm.cpp:50-80` — dlsym of `synStreamGetHclStreamHandle` and HCL's
  `streamWaitEvent` / `eventRecord`; SM2 monitor → SM3 LongSO (`mme_attention_long_sos`,
  `mme_attention_sm3_monitors`, `sos_pool_long_monitor_wa` SW-67146 WA);
  `src/direct_mme.cpp:842-890`; `include/g2m/direct_mme.hpp:230-280`
  (`submit_plan_signal_hcl`, `submit_plan_after_hcl`, `submit_overlap_then_join_hcl`).
- **`enable_isr: false` spin sync**: `src/ep_comm.cpp:5` ("Tier-1 low-latency spin sync with
  enable_isr:false"), `src/direct_mme_internal.hpp:620` (`spin_wait`, 50 ms spin then sleep).

---

(ev-scal-pdma)=
## PDMA — a measured round trip

**MEASURED (2026-12-24, Synapse 1.24.2 — `habanalabs-graph 1.24.2-481`, driver
`1.24.2-52a555d` — module 6).** `examples/04-scal/07_pdma_copy.cpp` builds a PDMA command buffer by
hand and verifies the bytes that come back. A 1024-byte pattern `(i*7+3) & 0xff` is written into a
`host_shared` buffer, copied to an `hbm_shared` buffer by a
`sched_arc_cmd_pdma_batch_transfer_t` in the `SCAL_PDMA_TX_DATA_GROUP` (H2D), copied back by one in
the `SCAL_PDMA_RX_GROUP` (D2H), and the read-back is compared: **all 1024 bytes match**.

The command is a 16-byte header + one 20-byte `sched_arc_pdma_commands_params_t`:

| field | H2D | D2H |
|---|---|---|
| `opcode` | `SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER` (8) | same |
| `engine_group_type` | `SCAL_PDMA_TX_DATA_GROUP` (5) | `SCAL_PDMA_RX_GROUP` (6) |
| `workload_type` | `ENG_PDMA_ARC_CMD_BATCH_NO_FRAGMENTATION` (1) | same |
| `stream_ctxt_id` | `PDMA_DIR_HOST2DEV` (1) | `PDMA_DIR_DEV2HOST` (0) |
| `has_payload` / `batch_count` | 1 / 1 | 1 / 1 |
| `pay_data` / `pay_addr` | `0x80000001` / host SOB addr | same |

**The two PDMA groups are independent queues.** With the H2D and the D2H in **one** submission and
one fence wait, the D2H **overtakes** the H2D and the read-back is stale — measured, and it is
deterministic (3/3 runs). The demo therefore submits the H2D, waits for its credit, then submits
the D2H (the direct path's `pdma_h2d_sync` then `pdma_d2h_sync` pattern), and only then reads back.
The `--single-submit` flag is the negative control: it asserts the race, and returns 0 when the
race is observed.

**`scal_stream_submit`'s `pi` is a cumulative producer index**, masked `pi & (ring − 1)` before the
call; a second submission must advance `pi` past the first (the ring demo and the direct path both
do this). Treating `pi` as a per-submission offset makes the second submission overwrite the first.

---

(ev-scal-edma)=
## EDMA — what a compiled recipe's DMA program looks like

The "DMA" engine a recipe uses is **EDMA** (`SCAL_EDMA_COMPUTE_GROUP`, engine group 2; five
compute engines `DCORE0_EDMA_0/1`, `DCORE1_EDMA_0/1`, `DCORE2_EDMA_0` per the vendored
`scal-g2m.json`), distinct from PDMA (the host↔device PCIe engine, `SCAL_PDMA_*_GROUP`).

**Source read** (the archived 1.16 tree, `platform/gaudi2/graph_compiler/`):

- **The descriptor** is `gaudi2::DmaDesc` = `block_axuser_dma_core_ctx` (240 B): an 80-byte
  `block_axuser`, 4 words of padding, then a 144-byte `block_dma_core_ctx`. Its register window is
  `DMA_BLOCK_BASE 0xB000` + `ctx_axuser` at 0x800 → `ctx` at **0xB860**; `ctx.commit` at
  **0xB8EC**, `ctx.wr_comp_wdata` at **0xB8C4**, `ctx.src_base_lo` at **0xB8D8**,
  `ctx.dst_base_lo` at **0xB8E0** (computed from the vendored `dma_core_ctx_regs.h` / `dma_core_regs.h`).
- **The descriptor generator** (`dma_descriptor_generator.cpp`) sets `src_tsize_0` = dim-0 bytes,
  `src_tsize_1..4` = dims in elements, `*_stride_*` = bytes, `src/dst_offset_*` and
  `src/dst_base_*` from the ROI, and for a transpose `te_numrows` and `ctrl.transpose`/`dtype`.
- **The `commit` register** (`DmaDescQueue::getCommitRegVal`) sets `add_offset_0 = 1` always,
  `wr_comp_en = 1` when signalling (or for transpose, a HW-bug workaround), `mem_set` for a
  memset, `lin` for a linear DMA.
- **Completion** is `wr_comp_wdata = (0xC0000000 & (SYNC_OP_ADD << 29)) | 1` = `0x80000001`
  (increment by 1), written to `wr_comp_addr_lo/hi` (the sync-object address).

**MEASURED (2026-12-24, Synapse 1.24.2, module 6).** A serialized `memcpy` recipe
(`synRecipeSerialize`; the compiler lowers `memcpy` to a `memcpy_dma` node, so this is the
compiler's own EDMA program) was decoded. The 264-byte execution blob is a QMAN program whose
packets are, in order:

1. a **base-register latency workaround** the compiler always emits: `WREG32 0xa2c8 = 1` then a
   `FENCE` (the same `BaseRegLatencyWaBlob` the eager template uses);
2. the descriptor register writes — `0xb810` (`axuser.hb_wr_reduction`), `0xb86c` (`ctx.idx`),
   `0xb870` (`ctx.idx_inc`), `0xb8bc` (`ctx.wr_comp_addr_hi`), a bulk write of
   `0xb8c0..0xb8e0`, and the tensor bases;
3. **`0xb8e8` (`ctx.dst_tsize_0`) written last, with `swtc=1`** (switch CQ: the descriptor is
   pushed into the ARC command queue).

The compiler's EDMA program **never writes `ctx.commit`** — the `commit` value lives in the
**work-distribution context** (`edma_wd_ctxt_t.dma_commit_reg`, 196 B) that the **dynamic ECB
list** copies into the engine's DCCM with an `ECB_CMD_SCHED_DMA` and then commits with
`ECB_CMD_WD_FENCE_AND_EXE` (`dma_completion=1`, `wd_ctxt_id`). The static list only *loads* the
descriptor registers; the dynamic list *fires* the descriptor.

**Not yet demonstrated: a hand-built EDMA copy from a bare SCAL ring.** The PDMA round trip above
is the demonstrated host↔device path; the EDMA descriptor layout above is a source read plus a
decoded compiler recipe. A direct-SCAL EDMA dispatch that fires a fence has not been built — see
the UNKNOWN register.

---

(ev-scal-anchor)=
## The anchor requirement — source read

**MEASURED (2026-12-24, Synapse 1.24.2 — `habanalabs-graph 1.24.2-481`, driver `1.24.2-52a555d` —
module 6): the anchor IS required.** `examples/02-tpc/lane_device.cpp`
is a direct-SCAL TPC dispatch (no graph compile). **With** the anchor graph it works: the fence
fires and the kernel's output reads back correct. **Without** it the direct dispatch
**does not signal the fence** (`scal_host_fence_counter_wait` times out, rc −2) and the device
reports a **critical error that requires a restart** ("Synapse detected a device critical error
that requires a restart"); the output readback then fails and the process aborts. The survey's #5
("skip the anchor and see what fails") is **answered**: what fails is the direct TPC dispatch's
completion signal, and the device errors out.

**In-tree repro:** `examples/02-tpc/run_lane_device.sh <module> --no-anchor` (the negative
control — expected to fail with the DRIFT lines above and a device critical error). The anchor
is required for the **MME** path too: `examples/04-scal/08_mme_gemm.cpp` runs the same anchor
graph first and has the same `--no-anchor` negative control ({numref}`Evidence %s <ev-scal-mme>`).

**Source read** — `NatTuck/GaudiRun` @ `29d84a0`, `src/graph.cpp:356-378` (`run_direct_anchor`):
it compiles and runs one tiny Synapse graph with a `gemm` node and a TPC node (`add_fwd_bf16`),
with the comment "so both MME and TPC engines initialize their ARC static recipe state before
Direct execution". It is called from every application before direct execution
(`apps/g2m_server.cpp:89`, `apps/g2m_dsv41_test.cpp:137`, `apps/g2m_direct_tool.cpp:670,1213`,
`apps/g2m_comm_bench.cpp:90`).

---

(ev-scal-tick)=
## The tick profiler — source reads

**source read** — `NatTuck/GaudiRun` @ `29d84a0`:

- `src/direct_mme.cpp:1215-1360` (`enable_device_tick_profiler`, `collect_device_ticks`).
- `src/direct_mme_internal.hpp:127-138` (`push_timestamp`): `PACKET_MSG_LONG`, `op = 1`,
  `weakly_ordered = 1`, `addr` the HBM slot.
- `src/direct_mme_emit.cpp:875-885` (emitted after `tpc_cmd` with `msg_barrier=0`).
- Default clock **49.97681 MHz** — `src/direct_mme.cpp:1237-1243`
  (`device_tick_mhz()`, `set_device_tick_mhz()`).
- The overhead claim (`< 1%` ratio distortion) is in `docs/architecture.md:82-84` — a **project
  claim, not an independent measurement here**.

The packet's shape is printed by `examples/04-scal/02_packets_layout.cpp` (16 bytes, `ctl =
0x3110000` for a timestamp packet with `op=1`, `weakly_ordered=1`).

**MEASURED (2026-12-28, module 6):** `examples/04-scal/08_mme_gemm.cpp` emits a `PACKET_MSG_LONG`
`op=1` before and after a hand-built MME descriptor and reads the two HBM words back. Both are
nonzero and ordered (`delta = 56 ticks = 1.12 µs` at 49.97681 MHz on the measured run), so the
50 MHz timestamp write is real on this hardware. The `< 1%` overhead claim is still a project
claim, not measured here.

---

(ev-scal-mme)=
## The MME descriptor on silicon — a hand-built GEMM

**MEASURED (2026-12-28, Synapse 1.24.2 — `habanalabs-graph 1.24.2-481`, driver `1.24.2-52a555d` —
module 6): a hand-built 182-dword MME descriptor dispatched from a bare SCAL ring computes a
bit-exact BF16 GEMM.** `examples/04-scal/08_mme_gemm.cpp` builds the descriptor by field name
from the vendored `block_mme_ctrl_lo` register structs, writes it as one `PACKET_WREG_BULK` at
`0xB008` followed by `cmd` (`0xB004`) = `0x3ff` and a terminating `PACKET_NOP` (`swtc=1`),
dispatches it to `SCAL_MME_COMPUTE_GROUP` on the `mme_attention0` stream, and waits on the host
fence. For `C[16,512] = A[16,256] @ B[256,512]` the read-back matched the CPU reference with
**max |C − A·B| = 0 (0 of 8192 elements differ)**. The fence fired from the descriptor's own
sync object (`arch_sync_obj_addr0`/`val0` = `0x80000001`), not from a separate packet: the
host fence counter went 0 → 1 with no `PACKET_MSG_LONG` credit write in the program.

**The descriptor is exactly 182 words = 728 bytes.** `sizeof(block_mme_ctrl_lo)` is 4096 (the
full register window); the descriptor spans `arch_base_addr` (offset 8) through the end of
`arch_non_tensor_end` (offset 736): `736 − 8 = 728 = 182 × 4`. `08_mme_gemm.cpp` copies those
182 words straight out of the register struct (`memcpy(words, (char*)&reg + 8, 182*4)`), so the
layout is the hardware's, not hand-counted offsets.

**The descriptor's shape** (the 4w1h BF16 GEMM from GaudiRun's
`MmeTemplate::make_attn_pv_4w1h_single`, `src/direct_mme.cpp:331`, Apache-2.0):

| field | value |
|---|---|
| `header_low.trans_a` / `trans_b` | `1` / `0` (A row-major `A[M,K]`, B row-major `B[K,N]`) |
| `header_low.agu_reads_a` / `agu_reads_b` | `0x01` / `0x1e` |
| `header_low.double_accums`, `store_en0` | `1`, `1` |
| `header_low.data_type_in` / `data_type_cout` | `9` / `9` (BF16) |
| `header_high.partial_height_loop_a/b` | `1` (M loop) / `2` (N loop) |
| `eus_master` / `eus_slave` | `0x10759C3F` / `0x10359CBF` (4w1h crossbar) |
| `arch_sync_obj_dw0` | `0x0001BF7F` (master waits for slave, `signalEn0`) |
| `arch_sync_obj_addr0` | the host fence SOB address |
| `arch_sync_obj_val0` / `val1` | `0x80000001` (+1 credit) |
| `arch_non_tensor_end.rate_limiter` | `0x00040404` (`08_mme_gemm.cpp:234`; the header default is `0x08040404`) |
| `cmd` (`0xB004`) | `0x3ff` |

**The descriptor layout is the hardware's.** The fields above are the same ones
`MmeTemplate::make_attn_pv_4w1h_single` sets; **source read** — `NatTuck/GaudiRun` @ `29d84a0`,
`src/direct_mme.cpp:331-414`. `08_mme_gemm.cpp` sets them through the vendored register structs
(field names), not hand-counted offsets, so the layout comes from `block_mme_ctrl_lo` itself.

**A `PACKET_MSG_LONG` with `op=1` writes a 50 MHz timestamp, and it reads back.** The same
program puts one timestamp packet before the descriptor and one after (each `op=1`,
`weakly_ordered=1`, `msg_barrier=0`, `addr` an HBM slot). The two words read back nonzero and
ordered; on the measured run `delta = 56 ticks = 1.12 µs` at 49.97681 MHz. That is the direct
path's tick-profiler instrument (`src/direct_mme_internal.hpp:127-138`), demonstrated on device
for the first time here. **The overhead claim (`< 1%`) is still not measured.**

**The anchor is required for the MME path too.** `08_mme_gemm.cpp` runs the same anchor graph
(one tiny Synapse graph with an MME node `gemm` and a TPC node `add_fwd_bf16`) and has the same
`--no-anchor` negative control; without it the direct MME dispatch's fence never fires
(`scal_host_fence_counter_wait` rc −2) and the device reports a critical error requiring a
restart — the same failure the TPC path shows ({numref}`Evidence %s <ev-scal-anchor>`).

**The MME register headers are vendored.** `mme_ctrl_lo_regs.h`, `mme_address_descriptor_regs.h`,
`mme_agu_core_regs.h`, `mme_tensor_regs.h`, `mme_non_tensor_descriptor_regs.h`,
`mme_non_tensor_descriptor_start_regs.h`, and (for the EDMA decode below) `dma_core_ctx_regs.h`,
`dma_core_regs.h`, `qman_cgm_regs.h` are byte-identical (hash in
`examples/04-scal/headers/SHA256SUMS`) to `heyuanliu-intel/Intel_Gaudi3_Software` @ `6de1f66` →
`specs/gaudi2/asic_reg_structs/`, the public mirror of the Gaudi 2 `specs/` tree, MIT
(`COPYING.MIT`).

**A crash to avoid:** freeing a host buffer (`synHostFree`) while a `synMemCopyAsync` is still
in flight kills the device with a critical error. The demo synchronises every upload before
freeing the staging buffer.

---

(ev-scal-unknown)=
## The UNKNOWN register — the survey's unrun experiments

The direct-SCAL survey (`notes/gaudirun-scout-report.md` §3) proposes 23 experiments; three more
(#24 PDMA, #25 EDMA, #26 MME descriptor) were added once the layer was probed. Five rows are
**ANSWERED**, the rest are **UNKNOWN**, with what would settle each. The rows that bear on other
chapters are also listed there.

| # | question | status | what would settle it |
|---|---|---|---|
| 1 | Does `kernel_config`'s `small_vlm` bit (not the source) decide the 16 KiB VLM boundary? | **UNKNOWN** — the bit and its source (`specialFunctionUsed`) are read, not tested | compile a kernel with a special function and read ELF header byte 4; declare 12/14/16/17 KB `__local__` arrays with and without a special function |
| 2 | Does `irf_32bit_compatibility = 0` lift the 2 GiB single-tensor ceiling? | **UNKNOWN** — the bit and `isIRF44ModeSupported = true` are read | a TPC kernel with a >2 GiB tensor in IRF44 mode |
| 3 | Do two TPC kernels overlap on disjoint TPC partitions? | **UNKNOWN at the descriptor level** — `direct_mme_emit.cpp:888-891` says idle TPCs skip `tpc_cmd`/`eng_barrier` so partitioned kernels run in parallel; that is a source comment, not a measurement | a direct plan with two `add_tpc_grid` calls (`tpc_start=0,tpcs=12` and `tpc_start=12,tpcs=12`) and measure union vs sum |
| 4 | What is the host launch overhead of a direct plan vs a one-node recipe? | **UNKNOWN** — the survey proposes the measurement | measure both |
| 5 | Is `run_direct_anchor` strictly required? | **ANSWERED — YES** (MEASURED 2026-12-24): without the anchor the direct TPC dispatch never signals the fence and the device reports a critical error; with it the fence fires and output is correct ({numref}`Evidence %s <ev-scal-anchor>`) | done |
| 6 | What is the tick profiler's overhead? | **UNKNOWN** — a project claim of `< 1%`, not measured here | enable it on a direct plan and compare against `prof=0` |
| 7 | What is the SOB/monitor ceiling of a plan? | **UNKNOWN** — the budget (254 SOBs, 112 MME monitors, 1413 TPC monitors) is read; the ceiling is not measured | build a plan with N stages and find where `prepare()` throws |
| 8 | What does a monitor wait cost vs a fence? | **UNKNOWN** | measure |
| 9 | What does `SW_L0CS` buy on a streaming load? | **UNKNOWN** — the hint exists and is used pervasively (1312 occurrences at `29d84a0`); its effect is not measured here | same kernel with and without `SW_L0CS` |
| 10 | Does `tpc_barrier_in_sram: false` actually return the 2 KiB? | **ANSWERED — YES** (MEASURED 2026-12-24): `scal_get_sram_size()` is `0x3000000` with the vendored config (`false`) and `0x2fff800` with the default (`true`), a 2 KiB delta ({numref}`Evidence %s <ev-scal-config>`) | done |
| 11 | What is the `hbm_shared` code-pool ceiling vs plan count? | **UNKNOWN** — the 85 MiB cap and hysteresis (84 MiB trigger / 78 MiB target) are read from `include/g2m/phase4a_control_laws.hpp:180-182` | measure `code_pool_used_bytes` vs plan count |
| 12 | Does dual-MME balanced work eliminate straggler skew? | **UNKNOWN** — the survey cites `docs/architecture.md:77-79` (-94.3 % max-of-8 skew), not measured here | a dual-MME balanced GEMM vs a single-MME one |
| 13 | What does `OUTER_LOOP` batching save vs N descriptors? | **UNKNOWN** | an OUTER_LOOP batched GEMM vs N separate descriptors |
| 14 | What does `opt_mask`/`opt_id` stage selection buy? | **UNKNOWN** — `compute_skip_sig` is read (`src/direct_mme_internal.hpp:1163-1178`) | a plan with 16 optional stages, masks 1/4/16, check emitted bytes and timing |
| 15 | What is the per-launch byte cost of `mme_diff` patching? | **UNKNOWN** | measure the bytes uploaded per step and the host time |
| 16 | Does `enable_isr: false` reduce host wake latency? | **UNKNOWN** | measure with `enable_isr` true vs false |
| 17 | What does HCL LongSO chaining save in host round-trip? | **UNKNOWN** | measure |
| 18 | What does a `DirectDynMmeSet` device-chain stage save in code_pool? | **UNKNOWN** | measure |
| 19 | What is the max plan size that fits the 64 KiB ring? | **PARTIALLY ANSWERED** (MEASURED 2026-12-28): a submission of `ring − 512` and of `ring − 256` bytes both advance the fence counter; `pi = 2 * ring` does not fire. So the direct path's `ring − 512` budget is a software margin and the hardware limit is the ring itself ({numref}`Evidence %s <ev-scal-ring>`). The max *plan* size (descriptors + configs, not raw fill) is still unmeasured | measure a real plan's size against the ring |
| 20 | Does the `0x80000001` SOB write add 1 credit as read? | **ANSWERED — YES** (MEASURED 2026-12-24): a hand-built ring with `LBW_WRITE 0x80000001` to the host fence SOB advances the host fence counter 0 → 1 ({numref}`Evidence %s <ev-scal-ring>`) | done |
| 21 | Does a >2 GiB tensor work with IRF44? | **UNKNOWN** | see #2 |
| 22 | What does `num_valid_srfs = 32` cost vs fewer? | **UNKNOWN** | measure |
| 23 | Does the `tpc_cmd = 0xa` (vs 0xf) cache-invalidate default matter? | **UNKNOWN** | measure |
| 24 | Does a hand-built PDMA H2D/D2H round trip carry bytes correctly? | **ANSWERED — YES** (MEASURED 2026-12-24): H2D then D2H of a 1024-byte pattern reads back identical; the two PDMA groups are independent queues, so one submission lets the D2H overtake the H2D ({numref}`Evidence %s <ev-scal-pdma>`) | done |
| 25 | What does a hand-built EDMA (device DMA) copy need to fire a fence? | **UNKNOWN** — the descriptor layout and the compiler's EDMA program are decoded (a serialized `memcpy` recipe: register loads, `dst_tsize_0` last with `swtc=1`, `commit` supplied from the work-distribution context by `SCHED_DMA` + `WD_FENCE_AND_EXE`), but a direct-SCAL EDMA dispatch from a bare ring has not been made to fire a fence ({numref}`Evidence %s <ev-scal-edma>`) | build a direct EDMA dispatch and find what makes it commit |
| 26 | Does a hand-built 182-dword MME descriptor compute a correct GEMM from a bare ring? | **ANSWERED — YES** (MEASURED 2026-12-28): a descriptor built by field name from `block_mme_ctrl_lo` and dispatched to `SCAL_MME_COMPUTE_GROUP` computed `C[16,512] = A[16,256] @ B[256,512]` with max abs diff 0 (bit-exact); the descriptor's own sync object fired the host fence; two `PACKET_MSG_LONG` `op=1` timestamps read back nonzero and ordered ({numref}`Evidence %s <ev-scal-mme>`) | done |

---

**Tagging convention** as throughout: MEASURED / source read / ASSUMED / INFERRED / UNKNOWN, see
`README.md`. The source reads here are against `NatTuck/GaudiRun` @ `29d84a0` and the 1.16
Synapse tree; the vendored headers are byte-identical to their public upstreams.
