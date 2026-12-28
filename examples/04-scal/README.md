# `examples/04-scal` — SCAL, the layer below Synapse

Companion code for [chapter 4](../../04-scal.md): the direct-SCAL programming model, the
descriptor and packet formats, the resource partition, and the sync-manager budget.

**Four CPU-only programs** — `g++ -std=c++20`, no device, no SynapseAI install — are the in-tree
evidence for the programming-model facts in the chapter: the numbers below are printed by the
programs and **asserted**, so a header or config change fails the run rather than silently
changing the printout. **Four on-device probes** (`05`, `06`, `07`, `08`) reach a real device
through SynapseAI and SCAL, and check the same facts against hardware.

```sh
./run.sh                 # builds and runs the four CPU-only programs
./run_device.sh [module] # builds and runs the four on-device probes (needs a device)
```

| file | what it shows | needs a device? |
|---|---|---|
| [`01_descriptor_layout.cpp`](01_descriptor_layout.cpp) | the `Gaudi2TpcDesc` size (1500 B = 16 tensors + sync object + non-tensor descriptor), the offsets of `kernel_config` (48), `tpc_cmd` (3476), `tpc_execute` (3480), and a decode of the `kernel_config` word (MMIO `0x538`): `small_vlm`, `aso_evict_l0`, `num_valid_srfs`, `rd/wr_rate_limit_rst_token`, `irf_32bit_compatibility`; **plus the MME and EDMA descriptor layouts** — the MME descriptor is the 182 words (728 B) of `block_mme_ctrl_lo` from offset 8 to 736, and the EDMA `block_dma_core` puts `ctx` at `0x860`, `commit` at `0x8EC`, `dst_tsize_0` at `0x8E8`. **Asserts** all the sizes, offsets and the `tpc_cmd` bit values, so a header drift fails the run | **no** |
| [`02_packets_layout.cpp`](02_packets_layout.cpp) | QMAN packet ids and sizes; `packet_msg_long` is 16 B with `op=1` the timestamp write; the SOB masks `VAL=0x7fff`, `INC=0x80000000`, `LONG_SOB=0x1000000`, and that `0x80000001` is "+1 credit". **Asserts** the packet ids, sizes, field offsets and masks | **no** |
| [`03_scal_config.cpp`](03_scal_config.cpp) | reads [`headers/scal-g2m.json`](headers/scal-g2m.json): `tpc_barrier_in_sram=false` (so SCAL reserves 0 B of SRAM, not 2 KiB), the memory pools (`host_shared` 128, `hbm_shared` 256, `hbm_binary` 32), the `mme_attention` stream set, the SOB/monitor pool sizes, `enable_isr:false` on the completion queues. **Asserts** the barrier flag, the three pool sizes, the `mme_attention` stream set and the ISR count | **no** |
| [`04_sync_audit.cpp`](04_sync_audit.cpp) | a condensed copy of the direct-SCAL sync-manager budget auditor (from GaudiRun, Apache-2.0) on three plans: a good one, one that overflows the 254-SOB pool, one with a same-fence credit-stealing race. It **reads the budget from the config** (`mme_attention_sos` 256 → 254 SOB cap, `mme_attention_monitors` 1424 → 1413 TPC monitor end) and **asserts** both the derived budget and the three outcomes | **no** |
| [`05_scal_device_info.cpp`](05_scal_device_info.cpp) | opens a device, reaches SCAL through the fd, and **checks** `sramBase`/`sramSize`, `scal_get_sram_size()` (and the 2 KiB `tpc_barrier_in_sram` delta), the memory pools, `mme_attention_sos` / `mme_attention_monitors`, a stream's alignment (invalid before `set_commands_buffer`), and the host fence counter | **yes** |
| [`06_ring_submit.cpp`](06_ring_submit.cpp) | builds a two-instruction ring (NOP + `LBW_WRITE 0x80000001` to the host fence SOB), submits it to `mme_attention0`, and **checks** the host fence counter advances 0 → 1 — a complete direct-SCAL round trip with no graph. Also probes the ring-budget boundary: submissions of `ring − 512` and `ring − 256` bytes both advance the fence counter; `pi = 2 * ring` is masked to 0 and does not fire | **yes** |
| [`07_pdma_copy.cpp`](07_pdma_copy.cpp) | a hand-built **PDMA** (host↔device) round trip: H2D a 1024-byte pattern to `hbm_shared` in the `SCAL_PDMA_TX_DATA_GROUP`, D2H it back in the `SCAL_PDMA_RX_GROUP`, and **checks** the read-back matches. Also shows the failure when both groups share one submission (they are independent queues, so the D2H overtakes the H2D); `--single-submit` is the negative control | **yes** |
| [`08_mme_gemm.cpp`](08_mme_gemm.cpp) | a hand-built **182-dword MME descriptor**, written by field name from the vendored `block_mme_ctrl_lo` register structs and dispatched from a bare SCAL ring to the `SCAL_MME_COMPUTE_GROUP`: computes `C = A @ B` in BF16 (M=16 K=256 N=512) and **checks** it bit-exact against a CPU reference. Also emits two `PACKET_MSG_LONG` `op=1` 50 MHz hardware timestamps and reads them back, and checks that the descriptor's own sync object fires the host fence | **yes** |

## The vendored headers — provenance and licence

The layout programs include **unmodified vendor headers**, vendored here so the facts can be
checked in-tree rather than trusted from a note. Every file is byte-identical to the public
upstream named below; `headers/SHA256SUMS` records the hash of each file so a mismatch is
checkable (`cd headers && sha256sum -c SHA256SUMS`).

| in-tree path | upstream | licence |
|---|---|---|
| `headers/hcl/scal.h` | `HabanaAI/HCL` → `dependencies/scal/scal.h` | Apache-2.0 (HCL README) |
| `headers/hcl/gaudi2_arc_{common,eng,sched}_packets.h` | `HabanaAI/HCL` → `dependencies/scal/` | SPDX MIT (in each file) |
| `headers/hl-thunk/gaudi2_packets.h` | `HabanaAI/hl-thunk-open` → `include/specs/gaudi2/gaudi2_packets.h` | MIT |
| `headers/hl-thunk/dcore0_sync_mngr_objs_masks.h` | `HabanaAI/hl-thunk-open` → `include/specs/gaudi2/asic_reg/` | MIT |
| `headers/synapseai-core/gaudi2/gaudi2_tpc_descriptor.h` | `HabanaAI/SynapseAI_Core` → `external_includes/gaudi2/` | MIT (`COPYING.MIT` alongside) |
| `headers/synapseai-core/gaudi2/asic_reg_structs/{axuser_regs,gaudi2_types,special_regs_regs,sync_object_regs,tpc_regs,tpc_tensor_regs,tpc_non_tensor_descriptor_regs}.h` | `HabanaAI/SynapseAI_Core` → `external_includes/gaudi2/asic_reg_structs/` | MIT |
| `headers/synapseai-core/gaudi2/asic_reg_structs/{mme_*,dma_core*,qman_cgm}_regs.h` | `heyuanliu-intel/Intel_Gaudi3_Software` @ `6de1f66` → `specs/gaudi2/asic_reg_structs/` (the public mirror of the Gaudi 2 `specs/` tree) | MIT (`COPYING.MIT`) |
| `headers/scal-g2m.json` | `NatTuck/GaudiRun` @ `29d84a0` → `tools/scal-g2m.json` | Apache-2.0 |

`headers/compat/asic_reg/gaudi2_blocks.h` is an **empty shim**, not a vendored file: upstream
`gaudi2_tpc_descriptor.h` includes the 2.3 MB `gaudi2_blocks.h` (54,594 lines of MMIO address
`#define`s) which the descriptor structs do not use. The shim lets the unmodified header
compile without vendoring the address table; the real file is
`HabanaAI/SynapseAI_Core: external_includes/gaudi2/asic_reg/gaudi2_blocks.h`.

## What each header proves

- **`scal.h`** — the SCAL C API surface: `scal_get_handle_from_fd`, `scal_get_sram_size`,
  `scal_get_pool_handle_by_name`, `scal_get_stream_handle_by_name`,
  `scal_stream_set_commands_buffer`, `scal_stream_submit`, `scal_get_so_pool_handle_by_name`,
  `scal_host_fence_counter_wait`, `scal_allocate_buffer`, `scal_get_so_monitor_handle_by_name`
  — and `SCAL_RESERVED_SRAM_SIZE_H6 0x800`.
- **`tpc_non_tensor_descriptor_regs.h`** — `reg_kernel_config` and its bit fields; the
  default `0x1040482` at `0x30` (relative to the non-tensor descriptor).
- **`tpc_regs.h`** — the `kernel_config` entry at `0x538` in the `block_tpc` register window,
  and `reg_tpc_cmd` (the four cache-invalidate bits).
- **`gaudi2_packets.h`** — the QMAN packet ids and the `packet_msg_long` / `packet_msg_short`
  bit fields (`op=1` timestamp write, `eng_barrier`, `msg_barrier`).
- **`dcore0_sync_mngr_objs_masks.h`** — the 15-bit SOB value mask and the `INC` bit.
- **`gaudi2_arc_*_packets.h`** — the ARC-scheduler command structs (`sched_arc_cmd_nop_t`,
  `sched_arc_cmd_dispatch_compute_ecb_list_t`, `sched_arc_cmd_fence_wait_t`,
  `sched_arc_pdma_commands_params_t`, `sched_mon_exp_fence_t`) a direct-SCAL plan encodes.
