# SCAL

**Kind: reference.** SCAL — the layer below Synapse: the handle, the resource partition, the
command ring, the raw descriptor formats, the sync-object budget, and the routes that bypass the
graph compiler.

**Evidence:** {doc}`evidence/04-scal` carries the source reads, provenance tables, and the
UNKNOWN register this chapter cites. Runnable examples are in
[`examples/04-scal/`](examples/04-scal/README.md) (four CPU-only programs plus four on-device
probes) and [`examples/02-tpc/`](examples/02-tpc/README.md) (`lane_probe.c` CPU-only, and
`lane_device.cpp` an on-device direct-SCAL TPC launch). `tools/run_examples.sh` runs a selection
of them and checks the results.

Synapse is the layer the manual usually talks to: graphs, recipes, `synLaunch`. **SCAL is the
layer underneath it** — the library that owns the command rings, the memory pools, the
synchronisation objects, and the ARC-scheduler queues that the Synapse runtime feeds. A
Synapse recipe is one client of SCAL; a *direct-SCAL* program is another, and it is what you
write when you want to submit pre-built command buffers to the engines yourself and skip the
graph compiler on the hot path.

> **Scope.** Most of what follows is the *interface*, documented from source reads and header
> decodes. A few probes have been run on a real Gaudi 2 — the device probe, a minimal ring
> submission, a direct-SCAL TPC launch, a PDMA round trip, and a hand-built MME GEMM — and they
> answered five of the survey's experiments (the anchor, the 2 KiB SRAM reservation, the SOB
> credit, PDMA, the MME descriptor); the rest of the 26 proposed experiments (what
> `kernel_config` costs, whether TPC partitions overlap, what the tick profiler costs, what a
> direct EDMA copy needs) are still mostly unrun (one is partially answered) and recorded in
> {numref}`Evidence %s <ev-scal-unknown>`. Do not read an
> interface fact as a measured performance claim.

---

(sec-scal-the-handle-and-the-config-file)=
## The handle and the config file

SCAL is reached from a Synapse device fd:

```c
int scal_get_handle_from_fd(int fd, scal_handle_t* scal);
uint32_t scal_get_sram_size(const scal_handle_t scal);
```

`synDeviceGetInfoV2` gives you `info.fd`, `info.sramBaseAddress` and `info.sramSize`. The SCAL
handle comes from that fd; the **config file path must be set before the device is constructed**
— `SCAL_CONFIG_FILE_PATH` (or `SCAL_CFG_FILE_PATH`), because SCAL reads it when it initialises,
not when you ask for a stream. The full API surface is in the vendored
[`examples/04-scal/headers/hcl/scal.h`](examples/04-scal/headers/hcl/scal.h).

**The config file is a resource partition, not a settings file.** It is where the streams, the
memory pools, the SOB and monitor pools, the interrupt settings and the SRAM reservation are
decided. The manual vendors a working one:
[`examples/04-scal/headers/scal-g2m.json`](examples/04-scal/headers/scal-g2m.json), with
[`03_scal_config.cpp`](examples/04-scal/03_scal_config.cpp) reading it back:

| what the config decides | the key | what it means |
|---|---|---|
| **SRAM reservation** | `memory.tpc_barrier_in_sram` | `true` (the default) makes SCAL reserve `SCAL_RESERVED_SRAM_SIZE_H6 = 0x800` (2 KiB) of SRAM; `false` reserves none |
| **memory pools** | `memory.control_cores_memory_pools` | `global_hbm`, `host_shared`, `hbm_shared`, `hbm_binary` — the sizes the direct path allocates from |
| **streams** | `streams_sets` | named stream sets (`compute` ×3, `pdma_rx` ×3, …, `mme_attention` ×1) |
| **sync budget** | `sync` | the SOB pools, monitor pools, completion queues, host fence counters |
| **interrupt vs spin** | `sync.sync_managers[].completion_queues[].enable_isr` | `false` makes the completion path spin rather than take an interrupt |

**The 2 KiB SRAM reservation is conditional.** The default config has `tpc_barrier_in_sram:
true`; the direct-SCAL config sets it `false`, and `scal_get_sram_size()` then returns the full
`info.sramSize` ({numref}`Evidence %s <ev-scal-config>`). The usable SRAM is the **minimum** of the two:

```c
s.sram_usable = s.sram_size;
if (const uint32_t scal_sram = scal_get_sram_size(s.scal); scal_sram > 0 && scal_sram < s.sram_size)
    s.sram_usable = scal_sram;
```

This is the mechanism behind the "2 KiB inside the HAL's SRAM size" note in
{numref}`sec-what-it-is-one-48-mib-pool-immediately-below-dram` — the reservation is real but the config can
turn it off. **Source reads and the config diff:** {numref}`Evidence %s <ev-scal-config>`.

**Measurements:** the pool sizes, the stream sets and the `enable_isr` count as the config
reader prints them, and the on-device probe's numbers — {numref}`Evidence %s <ev-scal-config>`.
The device probe [`05_scal_device_info.cpp`](examples/04-scal/05_scal_device_info.cpp) reads
`sramBase`/`sramSize`, `scal_get_sram_size()`, the pools, the SOB/monitor pools, a stream's
alignment and the host fence counter from a live device and checks them against this chapter.

---

(sec-scal-streams-pools-and-the-command-ring)=
## Streams, pools, and the command ring

A direct-SCAL plan owns its own command ring inside a SCAL pool:

```c
int scal_get_stream_handle_by_name(const scal_handle_t scal, const char *stream_name,
                                   scal_stream_handle_t *stream);
int scal_allocate_buffer(const scal_pool_handle_t pool, uint64_t size,
                         scal_buffer_handle_t *buff);
int scal_stream_set_commands_buffer(const scal_stream_handle_t stream,
                                    const scal_buffer_handle_t buffer);
int scal_stream_submit(const scal_stream_handle_t stream, unsigned pi,
                       unsigned submission_alignment);
```

The ring is a `host_shared` buffer; the submit's `pi` is the producer index, masked to the ring
size, and `submission_alignment` is the stream's required alignment. **A plan that does not fit
in the ring throws — it does not spill.** A working ring is **64 KiB**, with a usable budget of
`ring − 512` bytes ({numref}`Evidence %s <ev-scal-ring>`).

**Pools are named, and the direct path needs three:** `host_shared` (the ring and patch
buffers), `hbm_shared` (device-side code and staging) and `hbm_binary` (the uploaded TPC ELF).
A missing pool or a missing stream is a startup error, not a runtime one. **Source reads:**
{numref}`Evidence %s <ev-scal-ring>`.

**Measurements:** the ring size, the budget and the submit call — {numref}`Evidence %s <ev-scal-ring>`.
The on-device demo [`06_ring_submit.cpp`](examples/04-scal/06_ring_submit.cpp) builds a two-instruction
ring (a `NOP` and an `LBW_WRITE` of `0x80000001` to the host fence SOB), submits it, and waits for
the host fence counter to advance from 0 to 1 — a complete direct-SCAL round trip with no graph.
It also probes the boundary: submissions of `ring − 512` and of `ring − 256` bytes both advance
the fence counter, and `pi = 2 * ring` does not fire (consistent with `pi` being masked to the
ring) — the `ring − 512` budget is a software margin, and the hardware limit is the ring itself
({numref}`Evidence %s <ev-scal-ring>`).

---

(sec-scal-the-descriptor-layer)=
## The descriptor layer: raw MME and TPC descriptors

Above SCAL's ring sit the engine descriptors, and at this layer they are plain words:

- **MME**: a raw **182-dword** descriptor. Its engine is selected by a field (`0: DCORE0_MME_0`,
  `1: DCORE2_MME_0`) — the two MME engines the SCAL config lists. A template can carry an
  `OUTER_LOOP` batch (up to 256) and a per-descriptor engine mask. The 182 words are exactly the
  `block_mme_ctrl_lo` register block from `arch_base_addr` (offset 8) to the end of
  `arch_non_tensor_end` (offset 736): `736 − 8 = 728 = 182 × 4`. **A hand-built descriptor
  works on device**: [`08_mme_gemm.cpp`](examples/04-scal/08_mme_gemm.cpp) writes those 182
  words by field name from the vendored register structs, dispatches them to
  `SCAL_MME_COMPUTE_GROUP` from a bare ring, and computes `C[16,512] = A[16,256] @ B[256,512]`
  in BF16 **bit-exact** (max |C − A·B| = 0); the descriptor's own sync object fires the host
  fence ({numref}`Evidence %s <ev-scal-mme>`).
- **TPC**: a `Gaudi2TpcDesc` — **16 tensors, one sync object, one non-tensor descriptor**. Its
  exact size and field offsets are printed by
  [`01_descriptor_layout.cpp`](examples/04-scal/01_descriptor_layout.cpp) against the vendored
  [`gaudi2_tpc_descriptor.h`](examples/04-scal/headers/synapseai-core/gaudi2/gaudi2_tpc_descriptor.h).

The TPC descriptor's **`kernel_config` word** is the register at **MMIO `0x538`** that every
`tpc-clang` kernel opens by touching (`ld_l mmio %S0, 0x538` / `or.i32 %S0, %S0, 0x1000000` /
`st_l mmio 0x538, %S0` — see
[`examples/02-tpc/lane_probe.c`](examples/02-tpc/lane_probe.c) and its `run_lane_probe.sh`).
**Evidence:** {numref}`Evidence %s <ev-scal-descriptor>`.
Its bit fields, from the vendored
[`tpc_non_tensor_descriptor_regs.h`](examples/04-scal/headers/synapseai-core/gaudi2/asic_reg_structs/tpc_non_tensor_descriptor_regs.h):

| bit(s) | field | meaning |
|---|---|---|
| 0 | `small_vlm` | the 16 KiB vector-local-memory regime |
| 1 | `aso_evict_l0` | L0 eviction policy |
| 2–7 | `num_valid_srfs` | number of scalar-parameter registers in use (32 in the direct path) |
| 8–15 | `rd_rate_limit_rst_token` | read rate-limit reset token |
| 16–23 | `wr_rate_limit_rst_token` | write rate-limit reset token |
| 24 | `irf_32bit_compatibility` | 32-bit index mode — **caps a single tensor below 2 GiB** |

The reset value is `0x1040482`; decoding it gives `small_vlm=0`, `aso_evict_l0=1`,
`num_valid_srfs=32`, `rd=4`, `wr=4`, `irf_32bit_compatibility=1`. The prologue's
`or 0x1000000` sets bit 24. Setting `irf_32bit_compatibility = 0` is the IRF44 (43-bit-index)
mode. **The decode is printed by `01_descriptor_layout.cpp`; the source reads and the IRF44
evidence are in** {numref}`Evidence %s <ev-scal-descriptor>`.

**Measurements:** the sizes, offsets and the two register decodes as the program prints them —
{numref}`Evidence %s <ev-scal-descriptor>`.

**The `tpc_cmd` register** (offset `0xb000 + 3476` in the `block_tpc` window) carries the
cache-invalidate bits: bit 0 `icache_invalidate`, bit 1 `dcache_invalidate`, bit 2
`lcache_invalidate`, bit 3 `tcache_invalidate`. The direct path's default `0xa` is
`dcache_invalidate | tcache_invalidate`; the graph compiler's `InvalidateTPCCaches` sets all
four (`0xf`). The same program prints both.

**Packet format.** The QMAN packets a command buffer is made of — `PACKET_WREG_32`,
`PACKET_WREG_BULK`, `PACKET_MSG_LONG`, `PACKET_MSG_SHORT`, `PACKET_FENCE`, `PACKET_NOP` — are
defined in the vendored
[`gaudi2_packets.h`](examples/04-scal/headers/hl-thunk/gaudi2_packets.h), and
[`02_packets_layout.cpp`](examples/04-scal/02_packets_layout.cpp) prints their sizes and the
`packet_msg_long` field offsets: 16 bytes, with a 2-bit `op` (`0` writes a value, `1` writes a
timestamp), and single-bit `eng_barrier`, `msg_barrier` and `weakly_ordered` flags.

---

(sec-scal-tpc-elf-upload)=
## Uploading a TPC ELF without the graph compiler

The graph path embeds the TPC ELF in a glue library, exports a GUID, and lets Synapse resolve
it through `GC_KERNEL_PATH` ({numref}`sec-the-embed-and-the-symbol-name-trap`). The direct path
skips all of that: it reads the `.text` section out of the `.o` and uploads the bytes into the
`hbm_binary` pool, then points a TPC descriptor at them.

**There is no glue library, no GUID and no graph compile** — which also means there is no
`GetKernelGuids`/`InstantiateTpcKernel` contract to get wrong, and no `GC_KERNEL_PATH` entry to
misconfigure. The kernel's entry point is the ELF's own `.text`, and the scalar parameters go
in the descriptor's SRF registers (`num_valid_srfs`). **Source reads:**
{numref}`Evidence %s <ev-scal-elf>`.

**A worked direct-TPC launch.** [`examples/02-tpc/lane_device.cpp`](examples/02-tpc/lane_device.cpp)
does the whole path on a device: it uploads the `.text` of
[`lane_id_kernel.c`](examples/02-tpc/lane_id_kernel.c) into `hbm_binary`, builds a `Gaudi2TpcDesc`,
writes the descriptor into a per-TPC QMAN program, dispatches the ECB list on the `mme_attention0`
stream, waits on the host fence, and checks that the kernel's output is `out[i] == i` for all 64
lanes (the lane id). Run it with [`examples/02-tpc/run_lane_device.sh`](examples/02-tpc/run_lane_device.sh).

---

(sec-scal-synchronisation-the-sob-monitor-budget)=
## Synchronisation: the SOB/monitor budget

The engines synchronise through **sync objects (SOBs)** and **monitors**, and both are finite
pools handed out by the SCAL config. A plan that exceeds them fails at prepare time.

| resource | budget | where it comes from |
|---|---|---|
| **SM2 SOBs** | 256 in the config, **254 usable** (2 reserved: gather + chain) | `sync.sync_managers[].sos_pools` |
| **MME monitors** | **112** | `mme_attention_monitors` 1424 split at 112 |
| **TPC monitors** | **1413** (1424 − 11 reserved chain monitors) | `mme_attention_monitors` 1424 |
| **fences** | fence 2 and fence 3 (`fence_reg = fence3_addr − (3−id)×0x14`); fence 63 for chaining | `mmDCORE*_SYNC_MNGR_OBJS_BASE` |

The credit encoding is a **15-bit counter** in the low bits of the SOB word. The masks are in
the vendored
[`dcore0_sync_mngr_objs_masks.h`](examples/04-scal/headers/hl-thunk/dcore0_sync_mngr_objs_masks.h):
`SOB_OBJ_VAL_MASK = 0x7fff`, `SOB_OBJ_INC_MASK = 0x80000000`, `SOB_OBJ_LONG_SOB_MASK =
0x1000000`. **Writing `0x80000001` to an SOB adds one credit** — the top bit is the increment
flag, the low bits the amount. `02_packets_layout.cpp` prints the decode, and the ring demo
(`06_ring_submit.cpp`) uses exactly that write to advance a host fence counter 0 → 1 on a device.

**The pools are shared, and a hand-built plan must audit itself.** The three failure classes are
pool overflow, under-credited waits (a wait whose producers cannot produce the target) and the
same-fence credit-stealing race (two stages on the same engine queue sharing a `fence_id` with
no causal order between their producers). The auditor that checks all three — a condensed copy
of the one the direct path ships — is
[`04_sync_audit.cpp`](examples/04-scal/04_sync_audit.cpp); it runs three demo plans (a good
one, an overflow, and a race) on CPU. **Source reads and the pool geometry:**
{numref}`Evidence %s <ev-scal-sync>`.

---

(sec-scal-pdma-and-hcl-chaining)=
## PDMA and HCL chaining

Three more SCAL-level routes a direct plan uses:

- **PDMA** — the host↔device DMA engine, with scatter/gather and device-VA scatter. It is how
  patch buffers and ELF bytes reach HBM without going through Synapse's `synMemCopyAsync`.
  **A hand-built PDMA round trip works** ([`07_pdma_copy.cpp`](examples/04-scal/07_pdma_copy.cpp)):
  H2D a 1024-byte pattern to `hbm_shared` in the `SCAL_PDMA_TX_DATA_GROUP`, D2H it back in the
  `SCAL_PDMA_RX_GROUP`, and compare the read-back — all bytes match. Two things this pins down:
  the two PDMA groups are **independent queues**, so in one submission the D2H overtakes the H2D
  (the demo submits, waits, then submits); and `scal_stream_submit`'s `pi` is a **cumulative**
  producer index. The measured commands and fields are in
  {numref}`Evidence %s <ev-scal-pdma>`.
- **EDMA is the other "DMA"** — the device-internal DMA engine a *recipe* uses
  (`SCAL_EDMA_COMPUTE_GROUP`, five compute engines), not the host PCIe engine. A compiled DMA
  node's descriptor is `gaudi2::DmaDesc` at MMIO `0xB860`; its program loads the descriptor
  registers and writes `dst_tsize_0` last with `swtc=1`, and the descriptor is **committed from
  the work-distribution context** (`edma_wd_ctxt_t.dma_commit_reg`) by a dynamic ECB list's
  `SCHED_DMA` + `WD_FENCE_AND_EXE`, not by a register write in the static program. The decoded
  compiler recipe is in {numref}`Evidence %s <ev-scal-edma>`.
- **HCL chaining** — the direct path dlsyms `synStreamGetHclStreamHandle` and HCL's
  `streamWaitEvent` / `eventRecord`, and chains compute to a collective through a **hardware
  monitor** (SM2 monitor → SM3 LongSO), so a compute stage can signal HCCL and HCCL can signal
  compute back without a CPU round-trip. The config carries the SM3 pools
  (`mme_attention_long_sos`, `mme_attention_sm3_monitors`) and a `sos_pool_long_monitor_wa`
  workaround. **Source reads:** {numref}`Evidence %s <ev-scal-pdma-hcl>`.

---

(sec-scal-the-anchor-requirement)=
## The anchor requirement

A direct-SCAL program is **not** the first thing that runs on a device. The direct path launches
one tiny Synapse graph — a `gemm` node and a TPC node — before any direct work:

```
run_direct_anchor(dev, stream):   // one tiny Synapse graph
    gemm(a, b, c)
    add_fwd_bf16(c, a, d)
```

The comment in the source says it is there so both engines initialise their **ARC static
recipe state** before direct execution. Every application in the direct path calls it before
its first plan. **It is required**: the direct-TPC demo
([`lane_device.cpp`](examples/02-tpc/lane_device.cpp)) works with the anchor and fails without
it (`--no-anchor`) — the direct dispatch never signals the fence and the device reports a
critical error ({numref}`Evidence %s <ev-scal-anchor>`). The MME demo
([`08_mme_gemm.cpp`](examples/04-scal/08_mme_gemm.cpp)) runs the same anchor graph and has the
same `--no-anchor` negative control. The manual's graph-compile rule
({doc}`00-tldr`) is scoped to the PyTorch path; at the SCAL level, pre-built command buffers are
the alternative, and this anchor is the one graph they still need.

---

(sec-scal-the-tick-profiler)=
## The tick profiler

`synProfilerStart` returns `synUnsupported(18)` for a hand-built C-API graph
({numref}`Evidence %s <ev-verify-instrument>`), so the device trace is reachable only through
the torch plugin path. A direct plan has its own instrument: **a `PACKET_MSG_LONG` with `op=1` writes a
32-bit 50 MHz hardware timestamp into HBM** — zero fences, emitted after the engine's command
with `msg_barrier=0`. The direct path enables it per engine slot (2 MME, 24 TPC) and reads the
timestamps back.

The clock is **49.97681 MHz** by default (a settable value), and the reported overhead is
below 1 % — a claim that has **not** been independently measured here
({numref}`Evidence %s <ev-scal-tick>`). `02_packets_layout.cpp` prints the packet's shape;
[`08_mme_gemm.cpp`](examples/04-scal/08_mme_gemm.cpp) emits one before and one after a
hand-built MME descriptor and reads both back from HBM (nonzero, ordered — `delta = 56 ticks =
1.12 µs` on the measured run), so the 50 MHz timestamp write is real on hardware.

---

(sec-scal-what-this-chapter-does-not-establish)=
## What this chapter does not establish

This is an **interface** chapter. Most numbers above are a source read or a header decode, not a
measurement on our hardware. A first set of on-device probes (the device probe, the ring
submission, the direct-TPC lane-id launch, a PDMA round trip, a hand-built MME GEMM) have since
answered five of the direct-SCAL survey's 26 proposed experiments — the anchor's necessity, the
2 KiB SRAM reservation, the SOB credit, the PDMA round trip, and the hand-built MME descriptor.
The rest — the cost of `kernel_config`, whether disjoint TPC partitions overlap, the tick
profiler's overhead, the sync-manager ceiling, what a direct EDMA dispatch needs — are mostly
**not run** (the ring-budget boundary is partially answered). The full register, with what
would settle each, is {numref}`Evidence %s <ev-scal-unknown>`.

**Source reads, the config diff, and the UNKNOWN register:** {doc}`evidence/04-scal`.
