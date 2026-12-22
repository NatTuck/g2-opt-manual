# MME and DMA

**Kind: reference.** The MME and the DMA subsystem: the eight DMA tids and the five DRAM/SRAM
lanes, the vendor's queue taxonomy, and the MME's cost model.

**Evidence:** {doc}`evidence/03-mme-dma` carries the measurements and provenance this chapter
cites.

(sec-the-dma-subsystem-eight-tids-four-cores-five-dram-sram-lanes)=
## The DMA subsystem: eight tids, four cores, five DRAM/SRAM lanes

This is the part of the machine that cost us the most time, so it gets its own section.

The DMA tids are **8, not 5**, and they are laid out as **4 cores × 2 lanes**:

| tid | queue |
|---|---|
| 4052 / 4053 | `[D0] Internal DMA 0` / `[D0] Internal DMA 1` |
| 4062 / 4063 | `[D1] Internal DMA 0` / `[D1] Internal DMA 1` |
| 4072 / 4073 | `[D2] Internal DMA 0` / `[D2] Internal DMA 1` |
| 4082 / 4083 | `[D3] Internal DMA 0` / `[D3] Internal DMA 1` |

**Of the eight, five are DRAM/SRAM lanes** (`4052, 4053, 4062, 4063, 4072`) and **three are
HCL-dedicated** (`4073, 4082, 4083`) — HCL being the inter-device communication path. That split
is read off the queue names, and it is what makes "**5 DMA queues**" and "**8 DMA tids**" *both
correct statements about different things*:

- **"8 tids"** is the right answer to *"how many DMA queues does the profiler show me?"* — the
  full enumeration, including the HCL-dedicated lanes.
- **"5 queues"** is the right answer to *"how many lanes carry HBM↔SRAM traffic?"* — the
  DRAM/SRAM pool that your `DmaMemcpy`-shaped traffic actually uses.

The compiler library also exposes `GAUDI_QMAN_ID_DMA0..7` — **eight queue-manager ids**. Those
**coincide numerically** with the profiler's eight DMA tids, but they are **different
numberings**, and the relationship between them is **not established**: the profiler tids are a
**per-process** thread numbering (see {numref}`sec-the-three-engines`), while the queue ids are
the hardware's own enum, which contains **32 EDMA queues**. Do not read "eight QMAN ids" as
confirming "eight DMA queues" — that agreement is a coincidence of small integers.

**Measurements:** the tid enumeration from the trace's own `thread_name` metadata, the
queue-manager-id count, and the numbering caveat — {numref}`Evidence %s <ev-dma-tid-layout>`.

### The vendor's own queue taxonomy — three families, not two

The hardware's queues are grouped into families **named by purpose**, and there are **three** of
them — not the two ("host" vs "device") one reaches for informally:

| family | what it is | enum prefix |
|---|---|---|
| **PDMA** | **host PCIe** (H2D / D2H) | `GAUDI2_QUEUE_ID_PDMA_*` |
| **EDMA** | the **device's internal DMA** — the DRAM/SRAM lanes that carry `DmaMemcpy`-shaped traffic | `GAUDI2_QUEUE_ID_DCORE{n}_EDMA_*` |
| **NIC** | **RoCE v2 / HCL** — inter-device communication | `GAUDI2_QUEUE_ID_NIC_*` |

The driver separates them with a **predicate**, not a convention — `gaudi2_is_edma_queue_id()` in
the upstream habanalabs driver matches the DCORE0–3 EDMA ranges and nothing else.

**The EDMA geometry is `2 engines × 4 channels` per DCORE** (`EDMA_{0,1}_{0..3}`), across four
DCOREs — **eight queues per DCORE**, of which the profiler shows us a subset. **This is a design
parameter, and it is exactly what the "five DRAM/SRAM lanes" should be checked against**: five is
a *measured subset* of a *documented* eight, not a contradiction of it.

⇒ The three-way split is **supported** by the hardware's own taxonomy — the NIC family really
exists for the HCL role — but the family taxonomy is not the **tid→queue mapping**. Which family
tids `4073/4082/4083` belong to is open. Read the claim as supported, not settled.

**Source reads:** the queue-id enum in the upstream kernel header, the predicate, and what they
do to the earlier host/device split — {numref}`Evidence %s <ev-vendor-queue-taxonomy>`.

### One transfer at a time per lane — but five lanes in parallel

- **One lane runs one transfer at a time.**
- **The subsystem as a whole is a parallel pool** — the lanes overlap with **symmetric** pairwise
  overlap, so no lane is special.
- ⇒ **the aggregate DMA ceiling is up to 5× a single lane**, because the DRAM/SRAM pool has five
  lanes.

Read the measured parallelism correctly: it is the **achieved** parallelism on our traffic, not
the ceiling. If your transfers serialise — because they depend on each other, or because you issue
them from one stream in an order that forces it — you get one lane's throughput and the pool buys
you nothing.

**Measurements:** the per-lane seriality and the Σ/union overlap factors —
{numref}`Evidence %s <ev-dma-lane-parallelism>`.

### There is no op → queue mapping

This surprises people, so state it plainly: **the queue a transfer lands on is not a property of
the op, and not a property of the node.**

- Every device DMA family (`DmaMemcpy`, `DmaTranspose`, `DmaBroadcast`, `DmaMemset`,
  `StridedDmaViaTranspose`) uses **all five lanes**, with per-lane event counts identical to the
  digit.
- The same holds at the **execution** level: every execution of a copy op touches all five tids.

⇒ The lane is a **per-transfer round-robin choice** made by the driver. The exact round-robin
rule lives inside the runtime library and is **not** something you can control from a graph.

**Practical consequence:** you cannot steer a copy to a particular lane, so you cannot hand-tune
lane balance. What you *can* do is give the pool enough independent transfers to keep several
lanes busy — which is a property of your graph's **dataflow**, not of any op you write.

**Measurements:** the per-family lane counts, the per-execution lane counts, and the two open
questions (the round-robin rule, the tid→queue mapping) —
{numref}`Evidence %s <ev-no-op-queue-mapping>`.
