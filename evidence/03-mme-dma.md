# Evidence — MME and DMA

This is the evidence file for {doc}`03-mme-dma`. It carries the measurements, provenance tables,
source reads, experiment narratives, and the UNKNOWN / dead-end registers that the main chapter
cites. Every number in the main chapter has a pointer here.

(ev-dma-tid-layout)=
## The DMA tid enumeration, measured

**MEASURED** — the trace's own `thread_name` metadata enumerates all eight by name.

| tid | queue |
|---|---|
| 4052 / 4053 | `[D0] Internal DMA 0` / `[D0] Internal DMA 1` |
| 4062 / 4063 | `[D1] Internal DMA 0` / `[D1] Internal DMA 1` |
| 4072 / 4073 | `[D2] Internal DMA 0` / `[D2] Internal DMA 1` |
| 4082 / 4083 | `[D3] Internal DMA 0` / `[D3] Internal DMA 1` |

**Of the eight, five are DRAM/SRAM lanes** (`4052, 4053, 4062, 4063, 4072`) and **three are
HCL-dedicated** (`4073, 4082, 4083`) — HCL being the inter-device communication path.
**INFERRED / under test:** that split comes from the queue names, and it is what makes
"**5 DMA queues**" and "**8 DMA tids**" *both correct statements about different things*:

- **"8 tids"** is the right answer to *"how many DMA queues does the profiler show me?"* — the
  full enumeration, including the HCL-dedicated lanes.
- **"5 queues"** is the right answer to *"how many lanes carry HBM↔SRAM traffic?"* — the
  DRAM/SRAM pool that your `DmaMemcpy`-shaped traffic actually uses.

A separate count discrepancy is a **record-keeping artefact, not a mechanism**: the compiler
library exposes `GAUDI_QMAN_ID_DMA0..7` — **eight queue-manager ids**. **MEASURED**

> **Caveat added after the vendor taxonomy below was checked.** Those eight QMAN ids **coincide
> numerically** with the profiler's eight DMA tids, but the two are **different numberings**, and
> the relationship between them is **not established**. The profiler tids are a **per-process**
> thread numbering (see {numref}`sec-the-three-engines`); the queue ids are the hardware's own enum, which as the next
> subsection shows contains **32 EDMA queues**, not 8. So do not read "eight QMAN ids" as
> confirming "eight DMA queues" — that agreement is a coincidence of small integers, and the
> question of which physical queues the profiler's tids correspond to is open ({numref}`Evidence %s <sec-what-this-chapter-leaves-unknown>`, item 4).

---

(ev-vendor-queue-taxonomy)=
## The vendor queue taxonomy: the source reads

- **Source (public, checkable):** the upstream Linux kernel's habanalabs driver — the
  `GAUDI2_QUEUE_ID_*` enum in `include/uapi/drm/habanalabs_accel.h` (lines **200–463** in current
  upstream `master`; line numbers move between kernel releases, so check the symbol, not the line).

The driver separates the families with a **predicate**, not a convention:

```c
static bool gaudi2_is_edma_queue_id(u32 queue_id)
{
	switch (queue_id) {
	case GAUDI2_QUEUE_ID_DCORE0_EDMA_0_0...GAUDI2_QUEUE_ID_DCORE0_EDMA_1_3:
	case GAUDI2_QUEUE_ID_DCORE1_EDMA_0_0...GAUDI2_QUEUE_ID_DCORE1_EDMA_1_3:
	case GAUDI2_QUEUE_ID_DCORE2_EDMA_0_0...GAUDI2_QUEUE_ID_DCORE2_EDMA_1_3:
	case GAUDI2_QUEUE_ID_DCORE3_EDMA_0_0...GAUDI2_QUEUE_ID_DCORE3_EDMA_1_3:
		return true;
	default:
		return false;
	}
}
```

- **Source (public, checkable):** the upstream Linux kernel's habanalabs driver —
  `drivers/accel/habanalabs/gaudi2/gaudi2.c:2661-2673` (`gaudi2_is_edma_queue_id`).

**What this does to our earlier reading — it SUPPORTS it, and sharpens it, but does not settle
it.** The HCL-dedicated tids are neither host PCIe nor `compute_edma`, and the hardware genuinely
has a **third** family (NIC) for that role — so the three-way split is not something we invented
to explain an anomaly. But the driver's own queue enum gives the family *taxonomy*, not the
**tid→queue mapping**, so **which** family tids `4073/4082/4083` belong to remains open ({numref}`Evidence %s <sec-what-this-chapter-leaves-unknown>`).
Read the claim as "supported", not "settled".

> **Why this cost us time.** We had been treating "the DMA engine" as a single serial resource
> with a single bandwidth number, and had been attributing the host-PDMA tids to "host PCIe"
> on a rule that did not survive contact with the lane layout. The lane split above **splits**
> that earlier ruling: it covered tids `3090/3091/4082/4083` and called them all host; on the
> lane layout **`3090/3091` remain host**, while **`4073/4082/4083` are device lanes** (the
> HCL-dedicated ones). **Not fully settled** — see {numref}`Evidence %s <sec-what-this-chapter-leaves-unknown>`.

---

(ev-dma-lane-parallelism)=
## Lane parallelism, measured

- **One lane runs one transfer at a time.** **MEASURED**
- **The subsystem as a whole is a parallel pool.** Measured **Σ/union = 2.79–2.97×** over lanes
  `4052/4062/4072` across **all 14 traces** we have (2.97× on the most loaded one), with
  **symmetric** pairwise overlap — no lane is special. **MEASURED**
- ⇒ **the aggregate DMA ceiling is up to 5× a single lane**, because the DRAM/SRAM pool has five
  lanes. **INFERRED** (the 2.79–2.97× figure was measured over three lanes; the 5× ceiling is
  the extrapolation to all five).

Read the 2.79–2.97× correctly: it is the **achieved** parallelism on our traffic, not the
ceiling. If your transfers serialise — because they depend on each other, or because you issue
them from one stream in an order that forces it — you get one lane's throughput and the pool buys
you nothing.

---

(ev-no-op-queue-mapping)=
## The op → queue mapping, measured

This surprises people, so state it plainly: **the queue a transfer lands on is not a property of
the op, and not a property of the node.**

- All five device DMA families (`DmaMemcpy`, `DmaTranspose`, `DmaBroadcast`, `DmaMemset`,
  `StridedDmaViaTranspose`) use **all five lanes, with counts identical to the digit** — e.g.
  `DmaMemcpy` appears **1,185,712** times on *each* of `4052/4053/4062/4063/4072`.
- The same holds at the **execution** level: **160 of 160** `DmaTranspose` executions touched all
  five tids. **MEASURED**

⇒ The lane is a **per-transfer round-robin choice** made by the driver. **MEASURED.** The only
residual question is the exact round-robin rule, which lives inside the runtime library and is
**not** something you can control from a graph. **UNKNOWN** (would be settled by reading the
driver's queue-selection path).

**Where the two open questions live.** Both are carried in the hardware chapter's register:
item 3 (the round-robin queue-selection rule) and item 4 (which queue family tids
`4073/4082/4083` belong to) — {numref}`Evidence %s <sec-what-this-chapter-leaves-unknown>` in
{doc}`/evidence/01-hardware`.

---

**Tagging convention** as throughout: MEASURED / source read / ASSUMED / INFERRED / UNKNOWN, see
`README.md`. The trace figures here come from the archived traces of the manual's DeepSeek V4
Flash port on a 4-AIP Gaudi 2 container (`[DSv4F]`); the driver source reads are against upstream
Linux `master` and are cited by symbol rather than by line number, so they stay checkable across
releases.

**What this chapter leaves open:** {numref}`Evidence %s <sec-what-this-chapter-leaves-unknown>` (items 3 and 4).
