# Multi-device

**Kind: method.** Multi-device, pinning, and concurrent processes: the four numberings of one card,
`HABANA_VISIBLE_DEVICES` inside a container, pinning a process, concurrent processes, and
worker-process hygiene.

**Evidence:** {doc}`evidence/12-multi-device` carries the measurements and provenance this chapter
cites.

(sec-multi-device-pinning-and-concurrent-processes)=
## Multi-device, pinning, and concurrent processes

(sec-there-are-four-numberings-of-one-card-and-the-module-id-is-t)=
### There are four numberings of one card — and the **module id** is the one to reason and pin in

- **Physical module id / AIP** — what `hl-smi -L` shows as each AIP's Module ID. **The card's
  identity, fixed per card** — and the numbering that the pin (`HLS_MODULE_ID`) and the
  device-acquire path both speak, so **it is the one to reason and pin in**.
- **Local device index** — a **dense `0..N-1`** numbering over the devices visible to your process;
  what `torch.hpu.device_count()` reports and what `torch.hpu.set_device(i)` indexes. It is a
  **position**, not an identity: it is an index *into* `HABANA_VISIBLE_MODULES`, so it moves when the
  allocation moves. **This is NOT the vendor tool's index order** — see the table below.
- **`hl-smi` card index** — the vendor tool's own numbering, and a **third** one. It is
  **position-dependent** as well: it is a host index, and it is not the local index.
- **`hl-smi`'s default per-AIP row number** — the **accel-enumeration ordinal**, i.e. the same
  numbering the tool prints as `accelN`. It is **dense** over the AIPs you can see, which is why it is
  neither the index nor the local index: on this box the default view numbers its four rows `0..3`
  while `-Q index` reads `0, 2, 3, 6` for the same four cards.

`HABANA_VISIBLE_DEVICES` is a **container-runtime input**, consumed **outside** the container.
Nothing in the image reads it, so setting it *inside* a container is **inert** — the container's
`--device` flags are what actually isolate the cards. **INFERRED**
`HABANA_VISIBLE_MODULES` **is not a filter in this stack** — no library in `/usr/lib/habanalabs/`
contains the string, and the one C++ consumer uses it only as a **presence flag** before falling
through to the by-type acquire. **INFERRED** *(grep + disassembly; `hpu_isolation` {numref}`sec-customness-is-not-the-discriminator-and-this-trap-is-worth-a`.)* Its real
effect is the **local-index → module-id table** that `torch.hpu.set_device(i)` indexes. **MEASURED**
*(`hls_module_id` §4.7 — the mapping was verified physically for all four indices.)*

> **"Not a filter" is scoped to the *image*, and the vendor's page is the other half of the same
> sentence — read them together, or they look like a contradiction.** The container runtime accepts
> **either** variable to select the mount — *"you can select a Gaudi device to mount on Docker by
> setting `HABANA_VISIBLE_DEVICES` or `HABANA_VISIBLE_MODULES` when the Docker container is started"*
> — and recommends the module-id form (same page and fetch as below). So **the runtime** is where the
> module-id spelling is preferred, and **the image** is where the variable is a table rather than a
> filter; the INFERRED finding above is scoped to `/usr/lib/habanalabs/` and says nothing about the
> runtime. Both halves are needed: the runtime is why the module-id form is the one to set, the image
> is why the module *set* is what you read back.

**`HABANA_VISIBLE_DEVICES` and `HABANA_VISIBLE_MODULES` are not two knobs and not alternatives: they
are ONE allocation written in two numberings.** The module set is the identity; the index list is its
**position-dependent image**. On this box, 2026-10-15:

```
HABANA_VISIBLE_MODULES=0,1,2,3          <- the allocation, named in module ids
HABANA_VISIBLE_DEVICES=2,6,0,3          <- the SAME four cards, as its equivalent index rendering
hl-smi -Q index,module_id -f csv   ->   index 0 -> module 2
                                        index 2 -> module 0
                                        index 3 -> module 3
                                        index 6 -> module 1
```

The indices `2,6,0,3` are **exactly** the host indices of modules `0,1,2,3`, so the two name the same
four cards — and the index list is **derived, not given**: note that it is *not* `0,1,2,3` in order,
because the allocation is dense in **module** space, not in index space.

**Which of the two is actually *set* is a separate question, and the honest answer is narrower than
"both".** The container launcher here sets **only** `HABANA_VISIBLE_MODULES` — while **its own header
comment names `HABANA_VISIBLE_DEVICES=2,6,0,3` as the mechanism**, which is the same allocation in the
other numbering. The index list `2,6,0,3` is therefore the **equivalent rendering** of what the
launcher sets: documented in that comment, and **observed set alongside the module variable in an
earlier launch**, where the two agreed. So do not read this as "the container sets both" — read it as:
*the module variable is the one to set and to read; the index form is a rendering of the same
allocation.* **⇒ reason and pin in module ids; treat any index list as a derived, position-dependent
rendering of the module set.** **MEASURED** *(`Archive/by-date/2026-10-15/` — the index→module→PCI map
and both `hl-smi` snapshots: `ordpost2/REPORT.md`'s "Device, before and after" table; the
serial-carrying capture and the by-serial comparison:
`device-host-map/HOST-AND-CONTAINER-DEVICE-MAP.md`. **Scope:** the launcher is **working-tree state in
this project, not a committed artifact**, and the "earlier launch" is a recorded observation — so this
one sentence is **deployment-local**, not a property of the stack. What is `MEASURED` is the
index→module map and the module table.)*

⚠ **The numberings disagree, and "card N == module N" is not a rule — it is a coincidence when it
holds.** On this box (**SUPERSEDED 2026-10-15** at the values below — they were right for their own
box and were overtaken by a later one; the rule did not move):

| what | order |
|---|---|
| `hl-smi` card index → module | **`0→2, 2→0, 3→3, 6→1`** |
| local torch index → module | **`0→0, 1→1, 2→2, 3→3`** |
| modules **visible to this container** | **`0, 1, 2, 3`** |

Read the arithmetic, because the *shape* of the failure has changed: the identity holds for **1 of the
4** `hl-smi` indices (only `3→3` coincides; `0→2`, `2→0` and `6→1` all fail), and for **all 4** local
torch indices — but that last row is an **accident of this allocation**: the visible module set
happens to be the contiguous `0,1,2,3`, so the table *is* the identity. On the previous allocation
(`0,3,6,7`) the same row read `0→0, 1→3, 2→6, 3→7` and failed for **3 of 4**. **Do not read the
current row as a law; read `HABANA_VISIBLE_MODULES`.**

**Note which rows are measured and which is derived, because the tags differ.** The first and third
rows are **MEASURED** — the `-Q` read-out, and the module table with its acquire probe
(`Archive/by-date/2026-10-15/ordpost2/` — `REPORT.md`'s "Device, before and after" table). The
**middle row is DERIVED, not measured on this box**: a local index *is* an offset into
`HABANA_VISIBLE_MODULES`, so with the table `0,1,2,3` the row is the identity **by construction** —
which is exactly why it must not be read as a law, and why the previous allocation's `0→0, 1→3, 2→6,
3→7` is that row's real shape.

Derive a local index from `HABANA_VISIBLE_MODULES`, **never** from `hl-smi -L`'s accel order (which
here is `2, 0, 3, 1` — the module ids listed in `hl-smi` index order, and neither of the other two
rows). The **fourth** numbering — the default per-AIP row number — is the one to be careful with,
because it is the one you read by eye: on this box the default view numbers its four rows `0..3` while
`-Q index` reads `0, 2, 3, 6`, so **the row you are looking at is not the index you need**.
**MEASURED** *(the default view verbatim:
`Archive/by-date/2026-10-15/ordpost2/hl-smi-pre-ordpost2b.txt`; the mapping: `REPORT.md` as above.)*

**The index numbering is not stable across a reboot; the module ids are — and we have now measured
that, on the card rather than on the numbering.** The vendor's public multi-container page states it:
*"…`HABANA_VISIBLE_MODULES` when the Docker container is started. The device index set with
`HABANA_VISIBLE_DEVICES` may change after a system reboot or driver reinstallation, while module ID set
with `HABANA_VISIBLE_MODULES` remains the same."* *(the vendor's
`Multiple_Dockers_each_with_Single_Workload` page:
`https://docs.habana.ai/en/latest/Orchestration/Multiple_Tenants_on_HPU/Multiple_Dockers_each_with_Single_Workload.html`
— fetched 2026-10-15, HTTP 200, 81,909 bytes, sha256
`294b68dc8596f654a76b8151233b72c7dee55d9e583dbcc675261b8fca6dd344`.)* Across this box's 2026-10-15
reboot (with a driver reinstall, 1.24.1 → 1.24.2), **four of the four cards visible both before and
after kept their module ids exactly** — while the index map moved: host index `0` was module `0` before
and is module `2` now, and the host map now reads `0→2, 1→6, 2→0, 3→3, 4→7, 5→4, 6→1, 7→5`.
**MEASURED, and scoped — and the scope only parses once the two dumps are named.** The *before* read
is our container's **4-card `hl-smi -L`** (whose per-AIP blocks report Serial Number and Module ID);
the *after* read is the host's **8-card `hl-smi -Q index,module_id,serial,uuid -f csv`**. So the
comparison covers the **four** cards our container could see in both — not the host's eight, and not
two (the container's own 4-card view is the *before*; it is not a second container dump). Both dumps,
the post-reboot map and the by-serial comparison are in
`Archive/by-date/2026-10-15/device-host-map/HOST-AND-CONTAINER-DEVICE-MAP.md`.

**Reconcile two `hl-smi` dumps by SERIAL — not by index, and not by module id.** `hl-smi -Q` exposes a
per-card **serial** (and **UUID**), and those are the only fields that say whether two dumps describe
*the same card*:

```
hl-smi -Q index,module_id,serial,uuid -f csv,nounits
```

A card present in both dumps can then be checked for **which of the two numberings moved** — its
module id (identity) or its index (position). Reading the module *set* or the index instead is how
"the same card, renumbered" gets mistaken for "a different card": in a dump that does not carry the
serial, the two look identical. **MEASURED**

> **A module is acquired EXCLUSIVELY — one module, one process.** When two processes request the
> same physical module, the second **hard-fails at device-acquire** with
> `RuntimeError: synStatus=8 [Device not found] Device acquire failed.` (exit 3). There is **no
> silent sharing and no state in which both run**: a 4-way arm requesting one module for all four
> gave **exactly one winner and three identical failures**, and a **12-second-staggered** arm still
> failed while the other modules sat free. **⇒ a pin set must be a PARTITION — one distinct module
> per job.** **MEASURED** *(Archive/by-date/2026-10-11/hls_module_id/REPORT.md {numref}`sec-vector-registers-and-dtype-rules`–{numref}`sec-how-to-verify-any-of-this-yourself`.)*

(sec-setting-habanavisibledevices-inside-a-container-that-already)=
### Setting `HABANA_VISIBLE_DEVICES` inside a container that already limited you is INERT — and confusing

**Check first, then decide.** On a bare host you will see 8 AIPs (untested here — we have only ever
run in the 4-AIP container); the operative advice is to pin. **In a container that has already
limited you to 4, the four visible AIPs are already yours — setting `HABANA_VISIBLE_DEVICES` in
here has NO effect** (nothing in the image reads it; it is a `habanalabs-container-runtime` input
consumed **outside** the container, and the container's `--device` flags are what actually isolate
the cards). Do not rely on it, and do not try to pick global devices. Use relative numbering.
**INFERRED** *(whole-image grep + disassembly of the one device-acquire site:
`Archive/by-date/2026-10-11/hpu_isolation/REPORT.md` {numref}`sec-customness-is-not-the-discriminator-and-this-trap-is-worth-a`.)*

On this 4-AIP box the container's allocation is **`HABANA_VISIBLE_MODULES=0,1,2,3`** — the host
indices `2,6,0,3`, i.e. the same four cards ({numref}`sec-there-are-four-numberings-of-one-card-and-the-module-id-is-t`) — a clean dense local view over a physical
subset. **The module set is box-specific: read it, do not assume it.** That sentence is the durable
one; the *value* moves — **four times** on this project, and the history is two paragraphs down.
**Every one of the four is a real box's set**, which is the point: the value is not a fact about
Gaudi, it is a fact about the box in front of you. **SUPERSEDED 2026-10-15** at the value; the rule
did not move. That is why 4-device runs "just work" there — and why the check below is not optional.
**MEASURED** *(`Archive/by-date/2026-10-15/ordpost2/` — `REPORT.md`'s "Device, before and after"
table and the `hl-smi` snapshots.)*

⚠ **Then check the set against the vendor's recommended combinations — because a set that is merely
unusual is a set you will end up debugging.** Read the page precisely, because the distinction is
load-bearing: *"only 2-Gaudi and 4-Gaudi scenarios are supported. **It is highly recommended** to set
module ID in `HABANA_VISIBLE_MODULES` using the combinations listed below: 2-Gaudi: `0,1`, `2,3`,
`4,5` or `6,7` — 4-Gaudi: `0,1,2,3` or `4,5,6,7`"* — and *"Avoid mounting the same index on multiple
containers."* ⇒ **"supported" is the vendor's word for the *count* of processors; the combinations are
a *recommendation*.** The lists are **module IDs**: **2-Gaudi = `0,1`, `2,3`, `4,5` or `6,7`; 4-Gaudi
= `0,1,2,3` or `4,5,6,7`.** And the page's **own first example is non-adjacent** — it mounts four
processors with module IDs `5,4,7,6` — so a non-adjacent set is not forbidden by the page; it is
simply **outside the recommended list**. *(Same vendor page and fetch as {numref}`sec-there-are-four-numberings-of-one-card-and-the-module-id-is-t`.)*

**Our own container's allocation, and it has moved four times:** `4,5,6,7` — which **is** one of the
two recommended 4-Gaudi combinations — until **2026-10-07** (archived as `4,5,6,7` on 2026-09-26 and
2026-10-04; the first `0,3,6,7` record is 2026-10-07); then `0,3,6,7` from 2026-10-07, then `0,2,3,6`
after the 2026-10-15 driver bump, and now `0,1,2,3`. **So the recommended regime is the LONG one and
the non-recommended regime is the short one: the switch is at 2026-10-07, ~8 weeks after this project's
first archived work (2026-08-13), and the non-recommended sets are 8 days old.** The HPU measurements
this manual reports therefore fall in **both** regimes, and its CPU-only figures have no topology at
all. A reader who copies the allocation published in this section builds a TP4 run on a set **outside**
the recommended combinations; **this manual cannot tell them what that costs, because we have not
measured it.** *(The September `4,5,6,7` runs are the natural comparison for anyone who wants the
number, but they are code-state-confounded.)* **⇒ For any collective or interconnect figure, check
which regime it came from before attributing anything to the model.** **ASSUMED (vendor
documentation)** for the recommendation — the quotation above is the citation — and **MEASURED** for our
own allocations: `Archive/by-date/2026-09-26/runA.env` and `runB.env` (the `4,5,6,7` era),
`Archive/by-date/2026-10-04/old-notes/picking-hpus.md` (the same set, as *"physical set = host modules
4-7"*), `Archive/by-date/2026-10-15/device-host-map/HOST-AND-CONTAINER-DEVICE-MAP.md` **§2** (the
pre-reboot block, which is the `0,3,6,7` record) and **§3** (the post-reboot `0,1,2,3` map), and
`Archive/by-date/2026-10-15/ordpost2/REPORT-01-device-blocked.md` (the `0,2,3,6` state).

**Check before you assume:**

```
hl-smi -L                                   # 8 AIPs on a host, 4 in a limited container
hl-smi -Q index,module_id,memory.used -f csv,nounits   # the only honest placement read-out
hl-smi -Q index,module_id,serial,uuid -f csv,nounits   # ... and the serial: "same card" vs "different card"
env | grep -iE "HABANA_VISIBLE"
python -c "import torch, torch_hpu; print(torch.hpu.device_count())"
```

**An idle device reads ~768 MiB used; much higher means a process holds it.** **MEASURED**

(sec-pinning-a-process)=
### Pinning a process

**`HLS_MODULE_ID` is the primitive.** It names a **physical module id**, not a local index.

- **Export it to pin a process:** `HLS_MODULE_ID=6 ./venv/bin/python harness.py`. This is the
  out-of-process pin, and the only one **we have** that works for a job whose launcher must set the
  module *inside* the worker. **MEASURED** *(A second in-worker path exists in the image —
  `hccl._setup_module_id` writes the variable from `HABANA_VISIBLE_MODULES[local_rank]` on HCCL
  import — but it keys off `LOCAL_RANK`, which a plain launcher does not set, and the `LOCAL_RANK`
  injection route was tried and reverted. **INFERRED** (code analysis).)*
- **It is read LAZILY**, at device-acquire time — so it works when set *after* `import torch,
  torch_hpu`, as long as it precedes the first HPU tensor. A non-numeric value fails with
  **`ValueError: stoul` at allocation**, not at import. **MEASURED**
- **`torch.hpu.set_device(i)` as the FIRST HPU call** is the in-process wrapper: it writes
  `HLS_MODULE_ID = HABANA_VISIBLE_MODULES[i]`. In one 4-AIP container — **the `0,3,6,7` allocation of
  {numref}`sec-there-are-four-numberings-of-one-card-and-the-module-id-is-t`, not the current one** — the observed mapping was **0→0, 1→3, 2→6, 3→7**. Called after a
  device is already selected it is **silently ignored**. **MEASURED**
- **It does not override an existing pin — *except* when that pin is `0`.** An existing
  `HLS_MODULE_ID` wins, so keep the environment pin and any `set_device(i)` **consistent**
  (**INFERRED** — code analysis of `hpu/__init__.py:352-367`, `:381`; not executed). The exception is
  `HLS_MODULE_ID=0`: the guard is keyed on the Python helper `_get_module_id_from_environ()`, whose
  `if not device_index: device_index = -1` (`hpu/_utils.py:68`) maps `"0"` to `-1`, so the guard
  does **not** fire and `set_device(i)` **overwrites** the pin — pre-set `0` plus `set_device(3)`
  leaves the environment reading `"7"`. **MEASURED** *(`hpu_pinning/mechanism2_run.log` M3b.)* Note
  the **driver** still honours `0` — it pins to module 0 (`set_device(0)` writes `"0"` and lands on
  module 0; `hls_module_id` §4.7, `setdev_0/`); it is only this Python-side helper that treats `0`
  as `-1`. Never assume `set_device` is harmless when the pin is `0`.
- **The pin set must be a partition.** Because acquisition is exclusive ({numref}`sec-there-are-four-numberings-of-one-card-and-the-module-id-is-t`), N jobs need N
  *distinct* module ids; giving two jobs the same id fails the second one. **MEASURED**
- **A multi-rank job needs one distinct module per rank.** One shared `HLS_MODULE_ID` for the whole
  job **breaks** it — **3 of 4 processes died**, measured on four bare `torch_hpu` processes; the
  environment is inherited by spawned workers, so the same value reaches every rank (**INFERRED** —
  code analysis, not executed under a spawn). Distinct per-rank values work (four processes, one
  per module → `0,3,6,7`). **MEASURED** *(the bare-process arms; **not** a `vllm serve` job — see
  {numref}`sec-what-this-section-does-not-know`.)*
- **No self-report API works** — `current_device`, `current_device_index` and `tensor.device` all
  report **0**, even on processes physically on modules 3, 6 and 7. **Read
  `os.environ["HLS_MODULE_ID"]`** instead — and remember it is only meaningful if something *set*
  it, so **unset means "not pinned"**, not "module 0". (A literal `0` in the environment *is* a pin,
  to module 0 — see the `set_device` bullet above.) **MEASURED**

**What unpinned does — and it is not "module 0".** With `HLS_MODULE_ID` unset the acquire path is
`synDeviceAcquireByDeviceType`, i.e. **first free module, skipping modules already held** (on this
box: module `0`, then module `3`). Whether that order comes from the module table or from the
driver's own enumeration is **not settled** — the two coincide here, so this arm cannot separate
them ({numref}`sec-the-unknown-register`, item 16(a)). Two unpinned processes landed on *different* modules, and the pairing is
**not stable run to run** — it is a race. So unpinned concurrency already spreads; `HLS_MODULE_ID`
buys **determinism**, not collision avoidance. **MEASURED**

**`synStatus=8` is NOT diagnostic.** The identical string arises from **at least three** causes: a
module id that is **not visible** (`HLS_MODULE_ID=1` where the table is `0,3,6,7`), a module id that
is **already held** (above), and the **transient simultaneous-launch race** (3 of 5 at zero
stagger). The first two are **MEASURED here**; the launch race is recorded in the repo but was
**deliberately excluded** from the pinning experiment (every lock arm was staggered), so it is not
re-confirmed here. Never read it as "device taken", and never as "the pin failed". **Retry, then
check the process table.**

(sec-concurrent-processes-do-not-perturb-timing-much-a-4-concurre)=
### Concurrent processes do not perturb timing much — a 4-concurrent schedule is safe

- **< ~2 % device, < ~5 % host** perturbation from concurrency. **MEASURED**
- **Two gotchas**: (a) **stagger launches by ~2 s** — a simultaneous start lost a process to
  `synStatus=8` in **3 of 5** attempts; (b) **never sample `hl-smi` during startup or teardown** — it
  shows a transient (98304 MiB). **MEASURED**
- **You cannot share a module.** Acquisition is exclusive ({numref}`sec-there-are-four-numberings-of-one-card-and-the-module-id-is-t`), so "contention" between HPU
  processes on one module does not exist. A module reading above the ~768 MiB baseline has a process
  **holding** it — ordinarily **another HPU job** (another agent's, another user's, or your own),
  and only secondarily a non-HPU holder or a stale/interrupted run (an interrupted sandbox held a
  module for ~35 s). **MEASURED**

(sec-worker-process-hygiene)=
### Worker-process hygiene

- **Let the platform choose the worker launch method.** On HPU the multiprocessing method is
  auto-selected (`spawn`, because `fork` can hang on exit). **Forcing `fork` is a known dead end.**
  **MEASURED**
- **Workers live in a separate process group from the driver leader.** After killing the leader's
  process group you must also kill the worker PIDs explicitly, **or they orphan**. **MEASURED**
- **Never `pkill -f` on a shared machine** — it kills other users' servers. Track the PID you spawned.
  **MEASURED** (and it is a shared-server rule, not just a performance rule)

(sec-what-this-section-does-not-know)=
### What this section does not know

- **How a real `vllm serve` pins its workers end-to-end is UNKNOWN.** vllm-gaudi never references
  `HLS_MODULE_ID` (grep, whole tree) and calls `torch.accelerator.set_device_index(local_rank)`,
  which does **not** route to the acquire path. So a TP=N job spreads **by the by-type race**, not
  by a mechanism — our TP=4 runs complete, which under the exclusivity rule implies four distinct
  modules, but **no run read their placement back**. What *is* measured is the env-var path on a
  bare `torch_hpu` process. The **UNKNOWN register ({numref}`sec-the-unknown-register`, item 16)** carries this with the
  experiment that would settle it.
- **Whether the module-id table also restricts the driver's unpinned choice is UNKNOWN.** The binary
  analysis finds no `HABANA_VISIBLE_MODULES` string in `libhl-thunk.so`, and the PT-bridge's by-type
  function does not consult it (**INFERRED**), but the driver/thunk-level candidate set is left open
  (`hpu_isolation` §10.2). The two-process arm we *have* (two unpinned processes, watching which
  modules they take) used the container's **full** table, so it cannot separate the table from the
  container's `--device` cgroup: both processes land inside the table either way. A **discriminating**
  arm is still open. *({numref}`sec-the-unknown-register`, item 16(a); {numref}`sec-what-this-chapter-leaves-unknown`.)*
- **What `torch.device("hpu", N)` does when N ≠ the pinned module's index** — **MEASURED for an
  unpinned process**: the index is ignored, the bridge warns (`"hpu:X" notation is not supported
  ...`), and every allocation lands on the process's one acquired module (`hls_module_id` {numref}`sec-the-dma-subsystem-eight-tids-four-cores-five-dram-sram-lanes`). The
  *pinned* variant is untested. Until it is settled, keep the environment pin and any
  `set_device(i)` **consistent**.
- **The `~2 %` device / `~5 %` host figures above ({numref}`sec-concurrent-processes-do-not-perturb-timing-much-a-4-concurre`) are *better* controlled than they
  might read — but they are a bound, not a zero.** Each arm ran `torch.hpu.set_device(idx)` as
  its first HPU call, so it was **pinned**, and that pin is read back from the arm's own
  `HLS_MODULE_ID` (`0`, `3`, `6`, `7` for idx `0..3`). The run also samples `hl-smi` (`hl-smi
  -Q module_id,memory.used,utilization.aip -f csv,nounits`, before / during / after, around
  rather than during the arm's own run), which resolves the **neighbour**'s placement — the
  dev-heavy process on idx 3 reads as module **7** with its own 8389 MiB / 88 % footprint —
  but **not the arm's own**: module 0 reads the 768 MiB idle baseline in the samples that
  bracket the arm's run, and the single 98304 MiB reading on it is the init/teardown transient
  of {numref}`sec-concurrent-processes-do-not-perturb-timing-much-a-4-concurre` gotcha (b), not a steady footprint. What is *not* controlled is the box's other
  tenants: the run's own drift is **±5–7 %**, which is the dominant error term. **MEASURED**
  *(`Archive/by-date/2026-10-11/hpu_pinning/`: `timing_arm.py:33`, `timing_run.log`,
  `run_timing.sh`.)*
