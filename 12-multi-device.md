# Multi-device

**Kind: method.** Multi-device, pinning, and concurrent processes: the four numberings of one card,
`HABANA_VISIBLE_DEVICES` inside a container, pinning a process, concurrent processes, and
worker-process hygiene.

**Evidence:** {doc}`evidence/12-multi-device` carries the measurements and provenance this chapter
cites.

---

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
  allocation moves. **This is NOT the vendor tool's index order** — see {numref}`Evidence %s <ev-numberings>`.
- **`hl-smi` card index** — the vendor tool's own numbering, and a **third** one. It is
  **position-dependent** as well: it is a host index, and it is not the local index.
- **`hl-smi`'s default per-AIP row number** — the **accel-enumeration ordinal**, i.e. the same
  numbering the tool prints as `accelN`. It is **dense** over the AIPs you can see, which is why it is
  neither the index nor the local index: the default view numbers its rows densely while `-Q index`
  reports the sparse host indices for the same cards.

**`HABANA_VISIBLE_DEVICES` is a container-runtime input**, consumed **outside** the container.
Nothing in the image reads it, so setting it *inside* a container is **inert** — the container's
`--device` flags are what actually isolate the cards. **`HABANA_VISIBLE_MODULES` is not a filter in
this stack** — no library in `/usr/lib/habanalabs/` treats it as one, and the one C++ consumer uses
it only as a **presence flag** before falling through to the by-type acquire. Its real effect is the
**local-index → module-id table** that `torch.hpu.set_device(i)` indexes.

> **"Not a filter" is scoped to the *image*, and the vendor's page is the other half of the same
> sentence — read them together, or they look like a contradiction.** The container runtime accepts
> **either** variable to select the mount — *"you can select a Gaudi device to mount on Docker by
> setting `HABANA_VISIBLE_DEVICES` or `HABANA_VISIBLE_MODULES` when the Docker container is started"*
> — and recommends the module-id form (same vendor page and fetch as the reboot rule below). So **the runtime** is where the
> module-id spelling is preferred, and **the image** is where the variable is a table rather than a
> filter; the finding above is scoped to `/usr/lib/habanalabs/` and says nothing about the
> runtime. Both halves are needed: the runtime is why the module-id form is the one to set, the image
> is why the module *set* is what you read back.

**`HABANA_VISIBLE_DEVICES` and `HABANA_VISIBLE_MODULES` are not two knobs and not alternatives: they
are ONE allocation written in two numberings.** The module set is the identity; the index list is its
**position-dependent image**. Read as a shape, the two renderings of one allocation look like this:

```
HABANA_VISIBLE_MODULES=<the module ids>        <- the allocation, named in module ids
HABANA_VISIBLE_DEVICES=<their host indices>    <- the SAME cards, as the equivalent index rendering
hl-smi -Q index,module_id -f csv               <- the read-out that pairs the two numberings
```

The index list is **derived, not given**: it is not `0,1,...,N-1` in order, because the allocation is
dense in **module** space, not in index space.

**Which of the two is actually *set* is a separate question, and the honest answer is narrower than
"both".** The launcher here sets **only** `HABANA_VISIBLE_MODULES` — the index list is the
**equivalent rendering** of that same allocation in the other numbering, documented in the
launcher's own header comment and observed set alongside the module variable in an earlier launch.
So do not read it as "the container sets both": the module variable is the one to set and to read,
and the index form is a rendering of the same allocation. **⇒ reason and pin in module ids; treat
any index list as a derived, position-dependent rendering of the module set.**

⚠ **The numberings disagree, and "card N == module N" is not a rule — it is a coincidence when it
holds.** The three mappings on this box — `hl-smi` card index → module, local torch index → module,
and the module set visible to this container — are tabulated in {numref}`Evidence %s <ev-numberings>`
with the arithmetic that separates the measured rows from the derived one.

Two rules follow, and neither depends on the box:

- **A local torch index is a *derived position*, not an identity** — it is an offset into
  `HABANA_VISIBLE_MODULES`, so it reads as the identity only when the visible set happens to be the
  contiguous `0,1,2,3`. **Do not read that as a law; read `HABANA_VISIBLE_MODULES`.**
- **Derive a local index from `HABANA_VISIBLE_MODULES`, never from `hl-smi -L`'s accel order.** The
  **fourth** numbering — the default per-AIP row number — is the one to be careful with, because it
  is the one you read by eye: **the row you are looking at is not the index you need.**

**The index numbering is not stable across a reboot; the module ids are** — and that is measured on
the card, not only asserted by the vendor: across a reboot with a driver reinstall the cards visible
both before and after kept their module ids exactly, while the host index map moved. The vendor's
multi-container page states the same rule: the index set with `HABANA_VISIBLE_DEVICES` may change
after a system reboot or driver reinstall, while the module ID set with `HABANA_VISIBLE_MODULES`
remains the same.

**Reconcile two `hl-smi` dumps by SERIAL — not by index, and not by module id.** `hl-smi -Q` exposes a
per-card **serial** (and **UUID**), and those are the only fields that say whether two dumps describe
*the same card*:

```
hl-smi -Q index,module_id,serial,uuid -f csv,nounits
```

A card present in both dumps can then be checked for **which of the two numberings moved** — its
module id (identity) or its index (position). Reading the module *set* or the index instead is how
"the same card, renumbered" gets mistaken for "a different card": in a dump that does not carry the
serial, the two look identical.

**Measurements:** the index→module table and its arithmetic, the four-numbering read-outs, the
reboot comparison by serial, and the vendor page's fetch — {numref}`Evidence %s <ev-numberings>`.

> **A module is acquired EXCLUSIVELY — one module, one process.** When two processes request the
> same physical module, the second **hard-fails at device-acquire** with
> `RuntimeError: synStatus=8 [Device not found] Device acquire failed.` (exit 3). There is **no
> silent sharing and no state in which both run**. **⇒ a pin set must be a PARTITION — one distinct
> module per job.**

**Measurements:** the 4-way arm, the staggered arm and the acquire probe —
{numref}`Evidence %s <ev-module-exclusivity>`.

(sec-setting-habanavisibledevices-inside-a-container-that-already)=
### Setting `HABANA_VISIBLE_DEVICES` inside a container that already limited you is INERT — and confusing

**Check first, then decide.** On a bare host you will see 8 AIPs (untested here — we have only ever
run in the 4-AIP container); the operative advice is to pin. **In a container that has already
limited you to 4, the four visible AIPs are already yours — setting `HABANA_VISIBLE_DEVICES` in here
has NO effect** (nothing in the image reads it; it is a `habanalabs-container-runtime` input consumed
**outside** the container, and the container's `--device` flags are what actually isolate the cards).
Do not rely on it, and do not try to pick global devices. Use relative numbering.

On a 4-AIP box the container's allocation is a **dense module set** — a clean dense local view over a
physical subset. **The module set is box-specific: read it, do not assume it.** The value is not a
fact about Gaudi, it is a fact about the box in front of you, and on this project it has moved four
times; the history is in the evidence. That is why 4-device runs "just work" there — and why the
check below is not optional.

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

**For any collective or interconnect figure, check which regime it came from before attributing
anything to the model.** This box's allocation has been inside *and* outside the vendor's recommended
combinations; the manual cannot tell you what the non-recommended regime costs, because it has not
been measured.

**Check before you assume:**

```
hl-smi -L                                   # 8 AIPs on a host, 4 in a limited container
hl-smi -Q index,module_id,memory.used -f csv,nounits   # the only honest placement read-out
hl-smi -Q index,module_id,serial,uuid -f csv,nounits   # ... and the serial: "same card" vs "different card"
env | grep -iE "HABANA_VISIBLE"
python -c "import torch, torch_hpu; print(torch.hpu.device_count())"
```

**An idle device reads ~768 MiB used; much higher means a process holds it.**

**Measurements:** the container's allocation history, the vendor page's recommended combinations,
and the idle baseline — {numref}`Evidence %s <ev-container-allocation>`; the whole-image grep and
disassembly behind the inertness finding — {numref}`Evidence %s <ev-visible-variables>`.

(sec-pinning-a-process)=
### Pinning a process

**`HLS_MODULE_ID` is the primitive.** It names a **physical module id**, not a local index.

- **Export it to pin a process:** `HLS_MODULE_ID=6 ./venv/bin/python harness.py`. This is the
  out-of-process pin, and the only one **we have** that works for a job whose launcher must set the
  module *inside* the worker. A second in-worker path exists in the image — `hccl._setup_module_id`
  writes the variable from `HABANA_VISIBLE_MODULES[local_rank]` on HCCL import — but it keys off
  `LOCAL_RANK`, which a plain launcher does not set, and the `LOCAL_RANK` injection route was tried
  and reverted.
- **It is read LAZILY**, at device-acquire time — so it works when set *after* `import torch,
  torch_hpu`, as long as it precedes the first HPU tensor. A non-numeric value fails with
  **`ValueError: stoul` at allocation**, not at import.
- **`torch.hpu.set_device(i)` as the FIRST HPU call** is the in-process wrapper: it writes
  `HLS_MODULE_ID = HABANA_VISIBLE_MODULES[i]`. Called after a device is already selected it is
  **silently ignored**.
- **It does not override an existing pin — *except* when that pin is `0`.** An existing
  `HLS_MODULE_ID` wins, so keep the environment pin and any `set_device(i)` **consistent**. The
  exception is `HLS_MODULE_ID=0`: the guard is keyed on the Python helper
  `_get_module_id_from_environ()`, whose `if not device_index: device_index = -1`
  (`hpu/_utils.py:68`) maps `"0"` to `-1`, so the guard does **not** fire and `set_device(i)`
  **overwrites** the pin. Note the **driver** still honours `0` — it pins to module 0; it is only
  this Python-side helper that treats `0` as `-1`. Never assume `set_device` is harmless when the
  pin is `0`.
- **The pin set must be a partition.** Because acquisition is exclusive, N jobs need N *distinct*
  module ids; giving two jobs the same id fails the second one.
- **A multi-rank job needs one distinct module per rank.** One shared `HLS_MODULE_ID` for the whole
  job **breaks** it — ranks die at device-acquire — and the environment is inherited by spawned
  workers, so the same value reaches every rank. Distinct per-rank values work.
- **No self-report API works** — `current_device`, `current_device_index` and `tensor.device` all
  report **0**, even on processes physically on modules 3, 6 and 7. **Read
  `os.environ["HLS_MODULE_ID"]`** instead — and remember it is only meaningful if something *set* it,
  so **unset means "not pinned"**, not "module 0". (A literal `0` in the environment *is* a pin, to
  module 0 — see the `set_device` bullet above.)

**Measurements and code reading:** the export arm, the `set_device` mapping and the M3b log, the
per-rank spawn arms, and the code-analysis provenance for the `set_device` guard —
{numref}`Evidence %s <ev-pinning-mechanism>`.

**What unpinned does — and it is not "module 0".** With `HLS_MODULE_ID` unset the acquire path is
`synDeviceAcquireByDeviceType`, i.e. **first free module, skipping modules already held**. Whether
that order comes from the module table or from the driver's own enumeration is **not settled** — the
two coincide here, so the arm cannot separate them ({numref}`Evidence %s <sec-the-unknown-register>`, item 16(a)).
Two unpinned processes landed on *different* modules, and the pairing is **not stable run to run** —
it is a race. So unpinned concurrency already spreads; `HLS_MODULE_ID` buys **determinism**, not
collision avoidance.

**`synStatus=8` is NOT diagnostic.** The identical string arises from **at least three** causes: a
module id that is **not visible** (`HLS_MODULE_ID=1` where the table is `0,3,6,7`), a module id that
is **already held**, and the **transient simultaneous-launch race**. Never read it as "device
taken", and never as "the pin failed". **Retry, then check the process table.**

(sec-concurrent-processes-do-not-perturb-timing-much-a-4-concurre)=
### Concurrent processes do not perturb timing much — a 4-concurrent schedule is safe

- **< ~2 % device, < ~5 % host** perturbation from concurrency.
- **Two gotchas**: (a) **stagger launches by ~2 s** — a simultaneous start lost a process to
  `synStatus=8`; (b) **never sample `hl-smi` during startup or teardown** — it shows a transient
  (98304 MiB).
- **You cannot share a module.** Acquisition is exclusive, so "contention" between HPU processes on
  one module does not exist. A module reading above the ~768 MiB baseline has a process **holding**
  it — ordinarily **another HPU job** (another agent's, another user's, or your own), and only
  secondarily a non-HPU holder or a stale/interrupted run (an interrupted sandbox held a module for
  ~35 s).

**Measurements:** the 4-concurrent timing arms, the launch-race counts, the transient read-out and
the pinned-pair probe — {numref}`Evidence %s <ev-concurrency>`.

(sec-worker-process-hygiene)=
### Worker-process hygiene

- **Let the platform choose the worker launch method.** On HPU the multiprocessing method is
  auto-selected (`spawn`, because `fork` can hang on exit). **Forcing `fork` is a known dead end.**
- **Workers live in a separate process group from the driver leader.** After killing the leader's
  process group you must also kill the worker PIDs explicitly, **or they orphan**.
- **Never `pkill -f` on a shared machine** — it kills other users' servers. Track the PID you spawned.
  (And it is a shared-server rule, not just a performance rule.)

**Measurements:** the fork-versus-spawn arms and the process-group observations —
{numref}`Evidence %s <ev-worker-hygiene>`.

(sec-what-this-section-does-not-know)=
### What this section does not know

**The register of what this section does not know** — the end-to-end `vllm serve` pinning path, the
discriminating arm for the driver's unpinned choice, `torch.device("hpu", N)` under a pin, and the
error terms on the concurrency figures — is {numref}`Evidence %s <ev-unknown-register>`.

---

**Tagging convention** as throughout: the manual's basis tags, see `README.md`. The figures behind
this chapter are from one 4-AIP Gaudi 2 container.
