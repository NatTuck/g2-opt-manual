# Picking HPUs

How to choose and verify which Gaudi 2 devices we're on, and the device-numbering
model that matters. Accumulated 2026-08 → 2026-09 (see JOURNAL.md for the TP=4
init-failure saga that motivated the isolation approach).

## The numbering model (the core lesson)

There are **two distinct notions of device identity**, and confusing them caused
every TP=4 worker-init failure:

- **Local device index** — what `torch.hpu.device_count()`/`HABANA_VISIBLE_DEVICES`
  and `hl-smi` call `accel0..N` in *your* view. Indexes are dense, start at 0.
- **Physical module id / AIP** — `hl-smi -L` shows each AIP's "Module ID"
  (and the PCI bus). These are fixed per card and are what the host exposes.

`HABANA_VISIBLE_DEVICES` re-numbers the visible set into a dense 0..N local view.
`HABANA_VISIBLE_MODULES` (seen in the container below) is a *physical* filter and can
differ in ordering/value from the local index.

When two processes pick the *same physical module* under *different local views*,
they collide silently (both think they "own" a free device). That was the TP=4
`synStatus=8 [Device not found]` / `c10::Error` worker failures: inconsistent
numbering → workers landing on HPUs another app was using.

## Two execution contexts and their rules

### Host (8 HPUs visible)
- See **8** devices in `hl-smi`. Use **HPUs 4-7**:
  ```bash
  export HABANA_VISIBLE_DEVICES=4,5,6,7
  ```
  Workers land on host modules 4-7. HPUs 0-3 belong to other users.
- `HABANA_VISIBLE_DEVICES=4,5,6,7` **is honored** (workers do land on 4-7).
  If your workers appear on 0-3, the launch is misconfigured — clean up your leaked
  `VLLM::Worker_TP` (by your process group) and relaunch.

### Container (4 HPUs visible)
- See **4** devices → you are inside the isolation container
  (`docker_4hpu.sh`). **Do not** set `HABANA_VISIBLE_DEVICES` (the container already
  restricts and renumbers). Use **relative device numbering** (0..3); that is the
  point of the container.
- Observed env inside the container:
  ```bash
  HABANA_VISIBLE_DEVICES=0,1,2,3     # local view the container hands us
  HABANA_VISIBLE_MODULES=4,5,6,7     # physical set = host modules 4-7
  ```
  `torch.hpu.device_count()` == 4; `hl-smi -L` shows `accel0..3` whose Module IDs are
  the host modules **4-7** (order may appear reversed, e.g. 7,6,5,4). Net effect: the
  container hands us exactly the "correct" host modules (4-7) under a clean, dense,
  isolated local view — which is why TP=4 "just works" here.

## How to check what you have (always do this first)

```bash
# Number of visible HPUs
hl-smi -L                                # 8 on host; 4 in the container
./venv/bin/python -c "import torch; torch.accelerator.set_device_index(0); import torch_hpu; print(torch.hpu.device_count())"

# Which physical modules are behind my local accelN (container):
env | grep -iE "HABANA_VISIBLE"
hl-smi -L | grep -iE "accel|Module ID|Product Name"
```

Idle devices read **~768 MiB used**. Anything much higher means a process holds it.

## The TP=4 init-failure lesson (why the container exists)

- Symptom: with spawn-based workers, ranks 2/3 consistently died at
  `synStatus=8 [Device not found]` during `init_device()`; workers could land on HPUs
  0-3 (another user's) even though we "chose" 4-7.
- Root cause: **inconsistent device numbering → collisions with other apps**, not a
  code bug. A flurry of "fixes" (forcing spawn, injecting `LOCAL_RANK`/`WORLD_SIZE`
  before hccl init) were dead ends and were **reverted** — the LOCAL_RANK hack was
  "not root cause, may interfere."
- Real fix: run inside the 4-HPU isolation container so numbering is consistent and
  collision-free, and **do not** override the launch method. The container maps host
  modules 4-7 to local 0-3.

## Process / launch / hygiene rules

- **vllm-gaudi auto-selects `spawn`** on HPU (platform init sets
  `VLLM_WORKER_MULTIPROC_METHOD=spawn` because fork can hang on exit). Do **not** force
  fork/spawn in code or env; let the platform default apply.
- The `LOCAL_RANK`/`WORLD_SIZE` injection hack was reverted — do not re-add it.
- Launch under `setsid ... &`, record the PID in a pidfile, and use
  `HABANA_VISIBLE_DEVICES` appropriately for the context above.
- **Never** `pkill -f "vllm serve"` / `pkill -f "VLLM::"` / a broad `VLLM::Worker`
  loop — those match other users' servers (e.g. `Qwen3.6-35B` on port 8003,
  `Qwen3.5` on 8004). Kill only your own tracked PIDs / process group.
- vllm workers live in a **separate process group** from the `vllm serve`/driver
  leader; after `kill -- -<leader>` also explicitly kill your `VLLM::Worker_TP*` PIDs
  (they can orphan).
- Ports: use 8020-8029. **Never 8004** (another user's Qwen). Don't probe liveness
  with `pgrep -f "<port>"` (can match another user's process on that port); track the
  PID you spawned.
- Transient worker-init failures (`c10::Error`/`BrokenPipe` during model load) recur
  even when HPUs are free — just retry the launch.

## Memory/idle baseline to confirm clean state

```bash
hl-smi -L | grep -E "Used|Free"    # expect ~768 MiB Used per idle HPU
ps -eo pid,cmd | grep -iE "VLLM::Worker|EngineCore" | grep -v grep   # expect none of yours
```
