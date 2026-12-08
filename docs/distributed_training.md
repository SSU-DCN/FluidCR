# Distributed Training Support in FluidCR

> **Status:** Phase 1 (full-job coordinated checkpoint) is **implemented** for
> PyTorch DDP and Ray (Strategy C) and unit-tested over gloo. The end-to-end
> multi-node migration test (Phase 5) and all partial-migration work
> (Phases 6–8) are **not yet implemented**. See §7 for per-phase status.
> Note: the implemented Phase 1 uses a **step-boundary all-reduce rendezvous**,
> not the in-handler `barrier()` + `destroy_process_group()` sketch this
> document originally proposed — see §3.6 for why and what shipped.
> **Audience:** FluidCR maintainers, contributors planning the multi-GPU work.
> **Companion doc:** [FluidCR_Architecture.md](FluidCR_Architecture.md) (single-worker baseline).

---

## 0. Goals and Non-Goals

### Goals (v1)

- Live-migrate **PyTorch DDP** jobs launched via `torchrun` or Ray Train / RayJob.
- Support two migration scenarios with a single shared protocol:
  1. **Full-job migration** — all `N` ranks are snapshotted and restored
     (e.g. cluster-wide drain, GPU generation swap across an entire job).
  2. **Partial migration** — `1..K` ranks are snapshotted; surviving ranks
     stay in place with their CUDA context intact (e.g. single-node failure,
     hot-swap one slot V100 → A100, scheduler defragmentation).
- Preserve FluidCR's **zero-code-change** contract: `train.py` should remain a
  plain DDP script. The launcher and runtime hooks absorb the new logic.
- Coordinate the snapshot through the existing `fluidcr-ctrl` REST API
  ([fluidcr/ctrl.py](../fluidcr/ctrl.py)), extended for multi-rank fan-out.

### Non-Goals (v1)

- **Elastic world-size changes** (e.g. 8 ranks → 4 ranks after migration).
  Requires optimizer/sampler resharding. Tracked as a v2 follow-up.
- **DeepSpeed ZeRO-3 / FSDP** with sharded optimizer state. Partial migration
  of a sharded rank requires reshard logic. v2.
- **Non-PyTorch backends** (TensorFlow, JAX). The protocol generalises, but
  the runtime hooks are PyTorch-specific.
- **InfiniBand / RDMA-specific tuning.** The design assumes NCCL over TCP
  for the first iteration. RDMA may require extra teardown logic; tracked
  as a known risk in §10.

---

## 1. Background

The current single-worker architecture is:

```
Launcher  ──spawns──>  Worker (Python, holds CUDA ctx)
   |
   | SIGUSR1 from external controller
   v
Worker     ──save .pt──>  exit(99)
   |
   v
CRIU snapshots container, restores on new node, Worker respawns,
sitecustomize.py auto-loads checkpoint, training continues.
```

This works because exactly **one process** owns the GPU and there is no
cross-process state to coordinate. Distributed training breaks all three
assumptions:

| Property                | Single-worker  | DDP / Ray Train               |
| ----------------------- | -------------- | ----------------------------- |
| Worker processes        | 1              | `N` (one per GPU)             |
| Shared state            | None           | NCCL communicator, gradients  |
| Snapshot trigger        | One SIGUSR1    | Coordinated across `N` ranks  |
| Worker independence     | Total          | Lockstep at every collective  |
| Storage                 | Local OK       | Often needs shared volume     |
| Network identity        | Stable per pod | IPs may change post-migration |

The rest of this document explains how each row gets addressed.

---

## 2. NCCL: the load-bearing constraint

Every design decision below traces back to one fact:

> **An NCCL communicator is a tuple of `N` endpoints baked into the
> communicator object at `ncclCommInitAll` time. It cannot be partially
> restored. Any rank disappearing causes the rest to deadlock on the next
> collective (or be killed by NCCL's watchdog after ~10 minutes).**

Consequences:

1. **No truly-independent rank migration.** Even if only rank `K` moves,
   ranks `0..N-1\{K}` must participate in a teardown / rebuild cycle.
2. **In-flight collectives must drain** before any rank may exit or any
   communicator may be destroyed. Otherwise NCCL streams are left in an
   undefined state.
3. **Checkpoint timing must align across ranks.** If rank `0` checkpoints at
   step `T` and rank `1` checkpoints at step `T+1`, the saved model and
   optimizer states are inconsistent — gradients accumulated on rank 1 for
   step `T+1` reflect parameters that rank 0 had at step `T`.
4. **NCCL watchdog timeout** (`TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC`, default
   600s) puts an upper bound on how long a rank can pause without being
   killed. All coordination must fit comfortably inside this budget.

These constraints are why the design centers on a *coordinated barrier*
rather than per-rank autonomy.

---

## 3. `destroy_process_group()` semantics — the explicit answer

Whether we can pause survivor ranks in place hinges on what
`torch.distributed.destroy_process_group()` actually does. The short answer:

> **It tears down the NCCL communicator only. It does not kill the Python
> process, does not free model/optimizer VRAM, and does not invalidate the
> CUDA context. Survivor pause is feasible.**

### 3.1 What `destroy_process_group()` does

1. Calls `ProcessGroupNCCL::shutdown()` in C++.
2. Synchronises any pending NCCL streams (this is why a `barrier()` first
   is recommended — otherwise `destroy` blocks until in-flight collectives
   drain, which can itself fail if NCCL is in an error state).
3. Invokes `ncclCommDestroy(comm)` per device. This frees:
   - NCCL workspace buffers (typically **100–300 MB per GPU**, controlled
     by `NCCL_BUFFSIZE`).
   - NCCL bootstrap connection objects.
   - Per-device NCCL CUDA streams.
4. Removes the process group entry from `torch.distributed.distributed_c10d._world.pg_map`.
5. Releases the Python-side `ProcessGroup` object once all references drop.

### 3.2 What it does **not** do

- **Does not** kill the Python process. The interpreter keeps running.
- **Does not** release the CUDA context. `torch.cuda.is_available()` stays
  `True`, allocator state is intact.
- **Does not** free model parameters, gradients, optimizer state, or
  activations from VRAM. These live in the caching allocator, owned by
  `torch`, not NCCL.
- **Does not** release DataLoader workers or any non-NCCL state.
- **Does not** invalidate file descriptors held by the process (including
  `/dev/nvidia*`).

### 3.3 VRAM accounting (typical 8B-param model on A100)

| State                           | Owner             | Cleared by destroy_process_group |
| ------------------------------- | ----------------- | -------------------------------- |
| Model params (~16 GB fp16)      | torch allocator   | No                               |
| Gradients (~16 GB)              | torch allocator   | No                               |
| Optimizer state (~64 GB Adam)   | torch allocator   | No                               |
| Activations (~10–30 GB)         | torch allocator   | No                               |
| DDP gradient buckets (~few GB)  | DDP `Reducer`     | **Yes, transitively**            |
| NCCL workspace (~100–300 MB)    | NCCL              | **Yes**                          |

The numbers in bold are why survivor pause is cheap: only a few hundred MB
get freed and re-allocated, compared to tens-to-hundreds of GB that would
have to be re-loaded from disk in full-migration mode.

### 3.4 The DDP wrapper caveat

`DistributedDataParallel` holds a `Reducer` (C++ object) which holds a
`std::shared_ptr<ProcessGroup>`. Calling `destroy_process_group()` while a
DDP wrapper still holds a reference will:

- *Sometimes* succeed but leave the DDP wrapper in a broken state: its
  next `forward()` will fail because the underlying PG is dead.
- *Sometimes* fail outright with a CUDA error if a bucket all-reduce is
  in flight.

The safe pattern is:

```python
# Survivor pause (correct order)
dist.barrier()                         # 1. drain in-flight collectives
inner_model = model.module             # 2. unwrap DDP
del model                              # 3. drop DDP -> Reducer -> PG ref
dist.destroy_process_group()           # 4. now safe to destroy
# ... wait for migration to complete ...
dist.init_process_group(...)           # 5. rebuild PG with new endpoint
model = DDP(inner_model, device_ids=[local_rank])  # 6. re-wrap
optimizer.param_groups[0]["params"] = list(inner_model.parameters())  # if needed
```

The model weights and optimizer state survive untouched in VRAM across
steps 1–6.

### 3.5 Error path: `abort()` vs `destroy()`

If NCCL is already in an error state (a peer rank crashed, for example),
`destroy_process_group()` itself can hang inside the stream-sync step.
PyTorch exposes `ProcessGroupNCCL.abort()` for this case (added in
PyTorch 2.0+). The survivor handler should prefer `destroy()` for normal
migration and fall back to `abort()` with a timeout when health checks
indicate a peer is dead.

### 3.6 Implemented full-job path: step-boundary rendezvous (no in-handler teardown)

The discussion above (and the original Phase 1 sketch in §7) assumed the
SIGUSR1 handler would `barrier()` then `destroy_process_group()` before saving.
**Implementation found this unsafe, and the shipped Phase 1 does not do it.**

A Python signal handler runs asynchronously at an arbitrary bytecode boundary,
independently on each rank. A `dist.barrier()` injected there gets matched on
the wire against whatever collective the *other* rank has in flight — typically
the in-flight DDP gradient all-reduce — producing `message truncated: receiving
N bytes instead of M` and a corrupted communicator. NCCL is lockstep; you
cannot inject a collective from an async handler.

The shipped design splits the work in two:

1. **Handler — record only.** In distributed mode (`FLUIDCR_DISTRIBUTED=1`)
   `_sigusr1_handler` calls `request_checkpoint()`, which sets the
   `_checkpoint_requested` `threading.Event`, and returns. It touches no
   NCCL/CUDA state, does not save, and does not exit.
2. **Optimizer-step boundary — coordinate, then save.** FluidCR already patches
   `optimizer.step()`. After each step (a quiescent point: the backward
   all-reduce is done and no training collective is in flight) every rank runs
   `_coordinate_checkpoint_request()`, a single `all_reduce(MAX)` of its local
   flag. If *any* rank was asked to checkpoint, every rank reads `True`, and all
   of them `perform_checkpoint_and_exit()` together — coordinated and
   all-or-nothing.

For **full-job** migration this needs **no `destroy_process_group()`**: every
rank is exiting, so there is no survivor whose communicator must be torn down,
and no further collective follows the save. The `destroy_process_group()` /
`abort()` machinery in §3.1–§3.5 remains the basis of the **survivor pause**
path (Phase 6), where the communicator genuinely must be rebuilt while the
process keeps running.

Code references:
`request_checkpoint` / `checkpoint_requested` / `distributed_checkpoint_enabled`
in [fluidcr/__init__.py](../fluidcr/__init__.py);
`_coordinate_checkpoint_request` / `_maybe_coordinated_checkpoint` in
[fluidcr/backends/pytorch.py](../fluidcr/backends/pytorch.py).

---

## 4. Scenarios

### 4.1 Full-job migration

Trigger: cluster-wide drain, scheduled GPU generation upgrade, planned
maintenance window.

```
t=0:  Coordinator broadcasts CHECKPOINT_ALL via /checkpoint REST to all pods.
t=1:  Every rank's SIGUSR1 handler sets the _checkpoint_requested flag and
      returns -- it does NOT touch NCCL/CUDA (see §3.6).
t=2:  At the next optimizer.step() boundary every rank all-reduce(MAX)es the
      flag; all agree, then each save_checkpoint() and exit(99). No
      barrier()/destroy_process_group() -- every rank is leaving, so there is
      no survivor to deadlock.
t=3:  CRI-O / CRIU snapshots each pod in parallel.
t=4:  Pods restored on new nodes (possibly different GPU SKU).
t=5:  sitecustomize.py auto-loads checkpoint on each rank.
t=6:  train.py runs init_process_group() (always at startup) -> new communicator.
t=7:  Training resumes.
```

### 4.2 Partial migration

Trigger: single-node failure, hot-swap one GPU slot, scheduler wants to
defragment.

```
t=0:  Coordinator decides rank K is TARGET, rest are SURVIVORS.
t=1:  Coordinator fan-outs:
        - SIGUSR1 to rank K's pod (snapshot + exit path)
        - SIGUSR2 to survivor pods (pause path)
t=2:  All ranks (including K) enter barrier().
t=3:  All ranks destroy_process_group().
t=4:  Rank K: save_checkpoint() -> exit(99) -> CRIU snapshot -> restore on new node.
      Survivor ranks: write pause-lock, block waiting for rendezvous update.
t=5:  Coordinator publishes new endpoint for rank K to rendezvous store.
t=6:  Coordinator removes survivor pause-locks.
t=7:  All ranks call init_process_group() with new endpoint.
      Rank K's process is fresh (post-CRIU); survivor processes are the same.
      Their model + optimizer VRAM was never released.
t=8:  Training resumes.
```

The workflow below shows this scenario with **one survivor** and **one
failing target** (the same steps generalise to any `N`). Steps run in the
order shown — note that the survivor is parked *before* the target is
signalled, per the safe ordering in §9.7.

```mermaid
sequenceDiagram
    autonumber
    participant C as Coordinator
    participant S as Survivor worker
    participant T as Failing worker

    Note over S,T: Training running — shared NCCL process group

    C->>S: Pause
    S->>S: drain, tear down group, park<br/>(weights & optimizer stay in VRAM)
    S-->>C: parked

    C->>T: Checkpoint
    T->>T: drain, tear down group, save checkpoint
    T-->>C: checkpoint saved, then exit

    C->>T: snapshot, restore on a new node
    T->>T: restored process auto-loads checkpoint

    C->>C: publish new rendezvous address
    C->>S: unpark

    S->>T: rejoin at new address
    Note over S,T: NCCL process group rebuilt — training resumes
```

### 4.3 Cost comparison

For a `N=8`, 8B parameter model:

| Quantity                        | Full migration         | Partial (1 of 8)      |
| ------------------------------- | ---------------------- | --------------------- |
| GPU memory snapshotted          | `8 × shard`            | `1 × shard`           |
| Network transfer                | `8 × shard`            | `1 × shard`           |
| Survivor disk read on restore   | `8 × shard`            | `0`                   |
| Pause wall-clock                | `max(snapshot_time)`   | `snapshot_1 + 2×rebuild_PG` |
| Typical pause time              | 30 s – several min     | 5 – 30 s              |

Partial migration is roughly an order of magnitude cheaper when only one
rank actually needs to move.

---

## 5. Architecture

### 5.1 Components

```
                +-------------------------------+
                |       FluidCR Coordinator         |
                |  - K8s operator OR Ray task    |
                |  - Maintains rank topology     |
                |  - Selects target vs survivor  |
                |  - Drives CRI-O snapshots      |
                |  - Publishes rendezvous addrs  |
                +---------------+----------------+
                                |
                                | REST (parallel fan-out)
        +-----------------------+----------------+----------+
        v                       v                v          v
+----------------+    +----------------+    +----------------+
| Worker pod 0   |    | Worker pod K   |    | Worker pod N-1 |
| fluidcr-launcher  |    | fluidcr-launcher  |    | fluidcr-launcher  |
|   \-> worker   |    |   \-> worker   |    |   \-> worker   |
| ctrl :8298     |    | ctrl :8298     |    | ctrl :8298     |
+--------+-------+    +--------+-------+    +--------+-------+
         |                     |                     |
         +--------- NCCL process group --------------+
                              |
                +-------------v---------------+
                | Rendezvous service           |
                | (Ray GCS  OR  c10d TCPStore  |
                |  OR etcd, exposed as a       |
                |  K8s Service)                |
                +------------------------------+
```

### 5.2 Two integration paths

The same protocol underlies both. They differ only in *who* hosts the
coordinator and rendezvous.

**Path A — Plain DDP under K8s (torchrun-style)**

- Workers launched by a `PyTorchJob` (Kubeflow) or a custom `Job` with
  `torchrun` env vars.
- Rendezvous: c10d TCPStore on a K8s Service (headless or ClusterIP).
- Coordinator: a small K8s operator (or a `kubectl` script for the first
  iteration) that watches node-drain events and drives the REST fan-out
  and CRI-O snapshot.

**Path B — Ray Train / RayJob**

This path is more constrained than it first looks, because Ray actively
tracks actor lifecycle and will react badly to a worker exit(99) under
its default policy. There are three possible designs; v1 picks the
simplest.

*Why we cannot just "let Ray manage it":*

- Ray's GCS (Global Control Service) tracks each actor by `ActorID`.
  Raylet sends heartbeats every few seconds; if heartbeats stop for
  ~10 seconds the actor is declared dead.
- CRIU snapshot + node transfer + restore typically takes longer than
  10 seconds, so any actor migrated under CRIU will be declared dead
  by Ray before it comes back.
- The actor's process holds TCP connections to GCS and the local raylet.
  These connections are restored by CRIU as live file descriptors, but
  the remote end has been torn down (and is on a different node anyway).
  The next RPC fails.
- Once GCS marks an `ActorID` dead, it cannot be reused. A restored
  process cannot reclaim its old identity.

This rules out treating training workers as ordinary Ray actors.

*Three strategies, listed from simplest to most invasive:*

- **C — Ray as job runtime + rendezvous KV (recommended for v1).**
  Workers are *not* Ray actors. They are containers scheduled by Ray's
  job runtime (or directly by K8s under a `RayJob`-shaped CR) that
  internally just run `fluidcr-launcher python train.py`. They discover
  each other via a c10d `TCPStore` whose address is stored in Ray's
  internal KV (`ray.experimental.internal_kv`) or in a detached "registry"
  actor. Migration updates one KV entry and is otherwise invisible to
  Ray. This is the path described elsewhere in this doc.

- **B — Ray actors + `max_restarts=0` + manual re-attach.** Workers are
  Ray actors with restarts disabled. After CRIU restore the new process
  must call `ray.shutdown(); ray.init(...)` and somehow re-register
  itself under rank K's logical slot. Ray Core does not expose a clean
  API for "attach this fresh process to an existing actor handle held by
  the driver", so this requires reaching into Ray internals. Tracked
  for v2.

- **A — Ray Train with a custom Trainer.** Fork or subclass Ray Train's
  `TorchTrainer` so it treats `exit(99)` as a controlled migration
  rather than a worker failure, and so it accepts a FluidCR-restored
  process as the replacement for rank K. The most user-friendly but the
  most invasive — it tightly couples FluidCR to a specific Ray Train
  version. Not in v1.

Strategy C means **Ray does not need to "know" that a worker was
migrated**. From Ray's perspective:

- Before migration: a registry KV says `rank_3 -> 10.0.1.5:29500`.
- FluidCR does its work entirely outside Ray. CRI-O moves the pod, the new
  pod comes up with IP `10.0.2.7`.
- After migration: FluidCR coordinator overwrites the KV with
  `rank_3 -> 10.0.2.7:29500`.
- The next `init_process_group()` call (from any rank) reads the updated
  KV and rendezvouses at the new endpoint.

The runtime hooks inside the worker container are identical to Path A.

### 5.3 Where the existing code fits

| Concern                | Existing file                                 | Change needed |
| ---------------------- | --------------------------------------------- | ------------- |
| Worker hook (SIGUSR1)  | [fluidcr/__init__.py](../fluidcr/__init__.py) `_sigusr1_handler` | **Done (Phase 1):** set `_checkpoint_requested` flag only; coordinate + save at the optimizer-step boundary (§3.6). No in-handler drain/destroy. |
| Worker hook (SIGUSR2)  | [fluidcr/__init__.py](../fluidcr/__init__.py) (new) | New handler for survivor pause path |
| Re-entry on resume     | [fluidcr/backends/pytorch.py](../fluidcr/backends/pytorch.py) | Insert pause check in patched `optimizer.step()` |
| Checkpoint path        | [launcher.py:77](../launcher.py)              | Add `<RANK>` segment, support shared volume |
| Worker registry        | [fluidcr/ctrl.py:60](../fluidcr/ctrl.py)            | Record `(rank, world_size)` alongside PID |
| REST control           | [fluidcr/ctrl.py:369](../fluidcr/ctrl.py)           | Add `target_ranks` / `survivor_ranks` payload |
| External fan-out       | (new) `fluidcr/coordinator.py`                   | Talk to N pods in parallel |

---

## 6. Protocol design

### 6.1 Per-rank state machine

```
                  +------------+
                  |  RUNNING   |
                  +------+-----+
                         |
        SIGUSR1 received | SIGUSR2 received
        (target path)    | (survivor path)
                         v                 v
                  +------+----+      +-----+------+
                  | DRAINING  |      | DRAINING   |
                  | (barrier) |      | (barrier)  |
                  +------+----+      +-----+------+
                         |                 |
              destroy_process_group()      |
                         |                 |
                         v                 v
                  +------+-----+      +----+--------+
                  | SAVING     |      | PARKED      |
                  | (write .pt)|      | (poll lock, |
                  +------+-----+      |  no exit)   |
                         |            +----+--------+
                         v                 |
                  +------+-----+           |
                  | EXIT 99    |           |
                  +------+-----+           |
                         |                 |
                  [CRIU/CRI-O snapshot,    |
                   restore on new node,    |
                   process respawns]       |
                         |                 |
                         v                 |
                  +------+-----+           |
                  | RESTORED   |           |
                  +------+-----+           |
                         |                 |
                  init_process_group()<----+
                         |   (new endpoint)
                         v
                  +------+-----+
                  | RUNNING    |
                  +------------+
```

> **Phase 1 (implemented) takes the simpler full-job target path.** SIGUSR1
> only sets `_checkpoint_requested`; the `DRAINING (barrier)` and
> `destroy_process_group()` states above are skipped, because in a full-job
> migration every rank exits — there is no survivor to keep a communicator
> alive for. Ranks instead rendezvous via an `all_reduce(MAX)` of the flag at
> the next `optimizer.step()` (§3.6), then go straight to `SAVING -> EXIT 99`.
> The `destroy` / `PARKED` survivor branch is the Phase 6 design and is not yet
> built.

### 6.2 Signals

| Signal    | Sent to     | Meaning                                          |
| --------- | ----------- | ------------------------------------------------ |
| `SIGUSR1` | Target rank | **Implemented (§3.6):** set the `_checkpoint_requested` flag; the next optimizer-step boundary coordinates the save + exit 99. No teardown in the handler. |
| `SIGUSR2` | Survivor    | Drain, destroy PG, park (no save, no exit) — **not yet implemented (Phase 6)** |

Survivors hold a `pause-lock` file (mirroring the existing checkpoint lock
convention from [launcher.py:106](../launcher.py)) so the coordinator knows
when each survivor has reached the parked state.

### 6.3 REST API extensions

Extend `POST /checkpoint` on the in-container ctrl server:

```json
// Full migration (existing semantics, all ranks treated as target)
{ "all": true }

// Partial migration
{
  "target_ranks":   [3],
  "survivor_ranks": [0, 1, 2, 4, 5, 6, 7],
  "new_rendezvous": "tcp://rendezvous.fluidcr.svc.cluster.local:29500"
}
```

Response:

```json
{
  "results": {
    "0": "parked",
    "1": "parked",
    "3": "checkpoint-ready",
    ...
  }
}
```

Add `POST /resume`:

```json
{
  "rendezvous": "tcp://...:29500",
  "ranks": [0, 1, 2, 4, 5, 6, 7]   // survivors to unpark
}
```

### 6.4 Safe re-entry point in `train.py`

Pausing inside a signal handler is unsafe (Python's `signal` runs at
arbitrary bytecode boundaries; rebuilding NCCL inside a handler will
deadlock). The handler should only flip a flag; the actual barrier and
re-init must happen at a quiescent point in the training loop.

The cleanest "zero code change" hook is `optimizer.step()`, which FluidCR
already monkey-patches in [fluidcr/backends/pytorch.py](../fluidcr/backends/pytorch.py).
The patched `step()` calls a small helper:

```python
# pseudo-code inside the patched step()
def _patched_step(self, *args, **kwargs):
    _check_partial_migration_pause()   # NEW
    return _original_step(self, *args, **kwargs)

def _check_partial_migration_pause():
    if not _pause_flag.is_set():
        return
    # We are between forward/backward; safe to rebuild PG.
    dist.barrier()
    inner = _ddp_wrapper.module
    del _ddp_wrapper            # drop Reducer / PG references
    dist.destroy_process_group()
    _write_pause_lock()
    _wait_for_lock_removal()
    dist.init_process_group(init_method=_new_rendezvous(), ...)
    _ddp_wrapper = DDP(inner, device_ids=[local_rank])
    _pause_flag.clear()
```

For users who do *not* want the implicit DDP unwrap/rewrap (e.g. they wrap
DDP in something custom), FluidCR exposes an explicit
`fluidcr.distributed.pause_point()` they can call manually. The zero-code path
covers the common DDP pattern; the manual path covers everything else.

---

## 7. Implementation plan

The plan is incremental. Each phase produces something testable before
moving on. Phases 1–5 cover full-job migration; phases 6–8 add partial
migration on top.

### Phase 0 — Cluster survey (1–2 days)

- Identify available shared-storage class (PVC RWX: NFS, CephFS, S3 via
  csi). Decide between shared volume and per-node + sidecar transfer.
- Pick rendezvous backend: Ray GCS (for Ray paths), c10d TCPStore behind a
  K8s Service (for DDP paths). Decide for v1 whether to support both or
  pick one.
- Confirm CRI-O / CRIU fork tolerates concurrent snapshots of multiple
  pods on the same node (1 pod per GPU is the common DRA layout).

### Phase 1 — Full-job coordinated checkpoint (DONE)

**Implemented differently from the original sketch.** Calling `dist.barrier()`
/ `dist.destroy_process_group()` from inside `_sigusr1_handler` was tried first
and corrupted the NCCL communicator (the async-injected barrier raced the
in-flight DDP gradient all-reduce → "message truncated"). The shipped design
moves all NCCL work out of the handler — see §3.6 for the rationale.

What was built:

- [fluidcr/__init__.py](../fluidcr/__init__.py) `_sigusr1_handler`: in
  distributed mode (`FLUIDCR_DISTRIBUTED=1`) it only calls `request_checkpoint()`
  (sets the `_checkpoint_requested` Event) and returns. It does not barrier,
  destroy, save, or exit. `perform_checkpoint_and_exit()` does the eventual
  save + GPU release + `os._exit(99)`.
- [fluidcr/backends/pytorch.py](../fluidcr/backends/pytorch.py): the patched
  `optimizer.step()` calls `_maybe_coordinated_checkpoint()`, which every step
  `all_reduce(MAX)`es the flag via `_coordinate_checkpoint_request()`; when ranks
  agree, all save and exit together.
- `FLUIDCR_DISTRIBUTED=1` opt-in keeps single-GPU jobs on the original
  save-and-exit-in-handler path.
- Tests: [tests/test_coordinated_checkpoint.py](../tests/test_coordinated_checkpoint.py)
  (2 ranks over gloo/CPU — flag propagation + the step-wrapper integration).
  The multi-node kill+restore loop with loss-curve continuity is Phase 5
  (still pending).

### Phase 2 — Per-rank checkpoint layout (3–4 days)

- Change [launcher.py:77](../launcher.py) path scheme:
  - From `/checkpoint/<PID>/latest.pt`
  - To   `/checkpoint/<JOB_ID>/<RANK>/latest.pt`
- `RANK` and `JOB_ID` come from env (`RANK`, `FLUIDCR_JOB_ID`). `JOB_ID`
  defaults to the K8s Pod's owner UID if not set.
- Write a single `/checkpoint/<JOB_ID>/metadata.json` with
  `{global_step, epoch, world_size, rank_set}` so the coordinator can
  verify cross-rank consistency before allowing resume.

### Phase 3 — REST fan-out coordinator (4–5 days)

- New `fluidcr/coordinator.py` (CLI: `fluidcr-coordinator`).
  - Discovers worker pods (via K8s API label selector or Ray GCS).
  - Sends `POST /checkpoint` to all in parallel, collects results.
  - Waits for all `lock` files to appear.
  - Drives CRI-O snapshot per pod (or hands off to a K8s operator).
- This is the piece that does not exist today. The in-container REST
  endpoint exists; the external fan-out logic is new.

### Phase 4 — Rendezvous service (2–3 days)

- For Ray: trivial; use Ray's actor address discovery.
- For DDP/K8s: deploy `c10d` TCPStore as a `Deployment` + `Service`
  (single replica is fine; it only stores ~hundreds of small KVs).
- Worker reads `MASTER_ADDR` / `MASTER_PORT` from env on each startup
  (post-CRIU respawn re-reads env, so this works for free).

### Phase 5 — End-to-end full-migration test (1 week)

- 2-node × 2-GPU DDP, then 2-node × 2-GPU Ray Train.
- Verify: V100 → V100 migration, then V100 → A100.
- Loss curve must be continuous within numerical noise across the
  migration boundary.

**Milestone**: FluidCR supports full-job migration for DDP and Ray Train.

### Phase 6 — Survivor pause path (1 week)

- Add `_sigusr2_handler` in [fluidcr/__init__.py](../fluidcr/__init__.py): sets a
  `_pause_flag` event and writes `pause-lock` (parallel to the existing
  `checkpoint/lock`). Does **not** save, does **not** exit.
- Add `_check_partial_migration_pause()` to the patched `optimizer.step()`
  in [fluidcr/backends/pytorch.py](../fluidcr/backends/pytorch.py) (see §6.4).
- Expose `fluidcr.distributed.pause_point()` for explicit users.

### Phase 7 — Coordinator routing for partial migration (3–4 days)

- Extend the REST payload (§6.3) to accept `target_ranks` / `survivor_ranks`.
- Coordinator's decision logic (initial version): driven by external input
  (a node-drain event names the affected ranks). No automatic policy yet.

### Phase 8 — Partial migration end-to-end test (1 week)

- 1-of-8 migration with model weights large enough that the full vs partial
  cost difference is measurable (≥1B params).
- Verify: survivor GPU memory not reloaded from disk, NCCL communicator
  successfully rebuilt, training continues with continuous loss.

---

## 8. Storage and rendezvous

### 8.1 Storage layout

```
/checkpoint/
  <JOB_ID>/
    metadata.json                # one file, written by coordinator
    rank0/
      latest.pt                  # model + optimizer shard for rank 0
      lock                       # checkpoint-ready signal (rank 0)
      pause-lock                 # survivor-parked signal (rank 0)
    rank1/
      ...
```

For full-job migration every rank dir gets a `lock`. For partial migration
only the target rank dirs get `lock`; survivor dirs get `pause-lock`. The
coordinator can tell scenarios apart by which file is present.

### 8.2 Storage backends

| Backend           | Pros                            | Cons                                  |
| ----------------- | ------------------------------- | ------------------------------------- |
| PVC RWX (NFS)     | Simplest, all ranks see all     | NFS throughput often the bottleneck   |
| PVC RWX (CephFS)  | Better throughput than NFS      | More cluster ops complexity           |
| S3 / object store | Cheap, scales                   | Higher latency, eventual consistency  |
| Per-node + xfer   | Best snapshot throughput        | Sidecar to copy across nodes; complex |

Recommendation for v1: **NFS PVC**, with the option to swap to a per-node
fast path later. Snapshot throughput is rarely the bottleneck; pause time
is dominated by NCCL rebuild.

### 8.3 Rendezvous

Worker startup always runs `dist.init_process_group(init_method=...)`. The
`init_method` is read from env on each startup, so the *only* thing the
coordinator must guarantee is that the env / rendezvous service points at
a fresh endpoint after migration:

- **Ray**: handled by Ray. The actor's `init_method` is rebuilt from
  Ray's actor registry by FluidCR glue code before the worker starts.
- **DDP/K8s**: `MASTER_ADDR` and `MASTER_PORT` point at a stable K8s
  Service in front of a c10d TCPStore. The Service endpoint is stable
  across migrations; only the TCPStore's internal state is reset.

---

## 9. Caveats and edge cases

The list below is a working catalogue of things that have bitten similar
projects and that we expect to bite us.

1. **NCCL watchdog timeout** (`TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC`, default
   600s). All coordinated operations must fit inside this. For partial
   migration, the survivor's `init_process_group` after rendezvous update
   counts against this budget.

2. **`destroy_process_group()` can hang** if NCCL is already in an error
   state. Fallback: `pg._abort()` with a 30 s timer, then continue.

3. **DataLoader workers**: if `num_workers > 0`, prefetch workers are
   still running in subprocesses during pause. They will accumulate
   batches in RAM. Either drain them (`dataloader._iterator._shutdown_workers()`)
   before parking, or document the RAM ceiling.

4. **AMP / `GradScaler`** state is local; survives pause for free.

5. **Stragglers entering the barrier**: if one survivor is mid-collective
   when SIGUSR2 arrives, it will only reach the barrier on the next
   collective. Set `NCCL_TIMEOUT` (or the modern `TORCH_NCCL_BLOCKING_WAIT`
   alternative) low enough that hung peers are detected before the
   coordinator times out.

6. **CUDA context lifetime during a long pause**: if pause exceeds ~30
   minutes, some drivers (especially with HAMi vGPU interceptors) may
   reset the context. Cap pause duration; if exceeded, escalate from
   partial to full migration (snapshot the survivors after all).

7. **Race: target dies before survivors enter barrier**. The survivor's
   barrier will hang. Mitigation: coordinator sends SIGUSR2 *first*, waits
   for all `pause-lock`s to appear (proves all survivors are parked),
   *then* sends SIGUSR1 to the target.

   Updated event ordering:
   ```
   1. SIGUSR2 -> survivors    (parallel)
   2. wait for all pause-locks
   3. SIGUSR1 -> target
   4. wait for target's checkpoint lock
   5. CRI-O snapshot target
   6. restore target on new node
   7. publish new rendezvous
   8. remove pause-locks (survivors proceed)
   ```

8. **Ray actor `max_restarts`**: Ray will try to restart any actor it
   considers dead. The target rank's exit(99) looks dead to Ray. Set
   `max_restarts=0` on the training actor; FluidCR owns lifecycle, not Ray.

9. **DistributedSampler seed**: the per-epoch shuffle is keyed off
   `sampler.epoch`. On resume, every rank must re-run `set_epoch()` with
   the saved epoch so each rank gets the same shuffled slice it would have
   gotten without migration. FluidCR's `_steps_per_epoch` tracking
   ([fluidcr/backends/pytorch.py:36](../fluidcr/backends/pytorch.py)) already
   handles step-in-epoch; epoch number is in `metadata.json`.

10. **InfiniBand / RDMA**: NCCL can pin RDMA buffers that survive a
    `ncclCommDestroy` only if the underlying HCA driver releases them
    cleanly. If RDMA paths cause issues in testing, force TCP fallback
    via `NCCL_IB_DISABLE=1` for the first iteration; revisit later.

11. **FSDP / DeepSpeed ZeRO-3** are out of scope for v1 specifically
    because partial migration of a sharded rank requires reshard logic.
    The model parameters for rank `K` are not self-contained — they are
    a slice of a logical full-parameter tensor distributed across ranks.

---

## 10. Open questions

1. Do we need a single rendezvous service per cluster, or one per job?
   Per-job is simpler operationally; per-cluster has lower steady-state
   resource cost.

2. Should `fluidcr-coordinator` be a K8s operator (CRD-driven) from day one,
   or start as a CLI script and graduate later? Recommendation: start as
   CLI, promote to operator after Phase 5.

3. Where does the migration policy live? "Rank `K` should migrate" is an
   input to the coordinator today, but eventually a scheduler/operator
   has to *decide* this from node-drain events, GPU health metrics, or
   external pressure signals. v1 keeps policy out of FluidCR and accepts it
   as a coordinator input.

4. What is the right behavior when a partial migration target fails to
   restore? The survivors are parked indefinitely. Options: (a) timeout
   + abort job, (b) timeout + escalate to full migration, (c) leave for
   the operator to decide. Recommendation: (a) with a generous timeout
   (e.g. 30 min) for v1.

---

## Appendix A — Code change inventory

A snapshot of the files expected to change, for planning purposes:

- `launcher.py` — checkpoint path scheme, register `(rank, world_size)`.
- `fluidcr/__init__.py` — NCCL drain in SIGUSR1 handler; new SIGUSR2 handler.
- `fluidcr/backends/pytorch.py` — pause-check in patched `optimizer.step()`;
  DDP unwrap/rewrap helper; epoch metadata I/O.
- `fluidcr/ctrl.py` — REST payload extensions; rank-aware worker registry.
- `fluidcr/coordinator.py` *(new)* — external fan-out, snapshot driver.
- `fluidcr/distributed.py` *(new)* — explicit `pause_point()` API,
  rendezvous helpers.
- `examples/dra/` — new manifests for `PyTorchJob` and `RayJob`,
  rendezvous Service, coordinator RBAC.
- `docs/distributed_training.md` — this document.

## Appendix B — Glossary

| Term       | Meaning                                                    |
| ---------- | ---------------------------------------------------------- |
| Rank       | Process index in the DDP group, 0..N-1.                    |
| World size | Total number of ranks `N`.                                 |
| Target     | A rank being migrated (snapshotted + restored).            |
| Survivor   | A rank that is *not* migrated but must pause to let NCCL be torn down and rebuilt. |
| PG         | Process group (`torch.distributed` ProcessGroup object).   |
| Rendezvous | The address service ranks use to find each other on init.  |
