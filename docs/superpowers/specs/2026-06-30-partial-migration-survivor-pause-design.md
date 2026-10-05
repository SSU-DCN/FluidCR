# Partial Migration (Survivor Pause) — MVP Design Spec

> **Status:** Approved design, not yet implemented.
> **Date:** 2026-06-30
> **Scope:** FluidCR distributed training, an MVP slice of Phase 6 of
> [docs/distributed_training.md](../../distributed_training.md).
> **Builds on:** Phase 1 (full-job coordinated checkpoint), already implemented.

---

## 1. Goal

Free **one rank's GPU** (the **target**) while the remaining ranks (the
**survivors**) keep their model and optimizer state resident in VRAM. After the
target's GPU has been released, the operator manually resumes: the target
respawns **in the same pod**, reloads its checkpoint, and rejoins; the survivors
rebuild the NCCL communicator and continue. Loss is continuous across the pause.

The survivors pay only the cost of tearing down and rebuilding NCCL (a few
hundred MB, seconds), not a full reload of weights/optimizer from disk.

## 2. What the target vs survivors do

| | Target (the freed rank) | Survivor (every other rank) |
|---|---|---|
| Process | save `.pt` → release GPU → `exit(99)` | stays alive |
| VRAM | **fully freed** (CUDA context destroyed) | model + optimizer **kept in VRAM** |
| NCCL | freed (process dies) | `destroy_process_group()` frees ~few-hundred-MB workspace, rebuilt on resume |
| On resume | launcher respawns it in the **same pod**, reloads `.pt` | re-init PG, rebuild DDP in place, continue |

The target path reuses the existing Phase 1 SIGUSR1 machinery
(`perform_checkpoint_and_exit` already does save → `_release_gpu_best_effort` →
`os._exit(99)`) and the existing launcher resume loop
([launcher.py:190-201](../../../launcher.py): `exit(99)` → wait for lock removal
→ respawn worker in the same pod). The **only genuinely new behavior** is the
survivor pause/rebuild path and the full-vs-partial distinction.

## 3. Decisions (locked)

| # | Decision | Choice |
|---|----------|--------|
| 1 | Integration path | Ray Strategy C / DDP-under-K8s (`examples/ray/with-fluidcr`) |
| 2 | Target movement | Same-pod respawn via the existing launcher loop (no pod recreation, no CRIU) |
| 3 | Rendezvous | Reuse the existing `master-svc` (rank 0 anchors it); no standalone TCPStore |
| 4 | Survivor DDP rebuild | Zero-code: re-run `DDP.__init__` on the same object in place |
| 5 | Coordination protocol | Single step-boundary rendezvous (Approach 1, §5) |
| 6 | Orchestration | Manual (`kubectl exec` + `fluidcr-ctrl`); no coordinator CLI |
| 7 | Target identity | Any rank, **including rank 0** (works because the pod is not recreated; see §7) |

## 4. Non-goals (MVP)

- Pod recreation / migration to a different node (target stays in its pod).
- CRIU process snapshot.
- Standalone TCPStore + rendezvous epoch (only needed for cross-node migration).
- Coordinator CLI (`fluidcr-coordinator`) — driven by hand for now.
- Elastic world-size; FSDP / ZeRO-3; non-PyTorch backends.
- Automatic migration policy.

## 5. Coordination protocol (Approach 1)

Reuses the proven Phase 1 mechanism: a flag set by a signal handler, consumed at
the `optimizer.step()` boundary via one collective. Extended to distinguish
**full** (everyone exits) from **partial** (one target exits, the rest pause),
using a small intent code so signal ordering is irrelevant.

```
Signals (handlers only SET A FLAG and return; they never touch NCCL/CUDA):
  SIGUSR1 -> intent = 1  (FULL: this rank is a full-checkpoint trigger)   [unchanged]
  SIGUSR2 -> intent = 2  (PARTIAL: this rank is the partial-migration target)  [new]

Every optimizer.step() boundary (distributed mode only):
  mode = all_reduce(MAX, intent_local)      # one tiny collective, every step
  if mode == 0:  continue training
  dist.barrier()                            # all ranks drain together
  if mode == 1 (FULL):     every rank -> perform_checkpoint_and_exit()  [Phase 1, unchanged]
  if mode == 2 (PARTIAL):
        if intent_local == 2:  TARGET   -> perform_checkpoint_and_exit()  (save+free+exit)
        else:                  SURVIVOR -> _survivor_pause_and_rebuild()   (keep VRAM)
```

Why this is safe and order-independent:
- The migration is triggered by the **target's** intent propagating via
  `all_reduce(MAX)`. A survivor is *inferred* (`mode==2 and intent_local!=2`),
  so it never needs its own signal and can never be mis-typed as a target.
- All N ranks reach **one shared `barrier()`** before anyone tears down NCCL.
  This is the lesson from Phase 1: never inject a barrier from an async signal
  handler. (This is why doc §9.7's "pause survivors first, then signal target"
  ordering is rejected — a survivor cannot drain without the target in the
  barrier.)
- After the barrier no rank issues another training collective, so each rank's
  `destroy_process_group()` is purely local and the target may exit while
  survivors park, in any order.

Backward compatibility: SIGUSR1 keeps its exact current meaning (full-job,
everyone exits), so the existing `fluidcr-ctrl checkpoint --all` flow is
unchanged.

## 6. Survivor pause/rebuild (the core new code)

`_survivor_pause_and_rebuild()` runs at the step boundary, after the shared
barrier:

1. `dist.destroy_process_group()` — frees only NCCL; model/optimizer stay in
   VRAM. On hang/NCCL-error, fall back to `pg._abort()` with a timeout.
2. Write `pause-lock` (parallel to the existing checkpoint `lock`).
3. Poll until `pause-lock` is removed (the unpark signal), with a timeout.
4. `dist.init_process_group(...)` — rebuild the PG at the same rendezvous.
5. Rebuild every tracked DDP wrapper **in place** (§6.1).
6. Clear the pause flag; return into the training loop.

The model + optimizer never leave VRAM across steps 1–6.

### 6.1 Zero-code DDP rebuild in place

The user's `train.py` holds `model = DDP(...)` in local scope, so the rebuilt
wrapper must keep the same object identity.

- Patch `torch.nn.parallel.DistributedDataParallel.__init__` (same pattern
  FluidCR already uses for `nn.Module.__init__` / `optim.Optimizer.__init__`) to
  record per instance: a weakref to the wrapper, the `module` arg, and the
  construction kwargs (`device_ids`, `output_device`, `broadcast_buffers`,
  `find_unused_parameters`, `gradient_as_bucket_view`, `static_graph`, …).
- On rebuild, after the new PG exists:
  ```python
  kwargs = recorded_kwargs.copy()
  kwargs.pop("process_group", None)        # force the new default PG
  type(wrapper).__init__(wrapper, wrapper.module, **kwargs)
  ```
  Re-running `__init__` on the existing object builds a fresh `Reducer` bound to
  the new PG while keeping `id(model)` stable — `model` in `train.py` keeps
  working.
- The optimizer needs no fixup: DDP does not copy parameters; `model.parameters()`
  returns the inner module's tensors — the same tensors the optimizer holds,
  which never leave VRAM.

MVP limitation: supports DDP built against the default process group. If the user
passed an explicit `process_group=`, the MVP substitutes the new default PG.
Custom wrappers use the optional `fluidcr.distributed.pause_point()` escape hatch.

## 7. Rendezvous (reuse master-svc, incl. rank 0)

The pod is never recreated, so every pod keeps its IP and `master-svc` stays
valid. No standalone TCPStore is needed.

- If the target is **not rank 0**: rank 0 stays alive and keeps hosting the c10d
  TCPStore the whole time; survivors and the respawned target re-init against it.
- If the target **is rank 0**: rank 0's TCPStore dies when it exits, but
  survivors do not need it while parked (they poll a file). On resume, rank 0
  respawns in the same pod and re-binds the store at the same `MASTER_ADDR:PORT`.
  Convergence rule: resume the target first, OR rely on the TCPStore client
  connect-retry — `init_process_group()` blocks until all N ranks join anyway.

A fresh `init_process_group()` recreates the store cleanly, so no rendezvous
epoch is required in the MVP.

## 8. Control surface (`fluidcr/ctrl.py`)

The per-pod ctrl already signals its local worker and is the right entry point.

- New `fluidcr-ctrl migrate` subcommand (and `POST /migrate`, or a `--partial`
  flag on `checkpoint`): sends `SIGUSR2` to the local GPU worker(s). Run it via
  `kubectl exec` into the **target** pod. Survivors need no signal.
- `SIGUSR1` / `checkpoint --all` unchanged (full-job).
- `resume` extended to also remove `pause-lock` (currently it only removes
  `lock`), so the same command unparks both a respawned target and a survivor.

## 9. Manual operator flow

```
# 1. Free target rank 2 (or any rank, incl. 0)
RANK2=$(kubectl get pod -n fluidcr-demo -l fluidcr-rank=2 -o jsonpath='{.items[0].metadata.name}')
kubectl exec -n fluidcr-demo "$RANK2" -- fluidcr-ctrl migrate
#  rank2: save .pt, free VRAM, exit(99); launcher waits at lock
#  others: barrier, destroy NCCL, KEEP VRAM, park at pause-lock

# (rank2's GPU is now free.)

# 2. Resume target first: respawn worker in the same pod, reload .pt
kubectl exec -n fluidcr-demo "$RANK2" -- fluidcr-ctrl resume --all   # removes lock

# 3. Unpark survivors: rebuild NCCL + DDP, rejoin
for r in 0 1 3; do
  POD=$(kubectl get pod -n fluidcr-demo -l fluidcr-rank=$r -o jsonpath='{.items[0].metadata.name}')
  kubectl exec -n fluidcr-demo "$POD" -- fluidcr-ctrl resume --all   # removes pause-lock
done
```

## 10. File change inventory

| File | Change |
|------|--------|
| `fluidcr/__init__.py` | `_sigusr2_handler` (set `_pause_requested`; no exit, no watchdog); `request_pause` / `pause_requested`; register + re-register SIGUSR2 after torch import |
| `fluidcr/backends/pytorch.py` | extend the step-boundary check to the intent-code `mode`; full vs partial vs survivor divergence; patch `DDP.__init__` to record args; call the survivor pause path |
| `fluidcr/distributed.py` (new) | `rebuild_tracked_ddp()`; optional `pause_point()` |
| `fluidcr/ctrl.py` | `migrate` subcommand + `POST /migrate` sending SIGUSR2 to local worker; `resume` also removes `pause-lock` |
| `launcher.py` | none expected (existing resume-respawn loop is reused) |

## 11. Edge cases (MVP)

- **`destroy_process_group()` hangs** (NCCL already errored) → `pg._abort()` with
  a timeout, then continue.
- **Survivor parked too long** (e.g. HAMi may reset the CUDA context) → cap the
  wait with a timeout; on expiry, abort with a clear error. No auto-escalation in
  the MVP.
- **DataLoader `num_workers > 0`**: prefetch workers keep running while parked,
  accumulating batches in RAM. MVP documents the ceiling; the demo uses
  `num_workers=0`.
- **rank 0 as target**: resume the target first (or rely on store connect-retry)
  so the rendezvous host is back before survivors re-init (§7).

## 12. Testing strategy

**Unit (gloo / CPU, extend `tests/test_coordinated_checkpoint.py`):**
- Intent-code `mode` logic: 0 / full / partial decisions across a mixed flag set.
- Role divergence: in `mode==2`, the intent-2 rank takes the target path and the
  others take the survivor path.
- DDP rebuild-in-place: object identity preserved across re-`__init__`; optimizer
  parameter tensors unchanged (same `id()`); a sentinel buffer survives.
- Survivor park/unpark: `pause-lock` written, then removal observed, then re-init
  proceeds.
- `resume` removes `pause-lock` as well as `lock`.

**Integration (real cluster, manual):**
- N ≥ 4 DDP job. `fluidcr-ctrl migrate` on rank 2 → rank 2's GPU frees, survivors
  hold VRAM. Resume → loss continuous.
- Repeat with target = rank 0 to exercise §7's rendezvous-host path.
- Assert survivors' VRAM is not reloaded from disk (a VRAM sentinel persists).
