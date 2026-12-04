# FluidCR with PyTorch FSDP2

[Tiếng Việt](README.vi.md)

FluidCR checkpoints and resumes plain PyTorch FSDP2 training
([`torch.distributed.fsdp.fully_shard`](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html))
without changes to the training script. This example runs a 4-rank job, one rank
per pod, and migrates part of it: ranks 2 and 3 are checkpointed, CRIU-dumped and
restored, while ranks 0 and 1 stay paused with their state in GPU memory.

Requires fluidcr >= 0.3.23.

## What each rank saves

Each rank saves only what it holds. `fully_shard` turns every parameter into a
DTensor sharded on dim 0, and the AdamW state (`exp_avg`, `exp_avg_sq`) follows
the parameters. FluidCR calls `model.state_dict()` and `optimizer.state_dict()`
on the live objects and `torch.save`s them per rank, together with the LR
scheduler, RNG states and data position. No collective runs during the save or
the restore.

| | |
|---|---|
| Model | 101.8M parameters |
| Held by each rank | 25.4M parameters plus their AdamW state |
| Saved by each rank | its own shard, not the gathered model |

On restore the new worker builds the model and optimizer again, and FluidCR loads
the shard back with `load_state_dict`. A shard therefore has to come back as the
**same rank in a world of the same size**. FluidCR records the rank and world
size in the payload and refuses a sharded payload on any other rank, because
every rank's shard has the same shape and a mismatch would otherwise load
silently. Restoring onto a different world size needs resharding through
`torch.distributed.checkpoint`, which this example does not do.

## Files

| File | Content |
|---|---|
| `training-script.yaml` | ConfigMap with `train.py`: FSDP2 on an MLP with residual blocks (one `fully_shard` per block plus the root), fixed fake data, `DistributedSampler`, AdamW, OneCycleLR, grad clipping. No FluidCR code. |
| `training-pods.yaml` | 4 pods `fluidcr-fsdp2-{0..3}`, one rank and one `fluidcr-launcher` each, `FLUIDCR_DISTRIBUTED=1`, a shared `FLUIDCR_CHECKPOINT_DIR` and one `FLUIDCR_CHECKPOINT_PATH` per rank |
| `resource-claim-template.yaml` | One whole V100 per pod (HAMi DRA) |
| `service.yaml` | Rendezvous address of rank 0, selected by label so a restored pod keeps the name |
| `checkpoint-restore.sh` | One partial (or full) migration round, with checks |

Image: `anhvt/deepspeed:0.19.9-torch2.10.0-cu128` (torch 2.10.0). The pods
install the FluidCR wheel from `/checkpoint/fluidcr-fsdp2/dist/` on the shared
PVC `fluidcr-checkpoint-shared`.

Script settings, as pod env vars: `EPOCHS` (50), `BATCH` (32), `SAMPLES` (8192),
`HIDDEN` (2048), `LAYERS` (6), `STEP_DELAY` (0.05 s), `LOG_EVERY` (20).

The training loop issues no collective of its own outside the model and the
optimizer step; the logged loss is the local one. A survivor resumes right after
`scheduler.step()`, while a restored rank starts a fresh iteration, so an extra
`all_reduce` in the loop would not line up between the two.

## Running

```bash
# Stage the wheel on the PVC (from the repository root)
pip wheel --no-deps . -w /tmp/whl
cp /tmp/whl/fluidcr-*.whl <PVC>/fluidcr-fsdp2/dist/

kubectl apply -f resource-claim-template.yaml -f service.yaml \
  -f training-script.yaml -f training-pods.yaml
kubectl wait --for=condition=Ready pod -l app=fluidcr-fsdp2 -n fluidcr-demo --timeout=10m

./checkpoint-restore.sh                 # ranks 2,3 migrate, ranks 0,1 paused
TARGETS=all ./checkpoint-restore.sh     # every rank is checkpointed
DEST=<node>:<claim template> ./checkpoint-restore.sh   # restore the targets on another node
```

The pods are pinned to one node with a hostname `nodeSelector` (never
`nodeName`, which skips DRA allocation). Each pod requests 1 CPU and 8 GiB.

## One round, step by step

1. `fluidcr-ctrl checkpoint --rank 2,3`, sent to rank 0 (a survivor stays
   reachable). It advances the shared migration generation, writes the target
   manifest, and signals the worker.
2. At the next optimizer step boundary (after the LR scheduler has stepped) all
   ranks agree on the request through one `all_reduce`, then read the manifest:
   - **targets (2, 3):** save their shard and exit; the launcher parks;
   - **survivors (0, 1):** destroy the NCCL process group and wait at their
     `pause-lock`, model and optimizer shards still in VRAM.
3. The script CRIU-dumps the target containers through the kubelet checkpoint
   API, deletes the target pods, and recreates them from the archives
   (`checkpoint-restore.crio.io/trainer` annotation).
4. `fluidcr-ctrl resume --all` clears every lock and pause-lock on the shared
   directory. Targets start a new worker, which rebuilds the model and loads its
   shard. Survivors rebuild the process group on the new generation's
   rendezvous keys and rebind their FSDP2 meshes to it.
5. Checks: every target resumes from the step it saved, every survivor rejoins
   in the same pod (same UID) with its FSDP2 meshes rebound, and all ranks log
   the same next step.

Expected output (abridged):

```
targets saved at steps: 94 94
survivors paused: ['.../rank0/pause-lock', '.../rank1/pause-lock']
fluidcr-fsdp2-2 (target) saved 94, resumed 94
fluidcr-fsdp2-3 (target) saved 94, resumed 94
fluidcr-fsdp2-0 (survivor) rejoined=1 same_pod=yes Rebound 7 FSDP2 mesh
fluidcr-fsdp2-1 (survivor) rejoined=1 same_pod=yes Rebound 7 FSDP2 mesh
rank 0..3 first step after the round: Epoch 1 | Step 40/64 | global 105
OK
```

## Verified

On gpu-1 with 4x V100, ranks 2 and 3 migrated at step 94. The run was compared
with an uninterrupted run of the same job, using per-step fingerprints on every
rank (batch checksum, loss, parameter shard checksum, optimizer state checksum,
optimizer step) from global step 60 to 120: **253 of 253 identical**.

## What FluidCR 0.3.23 changed for this

The save path worked already; the partial migration did not.

| Problem | Fix |
|---|---|
| A survivor crashed after the NCCL rebuild: FSDP2 caches the process group at `fully_shard` time ("Process group ... is not initialized in the world group map") | `rebind_fsdp2_process_groups()` in `fluidcr/distributed.py` resolves each FSDP2 mesh's group again after the rebuild. Supports meshes over the default process group. |
| A survivor skipped the once-per-process resume consensus, so restored ranks issued two all-reduces it did not | The survivor re-arms the check when it rebuilds |
| The coordinated checkpoint ran before `scheduler.step()`: restored ranks resumed one LR step behind the survivors | The rendezvous waits for the scheduler to step |
| The first update after a restore used step-0 momentum (OneCycleLR also schedules `betas[0]`) | The saved param-group hyperparameters are reapplied after the scheduler is rebuilt |
| A shard could be loaded on the wrong rank without an error | Sharded payloads carry rank and world size and are refused elsewhere |

## Limits

- Same rank, same world size on restore (see above).
- Survivor rebind covers a 1-D FSDP mesh over the whole world (the
  `fully_shard` default). HSDP or meshes with sub-groups are not covered and
  fail with an explicit error.
- Each round leaves one CRIU archive per target in
  `/var/lib/kubelet/checkpoints/` on the node (about 320 MB each here).
