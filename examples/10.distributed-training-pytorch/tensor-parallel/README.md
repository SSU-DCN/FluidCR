# FluidCR with PyTorch tensor parallel

[Tiếng Việt](README.vi.md)

FluidCR checkpoints and resumes plain PyTorch tensor-parallel training
([`torch.distributed.tensor.parallel`](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html))
without changes to the training script. This example runs a 4-rank job, one rank
per pod, and migrates part of it: ranks 2 and 3 are checkpointed, CRIU-dumped and
restored, while ranks 0 and 1 stay paused with their state in GPU memory. A full
round, where every rank is checkpointed, works the same way.

Requires fluidcr >= 0.3.24.

## What each rank saves

Each rank saves only what it holds. `parallelize_module` turns every parameter
of a parallelized `nn.Linear` into a DTensor: `ColwiseParallel` splits the
weight on dim 0, `RowwiseParallel` on dim 1. The AdamW state follows the
parameters. FluidCR calls `model.state_dict()` and `optimizer.state_dict()` on
the live objects and `torch.save`s them per rank, together with the LR
scheduler, RNG states and data position. This is the same path as FSDP2: no
collective runs during the save or the restore.

| | |
|---|---|
| Model | 101.8M parameters, every one a DTensor |
| Held by each rank | 25.5M parameters plus their AdamW state |
| Saved by each rank | its own slice (about 290 MB), not the gathered model |

On restore the new worker builds the model and optimizer again, and FluidCR
loads the slice back with `load_state_dict`. A slice therefore has to come back
as the **same rank in a world of the same size**. FluidCR records the rank and
world size in the payload and refuses sharded state on any other rank. Moving
to a different TP degree needs resharding through `torch.distributed.checkpoint`,
which this example does not do.

## Files

| File | Content |
|---|---|
| `training-script.yaml` | ConfigMap with `train.py`: an MLP with residual blocks on a 1-D TP mesh over 4 ranks. In each block `fc1` is `ColwiseParallel` and `fc2` `RowwiseParallel`; the input and output layers are split too. Fixed fake data, AdamW, OneCycleLR, grad clipping. No FluidCR code. |
| `training-pods.yaml` | 4 pods `fluidcr-tp-{0..3}`, one rank and one `fluidcr-launcher` each, `FLUIDCR_DISTRIBUTED=1`, a shared `FLUIDCR_CHECKPOINT_DIR` and one `FLUIDCR_CHECKPOINT_PATH` per rank |
| `resource-claim-template.yaml` | One whole V100 per pod (HAMi DRA) |
| `service.yaml` | Rendezvous address of rank 0, selected by label so a restored pod keeps the name |
| `checkpoint-restore.sh` | One partial (or full) migration round, with checks |

Image: `anhvt/deepspeed:0.19.9-torch2.10.0-cu128` (torch 2.10.0). The pods
install the FluidCR wheel from `/checkpoint/fluidcr-tp/dist/` on the shared PVC
`fluidcr-checkpoint-shared`.

Script settings, as pod env vars: `EPOCHS` (50), `BATCH` (32), `SAMPLES` (8192),
`HIDDEN` (2048), `LAYERS` (6), `STEP_DELAY` (0.05 s), `LOG_EVERY` (20). `DEVICE=cpu`
runs the same script on gloo, for a quick check without GPUs.

Tensor parallelism splits the model, not the data: every rank must see the same
batch. The script uses `DistributedSampler(num_replicas=1)`, so the shuffle is
the same on every rank and still changes per epoch.

The training loop issues no collective of its own outside the model, the
gradient clipping and the optimizer step; the logged loss is the same on every
rank. A survivor resumes right after `scheduler.step()`, while a restored rank
starts a fresh iteration, so an extra `all_reduce` in the loop would not line up
between the two.

## Running

```bash
# Stage the wheel on the PVC (from the repository root)
pip wheel --no-deps . -w /tmp/whl
cp /tmp/whl/fluidcr-*.whl <PVC>/fluidcr-tp/dist/

kubectl apply -f resource-claim-template.yaml -f service.yaml \
  -f training-script.yaml -f training-pods.yaml
kubectl wait --for=condition=Ready pod -l app=fluidcr-tp -n fluidcr-demo --timeout=10m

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
   - **targets (2, 3):** save their slice, marked as a partial-migration
     target, and exit; the launcher parks;
   - **survivors (0, 1):** destroy the NCCL process group and wait at their
     `pause-lock`, model and optimizer slices still in VRAM.
3. The script CRIU-dumps the target containers through the kubelet checkpoint
   API, deletes the target pods, and recreates them from the archives
   (`checkpoint-restore.crio.io/trainer` annotation).
4. `fluidcr-ctrl resume --all` clears every lock and pause-lock on the shared
   directory. Targets start a new worker, which rebuilds the model and loads its
   slice. Survivors rebuild the process group on the new generation's
   rendezvous keys.
5. Checks: every target resumes from the step it saved, every survivor rejoins
   in the same pod (same UID), and all ranks log the same next step.

With `TARGETS=all` every rank saves and exits, every container is dumped and
restored, and every rank rebuilds its model and loads its slice.

Expected output (abridged):

```
targets saved at steps: 222 222
survivors paused: ['.../rank0/pause-lock', '.../rank1/pause-lock']
fluidcr-tp-2 (target) saved 222, resumed 222
fluidcr-tp-3 (target) saved 222, resumed 222
fluidcr-tp-0 (survivor) rejoined=1 same_pod=yes
fluidcr-tp-1 (survivor) rejoined=1 same_pod=yes
rank 0..3 first step after the round: Epoch 0 | Step 240/256 | global 241
OK
```

## Why survivors need no rebind here

FSDP2 keeps the process-group object it resolved at `fully_shard` time, so a
survivor has to rebind it after the NCCL rebuild (`rebind_fsdp2_process_groups`).
Tensor parallel does not: a 1-D mesh over the whole world uses the default
process group, the DeviceMesh stores only its name, and DTensor resolves the
group by name on every collective. The rebuilt default group is registered under
the same name, so the survivors pick it up without any change.

## What FluidCR 0.3.24 changed for this

The save path, the restore path and the survivor rebuild worked already. The
restored targets of a partial migration did not start.

| Problem | Fix |
|---|---|
| A restored target hung right after `init_process_group`. `parallelize_module` defaults to `src_data_rank=0`, so `distribute_tensor` scatters every weight from rank 0 while it splits it. The target rebuilds its model while the survivors are already training, and that scatter is never matched. FSDP2 is not affected: `fully_shard` splits locally. | A target of a partial migration records that in its payload. When a worker is about to load such a payload, FluidCR calls `parallelize_module` with `src_data_rank=None`: each rank cuts its slice from its local copy, and the checkpoint replaces the values right after. A fresh start and a full restore keep torch's default. The payload read is kept for the restore, so it is deserialized once. |
| The wrong-rank refusal named FSDP2 only | It now says "DTensor shards (FSDP2/tensor parallel)" |

## Verified

On gpu-1 with 4x V100, one job went through two rounds: a partial migration
(ranks 2 and 3) at step 222, then a full round (all ranks) at step 546. The
logged loss and learning rate on every rank were compared with an
uninterrupted run of the same job, every 20 steps from global step 1 to 613:
**identical on all 4 ranks**.

## Limits

- Same rank, same world size on restore (see above).
- 1-D TP mesh over the whole world only. A 2-D mesh (data parallel x tensor
  parallel) uses sub-groups that do not survive the survivor's NCCL rebuild,
  as for HSDP with FSDP2. Not covered yet.
- `src_data_rank=None` only removes the scatter inside `parallelize_module`. A
  model built on the meta device and initialized after parallelization
  (torchtitan style) runs random ops on DTensors, whose RNG tracker
  broadcasts its seed from rank 0 the first time; a restored target of a
  partial migration would hang there too. Not covered.
- Buffers registered with `persistent=False` and tensors distributed outside
  the model are not in the checkpoint. On a restored target they keep the value
  the rank computed locally, so they must not depend on the rank.
- Each round leaves one CRIU archive per target in
  `/var/lib/kubelet/checkpoints/` on the node (about 320 MB each here).
