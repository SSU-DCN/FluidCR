# FluidCR with PyTorch pipeline parallel

[Tiếng Việt](README.vi.md)

FluidCR checkpoints and resumes plain PyTorch pipeline-parallel training
([`torch.distributed.pipelining`](https://docs.pytorch.org/docs/main/distributed/pipelining.html))
without changes to the training script. This example runs a 4-stage job, one
stage per rank and one rank per pod, and migrates part of it: ranks 2 and 3 are
checkpointed, CRIU-dumped and restored, while ranks 0 and 1 stay paused with
their state in GPU memory. A full round, where every rank is checkpointed, and
a restore of one rank on another node with another GPU model work the same way.

Requires fluidcr >= 0.3.25.

## What each rank saves

Each rank saves only its own stage. The model is cut by hand into 4 stages, each
rank builds its stage as a plain `nn.Module` and creates its own AdamW over it.
FluidCR calls `model.state_dict()` and `optimizer.state_dict()` on the live
objects and `torch.save`s them per rank, together with the LR scheduler, RNG
states and data position. No collective runs during the save or the restore.

| | |
|---|---|
| Model | 135.4M parameters: input layer, 8 residual blocks, output layer |
| Held by each rank | 2 blocks (33.6M parameters), plus the input layer on rank 0 and the output layer on rank 3 |
| Saved by each rank | its own stage and its AdamW state (about 384 MB) |

A stage therefore has to come back as the **same rank in a world of the same
size**. FluidCR records the rank and world size in the payload. Changing the
number of stages needs a re-split of the model, which this example does not do.

## Files

| File | Content |
|---|---|
| `training-script.yaml` | ConfigMap with `train.py`: an MLP with residual blocks split into `WORLD_SIZE` stages through a manual `PipelineStage` (shapes inferred at runtime), `Schedule1F1B` or `ScheduleGPipe` with 4 microbatches, fixed fake data, AdamW, OneCycleLR. No FluidCR code. |
| `training-pods.yaml` | 4 pods `fluidcr-pp-{0..3}`, one rank and one `fluidcr-launcher` each, `FLUIDCR_DISTRIBUTED=1`, a shared `FLUIDCR_CHECKPOINT_DIR` and one `FLUIDCR_CHECKPOINT_PATH` per rank |
| `resource-claim-template.yaml` | One whole V100 per pod (HAMi DRA), and `fluidcr-pp-gpu-5090` for a restore on gpu-3 |
| `service.yaml` | Rendezvous address of rank 0, selected by label so a restored pod keeps the name |
| `checkpoint-restore.sh` | One partial (or full) migration round, with checks |

Image: `anhvt/deepspeed:0.19.9-torch2.10.0-cu128` (torch 2.10.0). The pods
install the FluidCR wheel from `/checkpoint/fluidcr-pp/dist/` on the shared PVC
`fluidcr-checkpoint-shared`.

Script settings, as pod env vars: `SCHEDULE` (`1f1b` or `gpipe`), `EPOCHS` (50),
`BATCH` (32), `MICROBATCHES` (4, at least the number of stages), `SAMPLES`
(8192), `HIDDEN` (2048), `LAYERS` (8, a multiple of the number of stages),
`STEP_DELAY` (0.05 s), `LOG_EVERY` (20). `DEVICE=cpu` runs the same script on
gloo, for a quick check without GPUs.

Every rank walks the same batches: rank 0 feeds the inputs to the schedule, the
last rank the labels, the middle ranks only keep pace, so the data position is
the same on every rank. Only the last rank computes the loss and logs it.

The training loop issues no collective of its own outside the schedule. A
survivor resumes right after `scheduler.step()`, while a restored rank starts a
fresh iteration, so an extra collective after the optimizer step would not line
up between the two. One before `optimizer.step()` (a global gradient-norm clip,
for instance) would.

## Running

```bash
# Stage the wheel on the PVC (from the repository root)
pip wheel --no-deps . -w /tmp/whl
cp /tmp/whl/fluidcr-*.whl <PVC>/fluidcr-pp/dist/

kubectl apply -f resource-claim-template.yaml -f service.yaml \
  -f training-script.yaml -f training-pods.yaml
kubectl wait --for=condition=Ready pod -l app=fluidcr-pp -n fluidcr-demo --timeout=10m

./checkpoint-restore.sh                 # ranks 2,3 migrate, ranks 0,1 paused
TARGETS=all ./checkpoint-restore.sh     # every rank is checkpointed

# Rank 1 restored on gpu-3 (RTX 5090), the other ranks paused on gpu-1.
# The archive is copied over ssh.
export SSHPASS=...  SSH="sshpass -e ssh" SSH_gpu_3=ubuntu@<gpu-3 address>
TARGETS=1 DEST=gpu-3:fluidcr-pp-gpu-5090 ./checkpoint-restore.sh
```

The pods are pinned to one node with a hostname `nodeSelector` (never
`nodeName`, which skips DRA allocation). Each pod requests 1 CPU and 8 GiB.

## One round, step by step

1. `fluidcr-ctrl checkpoint --rank 2,3`, sent to rank 0 (a survivor stays
   reachable). It advances the shared migration generation, writes the target
   manifest, and signals the worker.
2. At the next optimizer step boundary all ranks agree on the request through
   one `all_reduce`, then read the manifest:
   - **targets (2, 3):** save their stage, and exit; the launcher parks;
   - **survivors (0, 1):** destroy the NCCL process group and wait at their
     `pause-lock`, stage and optimizer state still in VRAM.
3. The script CRIU-dumps the target containers through the kubelet checkpoint
   API, deletes the target pods, and recreates them from the archives
   (`checkpoint-restore.crio.io/trainer` annotation).
4. `fluidcr-ctrl resume --all` clears every lock and pause-lock on the shared
   directory. Targets start a new worker, which builds its stage, a new
   schedule, and loads its checkpoint. Survivors rebuild the process group on
   the new generation's rendezvous keys and reset their pipeline schedule (see
   below).
5. Checks: every target resumes from the step it saved, every survivor rejoins
   in the same pod (same UID), and all ranks log the same next step.

Expected output (abridged):

```
targets saved at steps: 231 231
survivors paused: ['.../rank0/pause-lock', '.../rank1/pause-lock']
fluidcr-pp-2 (target) saved 231, resumed 231
fluidcr-pp-3 (target) saved 231, resumed 231
fluidcr-pp-0 (survivor) rejoined=1 same_pod=yes
fluidcr-pp-1 (survivor) rejoined=1 same_pod=yes
rank 0..3 first step after the round: Epoch 0 | Step 240/256 | global 241
OK
```

## What FluidCR 0.3.25 changed for this

With 0.3.24 the save, the restore and the checkpoint load worked, and a full
round worked. After a partial migration all four ranks hung on the first step.

On its first `step()` a pipelining schedule initializes itself with its
neighbours: a warm-up send/recv with the previous and next stage
(`_get_init_p2p_neighbors_ops`), then, for a stage built without `input_args`,
the activation shapes (`_shape_inference`, `send_object_list` /
`recv_object_list`). A restored target builds a new schedule and runs that
exchange. A survivor's schedule did it at the start of the job, so it went
straight to sending activations. Each side waited for the other: `py-spy` showed
the target in `_initialize_stage` and the survivor in `_step_microbatches`, both
inside `batch_isend_irecv`.

| Change | Where |
|---|---|
| Every schedule is tracked (`_PipelineSchedule.__init__`), and a `PipelineStage` records whether it infers its shapes at runtime | `fluidcr/backends/pytorch.py` |
| `reset_pipeline_schedules()`, called when a survivor rebuilds its process group: clears the schedule's init flags and the shapes the stage inferred at runtime, so the survivor runs the same first-step exchange as the restored target. Parameters and optimizer state are not touched. | `fluidcr/distributed.py` |
| A 4-rank gloo test with real `torch.distributed.pipelining`: it hangs without the reset and gives the same losses as an uninterrupted run with it | `tests/test_pipeline_parallel_restore.py` |

The stage holds no process-group object of its own when it is built with
`group=None`: every send looks up the default group, so the rebuilt group is
used without a rebind.

## Verified

On gpu-1 with 4x V100, one job per schedule went through two rounds: a partial
migration (ranks 2 and 3), then a full round. The logged loss and learning rate
on every rank were compared with an uninterrupted run of the same job, every 20
steps from global step 1 to 989.

| Schedule | Partial round | Full round | Loss and LR, 4 ranks |
|---|---|---|---|
| 1F1B | step 231 | step 657 | identical |
| GPipe | step 243 | step 661 | identical |

Across nodes, with 1F1B: rank 1, a middle stage whose neighbours are both
survivors, was migrated at step 230 from a V100 on gpu-1 to the RTX 5090 on
gpu-3, while ranks 0, 2 and 3 stayed paused on gpu-1. It resumed from step 230,
the survivors rejoined, and NCCL ran between the two nodes. The learning rate
stayed identical to the uninterrupted run up to step 1009. The loss stayed
identical up to step 357, then differed at the level of float rounding (about
1e-6, another GPU architecture). The job has a loss spike near step 553 in the
uninterrupted run too (no gradient clipping, max LR 1e-3), and the spike
amplified that difference: afterwards the two runs differ per batch by up to
2x, at a similar level (mean loss over steps 750-1000: 0.91 against 0.80).

## Limits

- Same rank, same world size on restore (see above).
- Verified with one stage per rank (`Schedule1F1B`, `ScheduleGPipe`). The reset
  also covers the multi-stage schedules (`ScheduleInterleaved1F1B` and the
  others with `_stages`), which were not run.
- A stage built with a process group of its own (`group=dist.new_group(...)`)
  keeps that object, which does not survive the survivor's NCCL rebuild. Only
  `group=None` (the default group) is covered, as for FSDP2 and tensor parallel.
- On torch 2.10, runtime shape inference runs the stage once on zeros under
  `no_grad`. The reset makes a survivor run it again, as a fresh stage does. A
  module that changes state in such a forward (BatchNorm running statistics)
  will see that state change on the survivors too.
- Verified on the cluster with torch 2.10. Torch 2.12 rewrote the metadata
  inference; the gloo test passes there, the cluster run was not repeated.
- Restoring from gpu-3 back to gpu-1 was not tried in this example.
- Each round leaves one CRIU archive per target in
  `/var/lib/kubelet/checkpoints/` on the node (about 400 MB each here).
