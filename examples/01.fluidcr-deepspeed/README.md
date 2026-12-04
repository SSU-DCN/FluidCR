# FluidCR with DeepSpeed

[Tiếng Việt](README.vi.md)

FluidCR checkpoints and resumes DeepSpeed training without changes to the
training script. A plain DeepSpeed script, started as

```bash
fluidcr-launcher python train.py                      # one rank
fluidcr-launcher deepspeed --num_gpus 2 train.py      # several ranks in one pod
```

or as one `fluidcr-launcher python train.py` per pod (one rank per pod), saves
the DeepSpeed engine on request at the next optimizer step, parks for a CRIU
container checkpoint, and continues after restore from the same global step,
epoch and batch, with the optimizer, LR scheduler, loss scaler and RNG states.

Supported (requires fluidcr >= 0.3.12): ZeRO stages 0, 1, 2 and 3, fp16 and bf16,
ZeRO-Offload of the optimizer to the CPU, gradient accumulation, engines built
with `deepspeed.initialize`, the `deepspeed` and `torchrun` launchers as the
launcher's Worker, and jobs spread over several pods.

## Examples

| Directory | Job | Launch |
|---|---|---|
| `single-training/` | 1 V100 (gpu-1), ZeRO-2 fp16 | `fluidcr-launcher python train.py` |
| `distributed-training/` | 2 V100 in one pod, ZeRO-2, NCCL | `fluidcr-launcher deepspeed --num_gpus 2 train.py` |
| `multi-pod-training/` | 2 pods x 1 V100, ZeRO-2, NCCL over the pod network | `fluidcr-launcher python train.py` per pod, `RANK`/`WORLD_SIZE`/`MASTER_ADDR` in the pod spec |
| `Dockerfile` | Image `anhvt/deepspeed:0.19.9-torch2.10.0-cu128` | DeepSpeed 0.19.9 on `kernel-pytorch-gpu:3.2.3-cu128` (torch 2.10.0, sm_70 + sm_120) |
| `checkpoint-restore.sh` | One park, CRIU dump, restore, resume round with step and epoch checks | see [Running](#running) |

All examples run the same script (in each `training-script.yaml`): an MLP on
fixed fake data, a `DistributedSampler`, the DeepSpeed `Adam` optimizer
(FusedAdam, prebuilt in the image), `WarmupDecayLR` and 2 gradient accumulation
steps. It holds no FluidCR code. Script settings, as pod env vars:

| Variable | Default | Meaning |
|---|---|---|
| `ZERO_STAGE` | `2` | ZeRO stage 0 to 3 |
| `PRECISION` | `fp16` | `fp16` or `bf16` (bf16 needs Ampere or newer for speed) |
| `OFFLOAD` | `none` | `cpu`: ZeRO-Offload of the optimizer (DeepSpeedCPUAdam, compiled on first use) |
| `EPOCHS`, `MICRO_BATCH`, `GRAD_ACCUM`, `HIDDEN`, `SAMPLES`, `STEP_DELAY`, `LOG_EVERY` | | Size and pace of the run |

## Requirements

- The patched CRIU and CRI-O of the main [README](../../README.md), the HAMi DRA
  driver and the `fluidcr-demo` namespace with the RWX claim
  `fluidcr-checkpoint-shared`.
- The fluidcr wheel staged on the claim at `/checkpoint/fluidcr-deepspeed/dist/`
  (the pods install it at start). The image runs as uid 1000; the directories
  under `/checkpoint/fluidcr-deepspeed/` must be writable by it.
- Every rank of a job must see the same DeepSpeed checkpoint directory
  (`FLUIDCR_DEEPSPEED_DIR`, see below). Ranks under one launcher share it by
  default; pods of one job need it on the shared claim.
- `NCCL_CUMEM_HOST_ENABLE=0` in every pod, also with one rank: DeepSpeed always
  builds an NCCL process group, and HAMi-core's `cuMemCreate` hook crashes on
  NCCL's host-memory buffers.
- An emptyDir at `/dev/shm` sized for NCCL (the 64 MiB default is too small).
- For a restore on gpu-3 of an archive taken on gpu-1, the AVX2 cap
  (`GLIBC_TUNABLES`, `ATEN_CPU_CAPABILITY`, `MKL_ENABLE_INSTRUCTIONS`,
  `OPENBLAS_CORETYPE`, `NPY_DISABLE_CPU_FEATURES`) set when the pod is created,
  as in the manifests.
- A new pod clears its checkpoint directory before training (`FRESH_START=1`,
  the default); a CRIU-restored container does not run the pod command again.
  Set `FRESH_START=0` to resume a new pod from the files of an earlier one.

## Running

```bash
cd examples/fluidcr-deepspeed
kubectl apply -f single-training/                     # claim templates, script, pod

# Park only: the ranks save at the next engine step, the launcher waits at its lock
kubectl exec -n fluidcr-demo fluidcr-ds-single -- fluidcr-ctrl checkpoint --rank all --wait
kubectl exec -n fluidcr-demo fluidcr-ds-single -- fluidcr-ctrl status   # deepspeed_rank_steps
kubectl exec -n fluidcr-demo fluidcr-ds-single -- fluidcr-ctrl resume --all

# Full round with a CRIU dump, restored on the same node
./checkpoint-restore.sh single-training/training-pod.yaml
./checkpoint-restore.sh distributed-training/training-pod.yaml
./checkpoint-restore.sh multi-pod-training/rank0-pod.yaml multi-pod-training/rank1-pod.yaml

# Restored on gpu-3 instead (archive copied over ssh, see the script header);
# with password logins, export SSHPASS and use sshpass
SSH="sshpass -e ssh" SSH_gpu_3=ubuntu@<gpu-3 address> \
  DEST=gpu-3:fluidcr-ds-single-gpu-5090 ./checkpoint-restore.sh single-training/training-pod.yaml
```

Reading an archive on a node without passwordless sudo needs
`SUDO="echo <password> | sudo -S -p ''"`. A job whose pods hold different GPU
types (for example rank 0 on a V100, rank 1 on the RTX 5090) is restored with
each pod's own claim template.

For `multi-pod-training/`, apply `resource-claim-template.yaml`,
`training-script.yaml`, `service.yaml` and both pod files. The request goes to
one pod; every pod parks, and the script waits for all of them.

FluidCR settings:

| Variable | Default | Meaning |
|---|---|---|
| `FLUIDCR_DEEPSPEED_DIR` | `deepspeed/` next to `FLUIDCR_CHECKPOINT_PATH` | Engine checkpoints; shared by all ranks of the job |
| `FLUIDCR_DEEPSPEED_POLL_STEPS` | `1` | Optimizer steps between two checks of the request (each check with more than one rank is a 4-byte all-reduce); same value on every rank |
| `FLUIDCR_DEEPSPEED_SAVE_TIMEOUT` | `900` | Watchdog of one save, in seconds; on expiry the rank exits 99 and the previous complete checkpoint stays the one loaded |
| `FLUIDCR_AGENT_CHECKPOINT_TIMEOUT` | `1800` | How long a launcher process (`deepspeed`, `torchrun`) waits for its ranks to save and exit |
| `FLUIDCR_AGENT_STARTUP_WAIT` | `30` | How long it waits for a rank to load FluidCR when a request arrives during start-up |

## Architecture

### What FluidCR changes compared with DeepSpeed's own checkpointing

DeepSpeed is not modified. FluidCR wraps three entry points at import time
(`deepspeed.initialize`, `DeepSpeedEngine.__init__`, `DeepSpeedEngine.step`) and
calls DeepSpeed's own `save_checkpoint` and `load_checkpoint`, so the files on
disk are ordinary DeepSpeed checkpoints (`zero_to_fp32.py` works on them).
What FluidCR adds is when the save happens, who triggers it, what else is saved
with it, and how the job comes back. Teal marks FluidCR.

```mermaid
flowchart TB
    subgraph FCR["DeepSpeed with FluidCR"]
        direction LR
        FC["fluidcr-ctrl"]:::fcr -- "SIGUSR1" --> FW["Worker: python train.py<br/>or deepspeed / torchrun"]
        FL["fluidcr-launcher"]:::fcr -- "spawn, respawn" --> FW
        FW -- "forward to every rank" --> FR["Ranks: DeepSpeedEngine"]
        FR -- "agree at the next engine.step(),<br/>engine.save_checkpoint + RNG + data position,<br/>no user code" --> FS[("shared PVC<br/>fluidcr-latest -> fluidcr-step&lt;N&gt;")]:::fcr
        FS -. "after park and CRIU restore:<br/>loaded inside deepspeed.initialize,<br/>epoch loop and DataLoader resume" .-> FR
    end
    subgraph DS["DeepSpeed as shipped"]
        direction LR
        RD["deepspeed train.py"] --> RR["Ranks: DeepSpeedEngine"]
        RR -- "engine.save_checkpoint(dir)<br/>every N steps, written by the user" --> RS[("save_dir<br/>latest -> global_step&lt;N&gt;")]
        RS -. "after a failure: user code calls load_checkpoint,<br/>skips data itself, steps since the last save are lost" .-> RR
    end
    classDef fcr fill:#d8efec,stroke:#00756d,stroke-width:2px,color:#10302d
    linkStyle 0,1,2,3,4 stroke:#00756d,stroke-width:2px
```

Where FluidCR attaches:

| DeepSpeed part | As shipped | With FluidCR | How FluidCR attaches |
|---|---|---|---|
| `deepspeed.initialize` | Builds the engine | Also adopts the engine and, if `fluidcr-latest` exists, calls `engine.load_checkpoint` before returning; sets the epoch loop, DataLoader skip and RNG states | Wrapper installed when `deepspeed` is imported |
| `DeepSpeedEngine.__init__` | Builds the basic optimizer and its ZeRO / fp16 / bf16 wrapper | Optimizers built during it are left to the engine: FluidCR's generic optimizer tracking, step counter and auto-load skip them | Wrapper sets a per-thread "building an engine" flag |
| `DeepSpeedEngine.step` | Steps the optimizer at the gradient accumulation boundary (skipped on fp16 overflow) | When `global_steps` advanced: check for a request; with more than one rank, all-reduce it so every rank agrees on this step; then save and exit 99 | Wrapper |
| `engine.save_checkpoint` | Called by user code | Called by FluidCR with tag `fluidcr-step<N>` and `save_latest=False`; FluidCR adds `fluidcr-rank<r>.pt` and, after every rank finished, `fluidcr-latest` | Public API |
| `deepspeed` runner, `deepspeed.launcher.launch`, `torchrun` | Kill every rank as soon as one exits non-zero | On SIGUSR1 forward it to the ranks and wait for all of them, then exit 99 | `fluidcr.agent`, from the SIGUSR1 handler every FluidCR process has |
| Process group, NCCL | Unchanged | One extra 4-byte all-reduce per optimizer step when world size > 1 | Default process group |
| Checkpoint files, `zero_to_fp32.py`, universal checkpoints | Unchanged | Unchanged | None |

### Components

The `distributed-training` pod. In `single-training` the Worker is the rank
itself; in `multi-pod-training` every pod is a `single-training` pod and the
ranks meet over the pod network.

```mermaid
flowchart LR
    subgraph POD["Training pod"]
        CTRL["fluidcr-ctrl :8298<br/>checkpoint / resume / status"]:::fcr
        L["fluidcr-launcher (PID 1)<br/>lock, park, respawn"]:::fcr
        R["deepspeed runner (Worker)<br/>agent: forward + wait"]:::hooked
        LA["deepspeed.launcher.launch<br/>agent: forward + wait"]:::hooked
        subgraph RANKS["Ranks (one per GPU)"]
            R0["rank 0<br/>DeepSpeedEngine<br/>+ initialize / step hooks"]:::hooked
            R1["rank 1<br/>DeepSpeedEngine<br/>+ initialize / step hooks"]:::hooked
        end
    end
    PVC[("Shared PVC<br/>job/lock<br/>job/deepspeed/fluidcr-latest<br/>job/deepspeed/fluidcr-step&lt;N&gt;/")]:::fcr

    L -- "spawn, respawn on resume" --> R
    R -- "spawn" --> LA
    LA -- "spawn" --> R0
    LA -- "spawn" --> R1
    CTRL -- "SIGUSR1" --> R
    R -- "SIGUSR1" --> LA
    LA -- "SIGUSR1" --> R0
    LA -- "SIGUSR1" --> R1
    R0 <-- "NCCL: gradients, ZeRO,<br/>checkpoint agreement" --> R1
    R0 -- "save / load" --> PVC
    R1 -- "save / load" --> PVC
    L -- "lock" --> PVC
    CTRL -- "status, resume" --> PVC

    classDef fcr fill:#d8efec,stroke:#00756d,stroke-width:2px,color:#10302d
    classDef hooked fill:#fff4d6,stroke:#a06a00,stroke-width:1px,color:#3a2a00
```

Roles are decided in the SIGUSR1 handler of each process:

- A process with an adopted engine is a **rank**: it only records the request.
- A process that tracks no model, optimizer or engine but started other
  processes is an **agent** (the `deepspeed` runner, `deepspeed.launcher.launch`,
  torchrun): it signals the nearest descendants that handle SIGUSR1 (read from
  `SigCgt` in `/proc/<pid>/status`), looking through shells, never at forks of
  itself (DataLoader workers) or multiprocessing helpers, then waits in the
  handler. Its own monitor loop does not run meanwhile, so it cannot kill a
  rank that is still saving.
- Anything else follows the generic FluidCR path.

### Checkpoint and resume

```mermaid
sequenceDiagram
    autonumber
    participant C as fluidcr-ctrl
    participant L as fluidcr-launcher
    participant A as deepspeed / launch (agents)
    participant R0 as rank 0
    participant R1 as rank 1
    participant P as shared PVC

    C->>A: SIGUSR1 (to the Worker)
    A->>R0: SIGUSR1
    A->>R1: SIGUSR1
    Note over A: waits in the handler for every rank to exit
    Note over R0,R1: handler only sets the request flag
    R0->>R0: engine.step() advances global_steps
    R1->>R1: engine.step() advances global_steps
    R0->>R1: all-reduce(MAX) of the flag, same step on every rank
    R0->>P: fluidcr-stepN/fluidcr-rank0.pt (RNG, micro_steps, epoch, step in epoch)
    R1->>P: fluidcr-stepN/fluidcr-rank1.pt
    R0->>P: engine.save_checkpoint: model states + ZeRO partition 0
    R1->>P: engine.save_checkpoint: ZeRO partition 1
    R0->>P: rank0/latest.pt.meta.json, then fluidcr-latest = fluidcr-stepN
    R0->>R1: barrier (nothing is written after it)
    R0-->>A: exit 99
    R1-->>A: exit 99
    A-->>L: exit 99 (only when every rank exited 99)
    L->>P: lock, park
    Note over C,L: fluidcr-ctrl checkpoint --wait returns, CRIU dumps the container,<br/>the pod is recreated from the archive (same or another node)
    C->>P: resume: remove the lock
    L->>A: respawn deepspeed train.py
    A->>R0: start
    A->>R1: start
    R0->>P: deepspeed.initialize: load fluidcr-latest, own fluidcr-rank0.pt
    R1->>P: deepspeed.initialize: load fluidcr-latest, own fluidcr-rank1.pt
    Note over R0,R1: range() of the epoch loop starts at the saved epoch,<br/>the DataLoader skips the batches already done in it
```

The pointer file is what makes a save atomic: rank 0 writes `fluidcr-latest`
only after every rank's DeepSpeed and FluidCR files exist, and the load reads
the tag from it. A save that is cut short (watchdog, a rank killed) leaves the
previous tag the one that is loaded; older tags are deleted after the pointer
moves.

On-disk layout of one job:

```
<FLUIDCR_CHECKPOINT_DIR>/            generation, manifest (fluidcr-ctrl)
  job/lock                           launcher lock, next to FLUIDCR_CHECKPOINT_PATH
  job/deepspeed/                     FLUIDCR_DEEPSPEED_DIR
    fluidcr-latest                   tag of the last complete checkpoint
    fluidcr-step<N>/
      mp_rank_00_model_states.pt     DeepSpeed (module, scheduler, counters)
      zero_pp_rank_<r>_mp_rank_00_optim_states.pt   DeepSpeed, one per rank
      fluidcr-rank<r>.pt             FluidCR: RNG, micro_steps, epoch position
    rank<r>/latest.pt.meta.json      saved step, read by fluidcr-ctrl status
    zero_to_fp32.py                  DeepSpeed
```

What is resumed, and from where:

| State | Saved by | Restored by |
|---|---|---|
| Module weights, fp32 master weights, optimizer state (per ZeRO partition), loss scaler, LR scheduler, `global_steps`, `skipped_steps`, `global_samples` | `engine.save_checkpoint` | `engine.load_checkpoint` |
| `micro_steps` (batches consumed by this rank) | `fluidcr-rank<r>.pt` | FluidCR, after the load |
| Epoch, batch within the epoch, epoch-loop line | `fluidcr-rank<r>.pt` (from `micro_steps` and the DataLoader length) | FluidCR's `range()` and DataLoader patches |
| torch CPU/CUDA, Python, NumPy RNG | `fluidcr-rank<r>.pt` | FluidCR, after the load |

### Changes in FluidCR (0.3.12)

| File | Change |
|---|---|
| `fluidcr/deepspeed_integration.py` (new) | Engine adoption, step-boundary agreement, save with pointer, load in `initialize`; a backend registered ahead of PyTorch's while an engine is alive |
| `fluidcr/agent.py` (new) | Launcher processes as the Worker: forward SIGUSR1, wait for every rank, exit with their verdict |
| `fluidcr/__init__.py` | SIGUSR1 handler: DeepSpeed ranks record the request, agents forward it; watchdog with a per-call timeout |
| `fluidcr/backends/pytorch.py` | Optimizers built inside an engine are not tracked; no generic rendezvous while an engine is alive; `resume_position_fields` / `apply_resume_position` shared with DeepSpeed |
| `fluidcr/backends/__init__.py` | `register(..., first=True)` |
| `fluidcr/_config.py` | `inherited_fd` accepts only the launcher's memfd: a rank below `deepspeed`/torchrun inherits the variable but not the descriptor, and the number may name another file there |
| `fluidcr/ctrl.py` | `status`: `deepspeed_rank_steps`, and `own_global_step` from it |
| `tests/test_deepspeed_integration.py` (new) | Stub DeepSpeed engine end to end under the real launcher (same final weights as an uninterrupted run), agent forwarding under a monitor that kills ranks, handover descriptor check |

## Status

Verified on 2026-11-12, image `anhvt/deepspeed:0.19.9-torch2.10.0-cu128`, fluidcr 0.3.12:

| Case | Where | Result |
|---|---|---|
| `single-training`, ZeRO-2 fp16, CRIU same node | gpu-1 V100, cluster | Saved at global step 281, resumed at epoch 2 step 50, LR schedule continuous; repeated with the final wheel (step 74) |
| `distributed-training`, 2 ranks, ZeRO-2 fp16, CRIU same node, three rounds in a row (restore of a restore) | gpu-1 2x V100, cluster | Both ranks saved and resumed at 188, 451, 641 with matching epochs |
| `multi-pod-training`, 2 pods, ZeRO-2 fp16, request to rank 0's pod only | gpu-1, cluster | Both pods parked; both ranks resumed at 171 (epoch 2 step 86) and kept training in lockstep |
| ZeRO-0, ZeRO-1, ZeRO-3, 2 ranks via `deepspeed --num_gpus 2`, park and resume | gpu-1 2x V100, docker | Resumed at the saved step, ran to the planned final step |
| bf16 with ZeRO-1 (BF16_Optimizer) and ZeRO-2 | gpu-1 2x V100, docker | Same |
| ZeRO-2 with `offload_optimizer: cpu` (DeepSpeedCPUAdam) | gpu-1 2x V100, docker | Same |
| Single rank as `python train.py` | gpu-1 V100, docker | Same, LR continuous |
| `single-training`, ZeRO-2 fp16, CRIU same node, then a second round of the restored pod | gpu-3 RTX 5090, cluster | Resumed at 130 (epoch 1 step 4); second round at 388 (epoch 3 step 8) |
| `single-training`, ZeRO-2 bf16, CRIU same node | gpu-3 RTX 5090, cluster | Resumed at 75 (epoch 0 step 150) |
| `single-training`, cross-node restore gpu-1 -> gpu-3 | V100 -> RTX 5090, cluster | Resumed at 111 (epoch 0 step 222) on the RTX 5090, LR continuous |
| Same pod moved back, gpu-3 -> gpu-1 (third CRIU generation) | RTX 5090 -> V100, cluster | Resumed at 644 (epoch 5 step 8) on the V100 |
| `multi-pod-training` across nodes and GPU types: rank 0 on a gpu-1 V100, rank 1 on the gpu-3 RTX 5090 | cluster | Both pods parked and dumped on their nodes; both ranks resumed at 24 and kept training in lockstep |

gpu-3 has one RTX 5090, so `distributed-training` (two GPUs in one pod) runs on
gpu-1 only. The gpu-3 -> gpu-1 restore above was of a container first created on
gpu-1: CRIU replays the masked /proc and /sys mounts of the node a container was
created on, and gpu-1 lacks some of gpu-3's, so a container first created on
gpu-3 is not expected to restore on gpu-1.

## Known limitations and future work

High priority:

1. **Hugging Face Trainer / Accelerate with DeepSpeed.** The engine hooks apply
   (Accelerate calls `deepspeed.initialize`, and `backward` calls
   `engine.step()`), but the Trainer's own position does not resume: with
   transformers 4.57 `Trainer._init_training_state`, which
   `fluidcr/hf_integration.py` patches, no longer exists, so that patch is never
   installed (this also affects the Trainer without DeepSpeed). The Trainer
   recomputes `epochs_trained` only when `resume_from_checkpoint` is given, its
   epoch `range()` sits in site-packages where FluidCR's epoch-loop discovery
   does not look, and `state.global_step` starts at 0. Needs a Trainer-aware
   resume (set `state.global_step`, epochs and batches to skip from the engine)
   and transformers/accelerate in the image (neither is installed).
2. **Scripts that already checkpoint themselves.** Most real DeepSpeed scripts
   (Megatron-DeepSpeed, DeepSpeedExamples) call `engine.load_checkpoint(dir)`
   right after `initialize` and keep their own position in `client_state`.
   FluidCR wraps only `initialize`, so such a call replaces the state FluidCR
   just loaded with the script's older checkpoint, while the epoch loop and
   DataLoader still skip to FluidCR's step. Needs a hook on
   `engine.load_checkpoint` that, once FluidCR resumed the engine, returns
   FluidCR's tag and `client_state` instead of loading again (and saving the
   script's last `client_state` with each FluidCR save).
3. **DeepSpeed's own multi-node launchers.** `deepspeed --hostfile` starts the
   ranks of other nodes through PDSH, OpenMPI, MPICH, Intel MPI, MVAPICH or
   Slurm, and Kubeflow's MPIJob through `mpirun`. Those ranks are not
   descendants of the local launcher, so the agent cannot reach or wait for
   them, and their pods have no `fluidcr-launcher` to park in. The step
   agreement already makes a request to one rank enough; what is missing is a
   `fluidcr-launcher` around each remote rank (for example a wrapper in the
   hostfile's launch command) and an `mpirun`/`pdsh` that does not abort the job
   when ranks exit 99. `multi-pod-training/` shows the working shape today: one
   `fluidcr-launcher` per pod, ranks set by environment variables.

Medium priority:

4. **PipelineEngine.** `train_batch()` steps the optimizer through
   `_take_model_step`, not `engine.step()`, so no request is ever served; such
   an engine is reported and left to the generic hooks. Needs a hook on the
   pipeline schedule and a resume of the user's `for step in range(...)` loop
   around `train_batch`.
5. **A different world size on restore.** The checkpoint holds one ZeRO
   partition per rank, so a job must come back with as many ranks. DeepSpeed's
   universal checkpoint (`ds_to_universal`, `load_universal_checkpoint`) would
   allow fewer or more GPUs after a migration.
6. **Tensor and sequence parallelism.** AutoTP training
   (`"tensor_parallel": {"autotp_size": N}`), a Megatron `mpu`, and Ulysses /
   FPDT / AutoSP sequence parallelism (`deepspeed.sequence`) are untested.
   DeepSpeed writes one `mp_rank_XX` file per tensor-parallel rank and FluidCR's
   side file is per global rank, so the save should fit; to check: the DataLoader
   position when only the data-parallel group shards the data, and the agreement
   all-reduce over the whole world.
7. **Several engines in one process (RLHF).** DeepSpeed-Chat style jobs hold an
   actor, a critic, a reference and a reward engine, the actor as a
   `DeepSpeedHybridEngine`. FluidCR saves each adopted engine under
   `engine<i>/` in adoption order, which must be the same after a restart; the
   resume position is taken from engine 0 only. Untested.
8. **Faster saves.** The save is a plain `torch.save` per file on NFS, and the
   job is parked for as long as it takes. DeepSpeed's FastPersist
   (`FastCheckpointEngine`, needs `async_io`/libaio) and DataStates
   (`DataStatesCheckpointEngine`, needs the `datastates` package) write faster;
   decoupled engines are committed before the pointer is written but untested.
9. **In-memory handover.** The engine is saved to the shared PVC; the
   launcher's memfd handover (used by plain PyTorch scripts) is not used, so a
   large model goes through NFS twice per round.
10. **Generic DDP under torchrun.** The agent forwarding works for any launcher,
    but plain DDP ranks (no DeepSpeed) all use the launcher's
    `FLUIDCR_CHECKPOINT_PATH`; per-rank paths are needed before
    `fluidcr-launcher torchrun ...` works without DeepSpeed.
11. **Operator.** The `FluidCRCheckpoint`/`FluidCRRestore` resources were not
    tried with these pods; the examples use `checkpoint-restore.sh`.

Low priority:

12. NVMe offload (`async_io` is not built: no libaio in the image), ZeRO-3
    parameter offload, MoE / AutoEP, `deepspeed.initialize(training_data=...)`
    (DeepSpeedDataLoader, whose curriculum `data_sampler` state DeepSpeed
    saves itself), and unmanaged gradient accumulation (`micro_steps` then
    counts `step()` calls, not batches).
13. The CUDA RNG tracker of activation checkpointing
    (`deepspeed.checkpointing`) is not saved; only the global RNG states are.
14. The per-step all-reduce costs a device sync per optimizer step;
    `FLUIDCR_DEEPSPEED_POLL_STEPS` trades it against request latency.
15. `engine.compile()`: the respawned Worker compiles again after every resume.
    A TorchInductor cache on the shared claim (`TORCHINDUCTOR_CACHE_DIR`) would
    shorten that. Untested.
16. Only the newest tag is kept (older ones are deleted once the pointer
    moves). Keeping the last few would allow rolling back after a bad step.
