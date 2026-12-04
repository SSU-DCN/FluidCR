# FluidCR with Ray

[Tiếng Việt](README.vi.md)

FluidCR checkpoints and restores Ray training jobs without changes to the
training script. The script runs under `fluidcr-launcher` as usual; FluidCR
detects Ray when the script imports it and extends itself to every Ray worker
of the job.

Supported:

- Ray Train V2 `TorchTrainer`, one or several GPU workers (DDP).
- Ray Core: a `@ray.remote` task that trains with PyTorch.
- RLlib on the new API stack (`Algorithm.train()` in the driver).
- A local Ray instance started by `ray.init()` inside the pod, or a KubeRay
  `RayCluster` whose head pod runs the driver.

Ray Train V1 is not targeted (deprecated upstream).

## Examples

| Folder | Workload | Checkpoint path (on the shared PVC) |
|---|---|---|
| [single-training/](single-training/) | Ray Train V2, 1 GPU worker, local Ray in one pod | `/checkpoint/fluidcr-ray/single` |
| [distributed-training/](distributed-training/) | Ray Train V2, 2 GPU workers (DDP/NCCL), local Ray in one pod | `/checkpoint/fluidcr-ray/distributed` |
| [raycluster-training/](raycluster-training/) | Ray Train V2 on a KubeRay RayCluster: driver in the head, GPU workers in V100 (gpu-1) and RTX 5090 (gpu-3) worker groups | `/checkpoint/fluidcr-ray/raycluster` |
| [ray-core/](ray-core/) | One `@ray.remote(num_gpus=1)` task training a model with a DataLoader | `/checkpoint/fluidcr-ray/core` |
| [rllib-training/](rllib-training/) | RLlib PPO on CartPole-v1, 2 env runners, 1 GPU learner | `/checkpoint/fluidcr-ray/rllib` |
| [checkpoint-restore.sh](checkpoint-restore.sh) | One full round for a single-pod example: park, CRIU dump, recreate (optionally on another node), resume, check the resumed steps | |
| [raycluster-training/migrate.sh](raycluster-training/migrate.sh) | One round for the RayCluster: park, resize worker groups, resume, check steps and epoch | |

All examples use fake data (`TensorDataset` of random tensors) or a Gym
environment, the image `192.168.40.246:30080/anhvt/raytrain_base:v8`
(Ray 2.50.1, torch 2.9.0+cu128, Python 3.12) and namespace `fluidcr-demo`.

## Requirements

- The `fluidcr` wheel (0.3.15 or later; 0.3.11 to 0.3.14 save one training
  process at the next `optimizer.step()` only) in `/checkpoint/fluidcr-ray/dist/` on
  the PVC `fluidcr-checkpoint-shared`. Each pod installs it at start; Ray
  workers on other pods only need it installed, the driver hands them the rest.
- Every Ray node mounts the checkpoint PVC at the same path. Ranks save there
  and reload it from whatever node they land on after a restore.
- `FLUIDCR_CHECKPOINT_PATH` sits one directory below `FLUIDCR_CHECKPOINT_DIR`
  (`<dir>/job/latest.pt`): `fluidcr-ctrl resume --all` looks for the lock in a
  subdirectory.
- `RAY_TRAIN_V2_ENABLED=1`.
- `NCCL_CUMEM_HOST_ENABLE=0` on HAMi GPUs (libvgpu crashes in NCCL's
  `cuMemCreate`).
- A memory-backed `/dev/shm` volume for Ray's object store.
- Pin nodes with a `kubernetes.io/hostname` nodeSelector, never `nodeName`
  (that skips the DRA claim allocation).
- For a gpu-1 to gpu-3 restore, the CPU ISA cap (`GLIBC_TUNABLES`,
  `ATEN_CPU_CAPABILITY`, `MKL_ENABLE_INSTRUCTIONS`, `OPENBLAS_CORETYPE`,
  `NPY_DISABLE_CPU_FEATURES`) must be in the pod spec from the start: gpu-3
  has no AVX-512 and a restored process keeps its original environment.

## Running

Single-pod examples:

```bash
cd examples/fluidcr-ray
kubectl apply -f single-training/resource-claim-template.yaml \
              -f single-training/training-script.yaml \
              -f single-training/training-pod.yaml

# Park only (ranks save, the Ray instance stops, the launcher waits at its lock)
kubectl exec -n fluidcr-demo fluidcr-ray-single -- fluidcr-ctrl checkpoint --rank all --wait
kubectl exec -n fluidcr-demo fluidcr-ray-single -- fluidcr-ctrl status
kubectl exec -n fluidcr-demo fluidcr-ray-single -- fluidcr-ctrl resume --all

# Full round with a CRIU dump, restored on the same node
./checkpoint-restore.sh single-training/training-pod.yaml

# Restored on gpu-3 instead (claim template for its RTX 5090 must exist)
kubectl apply -f single-training/resource-claim-template-5090.yaml
export SSHPASS=...  SSH="sshpass -e ssh" SSH_gpu_3=ubuntu@192.168.40.209
DEST=gpu-3:fluidcr-ray-single-gpu-5090 ./checkpoint-restore.sh single-training/training-pod.yaml
```

`distributed-training`, `ray-core` and `rllib-training` work the same way with
their own manifests. For RLlib the "steps" reported are training iterations.

RayCluster:

```bash
cd examples/fluidcr-ray/raycluster-training
kubectl apply -f resource-claim-template-v100.yaml -f resource-claim-template-5090.yaml \
              -f training-script.yaml -f raycluster.yaml
./migrate.sh 1 1   # one rank on a V100, one on the RTX 5090
./migrate.sh 2 0   # both back on V100s
```

The head pod is not CRIU-dumped in this flow: the driver parks at its lock
inside the head, the worker pods hold no state once their ranks have saved,
and the RayCluster is resized while the job is parked.

Tuning (environment of the training pod):

| Variable | Default | Meaning |
|---|---|---|
| `FLUIDCR_RAY_CHECKPOINT_TIMEOUT` | `FLUIDCR_CHECKPOINT_WATCHDOG_TIMEOUT` or 120 s | How long the driver waits for every worker to report its save |
| `FLUIDCR_RAY_POLL_INTERVAL` | 0.5 s | How often a worker checks the Ray KV store for a request |
| `FLUIDCR_RAY_LOCAL_POLL_INTERVAL` | 0.05 s | How often a worker checks for its request marker file in its pod |
| `FLUIDCR_RAY_IMMEDIATE_CHECKPOINT` | 1 | With one training process, pause the training thread and save at once; 0 saves at the next `optimizer.step()` |
| `FLUIDCR_RAY_PAUSE_GRACE` | 0.2 s | How long the save waits for the training thread to stop before it goes ahead |
| `FLUIDCR_RAY_TEARDOWN_GRACE` | 5 s | SIGTERM to SIGKILL grace when stopping the driver's local Ray instance |
| `FLUIDCR_RAY_REGISTRY_DIR` | `/tmp/fluidcr-ray` | Registry and request marker files, local to the pod |
| `FLUIDCR_RLLIB_ITERATION_TIMEOUT` | 600 s | How long an RLlib driver may take to finish the iteration in flight |

## Architecture

### What FluidCR changes compared with Ray's own design

Ray itself is not modified: the Ray 2.50.1 packages in the image are unchanged
and no Ray API is replaced. FluidCR attaches at runtime, from inside the
processes Ray already runs, through Ray's public extension points
(`runtime_env`, the internal KV store) and a few targeted patches.

The difference shows when a job is interrupted. Teal marks what FluidCR adds.

```mermaid
flowchart TB
    subgraph FCR["Ray with FluidCR"]
        direction LR
        FC["fluidcr-ctrl"]:::fcr -- "SIGUSR1" --> FD["Driver<br/>python train.py"]
        FL["fluidcr-launcher"]:::fcr -- "spawn, respawn" --> FD
        FD -- "connect, register job,<br/>create actors" --> FG["GCS + raylet"]
        FG -- "start workers" --> FW["Train workers"]
        FD -- "write request" --> FK[("KV store<br/>+ marker file")]:::hooked
        FK -- "read by a FluidCR thread<br/>in the worker" --> FW
        FW -- "1 process: pause training, save now<br/>several ranks: save at the next optimizer step<br/>no user code" --> FS[("shared PVC, one file per rank")]:::fcr
        FS -. "after park, CRIU restore or resize<br/>each rank reloads at its first optimizer<br/>and continues from the saved step" .-> FW
    end
    subgraph RAY["Ray as shipped"]
        direction LR
        RD["Driver<br/>python train.py"] -- "connect, register job,<br/>create actors" --> RG["GCS + raylet"]
        RG -- "start workers" --> RW["Train workers"]
        RW -- "ray.train.report(checkpoint)<br/>save code written by the user" --> RS[("storage_path")]
        RS -. "after a failure the worker group restarts,<br/>user code calls get_checkpoint(),<br/>work since the last report is lost" .-> RW
    end
    classDef fcr fill:#d8efec,stroke:#00756d,stroke-width:2px,color:#10302d
    classDef hooked stroke:#00756d,stroke-width:2px,stroke-dasharray:5 3
    linkStyle 0,1,4,5,6,7 stroke:#00756d,stroke-width:2px
```

- **GCS** (Global Control Service): the cluster's single control process, on
  the head. It keeps the node, job and actor tables and the internal KV store.
- **raylet**: a daemon on every node; it schedules within the node, manages the
  object store and forks worker processes.
- With a local Ray instance, `ray.init()` in the driver starts GCS and raylet as
  its own children. In a RayCluster, KubeRay's `ray start` started them and
  `ray.init()` only connects.

Where FluidCR hooks into Ray:

| Ray component | Ray as shipped | With FluidCR | How FluidCR attaches |
|---|---|---|---|
| KubeRay head container | `ray start --head --block` is the main process | `ray start` without `--block`, then `exec fluidcr-launcher python train.py`: the driver runs in the head, under the launcher | Pod manifest (`ray.io/overwrite-container-cmd`) |
| `ray.init()` in the driver | Uses the `runtime_env` the script passes | Same, plus `PYTHONPATH` to FluidCR's bootstrap, the `FLUIDCR_*` settings and the driver id in `runtime_env.env_vars` (keys set by the script win) | Wrapper installed when the script imports `ray` |
| Ray worker process start | Runs Ray's worker loop with the job's `runtime_env` | Python imports FluidCR's `sitecustomize` from the bootstrap directory, so FluidCR is loaded before any user code | `runtime_env` (Ray feature) |
| Internal KV store (GCS) | Used by Ray internals and libraries | Also carries checkpoint requests, save acknowledgements and the driver's script source, under namespace `fluidcr` | `ray.experimental.internal_kv` |
| Ray Train worker (training function thread) | Checkpoints only when user code calls `ray.train.report(checkpoint=...)` | A FluidCR background thread receives the request. One training process: the training thread is paused at its next call, saved and the process exits. Several ranks: the ranks agree on a step with one all-reduce at `optimizer.step()`, save one file per rank and exit | Background thread, profile hook (`threading.setprofile_all_threads`), FluidCR's PyTorch optimizer hooks |
| SIGUSR1 in the driver | Ray Tune (under Train V1) installs its own handler to end the run | SIGUSR1 always means "checkpoint" | Guard on `signal.signal` in the driver |
| End of the driver | `ray.shutdown()` at exit | Stops only the Ray processes it started, exits 99, and the launcher parks | FluidCR driver round |
| Ray processes left without a parent | Re-parented to PID 1 | Reaped by the launcher, which is PID 1 | Launcher |
| RLlib `Algorithm` | Saved only when the script calls `save_to_path` | Saved between two iterations on request, restored in `__init__`, the iteration loop resumes | Patch of `Algorithm.__init__` and `Algorithm.train` |
| RLlib `TorchLearner._set_optimizer_state` | Turns optimizer hyperparameters into tensors on restore, which breaks Adam on a GPU | The saved plain values are put back after the load | Patch |
| Ray Train checkpoints (`report`, `get_checkpoint`), `FailureConfig`, Ray Data, Ray Tune, GCS | Unchanged | Unchanged (see [future work](#known-limitations-and-future-work)) | None |

### Components

Under `fluidcr-launcher python train.py` the launcher's Worker is the Ray
*driver*, but the model and the optimizer live in Ray worker processes forked
by a raylet, possibly in another pod. FluidCR therefore runs in two roles.

```mermaid
flowchart LR
    subgraph HEAD["Training pod / RayCluster head pod"]
        CTRL["fluidcr-ctrl :8298<br/>checkpoint / resume / status"]:::fcr
        L["fluidcr-launcher (PID 1)<br/>lock, park, reap orphans"]:::fcr
        D["Ray driver: python train.py<br/>+ ray.init wrapper<br/>+ SIGUSR1 checkpoint round<br/>+ RLlib Algorithm patch"]:::hooked
        GCS["GCS + raylet"]:::ray
    end

    subgraph WORKERS["Ray worker node (RayCluster only)"]
        RL["the node's raylet"]:::ray
        W["Ray Train worker rank N<br/>or @ray.remote task<br/>+ FluidCR request thread<br/>+ 1 process: pause training, save now<br/>+ several ranks: save at optimizer.step()"]:::hooked
        LRN["RLlib Learner actor<br/>+ TorchLearner restore fix"]:::hooked
    end

    KV[("Ray internal KV (in GCS)<br/>+ namespace fluidcr")]:::hooked
    PVC[("Shared PVC<br/>job/ray/rankN/latest.pt<br/>job/rllib/, job/lock")]:::fcr

    D -- "ray.init: connect, register job;<br/>fit(): create actors" --> GCS
    GCS -- "schedule" --> RL
    RL -- "start worker process" --> W
    RL -- "start actor" --> LRN
    CTRL -- "SIGUSR1" --> D
    L -- "spawn, respawn on resume" --> D
    D -. "runtime_env: PYTHONPATH bootstrap,<br/>FLUIDCR_* env, driver id" .-> W
    D -- "request, script source" --> KV
    KV -- "request (same pod:<br/>marker file)" --> W
    W -- "register, saved" --> KV
    W -- "save / load per rank" --> PVC
    D -- "RLlib save_to_path /<br/>restore_from_path" --> PVC

    classDef fcr fill:#d8efec,stroke:#00756d,stroke-width:2px,color:#10302d
    classDef hooked stroke:#00756d,stroke-width:2px,stroke-dasharray:5 3
    classDef ray fill:#eef1f5,stroke:#8a94a3,color:#1a212c
    linkStyle 4,5,6,7,8,9,10,11 stroke:#00756d,stroke-width:2px
```

- Filled teal: FluidCR's own processes and files.
- Dashed teal: a Ray process or store that FluidCR hooks into at runtime; the
  `+` lines list what it adds there.
- Grey boxes and arrows: Ray as shipped. Teal arrows: added by FluidCR.
- The drawing follows a RayCluster. With a local Ray instance (single-training,
  distributed-training, ray-core, rllib-training) both blocks are the same pod
  and there is one raylet: GCS, raylet and the workers are all children of the
  driver. In a RayCluster, GCS and raylets are started by `ray start`, outside
  the driver's process tree.

Roles:

- **Driver**: the first process in the launcher tree that imports `ray`. It
  sets `FLUIDCR_RAY_DRIVER=<host>:<pid>`, wraps `ray.init` so the job's
  `runtime_env` carries FluidCR to every worker, publishes the script source
  to the KV store, and announces itself to `fluidcr-ctrl` (a driver in a
  RayCluster head holds no GPU but must still be checkpointed).
- **Ray process**: every worker of the driver's job. A training worker
  registers when it creates its first optimizer, loads its rank's checkpoint
  if one exists, and starts a background thread that waits for a checkpoint
  request.

SIGUSR1 reaches the driver, not the workers, and Ray Train runs the training
function in a secondary thread while Python runs signal handlers only on the
main thread. So the checkpoint request travels over a channel of its own,
described next.

### Request channel between driver and workers

The driver and the workers exchange messages only at a checkpoint: the driver
says "save", each worker answers "saved". Data, gradients and the model never
go through this channel: gradients still go over NCCL between workers and the
checkpoint files to the PVC. Every request is sent two ways, and the worker acts
on whichever arrives first.

**Marker file** (a local Ray instance: driver and workers in one pod, sharing
`/tmp`):

1. On its first optimizer, a training worker writes the registry entry
   `/tmp/fluidcr-ray/<pid>` (directory set by `FLUIDCR_RAY_REGISTRY_DIR`), so
   the driver knows which workers share its pod.
2. On SIGUSR1 the driver creates `/tmp/fluidcr-ray/<pid>.checkpoint` for every
   registered worker. Only the file's existence matters, not its content.
3. The worker's background thread looks for it every 50 ms
   (`FLUIDCR_RAY_LOCAL_POLL_INTERVAL`).
4. After the round the driver removes these files.

**Ray's internal KV store** (a RayCluster: driver in the head pod, workers in
other pods, with no shared `/tmp` and no shared PID namespace, so neither files
nor signals reach them):

- It is not a separate database. It is a key-value table in the memory of the
  `gcs_server` process already running in the head, written to an external
  Redis only with GCS fault tolerance (off in these examples). Ray uses it for
  its own bookkeeping.
- FluidCR uses it as a mailbox under namespace `fluidcr`: the driver writes
  `<job>/request` (the workers asked to save, a few dozen bytes of JSON), each
  worker writes `<job>/saved/<host:pid>` once saved, and the driver deletes the
  keys afterwards.
- The worker's background thread reads the request key every 0.5 s
  (`FLUIDCR_RAY_POLL_INTERVAL`), a small gRPC call to GCS.
- KV is used because every Ray process is already connected to GCS, so nothing
  has to be added. The alternatives: a file on the shared PVC may be seen
  seconds late because NFS clients cache file attributes; signals do not cross
  pods; a socket per worker would be faster (pushed instead of polled) but
  needs port management and still a place to publish addresses (see
  [future work](#known-limitations-and-future-work)).

**The worker's background thread** runs next to the training thread and stays
out of the training loop:

- It sleeps most of the time, without the GIL. It wakes about 20 times a second
  (one `stat`, and a KV read every 0.5 s) and holds the GIL for some tens of
  microseconds each time. Estimated cost below 0.1% of training time; not
  measured.
- It never touches the GPU, CUDA, NCCL or the model. Its errors are caught, so
  it cannot crash the worker, and as a daemon thread it does not keep the
  process alive after training.
- The profile hook that holds the training thread is installed only when a
  request arrives; before that the training loop pays nothing for it.
- The thread runs in every rank. With several ranks (world size above 1) it
  does not save at once; it only sets the request flag, and the ranks agree at
  the next `optimizer.step()` (see below).

### Checkpoint and resume (Ray Train, Ray Core)

Shaded steps are added by FluidCR; the others are Ray's own behaviour.

```mermaid
sequenceDiagram
    actor Op as Operator / script
    participant C as fluidcr-ctrl
    participant L as Launcher
    participant D as Ray driver
    participant KV as Ray KV store
    participant W as Training workers (all ranks)
    participant S as Shared PVC

    D->>W: ray.init(), trainer.fit() starts the worker group
    W->>W: training loop (several ranks: DDP gradient all-reduce over NCCL)

    rect rgba(0, 117, 109, 0.15)
    Op->>C: checkpoint --rank all --wait
    C->>D: SIGUSR1
    D->>KV: put job/request (+ marker file for workers in this pod)
    KV-->>W: the FluidCR thread in the worker sees the request
    alt One training process (world size 1)
        W->>W: pause the training thread at its next call<br/>(a step in flight finishes first)
        W->>S: save rank0/latest.pt now
    else Several ranks
        W->>W: next optimizer.step(): all-reduce(MAX) agrees on one step
        W->>S: save rankN/latest.pt
    end
    W->>KV: put job/saved/host:pid, exit (GPU released)
    D->>D: every rank saved: stop its own Ray instance
    D-->>L: exit 99
    L->>L: create lock, reap orphans, park
    end

    Note over Op,S: CRIU dump and pod recreate, or RayCluster resize

    rect rgba(0, 117, 109, 0.15)
    Op->>C: resume --all
    C->>L: remove lock
    L->>D: respawn python train.py
    end
    D->>W: ray.init(), trainer.fit() again
    rect rgba(0, 117, 109, 0.15)
    W->>S: first optimizer: load rankN/latest.pt
    W->>W: skip to the saved batch, range() epoch loop resumes
    end
```

Details:

- **One training process** (Ray Train with `num_workers=1`, a Ray Core task):
  the background thread installs a profile hook
  (`threading.setprofile_all_threads`, Python 3.12 or later). The training
  thread is held at its next function call, also during evaluation or data
  loading. The background thread saves the checkpoint and exits the process,
  which releases the GPU, as FluidCR does without Ray.
  - If the training thread is inside `optimizer.step()`, that step finishes
    first, so parameters and optimizer state are never saved half updated.
  - The training thread is never held in Python standard-library code
    (logging, threading, imports), so it cannot be stopped while holding a lock
    the save needs. If it has not stopped after `FLUIDCR_RAY_PAUSE_GRACE`
    (0.2 s), because it is inside a long call that started before the request
    (a CUDA synchronisation, a `time.sleep`), the save goes ahead anyway: the
    training thread cannot enter `optimizer.step()` without stopping first.
  - On Python older than 3.12, or with `FLUIDCR_RAY_IMMEDIATE_CHECKPOINT=0`,
    the save happens at the next `optimizer.step()` as before.
- **Several ranks**: every rank saves at the same optimizer step, so DDP
  replicas stay consistent. Stopping one rank at once while the others are in
  an NCCL collective would hang the group, so this case still waits for the
  step boundary.
- Each rank writes `<dirname(FLUIDCR_CHECKPOINT_PATH)>/ray/rank<N>/latest.pt`.
  `fluidcr-ctrl status` reports them as `ray_rank_steps`.
- Epoch resume needs the `range()` loop around the DataLoader. Worker pods do
  not have the script file, so the driver publishes its source through the KV
  store and workers load it into `linecache` for the loop detection.
- The driver tears down only the Ray processes it started. In a RayCluster the
  cluster stays up; only the job ends.

### RLlib

Shaded steps are added by FluidCR; the others are RLlib's own behaviour.

```mermaid
sequenceDiagram
    participant C as fluidcr-ctrl
    participant L as Launcher
    participant D as Driver (Algorithm)
    participant R as Env runners + Learner actors
    participant S as Shared PVC

    D->>R: algo.train(): sample episodes, update the learner

    rect rgba(0, 117, 109, 0.15)
    C->>D: SIGUSR1: set request flag
    Note over D,R: algo.train() in flight finishes, the script's code after it runs
    D->>S: next algo.train(): save_to_path(job/rllib) + iteration
    D->>R: stop Ray instance
    D-->>L: exit 99, launcher parks
    end

    Note over C,S: CRIU dump and restore, possibly on another GPU

    rect rgba(0, 117, 109, 0.15)
    L->>D: respawn on resume
    D->>S: Algorithm.__init__: restore_from_path(job/rllib)
    D->>R: TorchLearner: optimizer state loaded, hyperparameters kept plain
    D->>D: for i in range(N) resumes at the saved iteration
    end
    D->>R: algo.train() continues
```

RLlib keeps state FluidCR's generic tracking cannot see (env step counters,
connector filters, metrics, the iteration counter), so the driver checkpoints
through RLlib's own `save_to_path` / `restore_from_path`. In the middle of an
`algo.train()` call the env runners and learners (actors in other processes)
are halfway through sampling and updating, so RLlib still waits for the
iteration to end. If none ends within `FLUIDCR_RLLIB_ITERATION_TIMEOUT`, the
driver exits without a new save.

RLlib 2.50's `TorchLearner._set_optimizer_state` turns `betas`, `eps`, ... into
tensors on restore, and Adam on a GPU then fails ("beta1 as a Tensor is not
supported"). FluidCR puts the saved plain values back after RLlib's load.

### Changes in FluidCR

| File | Change |
|---|---|
| `fluidcr/ray_integration.py` (new) | Driver/worker roles, `ray.init` wrapper and `runtime_env` propagation, KV and marker-file request/ack channel, the worker's request thread, pausing the training thread and saving at once when there is one training process, driver round and teardown, per-rank checkpoint path, script source publishing |
| `fluidcr/rllib_integration.py` (new) | `Algorithm.__init__` and `train` patch, save between iterations, restore on construction, iteration loop resume, `TorchLearner` optimizer fix |
| `fluidcr/__init__.py` | SIGUSR1 routed to the driver round or the worker request; saves reported to the driver; `isinstance(x, range)` keeps working under the range proxy; DataLoader subclasses recognised |
| `fluidcr/backends/pytorch.py` | Marks when the training thread is inside `optimizer.step()` and which thread trains; no NCCL call at world size 1; worker registers before loading its checkpoint; stale epoch-loop site dropped |
| `fluidcr/_config.py` | Pluggable checkpoint path resolver, used for per-rank paths |
| `fluidcr/ctrl.py` | A Ray driver is checkpointed even when it holds no GPU; `status` reports `ray_rank_steps` |
| `fluidcr/launcher.py` | Reaps Ray processes re-parented to PID 1 |

## Status

Verified on the cluster (gpu-1: 4x V100, gpu-3: 1x RTX 5090, HAMi DRA):

| Example | Round | Result |
|---|---|---|
| single-training | CRIU dump on gpu-1 (V100), restore on gpu-3 (RTX 5090) | Resumed at the saved step and epoch |
| distributed-training | CRIU dump and restore on gpu-1, 2 ranks | Both ranks resumed at the same step |
| raycluster-training | Park, V100+V100 to V100+RTX 5090, and back | Steps and epoch continue on the new GPUs |
| ray-core | CRIU dump and restore on gpu-1 | Resumed at the saved step |
| single-training, 0.3.15 | Trigger while the training thread sleeps 20 s after a step (stand-in for a long phase without optimizer steps) | Saved 0.6 s after the driver got SIGUSR1 (the step-boundary design waited about 13 s more); resumed at the saved step |
| distributed-training, 0.3.15 | CRIU dump and restore on gpu-1, 2 ranks | Both ranks still save at the same step (66) and resume there |
| raycluster-training, 0.3.15 | One worker in its own pod, trigger during a 5 s pause | Request through the KV store reached the worker in 40 ms, saved at once, resumed at the saved step |
| rllib-training | Park and resume on V100; CRIU gpu-1 to gpu-3 | Iteration, env steps and return continue (no return to the initial reward) |

Not retested with 0.3.15: a RayCluster with several ranks, each in its own pod
(request through KV, save at the step boundary), including ranks on different
physical machines (gpu-1 and gpu-3; 0.3.11 ran that case). The KV reader thread was
rewritten, but it sets the same flag as the 0.3.11 version that was tested, and
it has unit tests.

Also tested in Docker on CPU (Ray Train V2, Ray Core, RLlib with local and
remote learner) and by unit tests (`tests/test_ray_integration.py`,
`tests/test_rllib_integration.py`).

## Known limitations and future work

| Priority | Item | Current behaviour | Direction |
|---|---|---|---|
| High | Ray Data ingestion (`get_dataset_shard`, `iter_torch_batches`) | Model and optimizer restore, but the epoch restarts from its first batch and the epoch counter from 0: only `torch.utils.data.DataLoader` positions are tracked | Track the batch iterator of a dataset shard and its epoch, skip consumed batches on resume |
| High | Ray Tune (Tuner trials, RLlib run through Tune) | Checkpoints are keyed by rank only, so concurrent trials overwrite each other; algorithms in trial actors are not patched | Key checkpoints by trial, or drive Tune's own experiment save/restore from the driver |
| High | KubeRay RayJob and FluidCR operator support | Only a RayCluster with the driver in the head pod is covered; a RayJob driver (`ray job submit`, JobSupervisor) is untested; the RayCluster round is the `migrate.sh` script | Run the RayJob entrypoint under `fluidcr-launcher`; add a RayCluster-aware CR to the operator |
| Medium | Several training actors/tasks in one job (parameter server, independent tasks) | They all report rank 0 and share one file; state outside torch modules and optimizers (numpy arrays, dicts) is not saved | Key by actor/task identity; hook for user state |
| Medium | Different worker count on resume (elastic) | A new rank finds no file and starts with fresh optimizer state; fewer ranks change the data split | Redistribute rank files, rebuild the sampler position from the global step |
| Medium | Automatic trigger on preemption or node drain (SIGTERM, KubeRay scale-down) | Checkpoints start only from `fluidcr-ctrl` or the operator CR | Turn a pod SIGTERM or a drain event into a checkpoint request |
| Medium | Ray Train's own checkpoints (`ray.train.report(checkpoint=...)`, `get_checkpoint()`) | Not coordinated: a script that loads an older Ray checkpoint can overwrite the newer state FluidCR restored | Detect `get_checkpoint()` restores and keep the newer of the two |
| Medium | Ray imported inside a notebook-mode kernel (`FLUIDCR_NOTEBOOK=1`, e.g. [notebook-eg](../notebook-eg/)), directly or by a library | Untested. The kernel claims the Ray driver role, and the Ray branch of the SIGUSR1 handler runs before the notebook branch: the user namespace is not pickled, the 0.3.9 decline on CUDA grandchildren is bypassed, and the driver's SIGUSR1 guard blocks later handlers. Notebooks that never import Ray are unaffected | Simple: no driver role in notebook mode, and decline the checkpoint while a Ray instance runs. Full: Ray round first, then pickle the namespace; the re-run cell calls `ray.init()` again |
| Medium | Workers that are shell wrappers around a GPU process | `fluidcr-ctrl` now counts GPU use of the worker's descendants (needed for a Ray driver). A bash wrapper whose child holds the GPU used to be skipped (`skipped-no-gpu`); it now receives SIGUSR1, and bash without a handler dies | Signal the wrapper only when it runs FluidCR (or is a Ray driver); otherwise keep skipping it |
| High | Stale rank files resumed by an unrelated job | Rank files (`ray/rank<N>/latest.pt`, `rllib/`) are real files on the PVC and are never removed, not even when the job exits 0. Where the launcher derives the path from its PID (`<FLUIDCR_CHECKPOINT_DIR>/<launcher pid>/`, as in [vscode-server](../vscode-server/) and [normal-terminal](../normal-terminal/)), a new job that gets the same PID, e.g. after the pod is recreated on the same workspace PVC, silently loads the previous job's model, optimizer, step and epoch. The fixed paths of these examples do the same on a re-run. Non-Ray jobs keep their state in the launcher's memfd and are unaffected | (a) Remove `ray/` and `rllib/` when the job exits 0; does not cover crashed jobs. (b) Stamp every checkpoint with a job id generated by the launcher (kept across CRIU restore through the environment) and load only matching files. (c) Replace PID-derived paths with unique names; also fixes PVC-sharing collisions but changes the layout `fluidcr-ctrl` and the operator rely on |
| Medium | `ray.init()` joining a Ray instance that already runs | Without an address, `ray.init()` connects to an existing instance (`RAY_ADDRESS`, or the most recently started one) before starting its own. If the user ran `ray start --head` in the terminal, GCS, raylet and workers live outside the launcher tree, keep running after the park and end up in the CRIU dump (gRPC sockets, shared memory), which is unlikely to dump or restore. If two Ray jobs run in one pod, the second joins the first's instance, and checkpointing the first tears it down under the second. normal-terminal's `fluidcr.bashrc` allows one job at a time (bypassed by `command python`); vscode-server has no guard | (a) The driver warns when its Ray instance is not its own descendant. (b) Force a private instance per job when the script gives no address and `RAY_ADDRESS` is unset; breaks a deliberate `ray start` setup |
| Medium | A hung rank never exits | Ray workers have no watchdog like plain FluidCR ranks. If a rank hangs (inside an NCCL collective, say), the driver waits `FLUIDCR_RAY_CHECKPOINT_TIMEOUT` and then stops only the Ray instance it started itself; a rank in another pod (RayCluster) keeps its GPU until Ray cleans up the job | Arm FluidCR's watchdog when a worker receives the request; on timeout, have the driver kill the job's actors through Ray |
| Medium | Retest across machines with 0.3.15 | The KV channel with the step boundary, several ranks on different machines, has only unit tests in this version | Run `raycluster-training/migrate.sh 1 1` (V100 on gpu-1, RTX 5090 on gpu-3) |
| Low | Running Ray in the terminal pods ([vscode-server](../vscode-server/), [normal-terminal](../normal-terminal/)) | Untested there. The pods keep the 64 MiB default `/dev/shm` (Ray's object store falls back to `/tmp`; multi-GPU NCCL may fail); `kernel-huggingface-gpu` may not ship Ray, and only Ray 2.50.1 is tested; `/tmp/ray` session logs grow the CRIU rootfs diff; idle Ray workers per CPU cost memory (set `num_cpus`); normal-terminal wraps only `python x.py`, not `python -m`, `python -c` or `ray job submit` | Memory-backed `/dev/shm` in the pod specs, Ray in the image, a tested example |
| Low | FSDP or DeepSpeed inside Ray Train; RLlib with several learners | Expected to work per rank but untested; a DeepSpeed ZeRO optimizer is not a `torch.optim` optimizer | Test, then extend the optimizer hook |
| Low | Local Ray teardown time | With a local Ray instance, after the workers saved and released the GPU, the driver still waits the full `FLUIDCR_RAY_TEARDOWN_GRACE` (5 s) because one Ray process ignores SIGTERM, so the park comes 5 s later. No GPU is held | Find that process; or wait only for processes still holding the GPU and SIGKILL the rest |
| Low | Pushing the request to workers in other pods | A worker in another pod sees the request up to 0.5 s late (KV poll period) | Each worker opens a small port, publishes its address in KV, the driver calls it |
| Low | Cost of the background thread | Estimated below 0.1%, not measured | Measure steps per second with it on and off (`FLUIDCR_RAY_IMMEDIATE_CHECKPOINT=0`) |
| Low | Shared storage is required | Every Ray node must mount the same PVC (NFS on gpu-1 today) to write and read rank files | Send rank files to the head or to object storage (S3), so nodes need no shared storage |
| Low | GCS load with many workers | Each worker reads the KV store about twice a second; with hundreds of workers GCS serves hundreds of calls per second just for waiting | One waiting thread per node instead of per worker, or a push mechanism (GCS pubsub / long poll) |
| Low | Edge cases of the immediate save | When the training thread does not stop within `FLUIDCR_RAY_PAUSE_GRACE` (inside a long call), the save runs alongside it: BatchNorm buffers and the DataLoader position may be one batch off. Parameter updates outside `optimizer.step()` (e.g. `p.data -= ...`) and custom CUDA streams are not guarded | Wait for the long call to end where that can be detected; document the limits |
| Low | Head pod migration | The head (GCS) cannot be CRIU-dumped while worker nodes are connected. If the head dies, the KV store, and with it the checkpoint request channel, goes too | KubeRay GCS fault tolerance (external Redis) |
| Out of scope | Ray Serve, Ray Client (`ray://`) | Serve has no training state; a Ray Client driver runs outside the cluster | |
