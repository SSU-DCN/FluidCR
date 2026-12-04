# FluidCR with Kubeflow Trainer

[Tiếng Việt](README.vi.md)

FluidCR checkpoints and restores Kubeflow Trainer v2 TrainJobs with CRIU,
without changes to the training script: a running job is parked, its node
pods are dumped, and the TrainJob comes back from the archives on the same
node, on another node, or with its node pods spread over several nodes and GPU
types, continuing from the step it saved.

- Kubeflow Trainer **v2.4.0** (TrainJob, TrainingRuntime, JobSet v0.13.0). The
  Training Operator v1 (PyTorchJob, MPIJob, ...) is not targeted.
- The torch runtime (torchrun on every node), plain PyTorch DDP in the script.
- FluidCR **0.3.17** or later (torchrun support appeared in 0.3.16; 0.3.17
  brings the common rule for when a single process stops, see
  [When the save happens](#when-the-save-happens)).

## Examples

| File | What |
|---|---|
| [training-runtime.yaml](training-runtime.yaml) | TrainingRuntime `fluidcr-torch-distributed`: the torch runtime with `fluidcr-launcher torchrun` as the node command, FluidCR paths per TrainJob and node, NCCL and AVX2 settings |
| [resource-claim-templates.yaml](resource-claim-templates.yaml) | HAMi DRA claim templates: `fluidcr-kf-gpu` (a V100 or the RTX 5090, used by the runtime), `-v100`, `-v100x2`, `-5090` |
| [training-script.yaml](training-script.yaml) | ConfigMap with `train.py`: an MLP on fixed fake data, DistributedSampler, AdamW, cosine LR; no FluidCR code |
| [trainjob-single.yaml](trainjob-single.yaml) | TrainJob `fluidcr-kf-single`: 1 node x 1 process, pinned to gpu-1 |
| [trainjob-multi-node.yaml](trainjob-multi-node.yaml) | TrainJob `fluidcr-kf-multi`: 2 nodes x 1 process, DDP over NCCL between the pods, prefers gpu-1 |
| [fluidcr-kubeflow.sh](fluidcr-kubeflow.sh) | Runs `fluidcr-kubeflow` from this checkout in namespace `fluidcr-demo` |
| [without-fluidcr/training-runtime.yaml](without-fluidcr/training-runtime.yaml) | TrainingRuntime `torch-distributed-plain`: the upstream torch runtime without FluidCR, for comparison |
| [without-fluidcr/trainjob.yaml](without-fluidcr/trainjob.yaml) | TrainJob `plain-kf-ddp`: 2 nodes x 1 process on gpu-1, command `torchrun /workspace/train.py` |

The cluster side lives in the FluidCR package (`fluidcr/kubeflow/`, command
`fluidcr-kubeflow`); it needs only `kubectl`, and `ssh` to move archives.

## Requirements

- Kubeflow Trainer v2.4.0 with JobSet. On this cluster it runs standalone in
  `kubeflow-system`, installed from the trainer repository's manager overlay
  (no default ClusterTrainingRuntimes; the Kubeflow platform 1.10 and the
  Training Operator v1 in `kubeflow` are untouched):

  ```bash
  git clone --depth 1 --branch v2.4.0 https://github.com/kubeflow/trainer.git
  kubectl apply --server-side -k trainer/manifests/overlays/manager
  ```

- The patched CRIU and CRI-O of the main [README](../../../README.md), the HAMi
  DRA driver, the `fluidcr-demo` namespace with the RWX claim
  `fluidcr-checkpoint-shared`.
- The fluidcr wheel, alone, in `/checkpoint/fluidcr-kubeflow/dist/` on that
  claim (each node pod installs it at start; two wheels make `pip` fail).
- GPUs through claim templates, not `nvidia.com/gpu` limits: `fluidcr-demo` is
  excluded from the HAMi webhook. The runtime holds the claim; a TrainJob
  cannot patch claims unless the Trainer's alpha feature gate
  `TrainJobDynamicResourceAllocation` is on (it is off here), so a TrainJob
  chooses its GPU through the node it runs on.
- `NCCL_CUMEM_HOST_ENABLE=0` (HAMi-core's `cuMemCreate` hook crashes on NCCL's
  host buffers), and the AVX2 cap (`GLIBC_TUNABLES`, `ATEN_CPU_CAPABILITY`, ...)
  for a restore from gpu-1 on gpu-3, which has no AVX-512. Both are in the
  runtime: a restored process keeps the environment it was dumped with.
- Pin nodes with a hostname `nodeSelector` (or a preferred node affinity),
  never `nodeName`: that skips the DRA allocation.
- For a restore on another node: ssh to the nodes from where
  `fluidcr-kubeflow` runs, and reading the root-owned archive there (`sudo`).

## Running

```bash
cd examples/fluidcr-kubeflow/trainer
kubectl apply -f resource-claim-templates.yaml -f training-script.yaml \
              -f training-runtime.yaml -f trainjob-single.yaml

./fluidcr-kubeflow.sh status fluidcr-kf-single        # pods, parked or not, saved steps
./fluidcr-kubeflow.sh checkpoint fluidcr-kf-single    # park and dump; the pods stay parked
./fluidcr-kubeflow.sh resume fluidcr-kf-single        # go on in place
./fluidcr-kubeflow.sh restore fluidcr-kf-single       # recreate the pods from the last checkpoint
./fluidcr-kubeflow.sh migrate fluidcr-kf-single       # checkpoint, then restore (same node)

# On another node; with password logins export SSHPASS and use sshpass
export SSHPASS=...
NODES=(--ssh "sshpass -e ssh" --ssh-host gpu-3=ubuntu@192.168.40.209
       --sudo "gpu-3=echo \$SSHPASS | sudo -S -p ''")
./fluidcr-kubeflow.sh migrate fluidcr-kf-single --to gpu-3 "${NODES[@]}"
./fluidcr-kubeflow.sh migrate fluidcr-kf-single --to gpu-1 "${NODES[@]}"

# Two node pods; node pod 1 alone to the RTX 5090, then both back
kubectl apply -f trainjob-multi-node.yaml
./fluidcr-kubeflow.sh migrate fluidcr-kf-multi --place 1=gpu-3 "${NODES[@]}"
./fluidcr-kubeflow.sh migrate fluidcr-kf-multi --to gpu-1 "${NODES[@]}"

# Park only, inside one pod (what `checkpoint` asks every node pod)
kubectl exec -n fluidcr-demo <node pod> -c node -- fluidcr-ctrl checkpoint --rank all --wait
kubectl exec -n fluidcr-demo <node pod> -c node -- fluidcr-ctrl resume --all
```

`restore` checks that each restored container comes back parked at its lock
(a container started from the image instead would not be), releases the
launchers and waits until every rank reports the step it saved. A
`fluidcr-kubeflow` installed with the wheel works the same way
(`fluidcr-kubeflow migrate fluidcr-kf-single -n fluidcr-demo ...`).

`fluidcr-kubeflow` options:

| Option | Meaning |
|---|---|
| `-n`, `--namespace` | Namespace of the TrainJob (`NAMESPACE`; the wrapper sets `fluidcr-demo`) |
| `--to NODE` | Restore every node pod on NODE (default: the node each archive was taken on) |
| `--place POD=NODE` | Node of one node pod, by node index (`1=gpu-3`) or pod hostname; repeatable |
| `--ssh CMD`, `--ssh-host NODE=DEST` | ssh command and destination used to copy archives between nodes |
| `--sudo NODE=CMD` | How to read root-owned files on a node (default `sudo -n`; NODE may be `*`) |
| `--no-resume` | Leave the restored launchers parked |
| `--replicated-job`, `--container` | Names of the training ReplicatedJob and container (default `node`, `node`) |

FluidCR settings in the runtime (container `node`):

| Variable | Value | Meaning |
|---|---|---|
| `FLUIDCR_CHECKPOINT_DIR` | `/checkpoint/fluidcr-kubeflow/jobs/$(TRAINJOB_NAME)` | Shared by the node pods of one TrainJob: request manifest, generation |
| `FLUIDCR_CHECKPOINT_PATH` | `.../$(TRAINJOB_NAME)/node$(NODE_INDEX)/latest.pt` | One directory and launcher lock per node pod |
| `TRAINJOB_NAME`, `NODE_INDEX` | downward API: label `jobset.sigs.k8s.io/jobset-name`, annotation `batch.kubernetes.io/job-completion-index` | Used in the two paths above |
| `FLUIDCR_DISTRIBUTED` | `1` | Several ranks agree on the step boundary; one process stops at once |
| `FRESH_START` | `1` (default) | A new node pod clears its node directory; a restored container never runs the command again. `0` resumes a new pod from the files of an earlier one |
| `FLUIDCR_IMMEDIATE_CHECKPOINT` | `1` (default) | `0`: one process also waits for the next optimizer step |

## Kubeflow Trainer without FluidCR

[without-fluidcr/](without-fluidcr/) runs the same script on the Trainer's own
torch runtime, to see how the Trainer works before FluidCR is added. The
runtime follows the upstream `torch-distributed`; only the image (the upstream
CUDA 13 PyTorch image has no V100 build), the HAMi claim and the NCCL settings
differ.

```bash
cd examples/fluidcr-kubeflow/trainer
kubectl apply -f resource-claim-templates.yaml -f training-script.yaml \
              -f without-fluidcr/training-runtime.yaml -f without-fluidcr/trainjob.yaml
L=jobset.sigs.k8s.io/jobset-name=plain-kf-ddp

# What the Trainer built from the TrainJob
kubectl get trainjob,jobset -n fluidcr-demo
kubectl get jobs,pods,svc -n fluidcr-demo -l $L -o wide
kubectl get jobset -n fluidcr-demo plain-kf-ddp -o yaml     # runtime + TrainJob + PET_* merged

# Inside a node pod: hostname, PET_* variables, torchrun and its rank
P0=$(kubectl get pods -n fluidcr-demo -l $L,batch.kubernetes.io/job-completion-index=0 -o name)
kubectl exec -n fluidcr-demo $P0 -c node -- bash -c 'hostname; env | grep ^PET_; ps -eo pid,ppid,cmd'
kubectl logs -n fluidcr-demo $P0 -f

# Suspend and resume: the pods are deleted, the new ones start from epoch 0
kubectl patch trainjob -n fluidcr-demo plain-kf-ddp --type=merge -p '{"spec":{"suspend":true}}'
kubectl get pods -n fluidcr-demo -l $L
kubectl patch trainjob -n fluidcr-demo plain-kf-ddp --type=merge -p '{"spec":{"suspend":false}}'

# One node pod lost: the Job replaces it, the other rank waits in NCCL
kubectl delete -n fluidcr-demo $(kubectl get pods -n fluidcr-demo -l $L,batch.kubernetes.io/job-completion-index=1 -o name)
kubectl get job -n fluidcr-demo plain-kf-ddp-node-0 -o jsonpath='{.status}'

kubectl delete trainjob -n fluidcr-demo plain-kf-ddp
```

Seen on 2026-11-30 (Trainer v2.4.0):

| Step | Result |
|---|---|
| Create | TrainJob -> JobSet `plain-kf-ddp` -> Job `plain-kf-ddp-node-0` (Indexed, 2 completions, `backoffLimit: 6`, `restartPolicy: OnFailure`) -> pods `node-0-0`, `node-0-1`; headless Service `plain-kf-ddp` (port 29500) |
| Node pod | Hostname `plain-kf-ddp-node-0-0`; `PET_NNODES=2`, `PET_NPROC_PER_NODE=1`, `PET_NODE_RANK=0`, `PET_MASTER_ADDR=plain-kf-ddp-node-0-0.plain-kf-ddp`, `PET_MASTER_PORT=29500`; torchrun is PID 1, the rank its child |
| Suspend at epoch 6, resume | Pods deleted, JobSet suspended; after the resume the new pods train from epoch 0 step 0. The TrainJob condition is `Suspended=False, Resumed` |
| Delete node pod 1 | The Job counts one failure and creates a new pod 1, whose container restarts once (`OnFailure`); rank 0 stays in the collective of the lost rank with no progress. NCCL's timeout (10 min by default, not waited for here) then fails it, and the ranks start over from the image command |

The same three events with FluidCR: `fluidcr-kubeflow checkpoint` first, and
the restore continues from the saved step (see [With FluidCR](#with-fluidcr)).

## Architecture

### Kubeflow Trainer as shipped

A TrainJob names a runtime and the trainer settings (nodes, processes per
node, image, command, args, env); the Trainer controller merges them with the
runtime's JobSet template and its `runtimePatches`, and creates a JobSet. The
torch plugin injects the `PET_*` variables torchrun reads. JobSet creates one
Indexed Job per ReplicatedJob and a headless Service named after the TrainJob,
so node pod 0 is reachable as `<trainjob>-node-0-0.<trainjob>`.

```mermaid
flowchart TB
    U["User, kubectl or Kubeflow SDK<br/>TrainerClient().train()"] -- "create" --> TJ["TrainJob<br/>runtimeRef, trainer: numNodes, numProcPerNode,<br/>image, command, args, env<br/>runtimePatches, suspend"]
    RT["TrainingRuntime /<br/>ClusterTrainingRuntime<br/>mlPolicy.torch + JobSet template"]
    TC["Trainer controller<br/>(kubeflow-system)<br/>torch plugin: PET_NNODES, PET_NPROC_PER_NODE,<br/>PET_NODE_RANK, PET_MASTER_ADDR/PORT"]
    TJ --> TC
    RT -. "template" .-> TC
    TC -- "build, apply" --> JS["JobSet &lt;trainjob&gt;<br/>(jobset-controller)"]
    JS --> SVC["headless Service &lt;trainjob&gt;"]
    JS --> J["Job &lt;trainjob&gt;-node-0<br/>Indexed, parallelism = numNodes"]
    J --> P0["Pod node-0-0<br/>torchrun → rank(s)"]
    J --> P1["Pod node-0-1<br/>torchrun → rank(s)"]
    P0 <-- "c10d rendezvous at node-0-0.&lt;trainjob&gt;:29500,<br/>NCCL collectives" --> P1
```

What the Trainer does with a running job:

| Event | As shipped |
|---|---|
| A node pod fails | The Job counts it against `backoffLimit`; the JobSet fails, or restarts every Job from scratch with `failurePolicy.maxRestarts`. Training starts over unless the script checkpoints itself |
| `spec.suspend: true` (by a user or Kueue) | The Jobs are suspended and their pods deleted; resuming creates new pods that start from the image command |
| Move to other nodes or GPUs | Only by suspending, changing `runtimePatches` (allowed while suspended and inactive) and resuming: a restart from scratch |
| Checkpointing | Left to the script (or to the TrainJob status/initializer features), saved every N steps; the steps since the last save are lost |

### With FluidCR

Nothing in the Trainer, JobSet or the script changes. FluidCR adds a process
tree inside each node pod and a client next to `kubectl`. Teal marks FluidCR,
yellow the processes FluidCR hooks.

```mermaid
flowchart TB
    CLI["fluidcr-kubeflow<br/>(next to kubectl)"]:::fcr
    TJ["TrainJob<br/>+ runtime patch fluidcr.dcnlab.com/restore<br/>(scheduling gate, node)<br/>+ annotation fluidcr.dcnlab.com/checkpoint<br/>(archives, nodes, saved steps)"]
    TC["Trainer controller"] --> JS["JobSet"] --> J["Job node-0 (Indexed)"]
    TJ --> TC
    subgraph POD["Node pod i, container node"]
        L["fluidcr-launcher (PID 1)<br/>lock, park, respawn"]:::fcr
        T["torchrun (Worker)<br/>agent: forward, wait"]:::hooked
        R["rank(s)<br/>optimizer.step hooks,<br/>own file each"]:::hooked
        C["fluidcr-ctrl :8298"]:::fcr
        L -- "spawn, respawn on resume" --> T -- "spawn" --> R
        C -- "SIGUSR1" --> T -- "SIGUSR1" --> R
    end
    J --> POD
    PVC[("shared PVC<br/>jobs/&lt;trainjob&gt;/node&lt;i&gt;/lock<br/>jobs/&lt;trainjob&gt;/node&lt;i&gt;/torchrun/rank&lt;r&gt;/latest.pt")]:::fcr
    R -- "save / load" --> PVC
    L -- "lock" --> PVC
    K["kubelet checkpoint API<br/>CRIU dump"]
    CRIO["CRI-O: restore the container from<br/>checkpoint-restore.crio.io/node"]
    CLI -- "exec: checkpoint --wait, status, resume" --> C
    CLI -- "POST /checkpoint/ns/pod/node" --> K
    CLI -- "suspend, runtime patch, resume,<br/>record the checkpoint" --> TJ
    CLI -- "per gated pod: restore annotation,<br/>node, remove gate" --> POD
    CRIO -. "restored container" .-> POD
    classDef fcr fill:#d8efec,stroke:#00756d,stroke-width:2px,color:#10302d
    classDef hooked fill:#fff4d6,stroke:#a06a00,stroke-width:1px,color:#3a2a00
```

Where FluidCR attaches:

| Part | As shipped | With FluidCR | How |
|---|---|---|---|
| TrainingRuntime | Node command is `torchrun ...` | `fluidcr-launcher torchrun "$@"`; the TrainJob gives only `args` | A runtime of its own (`fluidcr-torch-distributed`) |
| torchrun | Kills every rank when one exits non-zero | On a request, forwards SIGUSR1 to its ranks, waits for all of them, exits 99 | `fluidcr.agent` (the SIGUSR1 handler every FluidCR process has) |
| Ranks | Train | Save at the step agreement (several ranks) or at once (one process), to their own file, then exit 99; resume from it in the respawned torchrun | Optimizer and `init_process_group` hooks, `fluidcr.torchrun`, `fluidcr._safepoint` |
| Node pod | Ends with the job | PID 1 is the launcher: parks at its lock after the ranks exited, the GPU free, ready for a CRIU dump | `fluidcr-launcher` |
| Suspend / resume | Pods deleted, new ones start from the image | Used to replace the pods; the new ones are held by a scheduling gate until each is pointed at its archive | Runtime patch with `schedulingGates`, pod annotation, pod `nodeSelector` |
| JobSet, Jobs, headless Service, PET_* | Unchanged | Unchanged: a restored pod has the same hostname, and its torchrun rendezvouses again at node-0-0 | None |

#### Checkpoint

```mermaid
sequenceDiagram
    autonumber
    participant F as fluidcr-kubeflow
    participant C as fluidcr-ctrl (every node pod)
    participant T as torchrun
    participant R as ranks
    participant L as fluidcr-launcher
    participant K as kubelet (CRIU)
    participant TJ as TrainJob

    F->>C: checkpoint --rank all --wait (all node pods at once)
    C->>T: SIGUSR1
    T->>R: SIGUSR1, then waits for them
    Note over R: one process: save now (after the optimizer step in progress)<br/>several ranks: all-reduce at the next step boundary, then save
    R->>R: save torchrun/rankR/latest.pt, exit 99
    T-->>L: exit 99 once every rank exited 99
    L->>L: lock, park (GPU free)
    C-->>F: parked
    F->>C: status (saved step per rank)
    F->>K: POST /checkpoint/ns/pod/node, per node pod
    K-->>F: archive path on that node
    F->>TJ: annotation fluidcr.dcnlab.com/checkpoint (archive, node, steps per pod hostname)
    Note over F,TJ: the pods stay parked; resume lets them go on, restore replaces them
```

#### Restore

```mermaid
sequenceDiagram
    autonumber
    participant F as fluidcr-kubeflow
    participant TJ as TrainJob / Trainer
    participant JS as JobSet / Job
    participant P as new node pods
    participant N as destination node (CRI-O)

    F->>TJ: suspend
    JS->>JS: Jobs suspended, node pods deleted
    F->>N: copy each archive whose pod changes node (ssh)
    F->>TJ: runtime patch fluidcr.dcnlab.com/restore:<br/>scheduling gate (+ node when the TrainJob pins one)
    Note over F,JS: a Job left with an earlier restore's hostname in its<br/>pod template is deleted; JobSet recreates it from its template
    F->>TJ: resume
    JS->>P: create node pods, held by the gate
    loop each gated pod, matched to its archive by hostname
        F->>P: annotation checkpoint-restore.crio.io/node = archive<br/>nodeSelector hostname = destination, remove the gate
    end
    P->>N: scheduled; the kubelet creates the container
    N->>P: CRI-O restores it from the archive: launcher parked at its lock
    F->>P: status: parked? then resume --all
    P->>P: torchrun respawned, ranks load their files,<br/>rendezvous at node-0-0 again
    F->>P: wait for "resuming from global step N" from every rank
```

Why the gate: the Job controller owns the node pods. A pod created by hand
would be adopted or deleted by it, and a pod the Job creates starts from the
image at once. Held by a scheduling gate, the Job's own pod accepts the
restore annotation and a node first; the annotation is read when the kubelet
creates the container, after scheduling.

Placement rules:

- One destination for all pods (default: where the archives were taken, or
  `--to`): each gated pod gets its node.
- Pods on different nodes (`--place`): the TrainJob must not pin a hostname in
  its pod template (use a preferred node affinity as in
  `trainjob-multi-node.yaml`). A gated pod accepts new `nodeSelector` keys but
  no change of an existing one.
- A TrainJob that pins a hostname itself (`trainjob-single.yaml`) moves as a
  whole: FluidCR's runtime patch replaces the hostname in the template.
- On resume JobSet merges the template's nodeSelector into the Jobs but never
  drops a key, and a Job that ran keeps its pod template immutable. A Job
  still naming a node from an earlier restore is therefore deleted while
  suspended, and JobSet recreates it (no restart is counted).

#### When the save happens

The unit of progress is one weight update (`optimizer.step()`). A checkpoint
always sits between two updates, so weights, optimizer state and data
position agree; the work since the last update is done again after resume.

| Job | Request served | Measured (park, inside the pod) |
|---|---|---|
| 1 node x 1 process | At once, at the next Python instruction of the rank (a CUDA call in flight completes first); inside `optimizer.step()`, when it returns | Parked in 1.0-1.2 s with 2 s and 5 s steps; request to saved 0.34-0.39 s |
| Several ranks | All ranks agree with a 4-byte all-reduce at the next `optimizer.step()` boundary, then save together; stopping one rank anywhere else would leave its peers in a collective | Parked in 1.6-2.8 s for 2 x 1 (steps of ~50 ms) |

The request goes to every node pod; when it reaches one node only, the ranks
of the others learn about it at the all-reduce and signal their own torchrun
before saving, so it waits for them instead of failing on exit code 99.

### On-disk layout

```
/checkpoint/fluidcr-kubeflow/
  dist/fluidcr-<version>-py3-none-any.whl
  jobs/<trainjob>/                      FLUIDCR_CHECKPOINT_DIR
    migration-manifest.json             request (fluidcr-ctrl), removed on resume
    migration-generation                rendezvous generation
    node<i>/                            one per node pod (FLUIDCR_CHECKPOINT_PATH's directory)
      lock                              the launcher parks here
      torchrun/rank<r>/latest.pt        model, optimizer, RNG, step counts, epoch position
      torchrun/rank<r>/latest.pt.meta.json   saved step, read by fluidcr-ctrl status
```

Archives: `/var/lib/kubelet/checkpoints/` on the node a pod was dumped on, and
`~/fluidcr-archives/` of the ssh account on a node they were copied to. They
are not removed.

## Status

Verified on 2026-11-25 on gpu-1 (4x V100) and gpu-3 (RTX 5090), Kubernetes
1.35, CRI-O 1.35 (patched), Trainer v2.4.0, image
`anhvt/kernel-pytorch-gpu:3.2.3-cu128`. Every round resumed at the step it
saved; the multi-node job kept training in lockstep.

| Case | fluidcr | Rounds (resumed at global step) |
|---|---|---|
| 1 x 1, CRIU on gpu-1, then gpu-1 -> gpu-3 (V100 -> RTX 5090), then back | 0.3.16 | 1106, 1480, 1876 |
| Same | 0.3.17 | 157, 199, 235 |
| Restore of a restore, four CRIU generations in a row (gpu-1, gpu-1, gpu-3, gpu-1) | 0.3.16 | 723, 4324, 4503, 4997 |
| 2 x 1 on gpu-1; then rank 0 on a gpu-1 V100 and rank 1 on the gpu-3 RTX 5090 (DDP across nodes and GPU types); then both back on gpu-1 | 0.3.16 | 2522, 2819, 2910 (epoch 22 batch 94) |
| Same | 0.3.17 | 222, 239, 244 |
| 1 x 1 with 5 s steps: park in place, resume | 0.3.16 | parked in 1.2 s, resumed at step 9 |
| Restore with a hostname left in a Job by an earlier restore | 0.3.16 | Job recreated, pods spread over gpu-1 and gpu-3, resumed at 888 |

Several ranks in one node pod (`numProcPerNode: 2`) ran under
`fluidcr-launcher torchrun --nproc_per_node 2` locally on CPU (gloo): a
request to one rank parked both at the same step in 0.4 s and they resumed
from their own files. On the cluster it needs a 2-GPU claim per pod, which a
TrainJob can only ask for with the alpha feature gate (see below).

## Known limitations and future work

High priority:

1. **The restore gate stays in the TrainJob.** Runtime patches change only
   while the TrainJob is suspended, so after a restore FluidCR's patch (the
   scheduling gate) remains. Node pods created later by the Job (a suspend and
   resume by a user or Kueue, a JobSet restart) wait in `SchedulingGated`
   instead of starting over silently; the next checkpoint replaces the patch.
   A small controller that releases such pods (or restores them from the last
   archive, e.g. after a Kueue preemption) would remove this.
2. **GPU claims per TrainJob.** With `TrainJobDynamicResourceAllocation` off,
   a TrainJob cannot change the runtime's claim: the GPU type follows the
   node, and several GPUs per pod need a runtime of their own. With the gate
   on, `resourceClaimsPerNode` and claim patches would allow it, and the
   restore could switch claim templates per destination.
3. **Other runtimes.** Only the torch runtime is covered. `deepspeed-distributed`
   and `mlx` start their ranks through `mpirun` from a launcher pod (the
   ranks are not descendants of the node pod's launcher), `jax`, `xgboost` and
   `torchtune` (LLM fine-tuning with dataset and model initializers) are
   untested. Initializer ReplicatedJobs are not checkpointed.
4. **LR schedulers.** Plain PyTorch does not save schedulers; a chainable
   schedule such as CosineAnnealingLR only looks continuous after resume. A
   general FluidCR gap, visible here because the Trainer examples use one.

Medium priority:

5. **`kubectl get trainjob` shows STATE `Suspended` after a restore.** The
   column is the type of the last condition; after a resume it is
   `Suspended` with status False and reason `Resumed`. `fluidcr-kubeflow
   status` shows the real state.
6. **Kubeflow platform integration.** The Trainer runs standalone; the
   `kubeflow-platform` overlay (TrainJobs from profile namespaces and
   notebooks, Istio sidecars, aggregated RBAC) is untried. A CRIU dump of a
   pod with an Envoy sidecar is a separate question.
7. **Kueue.** Admission, preemption (suspend) and resume of a TrainJob with
   FluidCR's gate are untested.
8. **Archive cleanup and transfer.** Archives stay on the nodes; copies go
   over ssh from where `fluidcr-kubeflow` runs.
9. **Python SDK.** `TrainerClient().train()` builds its own command; using the
   FluidCR runtime from the SDK (only `args`, or a `CustomTrainer` function) is
   untested.

Low priority:

10. The TrainJob's `status.trainerStatus` (progress, metrics) is not fed from
    FluidCR's saved step.
11. Only the last checkpoint is recorded in the TrainJob annotation.
