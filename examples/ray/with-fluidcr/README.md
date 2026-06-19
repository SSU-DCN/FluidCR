# FluidCR + Ray Distributed Training — Phase 1 (NCCL drain)

2-rank PyTorch DDP training with **FluidCR checkpoint/migration support**,
deployed via **KubeRay's `RayJob` CR** (Strategy C from
[docs/distributed_training.md](../../../docs/distributed_training.md#52-two-integration-paths)).

This implements **Phase 1**: adding NCCL drain
(`dist.barrier()` + `dist.destroy_process_group()`) to the SIGUSR1 handler
before saving checkpoints, so survivor ranks don't deadlock when a peer
checkpoints.

---

## Why "Strategy C"?

Vanilla Ray Train (`TorchTrainer`) cannot host FluidCR workers because Ray's
GCS marks any actor that misses heartbeats for ~10 s as dead, and FluidCR's
checkpoint protocol involves the worker process exiting (code 99). CRIU
restore takes longer than 10 s, so the actor would be declared dead before
it could rejoin.

**Strategy C**: use Ray as a *deployment shell* only. KubeRay schedules the
pods (head + workers), but each worker container **overrides its command**
to run `fluidcr-launcher python train_ddp.py` directly — bypassing `ray start`.
Workers are KubeRay-managed K8s pods, not Ray cluster members; they do
DDP directly via NCCL.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│  RayJob fluidcr-ddp-ray (namespace: fluidcr-demo)                              │
│                                                                          │
│  ┌────────────────────┐                                                  │
│  │ Head pod           │  Runs `ray start --head`; just sits.             │
│  │  entrypoint: sleep │  Required by RayJob CR, not used for training.   │
│  └────────────────────┘                                                  │
│                                                                          │
│  ┌────────────────────┐    ┌────────────────────┐                        │
│  │ Worker rank-0      │    │ Worker rank-1      │                        │
│  │  label: fluidcr-rank=0│    │  label: fluidcr-rank=1│                        │
│  │  ▼ command OVERRIDE│    │  ▼ command OVERRIDE│                        │
│  │  fluidcr-launcher     │    │  fluidcr-launcher     │                        │
│  │   └─ python train..│◄──►│   └─ python train..│                        │
│  │      DDP rank 0    │NCCL│      DDP rank 1    │                        │
│  │  ctrl REST :8298   │    │  ctrl REST :8298   │                        │
│  │  GPU via DRA       │    │  GPU via DRA       │                        │
│  └─────────┬──────────┘    └─────────┬──────────┘                        │
│            │                          │                                   │
│            │   ┌──────────────────────┘                                   │
│            ▼   ▼                                                          │
│   ┌───────────────────────┐                                              │
│   │ Service fluidcr-master-svc│  Headless; selector fluidcr-rank=0             │
│   │  -> rank-0 pod IP      │  -> stable MASTER_ADDR for NCCL             │
│   └───────────────────────┘                                              │
│                                                                          │
│   ┌────────────────────────────┐                                         │
│   │ PVC (nfs-csi, RWX)         │  /checkpoint/rank0/...                  │
│   │ mounted at /checkpoint     │  /checkpoint/rank1/...                  │
│   └────────────────────────────┘                                         │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## What changed in FluidCR code (Phase 1)

| File | Change |
|---|---|
| [fluidcr/__init__.py](../../../fluidcr/__init__.py) | New `_drain_distributed_for_checkpoint()`; called in `_sigusr1_handler` **before** `save_checkpoint`. Opt-in via `FLUIDCR_DISTRIBUTED=1`. |
| [fluidcr/ctrl.py](../../../fluidcr/ctrl.py) | `_lock_path_for_ppid()` now honors `FLUIDCR_CHECKPOINT_PATH` so per-rank paths on shared NFS work end-to-end. |

The training script (`train_ddp.py` in the ConfigMap) is **plain PyTorch DDP
with zero FluidCR-specific code** — FluidCR is injected transparently via
`fluidcr-launcher` / `sitecustomize.py`.

---

## File layout

```
examples/ray/with-fluidcr/
├── pvc-nfs.yaml                  - RWX PVC on nfs-csi, mount at /checkpoint
├── master-svc.yaml               - Service selecting rank-0 for MASTER_ADDR
├── resource-claim-template.yaml  - DRA: unique GPU claim per pod
├── training-script.yaml          - ConfigMap with train_ddp.py
├── rayjob.yaml                   - RayJob CR: head + 2 worker groups (rank-0, rank-1)
└── README.md
```

---

## Prerequisites

- KubeRay operator installed in the cluster
- `nfs-csi` StorageClass available
- DRA driver `gpu.nvidia.com` (HAMi or similar) + `nvidia-cdi` RuntimeClass
- Namespace `fluidcr-demo` exists
- FluidCR wheel built locally:
  ```bash
  cd /home/ubuntu/projects/FluidCR
  python -m build           # produces dist/fluidcr-*.whl
  ```

---

## Deploy

```bash
# Order matters: PVC, Service, DRA template, ConfigMap, then RayJob.
kubectl apply -f examples/ray/with-fluidcr/pvc-nfs.yaml
kubectl apply -f examples/ray/with-fluidcr/master-svc.yaml
kubectl apply -f examples/ray/with-fluidcr/resource-claim-template.yaml
kubectl apply -f examples/ray/with-fluidcr/training-script.yaml
kubectl apply -f examples/ray/with-fluidcr/rayjob.yaml

# Watch pods come up (1 head + 1 rank-0 + 1 rank-1)
kubectl get pods -n fluidcr-demo -w

# Stream training logs from rank-0 (the one that prints loss)
RANK0=$(kubectl get pod -n fluidcr-demo -l fluidcr-rank=0 -o jsonpath='{.items[0].metadata.name}')
kubectl logs -n fluidcr-demo "$RANK0" -f
```

Expected (after the wheel installs and DDP initialises):

```
[Rank 0/2] init on cuda:0
[Rank 1/2] init on cuda:0
Epoch 0 | Step 0  | Loss 11.0234
Epoch 0 | Step 10 | Loss 10.7821
...
```

---

## Test the checkpoint flow (Phase 1)

Trigger a **coordinated checkpoint** — both ranks must enter the NCCL
barrier together, so fire `fluidcr-ctrl` in parallel:

```bash
RANK0=$(kubectl get pod -n fluidcr-demo -l fluidcr-rank=0 -o jsonpath='{.items[0].metadata.name}')
RANK1=$(kubectl get pod -n fluidcr-demo -l fluidcr-rank=1 -o jsonpath='{.items[0].metadata.name}')

kubectl exec -n fluidcr-demo "$RANK0" -- fluidcr-ctrl checkpoint --all &
kubectl exec -n fluidcr-demo "$RANK1" -- fluidcr-ctrl checkpoint --all &
wait
```

Each worker logs:

```
[FluidCR] Distributed mode: draining NCCL communicator before checkpoint...
[FluidCR] NCCL communicator destroyed cleanly.
[FluidCR] SIGUSR1 received. Saving checkpoint...
[FluidCR] Checkpoint saved.
[FluidCR] Releasing GPU resources...
[FluidCR] Exiting for migration.
[Launcher] Worker exited with code 99
[Launcher] Lock at /checkpoint/rankN/lock. Waiting for controller...
```

Verify checkpoints on shared NFS:

```bash
kubectl exec -n fluidcr-demo "$RANK0" -- ls -la /checkpoint/rank0 /checkpoint/rank1
# Each dir: latest.pt + lock
```

**Resume training** — remove the locks; FluidCR respawns each worker and
sitecustomize.py auto-loads the checkpoint.  With shared NFS storage one
`resume --all` call is enough (it removes locks for **all** ranks at once
because every launcher polls its own lock independently):

```bash
kubectl exec -n fluidcr-demo "$RANK0" -- fluidcr-ctrl resume --all
# Output:
#   /checkpoint/rank0/lock: lock-removed
#   /checkpoint/rank1/lock: lock-removed
```

DDP re-initialises via the same `MASTER_ADDR`; the loss curve should
continue from the saved step on both ranks.

---

## Key env vars (set in `rayjob.yaml` per-rank)

| Var | Value | Purpose |
|---|---|---|
| `RANK` | `0` or `1` (hard-coded per group) | DDP rank |
| `WORLD_SIZE` | `2` | DDP world size |
| `MASTER_ADDR` | `fluidcr-master-svc.fluidcr-demo.svc.cluster.local` | NCCL rendezvous via headless Service |
| `MASTER_PORT` | `29500` | NCCL port |
| `FLUIDCR_DISTRIBUTED` | `1` | Opt-in: enables NCCL drain in SIGUSR1 handler |
| `FLUIDCR_CHECKPOINT_PATH` | `/checkpoint/rank<N>/latest.pt` | Per-rank path on shared NFS |

---

## Why one worker group per rank?

KubeRay names worker pods with random hashes (e.g. `*-worker-rank-0-abcd1`),
so there's no easy way to derive `RANK` from the hostname inside a group of
N replicas. By using **one group per rank** with `replicas: 1`, the rank is
just hard-coded in the group's env section. Scales fine for Phase 1 (2 ranks);
Phase 3's coordinator will handle larger world sizes more elegantly.

---

## Known limitations / next phases

| | Status |
|---|---|
| NCCL drain before save | ✅ Phase 1 (this example) |
| Per-rank checkpoint paths on shared NFS | ✅ via `FLUIDCR_CHECKPOINT_PATH` env (Phase 2 formalises) |
| Coordinator fan-out (auto SIGUSR1 to all pods) | ❌ Phase 3 (`fluidcr-coordinator`) |
| Survivor pause (partial migration) | ❌ Phase 6 |
| CRIU snapshot + cross-node restore | ❌ Out of scope for Phase 1 |

---

## Troubleshooting

**Pods stuck in `Init` for several minutes**: the `pip install` inside the
startup script can take 1–3 minutes the first time. Subsequent restarts on
the same node hit the image cache and are much faster.

**Rank 1 hangs at "waiting for MASTER_ADDR"**: rank-0 pod hasn't reached a
DNS-resolvable state. Check:
```bash
kubectl get pods -n fluidcr-demo -l fluidcr-rank=0
kubectl get endpoints -n fluidcr-demo fluidcr-master-svc
```
The Service needs at least one pod with `fluidcr-rank=0` selected.

**`fluidcr-ctrl checkpoint` hangs on one rank only**: the other rank didn't get
SIGUSR1, so this rank's `dist.barrier()` is still waiting. Always send to
both pods in parallel (`&` + `wait`). Phase 3 introduces `fluidcr-coordinator`
to automate this.

**Stale DRA ResourceClaims**: delete claims from previous runs:
```bash
kubectl delete resourceclaim -n fluidcr-demo \
  -l resource.k8s.io/claim-template-name=fluidcr-ddp-gpu-template
```
