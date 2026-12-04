# Ray Distributed Training — Original (No FluidCR)

Baseline example: GPT-2 trained across **2 GPU workers** using
[Ray Train's TorchTrainer](https://docs.ray.io/en/latest/train/getting-started-pytorch.html).

**No fault tolerance.** If a worker is preempted or crashes, the entire job
must restart from step 0.

---

## Architecture

```
RayJob
│
├── Head pod  (CPU only)
│     └── python train_ddp.py
│           └── ray.init()
│               TorchTrainer.fit()  ──── dispatches train_func() ──────┐
│                                                                       │
├── Worker pod 0  (GPU rank 0)  ◄─────────────────────────────────────┤
│     └── [Ray actor] train_func()                                     │
│           DDP rank 0, NCCL                                           │
│                                                                       │
└── Worker pod 1  (GPU rank 1)  ◄─────────────────────────────────────┘
      └── [Ray actor] train_func()
            DDP rank 1, NCCL
```

`TorchTrainer` automatically handles:
- NCCL process group initialisation across workers
- `DistributedDataParallel` wrapping
- Moving tensors to the correct GPU per rank

---

## Prerequisites

- KubeRay operator installed in the cluster
- Namespace `fluidcr-demo` exists (`kubectl create namespace fluidcr-demo`)
- Image `192.168.40.246:30080/gpu-images/deepspeed:v072_torch112_cu117`
  reachable from the cluster

> **Ray version**: pinned to `ray[train]==2.3.0` for compatibility with the
> deepspeed image (Python 3.8 + pydantic v1).  Ray ≥ 2.6 requires pydantic v2
> which conflicts with pydantic v1 already installed in the conda environment.
> When building a custom image with Ray pre-installed, a newer Ray version can
> be used freely.

---

## How to run

```bash
# 1. Create the namespace (skip if already exists)
kubectl create namespace fluidcr-demo

# 2. Create the GPU ResourceClaimTemplate for worker pods
#    (one template, K8s creates a unique ResourceClaim per pod automatically)
kubectl apply -f examples/ray/original/resource-claim-template.yaml

# 3. Upload the training script as a ConfigMap
kubectl apply -f examples/ray/original/training-script.yaml

# 4. Submit the RayJob
kubectl apply -f examples/ray/original/rayjob.yaml

# 5. Watch progress
kubectl get rayjob ray-ddp-original -n fluidcr-demo -w
kubectl get pods -n fluidcr-demo -w

# 6. Stream logs from the head pod
kubectl logs -n fluidcr-demo -l ray.io/node-type=head -f
```

### Cleanup stale ResourceClaims (if re-deploying)

If a previous run left stale ResourceClaims, worker pods will fail with
`already exists` from HAMi's webhook. Delete them before re-applying:

```bash
kubectl delete resourceclaim -n fluidcr-demo -l resource.k8s.io/claim-template-name=ray-worker-gpu-template
```

---

## Limitation vs FluidCR version

| | Original (this example) | With FluidCR (`examples/ray/with-fluidcr/`) |
|---|---|---|
| Worker crash / preemption | Restart from step 0 | Resume from last checkpoint |
| Live migration | Not supported | Supported via CRIU |
| Code changes to `train_ddp.py` | — | **None** (zero code change) |
| Manifest change | — | `fluidcr-launcher` added to worker command |

---

## HAMi GPU resource

If your cluster uses HAMi for GPU isolation, change the worker resource limit:

```yaml
# rayjob.yaml — workerGroupSpecs.template.spec.containers.resources.limits
limits:
  nvidia.com/vgpu: "1"        # HAMi virtual GPU
  nvidia.com/vgpu-memory: "8192"  # 8 GiB VRAM limit (optional)
```
