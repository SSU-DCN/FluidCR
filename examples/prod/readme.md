# FluidCR prod example: GPU checkpoint / restore (live migration)

End-to-end demo that trains a small GPT-2 model on one physical GPU, checkpoints
the running container with CRIU (via the CRI-O kubelet checkpoint API), and
restores the process on a **different** physical GPU.

Namespace: `fluidcr-demo`. Run all commands from this directory.

## Files

| File | Role |
|------|------|
| `ns.yaml` | Namespace `fluidcr-demo`. |
| `resource-claim.yaml` | DRA ResourceClaim pinning the SOURCE GPU (device `gpu-1`, UUID `GPU-8b22cd1c...`). |
| `training-script.yaml` | ConfigMap holding `train.py`. |
| `training-pod.yaml` | Training pod `fluidcr-train-pip` (container `trainer`). |
| `checkpoint-pod.sh` | Triggers a checkpoint of the running container. |
| `resource-claim-restore.yaml` | DRA ResourceClaim pinning the TARGET GPU (device `gpu-3`, UUID `GPU-e92160ac...`). |
| `restore-pod.yaml` | Restore pod `fluidcr-restore-demo`. |

`training-pod.yaml` and `restore-pod.yaml` MUST use the same container image,
otherwise CRIU restore fails (the restored memory image references the original
rootfs and its libraries).

## 1. Start training on the source GPU

```bash
kubectl apply -f ns.yaml
kubectl apply -f resource-claim.yaml
kubectl apply -f training-script.yaml
kubectl apply -f training-pod.yaml
kubectl logs -f -n fluidcr-demo fluidcr-train-pip
```

Wait until the training loop is printing steps (`Step N | Loss ...`).

## 2. Checkpoint the running container

```bash
./checkpoint-pod.sh
```

This freezes container `trainer` and writes a NEW archive under
`/var/lib/kubelet/checkpoints/` named
`checkpoint-fluidcr-train-pip_fluidcr-demo-trainer-<TIMESTAMP>.tar`.
The source container keeps running (checkpoint is non-destructive by default).

Show the archive that was just created:

```bash
sudo ls -t /var/lib/kubelet/checkpoints/ | head -1
```

## 3. Restore on the target GPU

IMPORTANT: every checkpoint produces a new timestamped `.tar`. Before applying,
update the annotation in `restore-pod.yaml` so it points to the archive from
step 2:

```yaml
annotations:
  checkpoint-restore.crio.io/trainer: "/var/lib/kubelet/checkpoints/checkpoint-fluidcr-train-pip_fluidcr-demo-trainer-<TIMESTAMP>.tar"
```

Then apply:

```bash
kubectl apply -f resource-claim-restore.yaml
kubectl apply -f restore-pod.yaml
kubectl logs -f -n fluidcr-demo fluidcr-restore-demo
```

The process resumes from the checkpoint on the target GPU and continues training
from the step where it was checkpointed.

## Notes

- On restore, the container `args` (`pip install` / `fluidcr-launcher`) are NOT
  re-executed; CRIU resumes the process from its memory image.
- The restore pod must be scheduled on the same node that holds the `.tar`
  (single-node cluster here, so this is automatic).
- For a true migration, delete the source pod after a successful restore so it
  stops occupying the source GPU:
  ```bash
  kubectl delete -f training-pod.yaml
  ```
