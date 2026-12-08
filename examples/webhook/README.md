# FluidCR Webhook Demo

Demonstrates transparent FluidCR injection on a plain PyTorch pod.

```bash
# 1. Create the namespace (already labeled for injection).
kubectl apply -f examples/webhook/namespace.yaml

# 2. Ship the training script as a ConfigMap.
kubectl create configmap fluidcr-demo-train \
  --from-file=train.py=examples/webhook/train.py \
  -n fluidcr-demo --dry-run=client -o yaml | kubectl apply -f -

# 3. Create the plain pod.
kubectl apply -f examples/webhook/training-pod.yaml

# 4. Inspect the mutation the webhook performed.
kubectl get pod fluidcr-demo-train -n fluidcr-demo -o yaml | less
```

Expected after admission:
- an init container `fluidcr-inject`,
- volumes `fluidcr-payload` and `fluidcr-checkpoint`,
- container `command` rewritten to
  `python /opt/fluidcr/bin/fluidcr-launcher python -u /workspace/train.py`,
- env `PYTHONPATH=/opt/fluidcr`, `PATH=/opt/fluidcr/bin:…`,
  `FLUIDCR_CHECKPOINT_DIR=/checkpoint`, `FLUIDCR_CTRL_PORT=8298`,
  `FLUIDCR_REGISTRY_DIR=/tmp/fluidcr-workers`,
- annotation `fluidcr.dcnlab.com/injected: "true"`.

## Trigger a checkpoint

Because the pod runs under the package launcher (`fluidcr-launcher`), each
worker registers itself, so the CLI tools work directly inside the container:

```bash
kubectl exec -it fluidcr-demo-train -n fluidcr-demo -- fluidcr-ctrl checkpoint --rank all
# resume after the external controller has snapshotted:
kubectl exec -it fluidcr-demo-train -n fluidcr-demo -- fluidcr-ctrl resume --all
```
