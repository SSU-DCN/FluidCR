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
  `python /opt/fluidcr/launcher.py python -u /workspace/train.py`,
- env `PYTHONPATH=/opt/fluidcr`, `FLUIDCR_CHECKPOINT_DIR=/checkpoint`,
  `FLUIDCR_CTRL_PORT=8298`,
- annotation `fluidcr.dcnlab.com/injected: "true"`.
