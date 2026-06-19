# FluidCR Admission Webhook — Deployment

Installs a mutating admission webhook that transparently injects FluidCR into
opted-in PyTorch pods.

## Prerequisites
- A Kubernetes cluster (>= 1.21 for the `kubernetes.io/metadata.name` label).
- Images built and pushed: `fluidcr-payload` and `fluidcr-webhook`
  (see `Dockerfile.payload` / `Dockerfile.webhook`).
- cert-manager installed (recommended) OR `openssl` + `kubectl` for `gen-certs.sh`.

## Install (cert-manager)
```bash
kubectl apply -f deploy/webhook/namespace.yaml
kubectl apply -f deploy/webhook/rbac.yaml
kubectl apply -f deploy/webhook/cert-manager.yaml
kubectl apply -f deploy/webhook/service.yaml
kubectl apply -f deploy/webhook/deployment.yaml
kubectl apply -f deploy/webhook/mutatingwebhookconfiguration.yaml
```

## Install (no cert-manager)
Apply everything except `cert-manager.yaml`, then run:
```bash
bash deploy/webhook/gen-certs.sh
```

## Enable a namespace
```bash
kubectl label namespace <ns> fluidcr.dcnlab.com/injection=enabled
```

## Opt in/out per pod
Annotations:
- `fluidcr.dcnlab.com/inject: "true"|"false"` — per-pod override.
- `fluidcr.dcnlab.com/command` — explicit original training command to wrap.
- `fluidcr.dcnlab.com/container` — target container (multi-container pods).
- `fluidcr.dcnlab.com/checkpoint-claim` — PVC name to mount at `/checkpoint`.
