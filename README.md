<p align="center" style="width: fit-content; margin: 0 auto; background: white; border-radius: 12px;">
  <img src="docs/logos/fluidcr-logo.png" alt="logo" width="120"/>
</p>

# FluidCR: Transparent AI/ML Workload Migration Across Heterogeneous GPU Environments

[![PyPi](https://img.shields.io/badge/pypi-%23ececec.svg?style=for-the-badge&logo=pypi&logoColor=1f73b7)](https://pypi.org/project/fluidcr/)

FluidCR lets you live-migrate long-running deep learning jobs between GPUs
using CRIU (Checkpoint/Restore in Userspace), **without** requiring any code
changes in your training script. Your existing `for step, batch in
enumerate(dataloader)` loop works as-is -- FluidCR transparently resumes from
the correct batch and step number after migration.

It targets PyTorch today and is structured to support additional backends
(e.g. TensorFlow) in the future.

![Introduce](docs/diagrams/fluidcr-introduce.png)

## Quick Start Guide

Choose one of two workflows below:
- **Workflow A: Manual Wheel Installation** — Build and stage the wheel to NFS, deploy pods manually.
- **Workflow B: Webhook-based Injection** — Deploy an admission webhook that automatically injects FluidCR into opted-in pods via annotation.

### Prerequisite (Both Workflows)

Install the patched versions of CRIU and CRI-O on your cluster nodes:

- **CRIU** (GPU migration support)  
  Repository: [lehuannhatrang/leehun-criu](https://github.com/lehuannhatrang/leehun-criu)  
  Branch: `2026-08-17/fix-nvidia-mount-skip-flag`  
  Follow build and install instructions in the repository README.

- **CRI-O** (restore-from-file support)  
  Repository: [lehuannhatrang/leehun-cri-o](https://github.com/lehuannhatrang/leehun-cri-o)  
  Branch: `2026-08-18/fix-redundant-mount`  
  Install as your Kubernetes container runtime following the repository README.

Also ensure:
- Kubernetes cluster with GPU nodes
- NVIDIA drivers and container runtime configured
- `kubectl` access to the cluster

---

## Workflow A: Manual Wheel Installation

### Step 1: Build and stage the FluidCR wheel

Clone the FluidCR repository and build the distribution package:

```bash
git clone https://github.com/lehuannhatrang/FluidCR.git
cd FluidCR
git checkout anhvt-op
python -m build
```

This generates a `/dist` folder containing the FluidCR wheel. Copy this folder to your NFS shared storage where Kubernetes pods can access it.

### Step 2: Deploy and checkpoint training

Apply the Kubernetes manifests to set up the namespace, resource claims, training script, and training pod:

```bash
kubectl apply -f examples/prod/ns.yaml
kubectl apply -f examples/prod/resource-claim.yaml
kubectl apply -f examples/prod/training-script.yaml
kubectl apply -f examples/prod/training-pod.yaml
```

Wait for the training pod to enter the training state. Then trigger a checkpoint:

```bash
kubectl apply -f examples/prod/fluidcrcheckpoint.yaml
```

### Step 3: Restore training on a different GPU

Apply the restore resource claim and FluidCR restore configuration:

```bash
kubectl apply -f examples/prod/resource-claim-restore.yaml
kubectl apply -f examples/prod/fluidcrrestore.yaml
```

Your training job will resume from the checkpoint on the new GPU, transparent to your training script.

---

## Workflow B: Webhook-based Injection

This workflow uses a Kubernetes mutating admission webhook to automatically inject FluidCR into opted-in pods.

### Step 1: Deploy the FluidCR webhook

Update the image references in `deploy/webhook/deployment.yaml`, then apply the manifests:

```bash
kubectl apply -f deploy/webhook/namespace.yaml
kubectl apply -f deploy/webhook/rbac.yaml
kubectl apply -f deploy/webhook/cert-manager.yaml         # or gen-certs.sh if no cert-manager
kubectl apply -f deploy/webhook/service.yaml
kubectl apply -f deploy/webhook/deployment.yaml
kubectl apply -f deploy/webhook/mutatingwebhookconfiguration.yaml
```

### Step 2: Deploy training pod with injection annotation

Create the namespace and deploy the training pod with the injection annotation:

```bash
kubectl apply -f examples/prod/ns.yaml
kubectl apply -f examples/prod/resource-claim.yaml
kubectl apply -f examples/prod/training-script.yaml
kubectl apply -f examples/prod/whook-training-pod-inject.yaml
```

The webhook automatically injects the FluidCR payload into the container without requiring manual wheel staging.

Wait for the training pod to enter the training state. Then trigger a checkpoint:

```bash
kubectl apply -f examples/prod/fluidcrcheckpoint-whook-pod.yaml
```

### Step 3: Restore training on a different GPU

Apply the restore resource claim and restore pod with the injection annotation:

```bash
kubectl apply -f examples/prod/resource-claim-restore.yaml
kubectl apply -f examples/prod/fluidcrrestore-whook-pod.yaml
```

Your training job will resume from the checkpoint on the new GPU with FluidCR automatically injected by the webhook.

---

## Choosing Between Workflows

| Aspect | Workflow A (Manual) | Workflow B (Webhook) |
|--------|-----------|----------|
| **Setup Complexity** | Simpler | Requires webhook deployment |
| **Scalability** | Per-pod manual wheel staging | Automatic for all opted-in pods |
| **NFS Requirement** | Required for wheel storage | Not required |
| **Per-pod Control** | Manual manifest editing | Annotation-based opt-in |
| **Multi-team** | Difficult to coordinate | Easy namespace-level control |
