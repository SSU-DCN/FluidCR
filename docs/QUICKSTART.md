# Quickstart — FluidCR Operator

This guide walks through deploying the FluidCR Operator and triggering an
in-place checkpoint + resume of a training workload.

---

## Prerequisites

- A Kubernetes cluster (1.30+) with the FluidCR admission webhook deployed.
  The webhook injects the `fluidcr.dcnlab.com/injected: "true"` annotation and
  the `FLUIDCR_CTRL_PORT` environment variable into managed pods.
- `kubectl` configured against that cluster.
- The kubelet checkpoint feature gate enabled (`ContainerCheckpoint=true`).
  Most distributions enable this by default from 1.30 onward.
- A container image for the operator.  See [BUILD.md](BUILD.md) to build one.

---

## 1. Install the CRD and deploy the operator

```bash
cd operator/

# Install the FluidCRMigration CRD into the cluster.
make install

# Deploy the controller-manager Deployment (namespace: fluidcr-system by default).
export IMG=<registry>/fluidcr-operator:<tag>
make deploy IMG=$IMG
```

Verify the manager is running:

```bash
kubectl -n fluidcr-system get pods
# NAME                                          READY   STATUS    RESTARTS   AGE
# operator-controller-manager-xxxxxxxxx-xxxxx   1/1     Running   0          30s
```

---

## 2. Confirm your workload is injected

The operator only targets pods that are:
- `Running`
- Annotated `fluidcr.dcnlab.com/injected: "true"` (set automatically by the
  admission webhook when the pod's namespace has `fluidcr.dcnlab.com/inject: "true"`)

Check:

```bash
kubectl get pods -n <namespace> -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.metadata.annotations.fluidcr\.dcnlab\.com/injected}{"\n"}{end}'
```

All pods you intend to checkpoint must show `true`.

---

## 3. Create a FluidCRMigration

```yaml
# migration.yaml
apiVersion: fluidcr.dcnlab.com/v1alpha1
kind: FluidCRMigration
metadata:
  name: my-migration
  namespace: <namespace>   # must match the workload's namespace
spec:
  workloadRef:
    apiVersion: apps/v1
    kind: Deployment        # Deployment | StatefulSet | Job
    name: my-training-job
  resume: true              # false = keep workers paused after checkpoint
  # appCheckpointTimeoutSeconds: 300
  # kubeletTimeoutSeconds: 300
```

```bash
kubectl apply -f migration.yaml
```

---

## 4. Watch progress

```bash
kubectl get fluidcrmigrations -n <namespace> -w
# NAME           PHASE                    WORKLOAD           AGE
# my-migration   AppCheckpointing         my-training-job    3s
# my-migration   ContainerCheckpointing   my-training-job    12s
# my-migration   Resuming                 my-training-job    18s
# my-migration   Completed                my-training-job    22s
```

Full detail with per-pod status:

```bash
kubectl describe fluidcrmigration my-migration -n <namespace>
```

The `status.pods` array lists each pod's phase and the path of the CRIU `.tar`
archive written to the node, e.g.:

```
Pods:
  Pod Name:  my-training-job-abc12
  Node Name: node-1
  Pod IP:    10.0.0.5
  Phase:     Resumed
  App Checkpoint Result: 2 checkpoint-ready
  Checkpoint Files:
    Container Name:   trainer
    File Path:        /var/lib/kubelet/checkpoints/checkpoint-default_my-training-job-abc12-trainer-20260624.tar
    Checkpoint Time:  2026-06-24T10:05:32Z
```

---

## 5. Phases reference

| Phase | Meaning |
|-------|---------|
| `Pending` | Waiting for Running, injected pods to appear |
| `AppCheckpointing` | Calling `POST /checkpoint` on all pods concurrently |
| `ContainerCheckpointing` | Calling kubelet CRIU checkpoint on each pod |
| `Resuming` | Calling `POST /resume` on all app-checkpointed pods |
| `Completed` | Workflow succeeded; workload resumed (if `resume: true`) |
| `Failed` | One or more steps failed; see `status.message` and per-pod `message` fields |

If a pod fails the application checkpoint, the CRIU step is skipped for all
pods (a partial checkpoint set is not consistent for distributed training).

If a pod's application checkpoint succeeds but a later step fails, the operator
still calls `/resume` on that pod so the workload is never left paused.

---

## 6. Re-run after a failure

A `FluidCRMigration` is single-shot for a given spec generation.  To retry,
either update any field in `spec` (which bumps the generation and causes the
controller to start fresh) or delete and recreate the resource.

---

## 7. Clean up

```bash
# Remove the migration object (a best-effort resume is issued on delete if
# workers might be paused).
kubectl delete fluidcrmigration my-migration -n <namespace>

# Uninstall the operator and CRD.
make undeploy
make uninstall
```
