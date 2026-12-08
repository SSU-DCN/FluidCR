# FluidCR Operator — Architecture

**Status:** Approved (design) — implementation in progress
**Date:** 2026-06-23
**Author:** Leehun
**Scope:** In-place checkpoint + resume of FluidCR-managed training workloads,
driven by a dedicated `FluidCRMigration` CRD and controller.

---

## 1. Goal & Motivation

FluidCR live-migrates long-running PyTorch training jobs across heterogeneous
GPUs using a two-layer checkpoint:

1. **Application checkpoint** — the FluidCR runtime (launcher + monkey-patched
   payload) dumps model / optimizer state to `/checkpoint` on `SIGUSR1` and then
   blocks on a lock file, leaving the container quiescent.
2. **Container checkpoint** — CRIU snapshots the whole container via the kubelet
   checkpoint API, producing a `.tar` on the host node.

Today this orchestration is performed by an external script (`fluidcr-ctrl`) or
by the `stateful-migration-operator`'s `CheckpointBackup` controller, which is
coupled to image building and a registry. This project delivers a **dedicated,
self-contained FluidCR Operator** that:

- watches a purpose-built `FluidCRMigration` CRD,
- fans out the checkpoint workflow across all pods of a target workload, and
- tracks per-pod and overall progress in the resource status.

The first milestone implemented here is **in-place checkpoint + resume**: the
operator triggers the application checkpoint, takes a CRIU container checkpoint
(`.tar` only — no image build, no registry push), then resumes the workload so
training continues without disruption.

## 2. Scope

### In scope

- A standalone **Go** controller-manager scaffolded with **kubebuilder**, living
  in the `operator/` module of this repository
  (`github.com/lehuannhatrang/fluidcr/operator`).
- A namespaced CRD **`FluidCRMigration`** (group `fluidcr.dcnlab.com`, version
  `v1alpha1`) with a rich `status` subresource for tracking the migration.
- A reconcile workflow that orchestrates, for every eligible pod of the target
  workload: application checkpoint (REST) → container checkpoint (kubelet CRIU)
  → resume (REST).
- Two internal clients: a **kubelet client** (CRIU container checkpoint) and a
  **FluidCR control-API client** (application checkpoint / resume).
- Deployment artifacts (CRD, RBAC, manager Deployment) via kubebuilder
  `config/` + kustomize.

### Out of scope (this milestone)

- Building checkpoint container images or pushing to a registry (explicitly
  dropped vs. the reference `CheckpointBackup` controller).
- Cross-node restore / recreating pods on a different node (full migration).
  The CRD and status are designed to be forward-compatible with this, but the
  restore controller is future work.
- Scheduling / cron-based recurring checkpoints. A `FluidCRMigration` is a
  single-shot operation.

## 3. High-Level Architecture

```
                         ┌──────────────────────────────────────────┐
                         │  FluidCR Operator (single Deployment,      │
                         │  leader-elected controller-manager)        │
                         │                                            │
   FluidCRMigration  ───▶│  FluidCRMigrationReconciler                │
   (CRD object)          │   ├─ resolve workloadRef → pods            │
                         │   ├─ ctrlapi.Client  (REST checkpoint/     │
                         │   │                    resume)             │
                         │   └─ kubelet.Client  (CRIU checkpoint)     │
                         └───────┬───────────────────────┬───────────┘
                                 │                        │
              POST http://<podIP>:<ctrlPort>/checkpoint   │ POST https://<hostIP>:10250
              POST http://<podIP>:<ctrlPort>/resume       │   /checkpoint/{ns}/{pod}/{container}
                                 │                        │
                                 ▼                        ▼
                       ┌───────────────────┐    ┌───────────────────────┐
                       │ Training Pod       │    │ Kubelet (target node)  │
                       │  fluidcr-launcher  │    │  CRIU → writes .tar to │
                       │  + in-pod control  │    │  /var/lib/kubelet/     │
                       │  API (8298)        │    │  checkpoints/          │
                       └───────────────────┘    └───────────────────────┘
```

- **Deployment model:** a single, central controller-manager (not a DaemonSet).
  It reaches each pod's control API over the pod IP and each node's kubelet over
  the node (host) IP, so it does not need `hostPath` mounts or privileged
  access. The CRIU `.tar` is written by the kubelet onto the pod's host node;
  the operator only records its path in status (the user requirement is "write
  the `.tar`", which the kubelet already satisfies).
- **No per-node component:** because the operator never reads or moves the
  `.tar`, it does not need to run on the node that owns the file.

## 4. CRD: `FluidCRMigration`

- **Group / Version / Kind:** `fluidcr.dcnlab.com` / `v1alpha1` /
  `FluidCRMigration` (matches the API group already used by the admission
  webhook).
- **Scope:** Namespaced. The referenced workload must live in the same
  namespace as the `FluidCRMigration`.
- **Subresource:** `status` enabled.

### 4.1 Spec

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `workloadRef.apiVersion` | string | yes | — | e.g. `apps/v1`, `batch/v1`. |
| `workloadRef.kind` | string | yes | — | `Deployment` \| `StatefulSet` \| `Job`. |
| `workloadRef.name` | string | yes | — | Workload name in the CR's namespace. |
| `resume` | *bool | no | `true` | If true, call `/resume` after checkpointing (in-place). |
| `container` | string | no | auto | Container to CRIU-checkpoint. Empty → resolved from the `fluidcr.dcnlab.com/container` annotation, or the sole container. |
| `ctrlPort` | int32 | no | `0` | Override the in-pod control-API port. `0` → read the container's `FLUIDCR_CTRL_PORT` env, else fall back to `8298`. |
| `appCheckpointTimeoutSeconds` | int32 | no | `300` | Timeout for each `/checkpoint` REST call. |
| `kubeletTimeoutSeconds` | int32 | no | `300` | Timeout for each kubelet checkpoint call. |

The controller targets pods that are `Running` and FluidCR-injected
(annotation `fluidcr.dcnlab.com/injected=true`).

### 4.2 Status

| Field | Type | Description |
|-------|------|-------------|
| `phase` | string | `Pending` \| `AppCheckpointing` \| `ContainerCheckpointing` \| `Resuming` \| `Completed` \| `Failed`. |
| `message` | string | Human-readable detail about the current state. |
| `observedGeneration` | int64 | Spec generation last reconciled. |
| `startTime` | *Time | When the workflow started. |
| `completionTime` | *Time | When the workflow reached a terminal phase. |
| `conditions` | []metav1.Condition | Standard conditions (e.g. `Ready`). |
| `pods` | []PodMigrationStatus | Per-pod progress. |

`PodMigrationStatus`:

| Field | Type | Description |
|-------|------|-------------|
| `podName` | string | Target pod name. |
| `nodeName` | string | Node the pod runs on. |
| `podIP` | string | Pod IP used for the control-API calls. |
| `phase` | string | `Pending` \| `AppCheckpointed` \| `ContainerCheckpointed` \| `Resumed` \| `Failed`. |
| `appCheckpointResult` | string | Summary of the REST `/checkpoint` response (e.g. counts of `checkpoint-ready`). |
| `checkpointFiles` | []CheckpointFile | CRIU `.tar` files produced for this pod. |
| `message` | string | Per-pod detail / error. |

`CheckpointFile`:

| Field | Type | Description |
|-------|------|-------------|
| `containerName` | string | Container that was checkpointed. |
| `filePath` | string | Absolute path on the host node, e.g. `/var/lib/kubelet/checkpoints/checkpoint-<ns>_<pod>-<container>-<ts>.tar`. |
| `checkpointTime` | *Time | When the checkpoint was created. |

### 4.3 Printer columns

`Phase` (`.status.phase`), `Workload` (`.spec.workloadRef.name`),
`Pods` (count of `.status.pods`), `Age`.

## 5. Reconcile Workflow

A `FluidCRMigration` is **single-shot**: once it reaches a terminal phase
(`Completed` / `Failed`) for the current spec generation, the controller no
longer acts on it.

```mermaid
sequenceDiagram
    participant R as FluidCRMigration Reconciler
    participant K as Kubernetes API
    participant P as Training Pods (control API :8298)
    participant N as Kubelet (:10250)

    R->>K: Get FluidCRMigration
    R->>K: Resolve workloadRef → list Running, injected pods
    Note over R: phase = AppCheckpointing
    par Fan out to ALL pods concurrently
        R->>P: POST /checkpoint {"all":true}
        P-->>R: results (per-pid checkpoint-ready)
    end
    Note over R: phase = ContainerCheckpointing
    loop For each pod
        R->>N: POST /checkpoint/{ns}/{pod}/{container}
        N-->>R: {"items":["/var/lib/kubelet/checkpoints/...tar"]}
        R->>K: record CheckpointFile in status
    end
    opt resume == true
        Note over R: phase = Resuming
        loop For each pod
            R->>P: POST /resume {"all":true}
            P-->>R: lock removed → worker continues
        end
    end
    Note over R: phase = Completed
```

### 5.1 Phases

1. **Pending → resolve.** Fetch the CR; short-circuit if already terminal for
   this generation. Add the finalizer. Resolve `workloadRef` to its label
   selector, list `Running` + injected pods, and initialize `status.pods`.
2. **AppCheckpointing.** Fan out **concurrently** to every target pod:
   `POST http://<podIP>:<ctrlPort>/checkpoint {"all":true}`. Concurrency is
   **mandatory**, not an optimization: distributed-training ranks block on a
   collective barrier, so if the operator signalled pods sequentially the
   already-signalled rank would hang waiting for ranks not yet signalled, and
   the REST call would never return. All calls share one deadline.
3. **ContainerCheckpointing.** For each pod, call the kubelet CRIU checkpoint
   API for the target container, parse the returned `.tar` path, and record a
   `CheckpointFile` in status. Independent per node, so this may run
   concurrently.
4. **Resuming** (only if `resume=true`). For each pod,
   `POST /resume {"all":true}` to release the lock so the launcher respawns /
   unblocks the worker, which auto-resumes from `/checkpoint`. Idempotent.
5. **Completed / Failed.** Set `completionTime` and the `Ready` condition.

### 5.2 Discovery (zero manual wiring)

For each target pod, the controller derives everything from the
webhook-injected pod spec:

- **Target container:** `spec.container` override → else the
  `fluidcr.dcnlab.com/container` annotation → else the sole container.
- **Control-API port:** `spec.ctrlPort` override → else the target container's
  `FLUIDCR_CTRL_PORT` env value → else `8298`.
- **Pod IP / node IP:** `pod.Status.PodIP` and `pod.Status.HostIP`.

### 5.3 Error handling & safeguards

- **Resume-on-failure:** if the application checkpoint succeeded (workers are
  paused on the lock) but a later step fails, the controller still runs the
  resume step on a best-effort basis before marking the CR `Failed`, so a job
  is never left stuck in a paused state.
- **Finalizer:** `fluidcrmigration.fluidcr.dcnlab.com/finalizer`. If the CR is
  deleted mid-flight while workers are paused, the finalizer triggers a
  best-effort resume during cleanup.
- **Status conflicts:** all status writes use get-modify-update with
  retry-on-conflict (mirrors the reference controller).
- **Re-entrancy:** both the overall phase and per-pod phase are persisted, so a
  controller restart resumes the workflow from where it left off rather than
  re-issuing completed steps.

## 6. Internal Clients

### 6.1 Kubelet client (`internal/kubelet`)

- Endpoint: `POST https://<hostIP>:10250/checkpoint/{namespace}/{pod}/{container}?timeout=<s>`.
- Auth: bearer token read from the in-cluster service account
  (`/var/run/secrets/kubernetes.io/serviceaccount/token`).
- TLS: `InsecureSkipVerify` (the kubelet serving cert is not in the cluster
  trust chain). Mirrors the reference `KubeletClient`.
- Response: JSON `{"items": ["<absolute .tar path>"]}`; the client returns the
  reported path. The `.tar` already lives under `/var/lib/kubelet/checkpoints`
  on the target node — the operator does not copy or read it.

### 6.2 FluidCR control-API client (`internal/ctrlapi`)

- Endpoints: `POST http://<podIP>:<ctrlPort>/checkpoint` and `/resume`.
- Bodies: `{"all": true}` to act on all GPU-using workers in the pod (the
  operator does not enumerate PIDs).
- Response: JSON `{"results": {"<pid>": "<status>"}}`; the client summarizes the
  statuses for the per-pod status field.

## 7. RBAC

The controller's service account is granted:

- `fluidcr.dcnlab.com` `fluidcrmigrations`: `get;list;watch;update;patch`;
  `fluidcrmigrations/status`: `get;update;patch`;
  `fluidcrmigrations/finalizers`: `update`.
- core `pods`: `get;list;watch`.
- core `pods/checkpoint`: `create;patch;proxy` (kubelet checkpoint
  authorization — mirrors the reference controller).
- `apps` `deployments`, `statefulsets` and `batch` `jobs`: `get;list;watch`
  (resolve the workload selector).

Network reachability is assumed from the controller pod to pod IPs and to node
port `10250`.

## 8. Deployment & Config

Standard kubebuilder `config/` (kustomize): generated CRD, RBAC role/binding,
and the manager Deployment with leader election enabled. The manager uses its
in-cluster service-account token for the kubelet calls. The deps are pinned to
match the rest of the repository: Kubernetes `v0.33`, controller-runtime
`v0.21`, Go `1.24`.

## 9. Module Layout

```
operator/
  go.mod                                   # github.com/lehuannhatrang/fluidcr/operator
  PROJECT                                  # kubebuilder metadata
  Makefile                                 # manifests / generate / build / test
  cmd/main.go                              # controller-manager entrypoint
  api/v1alpha1/
    groupversion_info.go
    fluidcrmigration_types.go              # Spec, Status, sub-types
    zz_generated.deepcopy.go               # controller-gen output
  internal/controller/
    fluidcrmigration_controller.go         # reconcile workflow
    suite_test.go                          # envtest bootstrap
    fluidcrmigration_controller_test.go
  internal/kubelet/client.go               # CRIU container checkpoint
  internal/ctrlapi/client.go               # FluidCR REST checkpoint/resume
  config/...                               # CRD, RBAC, manager (kustomize)
```

## 10. Testing Strategy

- **Unit:** `kubelet.Client` (build URL, parse `{"items":[...]}`), `ctrlapi.Client`
  (build request, parse `{"results":{...}}`), and the discovery helpers
  (container / port / IP resolution) against table-driven pod fixtures.
- **Workflow:** an `httptest` fake for both the in-pod control API and the
  kubelet endpoint, asserting the phase transitions and resume-on-failure
  safeguard.
- **Controller:** an envtest suite that creates a `FluidCRMigration` plus fake
  pods/workload and asserts status progression.

## 11. Future Work

- **Full migration:** add a restore path that recreates the workload's pods on a
  target node from the recorded `.tar` (a `FluidCRRestore` CRD or an extension
  of this one). The current status schema already records everything a restore
  step would need (per-pod node, container, `.tar` path).
- **Checkpoint export:** optionally copy the `.tar` off the node into shared
  storage for off-node restore.
