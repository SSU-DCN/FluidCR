# FluidCR Admission Webhook — Design

**Status:** Approved (design) — ready for implementation plan
**Date:** 2026-06-19
**Author:** Leehun
**Related diagram:** [`docs/diagrams/admission-webhook.mmd`](../../diagrams/admission-webhook.mmd)

---

## 1. Goal & Motivation

FluidCR live-migrates long-running PyTorch training jobs across heterogeneous
GPUs using CRIU, **without any code change** to the user's training script. The
runtime works by:

- running the training process under `launcher.py` (the supervisor that handles
  the checkpoint / respawn loop), and
- injecting `sitecustomize.py` + the `fluidcr/` package via `PYTHONPATH` so
  Python auto-loads the monkey-patching payload into the worker.

Today this wiring is **manual**: users must rewrite their pod command to
`fluidcr-launcher python -u train.py`, and either `pip install fluidcr` inside
the container or mount a pre-built wheel. This is error-prone and leaks FluidCR
details into every workload manifest.

**This project delivers a mutating admission webhook** that performs the wiring
automatically at pod-creation time. A user submits a *plain* PyTorch pod (a
normal `train.py`, a normal image, a normal command) and opts in with one
label/annotation. The webhook transparently turns it into a FluidCR-managed pod.

This implements the workflow in `docs/diagrams/admission-webhook.mmd`:

1. Add a shared volume.
2. Add an init container that stages the FluidCR library into that volume.
3. Overwrite the main container entrypoint to wrap it with the launcher.
4. Inject environment variables.

---

## 2. Scope

### In scope

- A standalone **Go** mutating admission webhook, self-contained in the FluidCR
  repository. FluidCR owns the full injection logic.
- A small **FluidCR payload OCI image** (launcher + sitecustomize + `fluidcr/`)
  consumed by the injected init container.
- Deployment artifacts: Deployment, Service, `MutatingWebhookConfiguration`,
  RBAC, and TLS bootstrap (cert-manager primary, self-signed script fallback).
- An end-to-end **demo**: a vanilla PyTorch `train.py` and a plain pod manifest
  that becomes FluidCR-managed purely via the webhook.
- Unit tests for the mutation logic (table-driven), optional envtest.

### Out of scope (this iteration)

- The migration controller, kubelet checkpoint API, and CRIU/CRI-O integration
  (these already exist elsewhere and are triggered out-of-band).
- A validating webhook.
- Automatic GPU provisioning (DRA `resourceClaims`, `runtimeClassName`). The
  user's pod manifest continues to declare GPU resources itself.

---

## 3. Key Decisions (locked)

| Decision | Choice |
|---|---|
| Language & location | **Go**, new self-contained webhook in the FluidCR repo (`webhook/` Go module). |
| Library delivery | **Payload image + init-container copy** (no runtime `pip install`). |
| Opt-in mechanism | **Namespace label + pod annotation override** (Istio-style, both directions). |
| Entrypoint rewrite | **Hybrid**: command annotation → existing `command`/`args` → skip + warn. |
| Checkpoint storage | Webhook ensures `/checkpoint` exists (emptyDir default; PVC via annotation). |
| Failure policy | `Ignore` (never block pod creation). |
| Webhook framework | `controller-runtime` admission server + cached client (reads namespace labels). |

---

## 4. Naming Convention

All FluidCR knobs use the `fluidcr.dcnlab.com/` prefix (consistent with the
sibling `migration.dcnlab.com` operator).

### Labels (on Namespace)

| Label | Values | Meaning |
|---|---|---|
| `fluidcr.dcnlab.com/injection` | `enabled` | Inject all eligible pods in this namespace by default. |

### Annotations (on Pod)

| Annotation | Example | Meaning |
|---|---|---|
| `fluidcr.dcnlab.com/inject` | `"true"` / `"false"` | Per-pod override. `false` opts out even if the namespace is enabled; `true` opts in even if the namespace is not labeled. |
| `fluidcr.dcnlab.com/command` | `"python -u /workspace/train.py"` | Explicit original training command to wrap (shell-split). Highest priority. |
| `fluidcr.dcnlab.com/container` | `"trainer"` | Which container to wrap when the pod has more than one container. |
| `fluidcr.dcnlab.com/checkpoint-claim` | `"fluidcr-ckpt-pvc"` | Mount this existing PVC at `/checkpoint` instead of an emptyDir (needed for cross-node migration). |
| `fluidcr.dcnlab.com/injected` | `"true"` | **Written by the webhook** to mark a pod as already mutated (idempotency guard). |

---

## 5. Architecture

```
                            (1) CREATE Pod (AdmissionReview)
   kube-apiserver  ───────────────────────────────────────────▶  FluidCR Webhook
        ▲                                                         (controller-runtime
        │                                                          admission server,
        │   (2) JSONPatch response                                 reads ns labels via
        └─────────────────────────────────────────────────────    cached client)
                                                                          │
   Resulting (mutated) Pod, scheduled by kubelet:                         │ pure fn:
   ┌───────────────────────────────────────────────┐                     ▼
   │ initContainer: fluidcr-inject                  │            buildPatches(pod) -> []patch
   │   image: fluidcr-payload:<ver>                 │
   │   cmd: cp -a /opt/fluidcr/. /fluidcr/          │
   │   mounts: fluidcr-payload -> /fluidcr          │
   ├───────────────────────────────────────────────┤
   │ container: trainer (user's image)              │
   │   command: python /opt/fluidcr/launcher.py \   │
   │            <original argv...>                  │
   │   env: PYTHONPATH=/opt/fluidcr, FLUIDCR_*      │
   │   mounts: fluidcr-payload  -> /opt/fluidcr (ro)│
   │           fluidcr-checkpoint -> /checkpoint    │
   ├───────────────────────────────────────────────┤
   │ volumes: fluidcr-payload (emptyDir)            │
   │          fluidcr-checkpoint (emptyDir | PVC)   │
   └───────────────────────────────────────────────┘
```

The webhook is a **pure transformation** of the incoming pod object plus the
incoming namespace's labels. It needs no other cluster state, which keeps the
core logic (`buildPatches`) easily unit-testable.

---

## 6. Components

### 6.1 FluidCR payload image (`Dockerfile.payload`)

A minimal image whose sole job is to carry the **installed** FluidCR package so
the init container can copy it out. It is built **multi-stage**:

- **Build stage** (`python:<ver>-slim`): `pip install --target=/opt/fluidcr .`,
  rewrite the generated console-script shebangs to `#!/usr/bin/env python`, and
  `python -m compileall` the sources. This yields, under `/opt/fluidcr`:
  - `fluidcr/` (the full package, with precompiled `__pycache__/*.pyc`)
  - `sitecustomize.py`
  - `bin/fluidcr-launcher`, `bin/fluidcr-ctrl` (console scripts)
- **Runtime stage** (`busybox`): copies `/opt/fluidcr` out of the build stage.
  The init container only needs `sh` + `cp`, so the shipped image stays ~5 MB.

It does **not** contain PyTorch — torch lives in the user's training image.
Tagged `fluidcr-payload:<version>` matching the `fluidcr` package version.

Two reasons this matters (both reported in practice):

1. **Console scripts.** The main container can run `fluidcr-launcher` /
   `fluidcr-ctrl` directly (the webhook puts `/opt/fluidcr/bin` on `PATH`).
2. **The package launcher, not the legacy script.** The repo's top-level
   `launcher.py` is a legacy supervisor with no worker registry and no control
   API. The console script invokes `fluidcr.launcher`, which registers each
   worker PID (so `fluidcr-ctrl checkpoint --all` can find it) and starts the
   in-container REST control API. The webhook therefore wraps with
   `fluidcr-launcher`, never `python /opt/fluidcr/launcher.py`.

The init container runs:

```sh
cp -a /opt/fluidcr/. /fluidcr/
```

copying the install onto the shared emptyDir that the main container mounts at
`/opt/fluidcr`.

> Rationale (vs. `pip install` at runtime): hermetic, version-pinned, fast,
> works air-gapped, and matches the diagram's "Save FluidCR Lib to Shared
> Volume" step.

### 6.2 Webhook server (`webhook/` Go module)

```
webhook/
  go.mod                          # module github.com/lehuannhatrang/fluidcr/webhook
  cmd/webhook/main.go             # controller-runtime manager + webhook server registration
  internal/inject/
    constants.go                  # label/annotation keys, volume/container names, defaults
    mutator.go                    # PodMutator.Handle(); decode, gate, marshal patches
    patch.go                      # buildPatches(pod, nsEnabled) -> []jsonpatch op  (pure)
    patch_test.go                 # table-driven unit tests
```

- `PodMutator.Handle` decodes the pod, evaluates the opt-in gate, calls
  `buildPatches`, and returns `admission.PatchResponseFromRaw` (or
  `admission.Allowed(reason)` when skipping).
- `buildPatches` is a **pure function** (no I/O) so it is unit-testable in
  isolation. Whether the namespace is enabled is passed in as a bool computed by
  `Handle` (via the cached client read of the namespace's labels).
- Webhook path: `/mutate-v1-pod`. Server port `9443` (controller-runtime
  default).

### 6.3 Deployment artifacts (`deploy/webhook/`)

- `deployment.yaml` — webhook Deployment (2 replicas for HA), namespace
  `fluidcr-system`.
- `service.yaml` — Service `fluidcr-webhook`, `443 -> 9443`.
- `rbac.yaml` — ServiceAccount + ClusterRole granting `get;list;watch` on
  `namespaces` only (no write access anywhere).
- `mutatingwebhookconfiguration.yaml` — rule on `CREATE pods`, `failurePolicy:
  Ignore`, `sideEffects: None`, `reinvocationPolicy: Never`, and a
  `namespaceSelector` that **excludes** system namespaces
  (`kube-system`, `kube-node-lease`, `fluidcr-system`).
- `cert-manager.yaml` — Issuer + Certificate; CA bundle wired into the webhook
  config via the `cert-manager.io/inject-ca-from` annotation. **Recommended.**
- `gen-certs.sh` — fallback that mints a self-signed CA + server cert, stores
  them in a Secret, and patches `caBundle` for clusters without cert-manager.
- `Dockerfile.webhook` — multi-stage build of the webhook server binary.

### 6.4 Demo (`examples/webhook/`)

- `train.py` — a **plain** PyTorch training loop
  (`for step, batch in enumerate(dataloader): ...`), zero FluidCR references.
- `training-pod.yaml` — a normal pod (image + `command: ["python",
  "/workspace/train.py"]`) carrying only the FluidCR opt-in annotation. After
  admission, `kubectl get pod -o yaml` shows the injected init container, shared
  volume, wrapped entrypoint, and FluidCR env vars.

---

## 7. Mutation Logic (detailed)

### 7.1 Opt-in gate (in `Handle`)

Compute `shouldInject`:

1. If pod annotation `fluidcr.dcnlab.com/inject == "false"` → **skip**.
2. Else if pod annotation `fluidcr.dcnlab.com/inject == "true"` → **inject**.
3. Else if the pod's namespace has label
   `fluidcr.dcnlab.com/injection == "enabled"` → **inject**.
4. Else → **skip**.

Additional guards that cause a skip (return `admission.Allowed`):

- Pod already has annotation `fluidcr.dcnlab.com/injected == "true"`, **or**
  already contains a volume/init container named `fluidcr-*` → **idempotent
  skip** (prevents double injection on pod re-creation).

### 7.2 Target container selection

- If `fluidcr.dcnlab.com/container` annotation is set → that container.
- Else if the pod has exactly one container → that container.
- Else (multiple containers, no annotation) → **skip + warn** (ambiguous which
  one to wrap).

### 7.3 Resolve the original command (hybrid)

In priority order:

1. Annotation `fluidcr.dcnlab.com/command` present → shell-split it into argv.
2. Else target container has explicit `command` and/or `args` → original argv =
   `command + args`.
3. Else (relies on the image's `ENTRYPOINT`/`CMD`, unknown to the webhook) →
   **skip + warn**, pod is still admitted unmodified.

### 7.4 Patches emitted

Given a resolved original argv `O = [o0, o1, ...]` and the target container index
`i`:

1. **Shared payload volume**
   - add volume `fluidcr-payload` (`emptyDir: {}`) to `/spec/volumes`.
   - add volumeMount `{name: fluidcr-payload, mountPath: /opt/fluidcr, readOnly:
     true}` to the target container.
2. **Init container** `fluidcr-inject`
   - image: the configured payload image (`--payload-image` flag / env).
   - command: `["sh", "-c", "cp -a /opt/fluidcr/. /fluidcr/"]`.
   - volumeMount: `{name: fluidcr-payload, mountPath: /fluidcr}` (read-write).
   - appended to `/spec/initContainers` (created if absent).
3. **Entrypoint rewrite** on the target container
   - `command = ["python", "/opt/fluidcr/bin/fluidcr-launcher"] + O`
     (the package launcher console script, run via `python` so it does not
     depend on the copied file's exec bit/shebang).
   - `args = []` (cleared — everything now lives in `command`).
4. **Environment variables** on the target container (each added only if not
   already set by the user)
   - `PYTHONPATH=/opt/fluidcr` (prepended if PYTHONPATH already present)
   - `PATH=/opt/fluidcr/bin:<…>` (prepended to a user-set PATH, else a sensible
     default covering conda/Debian images) so `fluidcr-launcher`/`fluidcr-ctrl`
     are runnable interactively.
   - `FLUIDCR_CHECKPOINT_DIR=/checkpoint`
   - `FLUIDCR_CTRL_PORT=8298`
   - `FLUIDCR_REGISTRY_DIR=/tmp/fluidcr-workers` (pod-local worker registry, kept
     off the possibly-shared checkpoint volume so entries never collide).
5. **Checkpoint volume** (only if the target container has nothing mounted at
   `/checkpoint`)
   - if annotation `fluidcr.dcnlab.com/checkpoint-claim` set → volume
     `fluidcr-checkpoint` with `persistentVolumeClaim.claimName = <value>`.
   - else → volume `fluidcr-checkpoint` (`emptyDir: {}`).
   - add volumeMount `{name: fluidcr-checkpoint, mountPath: /checkpoint}`.
6. **Idempotency marker**
   - set annotation `fluidcr.dcnlab.com/injected: "true"`.

> **Why `command` wrapping works for the worker:** the package launcher
> (`fluidcr/launcher.py:_build_env`) prepends `/opt/fluidcr/fluidcr` to
> `PYTHONPATH` for the child it spawns; combined with the container-level
> `PYTHONPATH=/opt/fluidcr`, Python's `sitecustomize` mechanism auto-loads
> `fluidcr` into the worker. The launcher also calls `register_worker_pid()` and
> `ensure_api_server_started()`, which is what makes `fluidcr-ctrl checkpoint
> --all` and the REST control API work — the legacy top-level `launcher.py` does
> neither, which is why wrapping with it left the worker registry empty.

### 7.5 Worked example

**Input pod (user-authored):**

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: gpt2-train
  namespace: fluidcr-demo            # labeled fluidcr.dcnlab.com/injection=enabled
spec:
  containers:
  - name: trainer
    image: registry/deepspeed:v072_torch112_cu117
    command: ["python", "-u", "/workspace/train.py"]
    volumeMounts:
    - { name: workspace, mountPath: /workspace }
  volumes:
  - name: workspace
    configMap: { name: train-script }
```

**After mutation (conceptual result):**

```yaml
spec:
  initContainers:
  - name: fluidcr-inject
    image: fluidcr-payload:0.3.3
    command: ["sh", "-c", "cp -a /opt/fluidcr/. /fluidcr/"]
    volumeMounts:
    - { name: fluidcr-payload, mountPath: /fluidcr }
  containers:
  - name: trainer
    image: registry/deepspeed:v072_torch112_cu117
    command: ["python", "/opt/fluidcr/bin/fluidcr-launcher", "python", "-u", "/workspace/train.py"]
    env:
    - { name: PYTHONPATH, value: /opt/fluidcr }
    - { name: PATH, value: "/opt/fluidcr/bin:/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" }
    - { name: FLUIDCR_CHECKPOINT_DIR, value: /checkpoint }
    - { name: FLUIDCR_CTRL_PORT, value: "8298" }
    - { name: FLUIDCR_REGISTRY_DIR, value: /tmp/fluidcr-workers }
    volumeMounts:
    - { name: workspace, mountPath: /workspace }
    - { name: fluidcr-payload, mountPath: /opt/fluidcr, readOnly: true }
    - { name: fluidcr-checkpoint, mountPath: /checkpoint }
  volumes:
  - { name: workspace, configMap: { name: train-script } }
  - { name: fluidcr-payload, emptyDir: {} }
  - { name: fluidcr-checkpoint, emptyDir: {} }
metadata:
  annotations:
    fluidcr.dcnlab.com/injected: "true"
```

---

## 8. Error Handling

- **Decode failure** → `admission.Errored(400, err)`. With `failurePolicy:
  Ignore`, the API server proceeds with the original pod, so a webhook bug can
  never block scheduling.
- **Namespace read failure** (cached client) → log and treat as
  "namespace not enabled"; the pod annotation can still force injection.
- **Any skip condition** (opt-out, already injected, ambiguous container,
  unknown command) → `admission.Allowed(reason)`; the reason is logged for
  observability.
- All decisions are logged with pod name + namespace at INFO, with details at
  V(1).

---

## 9. Testing Strategy

### 9.1 Unit tests (primary) — `internal/inject/patch_test.go`

`buildPatches` is pure, so tests construct a `*corev1.Pod`, call `buildPatches`,
apply the resulting JSON patch to the pod JSON, and assert on the result. Cases:

- Single container, explicit `command` → wrapped correctly, all volumes/env/init
  present.
- `command` annotation present → overrides existing `command`.
- No command + no annotation → no patch (skip).
- Multiple containers + `container` annotation → only that one wrapped.
- Multiple containers, no annotation → skip.
- Already injected (marker annotation / `fluidcr-*` volume present) → no patch.
- Opt-out annotation `inject=false` → no patch (gate level).
- Pod already mounts `/checkpoint` → no checkpoint volume added.
- `checkpoint-claim` annotation → PVC-backed checkpoint volume.
- User already set `PYTHONPATH` → value prepended, not clobbered.

### 9.2 Integration (optional) — envtest

Use controller-runtime `envtest` to stand up an API server, register the webhook
and `MutatingWebhookConfiguration`, create pods, and assert the admitted result.
Gated as optional because it requires the envtest binaries.

---

## 10. Deployment & Operations

1. Build & push images: `fluidcr-payload:<ver>` and the webhook server image.
2. `kubectl create namespace fluidcr-system`.
3. Install TLS: apply `cert-manager.yaml` (or run `gen-certs.sh`).
4. Apply `rbac.yaml`, `deployment.yaml`, `service.yaml`,
   `mutatingwebhookconfiguration.yaml`.
5. Label a workload namespace:
   `kubectl label ns fluidcr-demo fluidcr.dcnlab.com/injection=enabled`.
6. Apply `examples/webhook/training-pod.yaml`; verify injection with
   `kubectl get pod gpt2-train -o yaml`.

Observability: webhook logs every admission decision; `/healthz` and `/readyz`
probes back the Deployment.

---

## 11. Open Questions / Future Work

- Multi-worker pods (the dev example runs two launchers in one container via a
  shell script). The command-annotation path can express a single launcher; a
  multi-launcher shell wrapper remains the user's responsibility for now.
- Reinvocation: if other webhooks mutate the pod after us, `reinvocationPolicy:
  Never` plus the idempotency guard keeps behavior predictable; revisit if
  ordering issues appear.
- A future validating webhook could reject obviously-misconfigured opt-in pods
  (e.g. enabled but no resolvable command) instead of silently skipping.
