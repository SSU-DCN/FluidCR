# Build Guide — FluidCR Operator

All commands are run from the `operator/` directory unless stated otherwise.

## Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Go | 1.24+ | `go version` |
| Docker (or Podman) | any | for `docker-build`; set `CONTAINER_TOOL=podman` to override |
| kubectl | any | must be configured against a cluster for deploy targets |
| make | any | GNU make |

`controller-gen`, `kustomize`, `setup-envtest`, and `golangci-lint` are all
downloaded automatically into `operator/bin/` on first use — no manual installs
required.

---

## Common targets

```
make help          # list all targets with descriptions
```

### Code generation

Run after editing `api/v1alpha1/*_types.go` or any `// +kubebuilder:` markers:

```bash
make manifests     # regenerate CRDs and RBAC role (config/crd/bases/, config/rbac/role.yaml)
make generate      # regenerate DeepCopy methods (zz_generated.deepcopy.go)
```

Never edit the generated files by hand.

### Build the manager binary

```bash
make build         # output: bin/manager
```

The target runs `manifests`, `generate`, `go fmt`, and `go vet` first.

### Run locally (against current kubeconfig context)

```bash
make run
```

The CRDs must already be installed in the cluster (`make install`).

### Run tests

```bash
make test          # unit tests + envtest-based controller tests
```

A coverage report is written to `cover.out`.

### Lint

```bash
make lint          # report lint errors
make lint-fix      # auto-fix where possible
```

---

## Docker image

```bash
# Build
export IMG=<registry>/fluidcr-operator:<tag>
make docker-build IMG=$IMG

# Push
make docker-push IMG=$IMG

# Build + push multi-arch (linux/amd64, linux/arm64, ...)
make docker-buildx IMG=$IMG
```

The Dockerfile uses a two-stage build:
- Builder stage: `golang:1.25` with CGO disabled.
- Final stage: `gcr.io/distroless/static:nonroot` (no shell, runs as UID 65532).

---

## Installer bundle

Generate a single `dist/install.yaml` that contains the CRDs, RBAC, and
manager Deployment — suitable for `kubectl apply -f`:

```bash
make build-installer IMG=$IMG
```

---

## E2E tests

E2E tests require `kind` and a Docker-accessible cluster.  They build and load
the manager image, then run Ginkgo scenarios against it:

```bash
make test-e2e
```

The Kind cluster `operator-test-e2e` is created and torn down automatically.
