# FluidCR Admission Webhook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Go mutating admission webhook (in the FluidCR repo) that transparently injects FluidCR (shared volume + init container + entrypoint rewrite + env vars) into opted-in PyTorch pods, plus the payload image, deploy manifests, and an end-to-end demo.

**Architecture:** A `controller-runtime` admission server in a self-contained `webhook/` Go module. The core `Mutate(pod, nsEnabled, payloadImage)` is a **pure function** that mutates the pod struct in place; the handler computes the diff via `admission.PatchResponseFromRaw`. A minimal `fluidcr-payload` OCI image carries the Python sources; an injected init container copies them into a shared `emptyDir` the main container mounts at `/opt/fluidcr`.

**Tech Stack:** Go 1.24, sigs.k8s.io/controller-runtime v0.21.0, k8s.io/api v0.33.0, github.com/google/shlex; Docker (busybox payload image, distroless webhook image); Kubernetes `MutatingWebhookConfiguration` + cert-manager.

**Spec:** [`docs/superpowers/specs/2026-06-19-fluidcr-admission-webhook-design.md`](../specs/2026-06-19-fluidcr-admission-webhook-design.md)

---

## File Structure

```
webhook/
  go.mod                         # module github.com/lehuannhatrang/fluidcr/webhook
  go.sum
  cmd/webhook/main.go            # manager + webhook server wiring
  internal/inject/
    constants.go                 # label/annotation keys, names, defaults
    mutate.go                    # pure: gating, container/command resolution, struct mutation
    mutate_test.go               # table-driven unit tests for Mutate + helpers
    webhook.go                   # PodMutator.Handle + namespaceEnabled (controller-runtime glue)
    webhook_test.go              # Handle tests with fake client + raw AdmissionReview
Dockerfile.payload               # fluidcr-payload image (launcher + sitecustomize + fluidcr/)
Dockerfile.webhook               # webhook server image (multi-stage, distroless)
deploy/webhook/
  namespace.yaml
  rbac.yaml
  deployment.yaml
  service.yaml
  mutatingwebhookconfiguration.yaml
  cert-manager.yaml
  gen-certs.sh
  README.md
examples/webhook/
  namespace.yaml
  train.py                       # plain PyTorch, zero FluidCR references
  training-script-configmap.yaml
  training-pod.yaml              # plain pod + opt-in annotation
  README.md
```

**Assumptions (documented):** the user's training image has `python` on `PATH` (matches existing FluidCR examples). The payload image base (`busybox`) provides `sh` and `cp -a`.

---

## Task 1: Bootstrap the webhook Go module + constants

**Files:**
- Create: `webhook/go.mod`
- Create: `webhook/internal/inject/constants.go`

- [ ] **Step 1: Create `webhook/go.mod`**

```
module github.com/lehuannhatrang/fluidcr/webhook

go 1.24.0

require (
	github.com/google/shlex v0.0.0-20191202100458-e7afc7fbc510
	k8s.io/api v0.33.0
	k8s.io/apimachinery v0.33.0
	k8s.io/client-go v0.33.0
	sigs.k8s.io/controller-runtime v0.21.0
)
```

- [ ] **Step 2: Create `webhook/internal/inject/constants.go`**

```go
// Package inject contains the FluidCR pod-mutation logic for the admission webhook.
package inject

const group = "fluidcr.dcnlab.com"

// Namespace label that enables injection for eligible pods by default.
const (
	NamespaceLabel      = group + "/injection"
	NamespaceLabelValue = "enabled"
)

// Pod annotations recognised by the webhook.
const (
	AnnInject          = group + "/inject"           // "true" | "false" (per-pod override)
	AnnCommand         = group + "/command"          // shell-split original training command
	AnnContainer       = group + "/container"        // target container name (multi-container pods)
	AnnCheckpointClaim = group + "/checkpoint-claim" // PVC name to mount at /checkpoint
	AnnInjected        = group + "/injected"         // marker written by the webhook
)

// Names of the objects the webhook injects.
const (
	PayloadVolumeName    = "fluidcr-payload"
	CheckpointVolumeName = "fluidcr-checkpoint"
	InitContainerName    = "fluidcr-inject"
)

// Mount paths.
const (
	PayloadMountPath    = "/opt/fluidcr" // shared payload volume in the main container
	PayloadStagePath    = "/fluidcr"     // shared payload volume in the init container
	CheckpointMountPath = "/checkpoint"
)

// LauncherPath is the launcher entrypoint inside the payload mount.
const LauncherPath = PayloadMountPath + "/launcher.py"

// Default env values injected into the main container.
const DefaultCtrlPort = "8298"
```

- [ ] **Step 3: Download modules and verify the package compiles**

Run: `cd webhook && go mod tidy && go build ./...`
Expected: creates `go.sum`, builds with no errors (the package has no other files yet, so it builds an empty package).

- [ ] **Step 4: Commit**

```bash
git add webhook/go.mod webhook/go.sum webhook/internal/inject/constants.go
git commit -m "feat(webhook): bootstrap go module and injection constants"
```

---

## Task 2: Gating + container/command resolution (pure, TDD)

**Files:**
- Create: `webhook/internal/inject/mutate.go`
- Test: `webhook/internal/inject/mutate_test.go`

- [ ] **Step 1: Write failing tests for gating and resolution**

Create `webhook/internal/inject/mutate_test.go`:

```go
package inject

import (
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

func podWith(annotations map[string]string, containers ...corev1.Container) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Annotations: annotations},
		Spec:       corev1.PodSpec{Containers: containers},
	}
}

func ctr(name string, command, args []string) corev1.Container {
	return corev1.Container{Name: name, Image: "img", Command: command, Args: args}
}

func TestShouldInject(t *testing.T) {
	tests := []struct {
		name      string
		ann       map[string]string
		nsEnabled bool
		want      bool
	}{
		{"annotation true wins over disabled ns", map[string]string{AnnInject: "true"}, false, true},
		{"annotation false wins over enabled ns", map[string]string{AnnInject: "false"}, true, false},
		{"ns enabled, no annotation", nil, true, true},
		{"ns disabled, no annotation", nil, false, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pod := podWith(tt.ann, ctr("c", []string{"python", "train.py"}, nil))
			got, _ := shouldInject(pod, tt.nsEnabled)
			if got != tt.want {
				t.Fatalf("shouldInject = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestShouldInjectAlreadyInjected(t *testing.T) {
	pod := podWith(map[string]string{AnnInjected: "true"}, ctr("c", []string{"python"}, nil))
	if got, _ := shouldInject(pod, true); got {
		t.Fatal("already-injected pod must be skipped")
	}
}

func TestTargetContainerIndex(t *testing.T) {
	single := podWith(nil, ctr("only", []string{"python"}, nil))
	if idx, _ := targetContainerIndex(single); idx != 0 {
		t.Fatalf("single container idx = %d, want 0", idx)
	}

	multiNoAnn := podWith(nil, ctr("a", nil, nil), ctr("b", nil, nil))
	if idx, _ := targetContainerIndex(multiNoAnn); idx != -1 {
		t.Fatalf("multi container without annotation idx = %d, want -1", idx)
	}

	multiAnn := podWith(map[string]string{AnnContainer: "b"}, ctr("a", nil, nil), ctr("b", nil, nil))
	if idx, _ := targetContainerIndex(multiAnn); idx != 1 {
		t.Fatalf("annotated container idx = %d, want 1", idx)
	}

	multiBadAnn := podWith(map[string]string{AnnContainer: "missing"}, ctr("a", nil, nil), ctr("b", nil, nil))
	if idx, _ := targetContainerIndex(multiBadAnn); idx != -1 {
		t.Fatalf("non-matching annotation idx = %d, want -1", idx)
	}
}

func TestResolveCommand(t *testing.T) {
	annPod := podWith(map[string]string{AnnCommand: `python -u "/workspace/my train.py"`}, ctr("c", []string{"ignored"}, nil))
	argv, _ := resolveCommand(annPod, 0)
	want := []string{"python", "-u", "/workspace/my train.py"}
	if !equalSlice(argv, want) {
		t.Fatalf("annotation command argv = %v, want %v", argv, want)
	}

	cmdPod := podWith(nil, ctr("c", []string{"python", "-u"}, []string{"/workspace/train.py"}))
	argv, _ = resolveCommand(cmdPod, 0)
	want = []string{"python", "-u", "/workspace/train.py"}
	if !equalSlice(argv, want) {
		t.Fatalf("command+args argv = %v, want %v", argv, want)
	}

	entrypointPod := podWith(nil, ctr("c", nil, nil))
	if argv, _ := resolveCommand(entrypointPod, 0); argv != nil {
		t.Fatalf("entrypoint-only argv = %v, want nil", argv)
	}
}

func equalSlice(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
```

- [ ] **Step 2: Run tests to verify they fail (undefined functions)**

Run: `cd webhook && go test ./internal/inject/ -run 'TestShouldInject|TestTargetContainerIndex|TestResolveCommand' -v`
Expected: FAIL — `undefined: shouldInject`, `targetContainerIndex`, `resolveCommand`.

- [ ] **Step 3: Implement the gating/resolution functions**

Create `webhook/internal/inject/mutate.go`:

```go
package inject

import (
	"github.com/google/shlex"
	corev1 "k8s.io/api/core/v1"
)

// shouldInject evaluates the opt-in gate. It returns whether the pod should be
// mutated and a human-readable reason.
func shouldInject(pod *corev1.Pod, nsEnabled bool) (bool, string) {
	if alreadyInjected(pod) {
		return false, "already injected"
	}
	switch pod.Annotations[AnnInject] {
	case "false":
		return false, "opted out via annotation"
	case "true":
		return true, "opted in via annotation"
	}
	if nsEnabled {
		return true, "namespace enabled"
	}
	return false, "namespace not enabled and no opt-in annotation"
}

// alreadyInjected reports whether the pod has already been mutated by FluidCR.
func alreadyInjected(pod *corev1.Pod) bool {
	if pod.Annotations[AnnInjected] == "true" {
		return true
	}
	for _, v := range pod.Spec.Volumes {
		if v.Name == PayloadVolumeName {
			return true
		}
	}
	for _, c := range pod.Spec.InitContainers {
		if c.Name == InitContainerName {
			return true
		}
	}
	return false
}

// targetContainerIndex returns the index of the container to wrap, or -1 with a
// reason if it cannot be determined.
func targetContainerIndex(pod *corev1.Pod) (int, string) {
	if name := pod.Annotations[AnnContainer]; name != "" {
		for i := range pod.Spec.Containers {
			if pod.Spec.Containers[i].Name == name {
				return i, ""
			}
		}
		return -1, "container annotation does not match any container"
	}
	if len(pod.Spec.Containers) == 1 {
		return 0, ""
	}
	return -1, "multiple containers and no " + AnnContainer + " annotation"
}

// resolveCommand resolves the original training argv to wrap. Returns nil with a
// reason when the command cannot be determined.
func resolveCommand(pod *corev1.Pod, idx int) ([]string, string) {
	if raw := pod.Annotations[AnnCommand]; raw != "" {
		argv, err := shlex.Split(raw)
		if err != nil || len(argv) == 0 {
			return nil, "command annotation could not be parsed"
		}
		return argv, ""
	}
	c := pod.Spec.Containers[idx]
	argv := append(append([]string{}, c.Command...), c.Args...)
	if len(argv) == 0 {
		return nil, "no command annotation and container relies on image entrypoint"
	}
	return argv, ""
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd webhook && go test ./internal/inject/ -run 'TestShouldInject|TestTargetContainerIndex|TestResolveCommand' -v`
Expected: PASS (all subtests).

- [ ] **Step 5: Commit**

```bash
git add webhook/internal/inject/mutate.go webhook/internal/inject/mutate_test.go
git commit -m "feat(webhook): pod gating and command resolution logic"
```

---

## Task 3: Struct mutation + `Mutate` orchestration (pure, TDD)

**Files:**
- Modify: `webhook/internal/inject/mutate.go`
- Modify: `webhook/internal/inject/mutate_test.go`

- [ ] **Step 1: Write failing tests for the full `Mutate`**

Append to `webhook/internal/inject/mutate_test.go`:

```go
func findVolume(pod *corev1.Pod, name string) *corev1.Volume {
	for i := range pod.Spec.Volumes {
		if pod.Spec.Volumes[i].Name == name {
			return &pod.Spec.Volumes[i]
		}
	}
	return nil
}

func findMount(c corev1.Container, path string) *corev1.VolumeMount {
	for i := range c.VolumeMounts {
		if c.VolumeMounts[i].MountPath == path {
			return &c.VolumeMounts[i]
		}
	}
	return nil
}

func envValue(c corev1.Container, name string) (string, bool) {
	for _, e := range c.Env {
		if e.Name == name {
			return e.Value, true
		}
	}
	return "", false
}

func TestMutateHappyPath(t *testing.T) {
	pod := podWith(nil, ctr("trainer", []string{"python", "-u", "/workspace/train.py"}, nil))
	ok, _ := Mutate(pod, true, "fluidcr-payload:0.3.3")
	if !ok {
		t.Fatal("expected injection")
	}

	// Init container.
	if len(pod.Spec.InitContainers) != 1 || pod.Spec.InitContainers[0].Name != InitContainerName {
		t.Fatalf("init container not added: %+v", pod.Spec.InitContainers)
	}
	if pod.Spec.InitContainers[0].Image != "fluidcr-payload:0.3.3" {
		t.Fatalf("init image = %q", pod.Spec.InitContainers[0].Image)
	}
	if m := findMount(pod.Spec.InitContainers[0], PayloadStagePath); m == nil {
		t.Fatal("init container missing payload stage mount")
	}

	// Payload + checkpoint volumes.
	if findVolume(pod, PayloadVolumeName) == nil {
		t.Fatal("payload volume missing")
	}
	cv := findVolume(pod, CheckpointVolumeName)
	if cv == nil || cv.EmptyDir == nil {
		t.Fatal("checkpoint emptyDir volume missing")
	}

	c := pod.Spec.Containers[0]
	// Entrypoint rewrite.
	wantCmd := []string{"python", LauncherPath, "python", "-u", "/workspace/train.py"}
	if !equalSlice(c.Command, wantCmd) {
		t.Fatalf("command = %v, want %v", c.Command, wantCmd)
	}
	if len(c.Args) != 0 {
		t.Fatalf("args not cleared: %v", c.Args)
	}
	// Mounts.
	if m := findMount(c, PayloadMountPath); m == nil || !m.ReadOnly {
		t.Fatalf("payload mount missing or not read-only: %+v", m)
	}
	if findMount(c, CheckpointMountPath) == nil {
		t.Fatal("checkpoint mount missing")
	}
	// Env.
	if v, _ := envValue(c, "PYTHONPATH"); v != PayloadMountPath {
		t.Fatalf("PYTHONPATH = %q", v)
	}
	if v, _ := envValue(c, "FLUIDCR_CHECKPOINT_DIR"); v != CheckpointMountPath {
		t.Fatalf("FLUIDCR_CHECKPOINT_DIR = %q", v)
	}
	if v, _ := envValue(c, "FLUIDCR_CTRL_PORT"); v != DefaultCtrlPort {
		t.Fatalf("FLUIDCR_CTRL_PORT = %q", v)
	}
	// Idempotency marker.
	if pod.Annotations[AnnInjected] != "true" {
		t.Fatal("injected marker not set")
	}
}

func TestMutateSkips(t *testing.T) {
	// Opted out.
	out := podWith(map[string]string{AnnInject: "false"}, ctr("c", []string{"python"}, nil))
	if ok, _ := Mutate(out, true, "img"); ok {
		t.Fatal("opted-out pod must not be mutated")
	}
	// Entrypoint-only, no command.
	ep := podWith(map[string]string{AnnInject: "true"}, ctr("c", nil, nil))
	if ok, _ := Mutate(ep, true, "img"); ok {
		t.Fatal("entrypoint-only pod must not be mutated")
	}
	// Idempotent: running twice mutates only once.
	twice := podWith(nil, ctr("c", []string{"python", "x.py"}, nil))
	Mutate(twice, true, "img")
	volsAfterFirst := len(twice.Spec.Volumes)
	if ok, _ := Mutate(twice, true, "img"); ok {
		t.Fatal("second Mutate must be a no-op")
	}
	if len(twice.Spec.Volumes) != volsAfterFirst {
		t.Fatal("second Mutate changed the pod")
	}
}

func TestMutateCheckpointClaimAndExistingMount(t *testing.T) {
	// PVC-backed checkpoint via annotation.
	pvc := podWith(map[string]string{AnnCheckpointClaim: "ckpt-pvc"}, ctr("c", []string{"python", "x.py"}, nil))
	Mutate(pvc, true, "img")
	cv := findVolume(pvc, CheckpointVolumeName)
	if cv == nil || cv.PersistentVolumeClaim == nil || cv.PersistentVolumeClaim.ClaimName != "ckpt-pvc" {
		t.Fatalf("expected PVC-backed checkpoint volume, got %+v", cv)
	}

	// User already mounts /checkpoint -> webhook must not add its own volume.
	existing := podWith(nil, corev1.Container{
		Name:         "c",
		Command:      []string{"python", "x.py"},
		VolumeMounts: []corev1.VolumeMount{{Name: "user-ckpt", MountPath: CheckpointMountPath}},
	})
	Mutate(existing, true, "img")
	if findVolume(existing, CheckpointVolumeName) != nil {
		t.Fatal("must not add checkpoint volume when /checkpoint is already mounted")
	}
}

func TestMutatePreservesExistingPythonPath(t *testing.T) {
	pod := podWith(nil, corev1.Container{
		Name:    "c",
		Command: []string{"python", "x.py"},
		Env:     []corev1.EnvVar{{Name: "PYTHONPATH", Value: "/already/here"}},
	})
	Mutate(pod, true, "img")
	if v, _ := envValue(pod.Spec.Containers[0], "PYTHONPATH"); v != PayloadMountPath+":/already/here" {
		t.Fatalf("PYTHONPATH = %q, want prepended", v)
	}
}
```

- [ ] **Step 2: Run tests to verify they fail (undefined `Mutate`)**

Run: `cd webhook && go test ./internal/inject/ -run TestMutate -v`
Expected: FAIL — `undefined: Mutate`.

- [ ] **Step 3: Implement `Mutate` and the struct-mutation helpers**

Append to `webhook/internal/inject/mutate.go`:

```go
import "strings" // add to the existing import block

// Mutate applies FluidCR injection to pod in place. It is a pure function: it
// depends only on its arguments. Returns whether the pod was mutated and why.
func Mutate(pod *corev1.Pod, nsEnabled bool, payloadImage string) (bool, string) {
	if ok, reason := shouldInject(pod, nsEnabled); !ok {
		return false, reason
	}
	idx, reason := targetContainerIndex(pod)
	if idx < 0 {
		return false, reason
	}
	argv, reason := resolveCommand(pod, idx)
	if argv == nil {
		return false, reason
	}

	addPayloadVolume(pod, idx)
	addInitContainer(pod, payloadImage)
	rewriteEntrypoint(pod, idx, argv)
	injectEnv(pod, idx)
	ensureCheckpointVolume(pod, idx)
	markInjected(pod)
	return true, "injected"
}

func addPayloadVolume(pod *corev1.Pod, idx int) {
	pod.Spec.Volumes = append(pod.Spec.Volumes, corev1.Volume{
		Name:         PayloadVolumeName,
		VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}},
	})
	c := &pod.Spec.Containers[idx]
	c.VolumeMounts = append(c.VolumeMounts, corev1.VolumeMount{
		Name:      PayloadVolumeName,
		MountPath: PayloadMountPath,
		ReadOnly:  true,
	})
}

func addInitContainer(pod *corev1.Pod, payloadImage string) {
	pod.Spec.InitContainers = append(pod.Spec.InitContainers, corev1.Container{
		Name:    InitContainerName,
		Image:   payloadImage,
		Command: []string{"sh", "-c", "cp -a " + PayloadMountPath + "/. " + PayloadStagePath + "/"},
		VolumeMounts: []corev1.VolumeMount{
			{Name: PayloadVolumeName, MountPath: PayloadStagePath},
		},
	})
}

func rewriteEntrypoint(pod *corev1.Pod, idx int, argv []string) {
	c := &pod.Spec.Containers[idx]
	c.Command = append([]string{"python", LauncherPath}, argv...)
	c.Args = nil
}

func injectEnv(pod *corev1.Pod, idx int) {
	c := &pod.Spec.Containers[idx]
	prependPythonPath(c)
	setEnvIfAbsent(c, "FLUIDCR_CHECKPOINT_DIR", CheckpointMountPath)
	setEnvIfAbsent(c, "FLUIDCR_CTRL_PORT", DefaultCtrlPort)
}

func setEnvIfAbsent(c *corev1.Container, name, value string) {
	for i := range c.Env {
		if c.Env[i].Name == name {
			return
		}
	}
	c.Env = append(c.Env, corev1.EnvVar{Name: name, Value: value})
}

func prependPythonPath(c *corev1.Container) {
	for i := range c.Env {
		if c.Env[i].Name != "PYTHONPATH" {
			continue
		}
		switch {
		case c.Env[i].Value == "":
			c.Env[i].Value = PayloadMountPath
		case !strings.HasPrefix(c.Env[i].Value, PayloadMountPath):
			c.Env[i].Value = PayloadMountPath + ":" + c.Env[i].Value
		}
		return
	}
	c.Env = append(c.Env, corev1.EnvVar{Name: "PYTHONPATH", Value: PayloadMountPath})
}

func ensureCheckpointVolume(pod *corev1.Pod, idx int) {
	c := &pod.Spec.Containers[idx]
	for _, m := range c.VolumeMounts {
		if m.MountPath == CheckpointMountPath {
			return // user already provides /checkpoint
		}
	}
	var src corev1.VolumeSource
	if claim := pod.Annotations[AnnCheckpointClaim]; claim != "" {
		src = corev1.VolumeSource{PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: claim}}
	} else {
		src = corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}
	}
	pod.Spec.Volumes = append(pod.Spec.Volumes, corev1.Volume{Name: CheckpointVolumeName, VolumeSource: src})
	c.VolumeMounts = append(c.VolumeMounts, corev1.VolumeMount{Name: CheckpointVolumeName, MountPath: CheckpointMountPath})
}

func markInjected(pod *corev1.Pod) {
	if pod.Annotations == nil {
		pod.Annotations = map[string]string{}
	}
	pod.Annotations[AnnInjected] = "true"
}
```

> Note: merge the new `import "strings"` into the existing import block at the top of `mutate.go` (do not add a second import statement).

- [ ] **Step 4: Run all inject tests to verify they pass**

Run: `cd webhook && go test ./internal/inject/ -v`
Expected: PASS (all tests, including Task 2's).

- [ ] **Step 5: Commit**

```bash
git add webhook/internal/inject/mutate.go webhook/internal/inject/mutate_test.go
git commit -m "feat(webhook): implement FluidCR pod mutation (volumes, init, entrypoint, env)"
```

---

## Task 4: Admission handler + namespace lookup (TDD with fake client)

**Files:**
- Create: `webhook/internal/inject/webhook.go`
- Create: `webhook/internal/inject/webhook_test.go`

- [ ] **Step 1: Write the failing handler tests**

Create `webhook/internal/inject/webhook_test.go`:

```go
package inject

import (
	"context"
	"encoding/json"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	admissionv1 "k8s.io/api/admission/v1"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/webhook/admission"
)

func newMutator(t *testing.T, objs ...runtime.Object) *PodMutator {
	t.Helper()
	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	cl := fake.NewClientBuilder().WithScheme(scheme).WithRuntimeObjects(objs...).Build()
	return &PodMutator{
		Reader:       cl,
		Decoder:      admission.NewDecoder(scheme),
		PayloadImage: "fluidcr-payload:test",
	}
}

func admissionRequestFor(t *testing.T, pod *corev1.Pod, namespace string) admission.Request {
	t.Helper()
	raw, err := json.Marshal(pod)
	if err != nil {
		t.Fatal(err)
	}
	return admission.Request{AdmissionRequest: admissionv1.AdmissionRequest{
		Namespace: namespace,
		Object:    runtime.RawExtension{Raw: raw},
	}}
}

func TestHandleInjectsWhenNamespaceEnabled(t *testing.T) {
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{
		Name:   "team-a",
		Labels: map[string]string{NamespaceLabel: NamespaceLabelValue},
	}}
	m := newMutator(t, ns)
	pod := podWith(nil, ctr("trainer", []string{"python", "train.py"}, nil))
	resp := m.Handle(context.Background(), admissionRequestFor(t, pod, "team-a"))
	if !resp.Allowed {
		t.Fatal("response should be allowed")
	}
	if len(resp.Patches) == 0 {
		t.Fatal("expected JSON patches for an enabled namespace")
	}
}

func TestHandleSkipsWhenNamespaceNotEnabled(t *testing.T) {
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "team-b"}}
	m := newMutator(t, ns)
	pod := podWith(nil, ctr("trainer", []string{"python", "train.py"}, nil))
	resp := m.Handle(context.Background(), admissionRequestFor(t, pod, "team-b"))
	if !resp.Allowed {
		t.Fatal("response should be allowed")
	}
	if len(resp.Patches) != 0 {
		t.Fatalf("expected no patches, got %v", resp.Patches)
	}
}

func TestHandleAnnotationOptInWithoutNamespace(t *testing.T) {
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "team-c"}}
	m := newMutator(t, ns)
	pod := podWith(map[string]string{AnnInject: "true"}, ctr("trainer", []string{"python", "train.py"}, nil))
	resp := m.Handle(context.Background(), admissionRequestFor(t, pod, "team-c"))
	if len(resp.Patches) == 0 {
		t.Fatal("annotation opt-in should inject even without namespace label")
	}
}
```

- [ ] **Step 2: Run tests to verify they fail (undefined `PodMutator`)**

Run: `cd webhook && go test ./internal/inject/ -run TestHandle -v`
Expected: FAIL — `undefined: PodMutator`.

- [ ] **Step 3: Implement the handler**

Create `webhook/internal/inject/webhook.go`:

```go
package inject

import (
	"context"
	"encoding/json"
	"net/http"

	corev1 "k8s.io/api/core/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"
	logf "sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/webhook/admission"
)

// PodMutator is the controller-runtime admission handler that injects FluidCR.
type PodMutator struct {
	Reader       client.Reader // reads Namespace labels (non-cached API reader)
	Decoder      admission.Decoder
	PayloadImage string
}

// Handle implements admission.Handler.
func (m *PodMutator) Handle(ctx context.Context, req admission.Request) admission.Response {
	log := logf.FromContext(ctx).WithName("fluidcr-inject")

	pod := &corev1.Pod{}
	if err := m.Decoder.Decode(req, pod); err != nil {
		log.Error(err, "failed to decode pod")
		return admission.Errored(http.StatusBadRequest, err)
	}

	nsEnabled := m.namespaceEnabled(ctx, req.Namespace)

	injected, reason := Mutate(pod, nsEnabled, m.PayloadImage)
	if !injected {
		log.Info("skipping pod", "pod", podName(pod, req), "namespace", req.Namespace, "reason", reason)
		return admission.Allowed(reason)
	}

	marshaled, err := json.Marshal(pod)
	if err != nil {
		return admission.Errored(http.StatusInternalServerError, err)
	}
	log.Info("injected FluidCR", "pod", podName(pod, req), "namespace", req.Namespace)
	return admission.PatchResponseFromRaw(req.Object.Raw, marshaled)
}

// namespaceEnabled reports whether the namespace carries the FluidCR opt-in label.
func (m *PodMutator) namespaceEnabled(ctx context.Context, namespace string) bool {
	if namespace == "" {
		return false
	}
	ns := &corev1.Namespace{}
	if err := m.Reader.Get(ctx, client.ObjectKey{Name: namespace}, ns); err != nil {
		logf.FromContext(ctx).V(1).Info("could not read namespace", "namespace", namespace, "err", err.Error())
		return false
	}
	return ns.Labels[NamespaceLabel] == NamespaceLabelValue
}

func podName(pod *corev1.Pod, req admission.Request) string {
	switch {
	case pod.Name != "":
		return pod.Name
	case pod.GenerateName != "":
		return pod.GenerateName + "<generated>"
	default:
		return req.Name
	}
}
```

- [ ] **Step 4: Run all inject tests to verify they pass**

Run: `cd webhook && go test ./internal/inject/ -v`
Expected: PASS (all tests).

- [ ] **Step 5: Commit**

```bash
git add webhook/internal/inject/webhook.go webhook/internal/inject/webhook_test.go
git commit -m "feat(webhook): admission handler with namespace opt-in lookup"
```

---

## Task 5: Webhook server entrypoint (`cmd/webhook/main.go`)

**Files:**
- Create: `webhook/cmd/webhook/main.go`

- [ ] **Step 1: Implement `main.go`**

Create `webhook/cmd/webhook/main.go`:

```go
package main

import (
	"flag"
	"os"

	"k8s.io/apimachinery/pkg/runtime"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/healthz"
	logf "sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/log/zap"
	"sigs.k8s.io/controller-runtime/pkg/manager"
	metricsserver "sigs.k8s.io/controller-runtime/pkg/metrics/server"
	"sigs.k8s.io/controller-runtime/pkg/webhook"
	"sigs.k8s.io/controller-runtime/pkg/webhook/admission"

	"github.com/lehuannhatrang/fluidcr/webhook/internal/inject"
)

var scheme = runtime.NewScheme()

func init() {
	utilruntime.Must(clientgoscheme.AddToScheme(scheme))
}

func main() {
	var payloadImage, certDir string
	var port int
	flag.StringVar(&payloadImage, "payload-image", "docker.io/lehuannhatrang/fluidcr-payload:latest",
		"FluidCR payload image used by the injected init container")
	flag.StringVar(&certDir, "cert-dir", "/tmp/k8s-webhook-server/serving-certs",
		"directory containing tls.crt and tls.key")
	flag.IntVar(&port, "port", 9443, "webhook server port")
	flag.Parse()

	logf.SetLogger(zap.New())
	log := logf.Log.WithName("setup")

	mgr, err := manager.New(ctrl.GetConfigOrDie(), manager.Options{
		Scheme:                 scheme,
		Metrics:                metricsserver.Options{BindAddress: "0"},
		HealthProbeBindAddress: ":8081",
		WebhookServer: webhook.NewServer(webhook.Options{
			Port:    port,
			CertDir: certDir,
		}),
	})
	if err != nil {
		log.Error(err, "unable to create manager")
		os.Exit(1)
	}

	mgr.GetWebhookServer().Register("/mutate-v1-pod", &webhook.Admission{
		Handler: &inject.PodMutator{
			Reader:       mgr.GetAPIReader(),
			Decoder:      admission.NewDecoder(mgr.GetScheme()),
			PayloadImage: payloadImage,
		},
	})

	if err := mgr.AddHealthzCheck("healthz", healthz.Ping); err != nil {
		log.Error(err, "unable to add healthz check")
		os.Exit(1)
	}
	if err := mgr.AddReadyzCheck("readyz", healthz.Ping); err != nil {
		log.Error(err, "unable to add readyz check")
		os.Exit(1)
	}

	log.Info("starting FluidCR admission webhook", "port", port, "payloadImage", payloadImage)
	if err := mgr.Start(ctrl.SetupSignalHandler()); err != nil {
		log.Error(err, "manager exited with error")
		os.Exit(1)
	}
}
```

- [ ] **Step 2: Build, vet, and run the full test suite**

Run: `cd webhook && go mod tidy && go vet ./... && go build ./... && go test ./...`
Expected: builds clean, vet clean, all tests PASS.

- [ ] **Step 3: Commit**

```bash
git add webhook/cmd/webhook/main.go webhook/go.mod webhook/go.sum
git commit -m "feat(webhook): webhook server entrypoint and manager wiring"
```

---

## Task 6: Container images

**Files:**
- Create: `Dockerfile.payload`
- Create: `Dockerfile.webhook`
- Create: `.dockerignore` (if absent)

- [ ] **Step 1: Create `Dockerfile.payload`**

```dockerfile
# FluidCR payload image: carries the Python sources for the injected init
# container. Contains no PyTorch -- torch lives in the user's training image.
# The injected init container runs: cp -a /opt/fluidcr/. /fluidcr/
FROM busybox:1.36
WORKDIR /opt/fluidcr
COPY launcher.py sitecustomize.py ./
COPY fluidcr/ ./fluidcr/
```

- [ ] **Step 2: Create `Dockerfile.webhook`**

```dockerfile
# Multi-stage build of the FluidCR admission webhook server.
FROM golang:1.24 AS build
WORKDIR /src
COPY webhook/go.mod webhook/go.sum ./
RUN go mod download
COPY webhook/ ./
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -o /out/webhook ./cmd/webhook

FROM gcr.io/distroless/static:nonroot
COPY --from=build /out/webhook /webhook
USER 65532:65532
ENTRYPOINT ["/webhook"]
```

- [ ] **Step 3: Create/extend `.dockerignore`**

```
.git
__pycache__
*.pyc
.pytest_cache
dist
docs
benchmarking
examples
```

- [ ] **Step 4: Build the payload image to verify it assembles**

Run: `docker build -f Dockerfile.payload -t fluidcr-payload:dev .`
Expected: build succeeds. Verify contents:
Run: `docker run --rm fluidcr-payload:dev ls /opt/fluidcr`
Expected output includes: `launcher.py  sitecustomize.py  fluidcr`

- [ ] **Step 5: Build the webhook image to verify it compiles in-container**

Run: `docker build -f Dockerfile.webhook -t fluidcr-webhook:dev .`
Expected: build succeeds (binary built, copied into distroless).

- [ ] **Step 6: Commit**

```bash
git add Dockerfile.payload Dockerfile.webhook .dockerignore
git commit -m "feat(webhook): payload and webhook container images"
```

---

## Task 7: Deployment manifests

**Files:**
- Create: `deploy/webhook/namespace.yaml`
- Create: `deploy/webhook/rbac.yaml`
- Create: `deploy/webhook/deployment.yaml`
- Create: `deploy/webhook/service.yaml`
- Create: `deploy/webhook/mutatingwebhookconfiguration.yaml`
- Create: `deploy/webhook/cert-manager.yaml`
- Create: `deploy/webhook/gen-certs.sh`
- Create: `deploy/webhook/README.md`

- [ ] **Step 1: Create `deploy/webhook/namespace.yaml`**

```yaml
apiVersion: v1
kind: Namespace
metadata:
  name: fluidcr-system
```

- [ ] **Step 2: Create `deploy/webhook/rbac.yaml`**

```yaml
apiVersion: v1
kind: ServiceAccount
metadata:
  name: fluidcr-webhook
  namespace: fluidcr-system
---
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRole
metadata:
  name: fluidcr-webhook
rules:
- apiGroups: [""]
  resources: ["namespaces"]
  verbs: ["get"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRoleBinding
metadata:
  name: fluidcr-webhook
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: ClusterRole
  name: fluidcr-webhook
subjects:
- kind: ServiceAccount
  name: fluidcr-webhook
  namespace: fluidcr-system
```

- [ ] **Step 3: Create `deploy/webhook/deployment.yaml`**

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: fluidcr-webhook
  namespace: fluidcr-system
  labels:
    app: fluidcr-webhook
spec:
  replicas: 2
  selector:
    matchLabels:
      app: fluidcr-webhook
  template:
    metadata:
      labels:
        app: fluidcr-webhook
    spec:
      serviceAccountName: fluidcr-webhook
      containers:
      - name: webhook
        image: docker.io/lehuannhatrang/fluidcr-webhook:latest
        args:
        - --payload-image=docker.io/lehuannhatrang/fluidcr-payload:latest
        - --port=9443
        - --cert-dir=/tmp/k8s-webhook-server/serving-certs
        ports:
        - { name: webhook, containerPort: 9443 }
        - { name: health, containerPort: 8081 }
        livenessProbe:
          httpGet: { path: /healthz, port: health }
          initialDelaySeconds: 10
        readinessProbe:
          httpGet: { path: /readyz, port: health }
          initialDelaySeconds: 5
        resources:
          requests: { cpu: 50m, memory: 64Mi }
          limits: { cpu: 200m, memory: 128Mi }
        volumeMounts:
        - name: certs
          mountPath: /tmp/k8s-webhook-server/serving-certs
          readOnly: true
      volumes:
      - name: certs
        secret:
          secretName: fluidcr-webhook-tls
```

- [ ] **Step 4: Create `deploy/webhook/service.yaml`**

```yaml
apiVersion: v1
kind: Service
metadata:
  name: fluidcr-webhook
  namespace: fluidcr-system
spec:
  selector:
    app: fluidcr-webhook
  ports:
  - port: 443
    targetPort: 9443
```

- [ ] **Step 5: Create `deploy/webhook/mutatingwebhookconfiguration.yaml`**

```yaml
apiVersion: admissionregistration.k8s.io/v1
kind: MutatingWebhookConfiguration
metadata:
  name: fluidcr-inject
  annotations:
    # cert-manager injects the CA bundle from the Certificate below.
    cert-manager.io/inject-ca-from: fluidcr-system/fluidcr-webhook-cert
webhooks:
- name: inject.fluidcr.dcnlab.com
  admissionReviewVersions: ["v1"]
  sideEffects: None
  failurePolicy: Ignore
  reinvocationPolicy: Never
  timeoutSeconds: 5
  clientConfig:
    service:
      name: fluidcr-webhook
      namespace: fluidcr-system
      path: /mutate-v1-pod
      port: 443
  rules:
  - apiGroups: [""]
    apiVersions: ["v1"]
    operations: ["CREATE"]
    resources: ["pods"]
    scope: Namespaced
  namespaceSelector:
    matchExpressions:
    - key: kubernetes.io/metadata.name
      operator: NotIn
      values: ["kube-system", "kube-node-lease", "fluidcr-system"]
```

- [ ] **Step 6: Create `deploy/webhook/cert-manager.yaml`**

```yaml
apiVersion: cert-manager.io/v1
kind: Issuer
metadata:
  name: fluidcr-selfsigned
  namespace: fluidcr-system
spec:
  selfSigned: {}
---
apiVersion: cert-manager.io/v1
kind: Certificate
metadata:
  name: fluidcr-webhook-cert
  namespace: fluidcr-system
spec:
  secretName: fluidcr-webhook-tls
  dnsNames:
  - fluidcr-webhook.fluidcr-system.svc
  - fluidcr-webhook.fluidcr-system.svc.cluster.local
  issuerRef:
    name: fluidcr-selfsigned
    kind: Issuer
```

- [ ] **Step 7: Create `deploy/webhook/gen-certs.sh` (fallback, no cert-manager)**

```bash
#!/usr/bin/env bash
# Generate a self-signed CA + serving cert for the FluidCR webhook, store them
# in the fluidcr-webhook-tls Secret, and patch the caBundle into the
# MutatingWebhookConfiguration. Use this only when cert-manager is unavailable.
set -euo pipefail

NS="fluidcr-system"
SVC="fluidcr-webhook"
SECRET="fluidcr-webhook-tls"
WEBHOOK_CFG="fluidcr-inject"
WEBHOOK_NAME="inject.fluidcr.dcnlab.com"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

CN="${SVC}.${NS}.svc"

cat >"$TMP/csr.conf" <<EOF
[req]
req_extensions = v3_req
distinguished_name = dn
[dn]
[v3_req]
keyUsage = keyEncipherment, dataEncipherment
extendedKeyUsage = serverAuth
subjectAltName = @alt
[alt]
DNS.1 = ${SVC}.${NS}.svc
DNS.2 = ${SVC}.${NS}.svc.cluster.local
EOF

openssl genrsa -out "$TMP/ca.key" 2048
openssl req -x509 -new -nodes -key "$TMP/ca.key" -subj "/CN=fluidcr-webhook-ca" -days 3650 -out "$TMP/ca.crt"

openssl genrsa -out "$TMP/tls.key" 2048
openssl req -new -key "$TMP/tls.key" -subj "/CN=${CN}" -out "$TMP/tls.csr" -config "$TMP/csr.conf"
openssl x509 -req -in "$TMP/tls.csr" -CA "$TMP/ca.crt" -CAkey "$TMP/ca.key" -CAcreateserial \
  -out "$TMP/tls.crt" -days 3650 -extensions v3_req -extfile "$TMP/csr.conf"

kubectl create namespace "$NS" --dry-run=client -o yaml | kubectl apply -f -
kubectl -n "$NS" create secret tls "$SECRET" \
  --cert="$TMP/tls.crt" --key="$TMP/tls.key" \
  --dry-run=client -o yaml | kubectl apply -f -

CA_BUNDLE="$(base64 -w0 < "$TMP/ca.crt")"
kubectl patch mutatingwebhookconfiguration "$WEBHOOK_CFG" --type=json \
  -p "[{\"op\":\"replace\",\"path\":\"/webhooks/0/clientConfig/caBundle\",\"value\":\"${CA_BUNDLE}\"}]"

echo "Certs generated and caBundle patched into ${WEBHOOK_CFG}."
```

- [ ] **Step 8: Create `deploy/webhook/README.md`**

```markdown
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
Annotations: `fluidcr.dcnlab.com/inject: "true"|"false"`,
`fluidcr.dcnlab.com/command`, `fluidcr.dcnlab.com/container`,
`fluidcr.dcnlab.com/checkpoint-claim`.
```

- [ ] **Step 9: Validate YAML parses**

Run: `for f in deploy/webhook/*.yaml; do python3 -c "import sys,yaml; list(yaml.safe_load_all(open('$f')))" && echo "OK $f"; done`
Expected: `OK` for every file (valid YAML).

- [ ] **Step 10: Commit**

```bash
chmod +x deploy/webhook/gen-certs.sh
git add deploy/webhook/
git commit -m "feat(webhook): deployment manifests, cert-manager, and cert script"
```

---

## Task 8: End-to-end demo (plain PyTorch pod)

**Files:**
- Create: `examples/webhook/namespace.yaml`
- Create: `examples/webhook/train.py`
- Create: `examples/webhook/training-script-configmap.yaml`
- Create: `examples/webhook/training-pod.yaml`
- Create: `examples/webhook/README.md`

- [ ] **Step 1: Create `examples/webhook/namespace.yaml`**

```yaml
apiVersion: v1
kind: Namespace
metadata:
  name: fluidcr-demo
  labels:
    fluidcr.dcnlab.com/injection: enabled
```

- [ ] **Step 2: Create `examples/webhook/train.py` (plain PyTorch, zero FluidCR)**

```python
"""A plain PyTorch training loop. It contains no FluidCR references at all --
the admission webhook makes it migratable transparently."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

torch.manual_seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)


class RandomDataset(Dataset):
    def __init__(self, n=100000, dim=128):
        self.n, self.dim = n, dim

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        x = torch.randn(self.dim)
        y = x.sum().unsqueeze(0)
        return x, y


def main():
    model = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 1)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    loader = DataLoader(RandomDataset(), batch_size=64)

    for epoch in range(100):
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f}", flush=True)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Create `examples/webhook/training-script-configmap.yaml`**

```yaml
# Build with: kubectl create configmap fluidcr-demo-train \
#   --from-file=train.py=examples/webhook/train.py -n fluidcr-demo --dry-run=client -o yaml
# Or apply this file after pasting train.py contents under data.train.py.
apiVersion: v1
kind: ConfigMap
metadata:
  name: fluidcr-demo-train
  namespace: fluidcr-demo
data:
  train.py: |
    # Replace with the contents of examples/webhook/train.py, or generate this
    # ConfigMap from the file using the kubectl command in the comment above.
```

- [ ] **Step 4: Create `examples/webhook/training-pod.yaml` (plain pod + opt-in)**

```yaml
# A NORMAL PyTorch pod. The only FluidCR-specific lines are the opt-in
# annotation and (optionally) the command annotation. After admission, the pod
# gains the fluidcr-inject init container, the shared payload volume, a wrapped
# entrypoint, and FLUIDCR_* env vars.
apiVersion: v1
kind: Pod
metadata:
  name: fluidcr-demo-train
  namespace: fluidcr-demo
  annotations:
    fluidcr.dcnlab.com/inject: "true"
spec:
  restartPolicy: Never
  containers:
  - name: trainer
    image: pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime
    command: ["python", "-u", "/workspace/train.py"]
    volumeMounts:
    - name: workspace
      mountPath: /workspace
  volumes:
  - name: workspace
    configMap:
      name: fluidcr-demo-train
```

- [ ] **Step 5: Create `examples/webhook/README.md`**

```markdown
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
```

- [ ] **Step 6: Validate YAML parses**

Run: `for f in examples/webhook/*.yaml; do python3 -c "import sys,yaml; list(yaml.safe_load_all(open('$f')))" && echo "OK $f"; done`
Expected: `OK` for every file.

- [ ] **Step 7: Commit**

```bash
git add examples/webhook/
git commit -m "docs(webhook): end-to-end demo with a plain PyTorch pod"
```

---

## Task 9: Top-level docs + final verification

**Files:**
- Modify: `README.md` (add a "Kubernetes integration: admission webhook" section)

- [ ] **Step 1: Add a webhook section to `README.md`**

Insert after the "Deploying FluidCR example" section a short subsection:

```markdown
### Kubernetes integration: admission webhook

Instead of manually rewriting pod commands and installing the wheel, deploy the
FluidCR mutating admission webhook. It transparently injects FluidCR into
opted-in pods (shared volume + init container + entrypoint rewrite + env vars).

- Webhook source: `webhook/` (Go, controller-runtime).
- Images: `Dockerfile.payload`, `Dockerfile.webhook`.
- Deploy: `deploy/webhook/` (see its README).
- Demo: `examples/webhook/` (a plain PyTorch pod made migratable via one annotation).

Design: `docs/superpowers/specs/2026-06-19-fluidcr-admission-webhook-design.md`.
```

- [ ] **Step 2: Run the full Go verification suite**

Run: `cd webhook && gofmt -l . && go vet ./... && go test ./... && cd ..`
Expected: `gofmt -l` prints nothing (all formatted), vet clean, all tests PASS.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: document the FluidCR admission webhook in the README"
```

---

## Self-Review (completed by plan author)

**Spec coverage:**
- §1–3 goal/decisions → Tasks 1–9 (Go webhook, payload image, opt-in, hybrid entrypoint, checkpoint volume, Ignore policy, controller-runtime). ✓
- §4 naming → `constants.go` (Task 1). ✓
- §5 architecture / §6 components → module layout (Tasks 1–5), payload+webhook images (Task 6), deploy artifacts (Task 7), demo (Task 8). ✓
- §7 mutation logic (gate, container selection, command resolution, 6 patch groups, idempotency) → Tasks 2–3 with explicit tests. ✓
- §8 error handling → `Handle` returns `Errored`/`Allowed`; `failurePolicy: Ignore` in the MWC (Tasks 4, 7). ✓
- §9 testing (unit primary; envtest optional) → Tasks 2–4 unit tests; envtest intentionally omitted as optional. ✓
- §10 deployment/ops → Task 7 README + manifests. ✓
- §11 open questions → carried as documented assumptions; no code required.

**Placeholder scan:** No "TBD/TODO/handle edge cases". The ConfigMap `data.train.py` placeholder in Task 8 is intentional and accompanied by the exact `kubectl create configmap --from-file` command that supersedes it.

**Type/name consistency:** `Mutate`, `shouldInject`, `alreadyInjected`, `targetContainerIndex`, `resolveCommand`, `PodMutator{Reader, Decoder, PayloadImage}` are used identically across Tasks 2–5 and tests. Constants (`PayloadVolumeName`, `PayloadMountPath`, `PayloadStagePath`, `CheckpointMountPath`, `LauncherPath`, `AnnInjected`, etc.) defined once in Task 1 and referenced consistently. Init container mounts the shared volume at `PayloadStagePath` (`/fluidcr`) and copies from the image's baked `PayloadMountPath` (`/opt/fluidcr`); the main container mounts the shared volume at `PayloadMountPath` — no shadowing. ✓
