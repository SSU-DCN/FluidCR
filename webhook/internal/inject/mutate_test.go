package inject

import (
	"strings"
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
	// Entrypoint rewrite: must wrap with the package launcher console script.
	wantCmd := []string{"python", LauncherBin, "python", "-u", "/workspace/train.py"}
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
	if v, _ := envValue(c, "FLUIDCR_REGISTRY_DIR"); v != RegistryDir {
		t.Fatalf("FLUIDCR_REGISTRY_DIR = %q, want %q", v, RegistryDir)
	}
	// PATH must expose the FluidCR console scripts.
	if v, _ := envValue(c, "PATH"); !strings.HasPrefix(v, PayloadBinDir+":") {
		t.Fatalf("PATH = %q, want prefix %q", v, PayloadBinDir+":")
	}
	// Idempotency marker.
	if pod.Annotations[AnnInjected] != "true" {
		t.Fatal("injected marker not set")
	}
}

func TestMutatePrependsExistingPath(t *testing.T) {
	pod := podWith(nil, corev1.Container{
		Name:    "c",
		Command: []string{"python", "x.py"},
		Env:     []corev1.EnvVar{{Name: "PATH", Value: "/opt/conda/bin:/usr/bin"}},
	})
	Mutate(pod, true, "img")
	if v, _ := envValue(pod.Spec.Containers[0], "PATH"); v != PayloadBinDir+":/opt/conda/bin:/usr/bin" {
		t.Fatalf("PATH = %q, want user PATH preserved with bin prepended", v)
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
