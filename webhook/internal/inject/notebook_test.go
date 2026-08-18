package inject

import (
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// jegKernelPod reproduces what Jupyter Enterprise Gateway actually submits, taken
// from a live kernel-pod.yaml.j2 plus launch_kubernetes.py's extend_pod_env:
//
//   - no command or args -- the template sets none, so the image ENTRYPOINT runs;
//   - env copied wholesale from the gateway process, which is how RESPONSE_ADDRESS
//     and KERNEL_ID reach the kernel, and why PATH arrives already populated;
//   - volumes and volumeMounts render as null when the kernel declares none;
//   - runtimeClassName, nodeSelector and securityContext set by the template.
func jegKernelPod(extra map[string]string) *corev1.Pod {
	runtimeClass := "nvidia-cdi"
	uid := int64(1000)
	ann := map[string]string{
		"sidecar.istio.io/inject":                        "false",
		"cluster-autoscaler.kubernetes.io/safe-to-evict": "false",
		AnnInject: "true",
		AnnMode:   ModeNotebook,
	}
	for k, v := range extra {
		ann[k] = v
	}
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:        "kernel-6f2a",
			Namespace:   "enterprise-gateway",
			Labels:      map[string]string{"component": "kernel", "app": "enterprise-gateway"},
			Annotations: ann,
		},
		Spec: corev1.PodSpec{
			RuntimeClassName: &runtimeClass,
			RestartPolicy:    corev1.RestartPolicyNever,
			NodeSelector:     map[string]string{"gpu-type": "V100"},
			SecurityContext:  &corev1.PodSecurityContext{RunAsUser: &uid},
			Containers: []corev1.Container{{
				Name:  "kernel-6f2a",
				Image: "registry.local/khamb/jupyter_kernel_torch_cuda:latest",
				Env: []corev1.EnvVar{
					{Name: "PATH", Value: "/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"},
					{Name: "HOME", Value: "/home/jovyan"},
					{Name: "KERNEL_ID", Value: "6f2a-...."},
					{Name: "RESPONSE_ADDRESS", Value: "10.1.2.3:8877"},
					{Name: "PUBLIC_KEY", Value: "MIIBIjAN"},
				},
			}},
		},
	}
}

func TestJEGKernelPodIsInjectedAndStillFunctional(t *testing.T) {
	pod := jegKernelPod(map[string]string{
		AnnNotebookAutoload: "true",
		AnnNotebookAuto:     "true",
	})

	ok, reason := Mutate(pod, false, "registry.local/fluidcr-payload:v0.3")
	if !ok {
		t.Fatalf("JEG kernel pod was not injected: %s", reason)
	}

	c := pod.Spec.Containers[0]

	// The kernel keeps its own entrypoint: wrapping it with the Launcher would put
	// the CUDA context in the kernel process, and checkpointing would kill the
	// user's session.
	if len(c.Command) != 0 || len(c.Args) != 0 {
		t.Fatalf("entrypoint was rewritten: command=%v args=%v", c.Command, c.Args)
	}

	// The gateway handshake variables must survive. Dropping RESPONSE_ADDRESS or
	// PUBLIC_KEY would leave the kernel unable to register, which surfaces only as
	// a launch timeout.
	for name, want := range map[string]string{
		"RESPONSE_ADDRESS": "10.1.2.3:8877",
		"PUBLIC_KEY":       "MIIBIjAN",
		"KERNEL_ID":        "6f2a-....",
		"HOME":             "/home/jovyan",
	} {
		if got, ok := envValue(c, name); !ok || got != want {
			t.Fatalf("gateway env %s = %q (present=%v), want %q", name, got, ok, want)
		}
	}

	// PATH arrives populated from the gateway and already suits the kernel image,
	// so it must be preserved with the FluidCR bin dir prepended, not replaced.
	wantPath := PayloadBinDir + ":/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
	if got, _ := envValue(c, "PATH"); got != wantPath {
		t.Fatalf("PATH = %q,\nwant %q", got, wantPath)
	}

	// The gateway leaves PYTHONPATH unset, so the webhook supplies it outright.
	if got, _ := envValue(c, "PYTHONPATH"); got != PayloadMountPath {
		t.Fatalf("PYTHONPATH = %q, want %q", got, PayloadMountPath)
	}

	// Volumes and mounts render as null for a kernel that declares none; appending
	// to the nil slices must still work.
	for _, name := range []string{PayloadVolumeName, CheckpointVolumeName, IPythonVolumeName} {
		if findVolume(pod, name) == nil {
			t.Fatalf("volume %s missing", name)
		}
	}
	for _, path := range []string{PayloadMountPath, CheckpointMountPath, IPythonMountPath} {
		if findMount(c, path) == nil {
			t.Fatalf("mount %s missing", path)
		}
	}

	// Pod-level scheduling and security settings from the template are untouched.
	if pod.Spec.RuntimeClassName == nil || *pod.Spec.RuntimeClassName != "nvidia-cdi" {
		t.Fatal("runtimeClassName was altered")
	}
	if pod.Spec.NodeSelector["gpu-type"] != "V100" {
		t.Fatal("nodeSelector was altered")
	}
	if pod.Spec.SecurityContext == nil || pod.Spec.SecurityContext.RunAsUser == nil {
		t.Fatal("securityContext was altered")
	}
	if pod.Annotations["sidecar.istio.io/inject"] != "false" {
		t.Fatal("existing annotations were altered")
	}

	// Zero-notebook-code setup.
	if v, _ := envValue(c, "IPYTHONDIR"); v != IPythonMountPath {
		t.Fatalf("IPYTHONDIR = %q", v)
	}
	if v, _ := envValue(c, "FLUIDCR_NOTEBOOK_AUTO"); v != "1" {
		t.Fatalf("FLUIDCR_NOTEBOOK_AUTO = %q", v)
	}
	if v, _ := envValue(c, "FLUIDCR_NOTEBOOK_MODE"); v != "1" {
		t.Fatalf("FLUIDCR_NOTEBOOK_MODE = %q", v)
	}
}

// Without the mode annotation the same pod must be refused, since there is no
// command to wrap -- proof that notebook mode is what makes JEG pods injectable.
func TestJEGKernelPodRefusedInScriptMode(t *testing.T) {
	pod := jegKernelPod(nil)
	pod.Annotations[AnnMode] = ModeScript

	ok, reason := Mutate(pod, false, "img")
	if ok {
		t.Fatal("script mode must refuse an entrypoint-only kernel pod")
	}
	if !strings.Contains(reason, "image entrypoint") {
		t.Fatalf("reason = %q, want it to name the entrypoint problem", reason)
	}
}

func notebookPod(extra map[string]string, containers ...corev1.Container) *corev1.Pod {
	ann := map[string]string{AnnInject: "true", AnnMode: ModeNotebook}
	for k, v := range extra {
		ann[k] = v
	}
	return podWith(ann, containers...)
}

// A JEG kernel pod runs the image's own entrypoint (bootstrap-kernel.sh). Script
// mode refuses such pods because it has no argv to wrap; notebook mode must
// accept them precisely because it does not wrap anything.
func TestNotebookModeInjectsIntoEntrypointOnlyPod(t *testing.T) {
	pod := notebookPod(nil, ctr("kernel", nil, nil))

	ok, reason := Mutate(pod, false, "fluidcr-payload:0.3.3")
	if !ok {
		t.Fatalf("expected injection, got reason %q", reason)
	}

	c := pod.Spec.Containers[0]
	if len(c.Command) != 0 || len(c.Args) != 0 {
		t.Fatalf("kernel entrypoint must be left alone, got command=%v args=%v", c.Command, c.Args)
	}
	if findVolume(pod, PayloadVolumeName) == nil {
		t.Fatal("payload volume missing")
	}
	if findMount(c, PayloadMountPath) == nil {
		t.Fatal("payload mount missing")
	}
	if findMount(c, CheckpointMountPath) == nil {
		t.Fatal("checkpoint mount missing")
	}
	if len(pod.Spec.InitContainers) != 1 || pod.Spec.InitContainers[0].Name != InitContainerName {
		t.Fatalf("init container not added: %+v", pod.Spec.InitContainers)
	}
	if pod.Annotations[AnnInjected] != "true" {
		t.Fatal("injected marker not set")
	}
}

// Killing the process that holds the CUDA context is how FluidCR crosses GPU
// architectures. Wrapping a kernel with the Launcher would make that process the
// kernel itself, so a checkpoint would destroy the user's session.
func TestNotebookModeNeverWrapsTheEntrypoint(t *testing.T) {
	pod := notebookPod(nil, ctr("kernel", []string{"/usr/local/bin/bootstrap-kernel.sh"}, []string{"--arg"}))

	if ok, reason := Mutate(pod, false, "img"); !ok {
		t.Fatalf("expected injection, got %q", reason)
	}

	c := pod.Spec.Containers[0]
	if !equalSlice(c.Command, []string{"/usr/local/bin/bootstrap-kernel.sh"}) {
		t.Fatalf("command = %v, want the original entrypoint", c.Command)
	}
	if !equalSlice(c.Args, []string{"--arg"}) {
		t.Fatalf("args = %v, want preserved", c.Args)
	}
	if strings.Contains(strings.Join(c.Command, " "), "fluidcr-launcher") {
		t.Fatal("notebook mode must not wrap the kernel with the launcher")
	}
}

func TestNotebookModeEnv(t *testing.T) {
	pod := notebookPod(nil, ctr("kernel", nil, nil))
	Mutate(pod, false, "img")
	c := pod.Spec.Containers[0]

	// Keeps the payload inert outside the worker: sitecustomize loads FluidCR
	// into every process sharing PYTHONPATH, and a kernel that installed the
	// SIGUSR1 handler could be exited by a stray checkpoint signal.
	if v, _ := envValue(c, "FLUIDCR_NOTEBOOK_MODE"); v != "1" {
		t.Fatalf("FLUIDCR_NOTEBOOK_MODE = %q, want 1", v)
	}
	if v, _ := envValue(c, "FLUIDCR_NOTEBOOK_DIR"); v != NotebookSessionDir {
		t.Fatalf("FLUIDCR_NOTEBOOK_DIR = %q, want %q", v, NotebookSessionDir)
	}
	// A fixed checkpoint path keeps the Launcher and fluidcr-ctrl agreeing on one
	// lock file, and survives the Launcher coming back with a different PID.
	if v, _ := envValue(c, "FLUIDCR_CHECKPOINT_PATH"); v != NotebookCheckpointPath {
		t.Fatalf("FLUIDCR_CHECKPOINT_PATH = %q, want %q", v, NotebookCheckpointPath)
	}
	if v, _ := envValue(c, "FLUIDCR_BUFFER_DIRS"); v != NotebookSessionDir {
		t.Fatalf("FLUIDCR_BUFFER_DIRS = %q, want %q", v, NotebookSessionDir)
	}
	// The kernel must be able to import the payload and run fluidcr-launcher.
	if v, _ := envValue(c, "PYTHONPATH"); !strings.HasPrefix(v, PayloadMountPath) {
		t.Fatalf("PYTHONPATH = %q, want prefix %q", v, PayloadMountPath)
	}
	if v, _ := envValue(c, "PATH"); !strings.HasPrefix(v, PayloadBinDir+":") {
		t.Fatalf("PATH = %q, want prefix %q", v, PayloadBinDir+":")
	}
	// The operator finds the in-pod control API through this port.
	if v, _ := envValue(c, "FLUIDCR_CTRL_PORT"); v != DefaultCtrlPort {
		t.Fatalf("FLUIDCR_CTRL_PORT = %q", v)
	}
}

func TestNotebookModeRespectsUserEnvOverrides(t *testing.T) {
	pod := notebookPod(nil, corev1.Container{
		Name: "kernel",
		Env: []corev1.EnvVar{
			{Name: "FLUIDCR_CHECKPOINT_PATH", Value: "/checkpoint/custom/latest.pt"},
			{Name: "FLUIDCR_BUFFER_DIRS", Value: "/data/scratch"},
		},
	})
	Mutate(pod, false, "img")
	c := pod.Spec.Containers[0]

	if v, _ := envValue(c, "FLUIDCR_CHECKPOINT_PATH"); v != "/checkpoint/custom/latest.pt" {
		t.Fatalf("user checkpoint path overridden: %q", v)
	}
	if v, _ := envValue(c, "FLUIDCR_BUFFER_DIRS"); v != "/data/scratch:"+NotebookSessionDir {
		t.Fatalf("FLUIDCR_BUFFER_DIRS = %q, want the session dir appended", v)
	}
}

func TestNotebookModeBufferDirNotDuplicated(t *testing.T) {
	pod := notebookPod(nil, corev1.Container{
		Name: "kernel",
		Env:  []corev1.EnvVar{{Name: "FLUIDCR_BUFFER_DIRS", Value: NotebookSessionDir}},
	})
	Mutate(pod, false, "img")
	if v, _ := envValue(pod.Spec.Containers[0], "FLUIDCR_BUFFER_DIRS"); v != NotebookSessionDir {
		t.Fatalf("FLUIDCR_BUFFER_DIRS = %q, want no duplicate", v)
	}
}

func TestNotebookModeCheckpointClaim(t *testing.T) {
	pod := notebookPod(map[string]string{AnnCheckpointClaim: "ckpt-pvc"}, ctr("kernel", nil, nil))
	Mutate(pod, false, "img")
	cv := findVolume(pod, CheckpointVolumeName)
	if cv == nil || cv.PersistentVolumeClaim == nil || cv.PersistentVolumeClaim.ClaimName != "ckpt-pvc" {
		t.Fatalf("expected PVC-backed checkpoint volume, got %+v", cv)
	}
}

func TestNotebookModeMultiContainerNeedsAnnotation(t *testing.T) {
	pod := notebookPod(nil, ctr("kernel", nil, nil), ctr("sidecar", nil, nil))
	if ok, reason := Mutate(pod, false, "img"); ok {
		t.Fatalf("expected skip for multi-container pod, reason %q", reason)
	}

	targeted := notebookPod(map[string]string{AnnContainer: "kernel"}, ctr("kernel", nil, nil), ctr("sidecar", nil, nil))
	if ok, reason := Mutate(targeted, false, "img"); !ok {
		t.Fatalf("expected injection with container annotation, got %q", reason)
	}
	if findMount(targeted.Spec.Containers[0], PayloadMountPath) == nil {
		t.Fatal("payload not mounted into the annotated container")
	}
	if findMount(targeted.Spec.Containers[1], PayloadMountPath) != nil {
		t.Fatal("payload must not be mounted into the sidecar")
	}
}

func TestNotebookModeIsIdempotent(t *testing.T) {
	pod := notebookPod(nil, ctr("kernel", nil, nil))
	Mutate(pod, false, "img")
	volumes := len(pod.Spec.Volumes)
	inits := len(pod.Spec.InitContainers)

	if ok, _ := Mutate(pod, false, "img"); ok {
		t.Fatal("second Mutate must be a no-op")
	}
	if len(pod.Spec.Volumes) != volumes || len(pod.Spec.InitContainers) != inits {
		t.Fatal("second Mutate changed the pod")
	}
}

// Auto mode and magic autoload must both be reachable from the pod spec alone --
// a JEG kernel pod is rendered by the gateway, so nobody edits a notebook first.
func TestNotebookAutoFromAnnotation(t *testing.T) {
	pod := notebookPod(map[string]string{AnnNotebookAuto: "true"}, ctr("kernel", nil, nil))
	Mutate(pod, false, "img")
	if v, _ := envValue(pod.Spec.Containers[0], "FLUIDCR_NOTEBOOK_AUTO"); v != "1" {
		t.Fatalf("FLUIDCR_NOTEBOOK_AUTO = %q, want 1", v)
	}
}

func TestNotebookAutoOffByDefault(t *testing.T) {
	pod := notebookPod(nil, ctr("kernel", nil, nil))
	Mutate(pod, false, "img")
	if v, ok := envValue(pod.Spec.Containers[0], "FLUIDCR_NOTEBOOK_AUTO"); ok {
		t.Fatalf("auto must be opt-in, got FLUIDCR_NOTEBOOK_AUTO = %q", v)
	}
	// And no IPython profile unless autoload was asked for.
	if findVolume(pod, IPythonVolumeName) != nil {
		t.Fatal("IPython profile volume must be opt-in")
	}
	if _, ok := envValue(pod.Spec.Containers[0], "IPYTHONDIR"); ok {
		t.Fatal("IPYTHONDIR must not be set unless autoload is requested")
	}
}

func TestNotebookAutoloadStagesWritableIPythonProfile(t *testing.T) {
	pod := notebookPod(map[string]string{AnnNotebookAutoload: "true"}, ctr("kernel", nil, nil))
	Mutate(pod, false, "img")

	// A writable volume of its own: the payload mount is read-only and IPython
	// writes its history into the profile directory.
	v := findVolume(pod, IPythonVolumeName)
	if v == nil || v.EmptyDir == nil {
		t.Fatalf("expected an emptyDir IPython profile volume, got %+v", v)
	}
	c := pod.Spec.Containers[0]
	m := findMount(c, IPythonMountPath)
	if m == nil {
		t.Fatal("IPython profile not mounted into the kernel container")
	}
	if m.ReadOnly {
		t.Fatal("IPython profile must be writable")
	}
	if got, _ := envValue(c, "IPYTHONDIR"); got != IPythonMountPath {
		t.Fatalf("IPYTHONDIR = %q, want %q", got, IPythonMountPath)
	}

	init := pod.Spec.InitContainers[0]
	if findMount(init, IPythonStagePath) == nil {
		t.Fatal("init container cannot write the profile without mounting it")
	}
	script := strings.Join(init.Command, " ")
	for _, want := range []string{
		PayloadStagePath, // still copies the payload
		IPythonStagePath + "/profile_default/startup",
		NotebookStartupSrc,
		"chmod -R a+rwX", // kernel usually runs as a non-root user
	} {
		if !strings.Contains(script, want) {
			t.Fatalf("init script missing %q:\n%s", want, script)
		}
	}
}

// The init container inherits the pod's securityContext, and Kubeflow sets
// runAsUser on kernel pods. Operations only a file's owner may perform must not
// take the container down: `cp -a` cannot preserve ownership of root-owned files
// as a non-root user, and `chmod` cannot touch an emptyDir root it does not own.
// Both previously exited non-zero and left the pod stuck at
// "containers with incomplete status: [fluidcr-inject]".
func TestInitScriptToleratesNonRootUser(t *testing.T) {
	for _, autoload := range []bool{false, true} {
		script := initScript(autoload)

		if !strings.Contains(script, "cp -a "+PayloadMountPath+"/. "+PayloadStagePath+"/ 2>/dev/null || true") {
			t.Fatalf("payload copy must tolerate ownership-preservation failure:\n%s", script)
		}
		// Tolerating the error is only safe because the outcome is asserted.
		if !strings.Contains(script, "test -x "+PayloadStagePath+"/bin/fluidcr-launcher") {
			t.Fatalf("payload copy result must be verified:\n%s", script)
		}
		if !strings.Contains(script, "exit 1") {
			t.Fatalf("a genuinely failed copy must fail the init container:\n%s", script)
		}
	}

	withProfile := initScript(true)
	if !strings.Contains(withProfile, "chmod -R a+rwX "+IPythonStagePath+" 2>/dev/null || true") {
		t.Fatalf("chmod must be best-effort:\n%s", withProfile)
	}
	// An open history.sqlite fd on the injected emptyDir makes CRIU restore fail:
	// the volume comes back empty and the fd cannot be reopened.
	if !strings.Contains(withProfile, `c.HistoryManager.hist_file = ":memory:"`) {
		t.Fatalf("staged profile must keep IPython history off disk:\n%s", withProfile)
	}
	if !strings.Contains(withProfile, IPythonStagePath+"/profile_default/ipython_kernel_config.py") {
		t.Fatalf("history config must land in the staged profile:\n%s", withProfile)
	}
	if !strings.Contains(withProfile, "test -f "+IPythonStagePath+"/profile_default/startup/00-fluidcr.py") {
		t.Fatalf("staged startup file must be verified:\n%s", withProfile)
	}
}

func TestScriptModeNeverStagesIPythonProfile(t *testing.T) {
	pod := podWith(
		map[string]string{AnnNotebookAutoload: "true"},
		ctr("trainer", []string{"python", "train.py"}, nil),
	)
	Mutate(pod, true, "img")
	if findVolume(pod, IPythonVolumeName) != nil {
		t.Fatal("script mode must ignore the notebook autoload annotation")
	}
	if strings.Contains(strings.Join(pod.Spec.InitContainers[0].Command, " "), IPythonStagePath) {
		t.Fatal("script mode init container must not stage an IPython profile")
	}
}

func TestAnnotationTrueAcceptsCommonSpellings(t *testing.T) {
	for _, value := range []string{"true", "TRUE", "1", "yes", " true "} {
		pod := podWith(map[string]string{AnnNotebookAuto: value}, ctr("c", nil, nil))
		if !annotationTrue(pod, AnnNotebookAuto) {
			t.Fatalf("annotationTrue(%q) = false, want true", value)
		}
	}
	for _, value := range []string{"", "false", "0", "no", "maybe"} {
		pod := podWith(map[string]string{AnnNotebookAuto: value}, ctr("c", nil, nil))
		if annotationTrue(pod, AnnNotebookAuto) {
			t.Fatalf("annotationTrue(%q) = true, want false", value)
		}
	}
}

// Enterprise Gateway copies its whole environment into kernel pods, so IPYTHONDIR
// often arrives already set. Autoload cannot work then -- the staged profile would
// never be read -- so it must be skipped outright rather than leaving behind a dead
// volume and no explanation for why the magics never loaded.
func TestNotebookAutoloadSkippedWhenIPythonDirPreset(t *testing.T) {
	pod := notebookPod(map[string]string{AnnNotebookAutoload: "true"}, corev1.Container{
		Name: "kernel",
		Env:  []corev1.EnvVar{{Name: "IPYTHONDIR", Value: "/opt/custom_kernels/ipython_config"}},
	})

	ok, reason := Mutate(pod, false, "img")
	if !ok {
		t.Fatalf("pod must still be injected, got %q", reason)
	}

	// The user's profile wins.
	if v, _ := envValue(pod.Spec.Containers[0], "IPYTHONDIR"); v != "/opt/custom_kernels/ipython_config" {
		t.Fatalf("user IPYTHONDIR overridden: %q", v)
	}
	// No dead volume, no pointless staging.
	if findVolume(pod, IPythonVolumeName) != nil {
		t.Fatal("must not stage a profile the kernel will never read")
	}
	if findMount(pod.Spec.Containers[0], IPythonMountPath) != nil {
		t.Fatal("must not mount an unread profile")
	}
	if strings.Contains(strings.Join(pod.Spec.InitContainers[0].Command, " "), IPythonStagePath) {
		t.Fatal("init container must not stage the profile")
	}
	// The reason has to name the cause; it is the only signal an operator gets.
	if !strings.Contains(reason, "IPYTHONDIR") {
		t.Fatalf("reason = %q, want it to explain the skip", reason)
	}

	// Everything else notebook mode provides must still be there.
	if v, _ := envValue(pod.Spec.Containers[0], "FLUIDCR_NOTEBOOK_MODE"); v != "1" {
		t.Fatal("notebook mode env missing")
	}
	if findVolume(pod, PayloadVolumeName) == nil {
		t.Fatal("payload volume missing")
	}
}

func TestInjectionMode(t *testing.T) {
	tests := []struct {
		value string
		want  string
	}{
		{"", ModeScript},
		{ModeScript, ModeScript},
		{ModeNotebook, ModeNotebook},
		{"bogus", ""},
	}
	for _, tt := range tests {
		ann := map[string]string{}
		if tt.value != "" {
			ann[AnnMode] = tt.value
		}
		got, reason := injectionMode(podWith(ann, ctr("c", nil, nil)))
		if got != tt.want {
			t.Fatalf("injectionMode(%q) = %q (%s), want %q", tt.value, got, reason, tt.want)
		}
	}
}

func TestUnknownModeIsNotInjected(t *testing.T) {
	pod := podWith(map[string]string{AnnInject: "true", AnnMode: "bogus"}, ctr("c", []string{"python", "train.py"}, nil))
	ok, reason := Mutate(pod, true, "img")
	if ok {
		t.Fatal("unknown mode must not be injected")
	}
	if !strings.Contains(reason, "unknown") {
		t.Fatalf("reason = %q, want it to mention the unknown mode", reason)
	}
}

// Script mode must be untouched by the notebook work.
func TestScriptModeStillWrapsEntrypoint(t *testing.T) {
	pod := podWith(map[string]string{AnnMode: ModeScript}, ctr("trainer", []string{"python", "-u", "/workspace/train.py"}, nil))
	if ok, reason := Mutate(pod, true, "img"); !ok {
		t.Fatalf("expected injection, got %q", reason)
	}
	want := []string{"python", LauncherBin, "python", "-u", "/workspace/train.py"}
	if !equalSlice(pod.Spec.Containers[0].Command, want) {
		t.Fatalf("command = %v, want %v", pod.Spec.Containers[0].Command, want)
	}
	if _, ok := envValue(pod.Spec.Containers[0], "FLUIDCR_NOTEBOOK_MODE"); ok {
		t.Fatal("script mode must not set FLUIDCR_NOTEBOOK_MODE")
	}
}
