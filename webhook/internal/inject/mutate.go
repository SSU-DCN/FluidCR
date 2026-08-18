package inject

import (
	"strings"

	"github.com/google/shlex"
	corev1 "k8s.io/api/core/v1"
)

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

	mode, reason := injectionMode(pod)
	if mode == "" {
		return false, reason
	}

	if mode == ModeNotebook {
		// No command resolution and no entrypoint rewrite: the kernel keeps its
		// own entrypoint (JEG kernel pods rely on the image's, which script mode
		// refuses to touch) and starts the GPU worker itself.
		autoload := annotationTrue(pod, AnnNotebookAutoload)
		// Autoload works by pointing IPYTHONDIR at an injected profile, so it
		// cannot work when the container already declares IPYTHONDIR: that value
		// is preserved, and the staged profile would never be read. Enterprise
		// Gateway makes this common -- it copies the gateway process's entire
		// environment into every kernel pod, IPYTHONDIR included. Staging anyway
		// would leave a dead volume and no clue why the magics never loaded, so
		// skip it and report the reason, which reaches the webhook log.
		presetIPythonDir := autoload && hasEnv(&pod.Spec.Containers[idx], "IPYTHONDIR")
		stageProfile := autoload && !presetIPythonDir

		addPayloadVolume(pod, idx)
		addInitContainer(pod, payloadImage, stageProfile)
		injectEnv(pod, idx)
		injectNotebookEnv(pod, idx)
		if stageProfile {
			addIPythonProfile(pod, idx)
		}
		if annotationTrue(pod, AnnNotebookAuto) {
			setEnvIfAbsent(&pod.Spec.Containers[idx], "FLUIDCR_NOTEBOOK_AUTO", "1")
		}
		ensureCheckpointVolume(pod, idx)
		markInjected(pod)

		if presetIPythonDir {
			return true, "injected (notebook mode); " + AnnNotebookAutoload +
				" skipped because the container already sets IPYTHONDIR -- load the" +
				" magics from that profile's startup dir, or with %load_ext" +
				" fluidcr.notebook"
		}
		return true, "injected (notebook mode)"
	}

	argv, reason := resolveCommand(pod, idx)
	if argv == nil {
		return false, reason
	}

	addPayloadVolume(pod, idx)
	addInitContainer(pod, payloadImage, false)
	rewriteEntrypoint(pod, idx, argv)
	injectEnv(pod, idx)
	ensureCheckpointVolume(pod, idx)
	markInjected(pod)
	return true, "injected"
}

// annotationTrue reports whether an opt-in annotation is set to a truthy value.
func annotationTrue(pod *corev1.Pod, name string) bool {
	switch strings.ToLower(strings.TrimSpace(pod.Annotations[name])) {
	case "true", "1", "yes":
		return true
	}
	return false
}

// injectionMode resolves the requested mode, returning "" with a reason when the
// annotation names something unknown.
func injectionMode(pod *corev1.Pod) (string, string) {
	switch value := pod.Annotations[AnnMode]; value {
	case "":
		return ModeScript, ""
	case ModeScript, ModeNotebook:
		return value, ""
	default:
		return "", "unknown " + AnnMode + " value " + value
	}
}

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

func addInitContainer(pod *corev1.Pod, payloadImage string, stageIPythonProfile bool) {
	mounts := []corev1.VolumeMount{
		{Name: PayloadVolumeName, MountPath: PayloadStagePath},
	}
	if stageIPythonProfile {
		mounts = append(mounts, corev1.VolumeMount{
			Name: IPythonVolumeName, MountPath: IPythonStagePath,
		})
	}

	pod.Spec.InitContainers = append(pod.Spec.InitContainers, corev1.Container{
		Name:         InitContainerName,
		Image:        payloadImage,
		Command:      []string{"sh", "-c", initScript(stageIPythonProfile)},
		VolumeMounts: mounts,
	})
}

// initScript builds the payload-staging script.
//
// It has to survive running as an arbitrary user: the init container inherits the
// pod's securityContext, and platforms that manage notebooks (Kubeflow, for one)
// set runAsUser on kernel pods. Operations that only a file's owner may perform
// are therefore attempted but never allowed to fail the container, and what
// actually matters is asserted explicitly afterwards.
func initScript(stageIPythonProfile bool) string {
	// cp -a preserves timestamps, which keeps the payload's precompiled .pyc files
	// valid. It also tries to preserve ownership, which is not permitted for a
	// non-root user copying root-owned files; the copy itself still succeeds, so
	// that error is discarded and the result verified instead of trusted.
	parts := []string{
		"cp -a " + PayloadMountPath + "/. " + PayloadStagePath + "/ 2>/dev/null || true",
		"if ! test -x " + PayloadStagePath + "/bin/fluidcr-launcher; then" +
			" echo 'fluidcr: payload copy failed' >&2; exit 1; fi",
	}

	if stageIPythonProfile {
		startup := IPythonStagePath + "/profile_default/startup/00-fluidcr.py"
		config := IPythonStagePath + "/profile_default/ipython_kernel_config.py"
		parts = append(parts,
			"mkdir -p "+IPythonStagePath+"/profile_default/startup",
			"cp "+NotebookStartupSrc+" "+startup,
			// The profile lives on an emptyDir, so IPython's history database would
			// be an open fd on a volume that comes back empty after a restore --
			// CRIU cannot reopen it and the restore fails outright, defeating the
			// migration this whole mode exists to perform. ":memory:" is IPython's
			// documented way to keep history without a file.
			"printf '%s\\n' 'c.HistoryManager.hist_file = \":memory:\"' > "+config,
			// Widening permissions matters only when the init container runs as
			// root and the kernel as someone else. When the init container is
			// itself non-root it cannot chmod the volume root it does not own --
			// and does not need to, because kubelet has applied the pod's fsGroup
			// to the volume, so the kernel can already write there.
			"chmod -R a+rwX "+IPythonStagePath+" 2>/dev/null || true",
			"if ! test -f "+startup+"; then"+
				" echo 'fluidcr: ipython profile staging failed' >&2; exit 1; fi",
		)
	}

	return strings.Join(parts, "\n")
}

// addIPythonProfile mounts a writable IPython profile and points IPYTHONDIR at
// it, so every kernel in the pod loads the FluidCR magics without a %load_ext
// line. This replaces any profile baked into the kernel image, which is why it is
// opt-in via AnnNotebookAutoload.
func addIPythonProfile(pod *corev1.Pod, idx int) {
	pod.Spec.Volumes = append(pod.Spec.Volumes, corev1.Volume{
		Name:         IPythonVolumeName,
		VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}},
	})
	c := &pod.Spec.Containers[idx]
	c.VolumeMounts = append(c.VolumeMounts, corev1.VolumeMount{
		Name:      IPythonVolumeName,
		MountPath: IPythonMountPath,
	})
	setEnvIfAbsent(c, "IPYTHONDIR", IPythonMountPath)
}

func rewriteEntrypoint(pod *corev1.Pod, idx int, argv []string) {
	c := &pod.Spec.Containers[idx]
	// Wrap with the package launcher console script (not the legacy
	// launcher.py): it registers the worker PID and starts the control API.
	c.Command = append([]string{"python", LauncherBin}, argv...)
	c.Args = nil
}

func injectEnv(pod *corev1.Pod, idx int) {
	c := &pod.Spec.Containers[idx]
	prependPythonPath(c)
	prependPath(c)
	setEnvIfAbsent(c, "FLUIDCR_CHECKPOINT_DIR", CheckpointMountPath)
	setEnvIfAbsent(c, "FLUIDCR_CTRL_PORT", DefaultCtrlPort)
	setEnvIfAbsent(c, "FLUIDCR_REGISTRY_DIR", RegistryDir)
}

// injectNotebookEnv adds the variables the notebook split relies on.
//
// FLUIDCR_NOTEBOOK_MODE is what keeps the payload inert everywhere except the
// Worker: PYTHONPATH makes sitecustomize load FluidCR into every process in the
// container, and a kernel that installed the SIGUSR1 handler could be exited by a
// stray checkpoint signal. The Launcher marks the processes it spawns with
// FLUIDCR_ROLE=worker, and only those run the live payload.
func injectNotebookEnv(pod *corev1.Pod, idx int) {
	c := &pod.Spec.Containers[idx]
	setEnvIfAbsent(c, "FLUIDCR_NOTEBOOK_MODE", "1")
	setEnvIfAbsent(c, "FLUIDCR_NOTEBOOK_DIR", NotebookSessionDir)
	setEnvIfAbsent(c, "FLUIDCR_CHECKPOINT_PATH", NotebookCheckpointPath)
	appendBufferDir(c, NotebookSessionDir)
}

// appendBufferDir adds dir to FLUIDCR_BUFFER_DIRS, which tells the Launcher to
// carry that directory's contents through the snapshot in RAM. The notebook
// session directory holds the replay log and cell sources a respawned worker
// needs to rebuild its namespace.
func appendBufferDir(c *corev1.Container, dir string) {
	for i := range c.Env {
		if c.Env[i].Name != "FLUIDCR_BUFFER_DIRS" {
			continue
		}
		for _, existing := range strings.Split(c.Env[i].Value, ":") {
			if existing == dir {
				return
			}
		}
		if c.Env[i].Value == "" {
			c.Env[i].Value = dir
		} else {
			c.Env[i].Value = c.Env[i].Value + ":" + dir
		}
		return
	}
	c.Env = append(c.Env, corev1.EnvVar{Name: "FLUIDCR_BUFFER_DIRS", Value: dir})
}

// prependPath puts the FluidCR console-script dir at the front of PATH so the
// main container can run `fluidcr-launcher` / `fluidcr-ctrl` directly. A
// user-declared PATH is preserved (we prepend to it); otherwise we synthesise a
// sensible default.
func prependPath(c *corev1.Container) {
	for i := range c.Env {
		if c.Env[i].Name != "PATH" {
			continue
		}
		switch {
		case c.Env[i].Value == "":
			c.Env[i].Value = PayloadBinDir + ":" + DefaultPathSuffix
		case !strings.HasPrefix(c.Env[i].Value, PayloadBinDir):
			c.Env[i].Value = PayloadBinDir + ":" + c.Env[i].Value
		}
		return
	}
	c.Env = append(c.Env, corev1.EnvVar{Name: "PATH", Value: PayloadBinDir + ":" + DefaultPathSuffix})
}

func hasEnv(c *corev1.Container, name string) bool {
	for i := range c.Env {
		if c.Env[i].Name == name {
			return true
		}
	}
	return false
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
