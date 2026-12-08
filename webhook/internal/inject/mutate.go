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
