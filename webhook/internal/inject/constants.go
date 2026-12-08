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

// PayloadBinDir holds the console scripts (fluidcr-launcher, fluidcr-ctrl)
// produced when the FluidCR wheel is installed into the payload image.
const PayloadBinDir = PayloadMountPath + "/bin"

// LauncherBin is the package launcher console script. Unlike the legacy
// top-level launcher.py, it registers the worker PID and starts the in-container
// control API, which fluidcr-ctrl relies on for `checkpoint --all`.
const LauncherBin = PayloadBinDir + "/fluidcr-launcher"

// DefaultCtrlPort is the default FluidCR control-server port injected as env.
const DefaultCtrlPort = "8298"

// RegistryDir is the pod-local worker registry the launcher writes to and
// fluidcr-ctrl reads from. It is kept off the (possibly shared) checkpoint
// volume so registrations never collide across pods.
const RegistryDir = "/tmp/fluidcr-workers"

// DefaultPathSuffix is appended after PayloadBinDir when the webhook has to
// synthesise a PATH (the container did not declare one). It covers conda-based
// PyTorch images (/opt/conda/bin) and Debian-based python images.
const DefaultPathSuffix = "/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
