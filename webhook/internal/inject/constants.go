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

// DefaultCtrlPort is the default FluidCR control-server port injected as env.
const DefaultCtrlPort = "8298"
