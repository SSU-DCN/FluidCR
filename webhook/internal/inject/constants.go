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
	AnnMode            = group + "/mode"             // "script" (default) | "notebook"
	AnnInjected        = group + "/injected"         // marker written by the webhook

	// AnnNotebookAuto routes every ordinary notebook cell to the GPU worker, so
	// no cell needs a %%fluidcr marker. Notebook mode only.
	AnnNotebookAuto = group + "/notebook-auto"
	// AnnNotebookAutoload loads the FluidCR magics into every kernel in the pod,
	// so a notebook needs no %load_ext line. Notebook mode only.
	//
	// This works by pointing IPYTHONDIR at an injected, writable profile
	// directory, which REPLACES any IPython profile baked into the kernel image
	// (custom startup files, profile config). Hence opt-in. To keep the image's
	// profile, leave this off and bake fluidcr/notebook/ipython_startup.py into
	// the image at ~/.ipython/profile_default/startup/00-fluidcr.py instead.
	AnnNotebookAutoload = group + "/notebook-autoload"
)

// Injection modes.
//
// ModeScript is the original behaviour: the container's entrypoint is wrapped
// with fluidcr-launcher, so the training process itself is the migratable
// Worker.
//
// ModeNotebook targets Jupyter kernel pods (e.g. created by Enterprise
// Gateway). The entrypoint is deliberately NOT rewrapped: killing the process
// that holds the CUDA context is how FluidCR survives a move between GPU
// architectures, and doing that to a kernel would destroy the user's session.
// The payload, env and /checkpoint volume are injected so the kernel can start a
// separate GPU worker under the Launcher (see the fluidcr.notebook package),
// which keeps the kernel itself CPU-only and migratable.
const (
	ModeScript   = "script"
	ModeNotebook = "notebook"
)

// Names of the objects the webhook injects.
const (
	PayloadVolumeName    = "fluidcr-payload"
	CheckpointVolumeName = "fluidcr-checkpoint"
	IPythonVolumeName    = "fluidcr-ipython"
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

// NotebookSessionDir is the pod-local directory holding notebook session state
// (replay log, cell sources, job output, control socket). The Launcher buffers
// it into RAM across a snapshot, so it must not live on the checkpoint volume,
// which may be shared between pods.
const NotebookSessionDir = "/tmp/fluidcr-notebook"

// NotebookCheckpointPath pins the notebook worker's checkpoint to a fixed path
// instead of the default PID-derived one.
//
// Two things depend on this being deterministic: the checkpoint has to be found
// again after a restore, where the Launcher may not come back with the same PID;
// and `fluidcr-ctrl` resolves the lock file from this same variable, so an
// explicit value keeps the CLI, the in-pod REST API and the Launcher agreeing on
// one lock path.
const NotebookCheckpointPath = CheckpointMountPath + "/notebook/latest.pt"

// IPython profile paths used by notebook autoload. The profile directory must be
// a writable volume of its own: IPython writes history there, and the payload
// mount is read-only.
const (
	IPythonMountPath = "/var/run/fluidcr-ipython" // main container (IPYTHONDIR)
	IPythonStagePath = "/fluidcr-ipython"         // init container
)

// NotebookStartupSrc is the startup snippet inside the payload IMAGE (not the
// shared volume), which the init container copies into the IPython profile.
const NotebookStartupSrc = PayloadMountPath + "/fluidcr/notebook/ipython_startup.py"

// DefaultPathSuffix is appended after PayloadBinDir when the webhook has to
// synthesise a PATH (the container did not declare one). It covers conda-based
// PyTorch images (/opt/conda/bin) and Debian-based python images.
const DefaultPathSuffix = "/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
