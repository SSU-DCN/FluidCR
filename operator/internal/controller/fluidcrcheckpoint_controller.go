/*
Copyright 2026 Leehun.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package controller

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/tools/record"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	logf "sigs.k8s.io/controller-runtime/pkg/log"

	fluidcrv1alpha1 "github.com/lehuannhatrang/fluidcr/operator/api/v1alpha1"
	"github.com/lehuannhatrang/fluidcr/operator/internal/ctrlapi"
	"github.com/lehuannhatrang/fluidcr/operator/internal/podexec"
)

const (
	defaultFCAppCheckpointTimeoutSec = 300
	defaultFCParkTimeoutSec          = 900
	defaultFCKubeletTimeoutSec       = 600
	defaultFCTeardownTimeoutSec      = 300

	// fcParkPollInterval is how often the round re-asks the pod whether it has
	// parked. The wait is minutes long, so polling harder only adds exec churn.
	fcParkPollInterval = 5 * time.Second

	// fcStatusExecTimeout bounds one `fluidcr-ctrl status` call. The command
	// stats a few files and prints them, so a call that takes longer than this
	// is a wedged container rather than a slow one.
	fcStatusExecTimeout = 30 * time.Second

	// ctrlBinary is the in-pod FluidCR control CLI, on PATH in any container the
	// FluidCR wheel is installed in.
	ctrlBinary = "fluidcr-ctrl"
)

// PodExecAPI is the subset of pods/exec the controller uses. Both streams are
// returned even on error, because `fluidcr-ctrl` prints its diagnosis and then
// exits non-zero.
type PodExecAPI interface {
	Exec(ctx context.Context, namespace, pod, container string, command []string, timeout time.Duration) (stdout, stderr string, err error)
}

// FluidCRCheckpointReconciler reconciles a FluidCRCheckpoint object.
type FluidCRCheckpointReconciler struct {
	client.Client
	Scheme        *runtime.Scheme
	ExecClient    PodExecAPI
	KubeletClient KubeletAPI
	// Recorder emits one event per pod stage change; nil disables the events.
	Recorder record.EventRecorder
}

// podStageFields points at the stage fields of one pod's status.
func podStageFields(ps *fluidcrv1alpha1.PodCheckpointStatus) stageFields {
	return stageFields{stage: &ps.Stage, detail: &ps.StageDetail}
}

// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=fluidcrcheckpoints,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=fluidcrcheckpoints/status,verbs=get;update;patch
// +kubebuilder:rbac:groups="",resources=events,verbs=create;patch
// +kubebuilder:rbac:groups="",resources=pods,verbs=get;list;watch;delete
// +kubebuilder:rbac:groups="",resources=pods/exec,verbs=create
// +kubebuilder:rbac:groups="",resources=nodes/checkpoint,verbs=create
// +kubebuilder:rbac:groups=apps,resources=deployments;statefulsets,verbs=get;list;watch;update;patch
// +kubebuilder:rbac:groups=batch,resources=jobs,verbs=get;list;watch;update;patch

// Reconcile drives a FluidCRCheckpoint through trigger, park, dump and remove.
func (r *FluidCRCheckpointReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	log := logf.FromContext(ctx)

	var fc fluidcrv1alpha1.FluidCRCheckpoint
	if err := r.Get(ctx, req.NamespacedName, &fc); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}

	// No finalizer, on purpose. FluidCRMigration needs one because it owes the
	// workload a resume; this resource owes it nothing. A round interrupted by a
	// delete leaves the pod exactly as it found it -- alive, parked at its lock,
	// still holding its GPU -- which is what a failure leaves behind too, and
	// what `fluidcr-ctrl resume --all` exists to undo.
	if fc.DeletionTimestamp != nil {
		return ctrl.Result{}, nil
	}

	// Single-shot: do nothing once terminal for the current spec generation.
	if isCheckpointTerminal(fc.Status.Phase) && fc.Status.ObservedGeneration == fc.Generation {
		return ctrl.Result{}, nil
	}

	log.Info("Reconciling FluidCRCheckpoint", "workload", fc.Spec.WorkloadRef.Name, "phase", fc.Status.Phase)
	return r.reconcileWorkflow(ctx, &fc)
}

// reconcileWorkflow advances a round through its steps, persisting status
// between them so a controller restart resumes where it left off rather than
// re-running a step that cannot be re-run.
func (r *FluidCRCheckpointReconciler) reconcileWorkflow(ctx context.Context, fc *fluidcrv1alpha1.FluidCRCheckpoint) (ctrl.Result, error) {
	// Re-trigger: a terminal round whose spec advanced starts over.
	if isCheckpointTerminal(fc.Status.Phase) && fc.Status.ObservedGeneration != fc.Generation {
		fc.Status = fluidcrv1alpha1.FluidCRCheckpointStatus{}
	}

	// Past the CRIU dump, the recorded pod -- not the cluster -- is the round's
	// record of what it targeted. The pod is being removed on purpose by then, so
	// resolving the workload again would find nothing eligible and stall the round
	// in Pending while its own teardown was the reason.
	if teardownReached(fc) {
		return r.teardown(ctx, fc)
	}

	pod, container, res, err := r.resolveTarget(ctx, fc)
	if res != nil || err != nil {
		return derefResult(res), err
	}

	if fc.Status.StartTime == nil {
		now := metav1.Now()
		fc.Status.StartTime = &now
	}
	fc.Status.ObservedGeneration = fc.Generation
	if ps := ensureCheckpointPodStatus(fc, pod.name, pod.nodeName, pod.podIP, container); ps.Phase == "" {
		ps.Phase = fluidcrv1alpha1.CheckpointPodPhasePending
	}

	// Step 1: deliver the trigger. One exec, once, into the one target container.
	if podPhaseRank(fc, pod.name) < checkpointPodRank(fluidcrv1alpha1.CheckpointPodPhaseAppCheckpointRequested) {
		if res, err := r.triggerAppCheckpoint(ctx, fc, pod, container); res != nil || err != nil {
			return derefResult(res), err
		}
	}

	// Step 2: wait for the pod to actually park. The trigger returns as soon as
	// the signal is sent, so dumping on its say-so would archive a container that
	// still holds its VRAM.
	if podPhaseRank(fc, pod.name) < checkpointPodRank(fluidcrv1alpha1.CheckpointPodPhaseAppCheckpointed) {
		if res, err := r.awaitPark(ctx, fc, pod, container); res != nil || err != nil {
			return derefResult(res), err
		}
	}

	// Step 3: the CRIU dump.
	if podPhaseRank(fc, pod.name) < checkpointPodRank(fluidcrv1alpha1.CheckpointPodPhaseContainerCheckpointed) {
		if res, err := r.dumpContainer(ctx, fc, pod, container); res != nil || err != nil {
			return derefResult(res), err
		}
	}

	// Step 4: remove the pod, which is what actually frees the device.
	return r.teardown(ctx, fc)
}

// podTarget is the pod facts the round needs after resolution: its identity, the
// node holding its archive, and the host to ask for the CRIU dump.
type podTarget struct {
	namespace string
	name      string
	nodeName  string
	podIP     string
	hostIP    string
}

// resolveTarget resolves the workload reference to the single pod this round
// acts on. A non-nil result means the caller should return it: either the round
// is waiting for a pod to appear, or it failed on something terminal.
func (r *FluidCRCheckpointReconciler) resolveTarget(ctx context.Context, fc *fluidcrv1alpha1.FluidCRCheckpoint) (podTarget, string, *ctrl.Result, error) {
	pods, err := resolveWorkloadPods(ctx, r.Client, fc.Spec.WorkloadRef, fc.Namespace, isRunningPod)
	if err != nil {
		// Workload not found yet / transient list error: wait and retry.
		res, rerr := r.fcWaiting(ctx, fc, fmt.Sprintf("waiting for workload pods: %v", err))
		return podTarget{}, "", &res, rerr
	}
	if len(pods) == 0 {
		res, rerr := r.fcWaiting(ctx, fc, "no Running pods found for workload")
		return podTarget{}, "", &res, rerr
	}
	if len(pods) > 1 {
		// Terminal, and nothing has been signalled yet. Checkpointing one of them
		// would park the rest with no archive of their own, which is a job nobody
		// can restore as a whole -- a worse outcome than refusing.
		names := make([]string, 0, len(pods))
		for i := range pods {
			names = append(names, pods[i].Name)
		}
		res, rerr := r.fcFailed(ctx, fc, fmt.Sprintf(
			"%s %s has %d Running pods (%s); FluidCRCheckpoint targets a single pod. "+
				"Scale the workload to one replica, or use TrainingCheckpoint for a multi-rank job",
			fc.Spec.WorkloadRef.Kind, fc.Spec.WorkloadRef.Name, len(pods), strings.Join(names, ", ")))
		return podTarget{}, "", &res, rerr
	}

	pod := &pods[0]
	container, err := resolveContainerName(pod, fc.Spec.Container)
	if err != nil {
		// Configuration error: terminal, and nothing has been signalled yet.
		res, rerr := r.fcFailed(ctx, fc, err.Error())
		return podTarget{}, "", &res, rerr
	}
	return podTarget{
		namespace: pod.Namespace,
		name:      pod.Name,
		nodeName:  pod.Spec.NodeName,
		podIP:     pod.Status.PodIP,
		hostIP:    pod.Status.HostIP,
	}, container, nil, nil
}

// triggerAppCheckpoint runs `fluidcr-ctrl checkpoint --rank all` in the target
// container: the pod saves its state, releases its GPU and parks at its lock.
//
// The pod is marked AppCheckpointRequested and the status persisted BEFORE the
// exec, not after. The trigger advances the shared migration generation and
// rewrites the target manifest, so delivering it twice is the one mistake this
// step must never make -- and a controller that dies between the exec and the
// status write would do exactly that on its next pass. Marking first turns that
// crash into a park that never arrives, which times out with the pod alive and
// nothing deleted.
func (r *FluidCRCheckpointReconciler) triggerAppCheckpoint(ctx context.Context, fc *fluidcrv1alpha1.FluidCRCheckpoint, pod podTarget, container string) (*ctrl.Result, error) {
	command := []string{ctrlBinary, "checkpoint", "--rank", "all"}

	// Preflight. The shared volume must be clean before a round is declared,
	// because in single-pod mode the park check has no lock age to test: the pod
	// has no per-rank directory, so `own_lock` is structurally false and the check
	// falls back to "a lock exists and no worker holds a GPU". A lock left behind
	// by an abandoned round satisfies that, so refusing a dirty start is what
	// makes the fallback mean what it says.
	//
	// A status call that fails is not a dirty volume, so it waits rather than
	// failing: a pod still installing the wheel gets to finish.
	st, err := r.execStatus(ctx, pod, container)
	if err != nil {
		res, rerr := r.fcWaiting(ctx, fc, fmt.Sprintf("preflight status on %s: %v", pod.name, err))
		return &res, rerr
	}
	stage, detail := stageFromStatus(st, nil)
	setStage(r.Recorder, fc, pod.name, podStageFields(checkpointPodStatus(fc, pod.name)), stage, detail)
	if stale := st.StaleState(); stale != "" {
		res, rerr := r.fcFailed(ctx, fc, fmt.Sprintf(
			"%s reports leftover coordination state before this round started: %s. "+
				"Clear it with `fluidcr-ctrl resume --all` in the pod, then re-apply. "+
				"Nothing was signalled", pod.name, stale))
		return &res, rerr
	}

	fc.Status.Phase = fluidcrv1alpha1.FCPhaseAppCheckpointing
	fc.Status.Message = fmt.Sprintf("exec %s in %s (container %s)", strings.Join(command, " "), pod.name, container)
	now := metav1.Now()
	fc.Status.AppCheckpointRequestedTime = &now
	checkpointPodStatus(fc, pod.name).Phase = fluidcrv1alpha1.CheckpointPodPhaseAppCheckpointRequested
	if err := r.saveCheckpointStatus(ctx, fc); err != nil {
		return &ctrl.Result{}, err
	}

	stdout, _, execErr := r.ExecClient.Exec(ctx, pod.namespace, pod.name, container, command,
		secondsOrDefault(fc.Spec.AppCheckpointTimeoutSeconds, defaultFCAppCheckpointTimeoutSec))
	// Re-resolved after the save on purpose: a conflict retry replaces the object
	// the previous pointer came from, so mutations through it would be dropped.
	ps := checkpointPodStatus(fc, pod.name)
	if execErr != nil {
		ps.Phase = fluidcrv1alpha1.CheckpointPodPhaseFailed
		ps.Message = fmt.Sprintf("app checkpoint: %v", execErr)
		// The CLI writes the manifest and bumps the generation before it looks for
		// a worker to signal, so even a failed trigger can leave a target set on
		// the shared volume. `resume --all` is what clears it.
		res, rerr := r.fcFailed(ctx, fc, fmt.Sprintf("app checkpoint failed on %s: %v. "+
			"No pod was deleted. The trigger may still have left a target manifest on the shared volume: "+
			"clear it with `fluidcr-ctrl resume --all` before starting another round", pod.name, execErr))
		return &res, rerr
	}

	ps.AppCheckpointResult = summarizeExecOutput(stdout)
	ps.Message = "saving state and releasing GPU"
	if err := r.saveCheckpointStatus(ctx, fc); err != nil {
		return &ctrl.Result{}, err
	}
	// Hand the park its own pass rather than blocking this one: the save takes as
	// long as the model is large, and a reconcile that sat through it would hold a
	// worker for minutes and lose its place on a restart.
	return &ctrl.Result{RequeueAfter: fcParkPollInterval}, nil
}

// awaitPark polls the pod until it reports the park that belongs to this round:
// state written, GPU released, launcher waiting at its lock.
func (r *FluidCRCheckpointReconciler) awaitPark(ctx context.Context, fc *fluidcrv1alpha1.FluidCRCheckpoint, pod podTarget, container string) (*ctrl.Result, error) {
	fc.Status.Phase = fluidcrv1alpha1.FCPhaseWaitingForPark
	parkTimeout := secondsOrDefault(fc.Spec.ParkTimeoutSeconds, defaultFCParkTimeoutSec)

	// A field left unset arrives as 0 and the CRD stamps its 60s default, so a 0
	// read here was written deliberately -- and no tolerance at all is a valid,
	// strict choice. Reading the field directly is what keeps the two apart.
	slack := time.Duration(fc.Spec.ParkLockSlackSeconds) * time.Second

	// The lock must belong to THIS round, so its age is measured against how long
	// ago the round was declared.
	var elapsed time.Duration
	if fc.Status.AppCheckpointRequestedTime != nil {
		elapsed = time.Since(fc.Status.AppCheckpointRequestedTime.Time)
	}

	st, err := r.execStatus(ctx, pod, container)
	stage, stageDetail := stageFromStatus(st, err)
	setStage(r.Recorder, fc, pod.name, podStageFields(checkpointPodStatus(fc, pod.name)), stage, stageDetail)
	var detail string
	switch {
	case err != nil:
		// A status call can fail transiently while the worker tears its context
		// down, so this is only fatal once the round is out of time.
		detail = err.Error()
	case !parkedForRound(st, elapsed, slack):
		detail = parkDetail(st, false)
	default:
		ps := checkpointPodStatus(fc, pod.name)
		ps.Phase = fluidcrv1alpha1.CheckpointPodPhaseAppCheckpointed
		ps.Message = ""
		if err := r.saveCheckpointStatus(ctx, fc); err != nil {
			return &ctrl.Result{}, err
		}
		return nil, nil
	}

	ps := checkpointPodStatus(fc, pod.name)
	if expired(fc.Status.AppCheckpointRequestedTime, parkTimeout) {
		ps.Phase = fluidcrv1alpha1.CheckpointPodPhaseFailed
		ps.Message = "did not park: " + detail
		res, rerr := r.fcFailed(ctx, fc,
			fmt.Sprintf("timed out waiting for %s to park: %s%s", pod.name, detail, pausedHint(fc)))
		return &res, rerr
	}

	ps.Message = "waiting to park: " + detail
	fc.Status.Message = fmt.Sprintf("waiting for %s to park: %s", pod.name, detail)
	if err := r.saveCheckpointStatus(ctx, fc); err != nil {
		return &ctrl.Result{}, err
	}
	return &ctrl.Result{RequeueAfter: fcParkPollInterval}, nil
}

// dumpContainer asks the kubelet for a CRIU checkpoint of the target container.
func (r *FluidCRCheckpointReconciler) dumpContainer(ctx context.Context, fc *fluidcrv1alpha1.FluidCRCheckpoint, pod podTarget, container string) (*ctrl.Result, error) {
	log := logf.FromContext(ctx)

	fc.Status.Phase = fluidcrv1alpha1.FCPhaseContainerCheckpointing
	fc.Status.Message = fmt.Sprintf("creating CRIU container checkpoint of %s (container %s)", pod.name, container)
	setStage(r.Recorder, fc, pod.name, podStageFields(checkpointPodStatus(fc, pod.name)),
		StageContainerCheckpointing, "kubelet CRIU checkpoint of container "+container+" in progress")
	if err := r.saveCheckpointStatus(ctx, fc); err != nil {
		return &ctrl.Result{}, err
	}

	path, err := r.KubeletClient.Checkpoint(ctx, pod.hostIP, pod.namespace, pod.name, container,
		secondsOrDefault(fc.Spec.KubeletTimeoutSeconds, defaultFCKubeletTimeoutSec))
	// Re-resolved after the save above, for the same reason as in the trigger.
	ps := checkpointPodStatus(fc, pod.name)
	if err != nil {
		// Nothing is removed unless the archive exists. Killing a pod whose dump
		// failed converts a bad archive into lost work, and the pod is parked with
		// its state on disk either way.
		ps.Phase = fluidcrv1alpha1.CheckpointPodPhaseFailed
		ps.Message = fmt.Sprintf("container checkpoint: %v", err)
		res, rerr := r.fcFailed(ctx, fc,
			fmt.Sprintf("CRIU checkpoint of %s failed: %v%s", pod.name, err, pausedHint(fc)))
		return &res, rerr
	}

	now := metav1.Now()
	ps.CheckpointFiles = append(ps.CheckpointFiles, fluidcrv1alpha1.CheckpointFile{
		ContainerName:  container,
		FilePath:       path,
		CheckpointTime: &now,
	})
	ps.Phase = fluidcrv1alpha1.CheckpointPodPhaseContainerCheckpointed
	ps.Message = ""
	setStage(r.Recorder, fc, pod.name, podStageFields(ps), StageContainerCheckpointed, "archive "+path+" on node "+ps.NodeName)
	// The archive lives on the node that held the pod, so the path alone does not
	// say where to look for it.
	log.Info("CRIU archive written", "pod", pod.name, "node", ps.NodeName,
		"container", container, "archive", path)

	if err := r.saveCheckpointStatus(ctx, fc); err != nil {
		return &ctrl.Result{}, err
	}
	return nil, nil
}

// parkedForRound reports whether the pod has finished its application checkpoint
// for THIS round: state written, GPU released, launcher waiting at its lock.
//
// Which evidence is available depends on how the pod addresses its state. A rank
// of a distributed job sets FLUIDCR_CHECKPOINT_PATH, so it has a directory of its
// own and reports own_lock together with that lock's age -- the age is what tells
// this round's park from an abandoned round's leftovers.
//
// A single-pod job sets no such path. Its lock is named after the launcher PID,
// there is no stable per-pod directory, and ctrl.py reports own_lock as false by
// construction (`bool(own_dir) and ...`). Reading own_lock there would wait for a
// field that can never become true. What is left is the global lock list plus the
// GPU-worker count, which is sound because the trigger refuses to start on a
// volume that already holds a lock.
func parkedForRound(st *ctrlapi.Status, elapsed, slack time.Duration) bool {
	if st.CheckpointDir != "" {
		return st.ParkedSince(elapsed, slack)
	}
	return len(st.Locks) > 0 && st.GPUWorkersAlive == 0
}

// parkDetail reports what the pod said, naming which of the two checks was used
// so a stalled round does not look like the other one failing.
func parkDetail(st *ctrlapi.Status, parked bool) string {
	if st.CheckpointDir != "" {
		return fmt.Sprintf("own_lock=%t gpu_workers_alive=%d%s",
			st.OwnLock, st.GPUWorkersAlive, lockAgeDetail(st, parked))
	}
	return fmt.Sprintf("single-pod mode (no per-rank checkpoint dir): locks=%d gpu_workers_alive=%d",
		len(st.Locks), st.GPUWorkersAlive)
}

// execStatus reads the pod's control-API snapshot through the CLI, which prints
// the same payload as GET /status.
func (r *FluidCRCheckpointReconciler) execStatus(ctx context.Context, pod podTarget, container string) (*ctrlapi.Status, error) {
	stdout, _, err := r.ExecClient.Exec(ctx, pod.namespace, pod.name, container,
		[]string{ctrlBinary, "status"}, fcStatusExecTimeout)
	if err != nil {
		return nil, err
	}
	var st ctrlapi.Status
	if err := json.Unmarshal([]byte(jsonDocument(stdout)), &st); err != nil {
		return nil, fmt.Errorf("parsing `%s status` output: %w: %s", ctrlBinary, err, summarizeExecOutput(stdout))
	}
	return &st, nil
}

// jsonDocument returns the output from its first line that starts with "{".
// The payload prints notices on stdout before the CLI runs (the range-patch
// notice from sitecustomize, for one), and those are not part of the document.
func jsonDocument(stdout string) string {
	for i, line := range strings.Split(stdout, "\n") {
		if strings.HasPrefix(strings.TrimSpace(line), "{") {
			return strings.TrimSpace(strings.Join(strings.Split(stdout, "\n")[i:], "\n"))
		}
	}
	return strings.TrimSpace(stdout)
}

// teardown halts whatever would recreate the target pod, deletes it with grace
// period zero and waits for the pod object to disappear.
//
// The order matters and the wait matters. Deleting before the owner is halted
// hands the device straight to a replacement pod; finishing before the object is
// gone reports a free GPU that is still claimed by something Terminating.
func (r *FluidCRCheckpointReconciler) teardown(ctx context.Context, fc *fluidcrv1alpha1.FluidCRCheckpoint) (ctrl.Result, error) {
	ns := refNamespace(fc.Spec.WorkloadRef, fc.Namespace)

	pending := checkpointPodsAwaitingDeletion(fc)
	if len(pending) == 0 {
		return r.fcFinalize(ctx, fc, fluidcrv1alpha1.FCPhaseCompleted, "CheckpointCompleted",
			checkpointCompletedMessage(fc))
	}

	fc.Status.Phase = fluidcrv1alpha1.FCPhaseTearingDown
	fc.Status.ObservedGeneration = fc.Generation
	if fc.Status.TeardownStartedTime == nil {
		now := metav1.Now()
		fc.Status.TeardownStartedTime = &now
	}

	var waiting []string
	if err := haltWorkloadOwner(ctx, r.Client, fc.Spec.WorkloadRef, ns); err != nil {
		// Do not delete the pod while its owner can still replace it.
		waiting = append(waiting, fmt.Sprintf("halting %s %s: %v", fc.Spec.WorkloadRef.Kind, fc.Spec.WorkloadRef.Name, err))
	} else {
		for _, ps := range pending {
			if err := forceDeletePod(ctx, r.Client, ns, ps.PodName); err != nil {
				ps.Message = fmt.Sprintf("delete: %v", err)
				waiting = append(waiting, fmt.Sprintf("%s: %v", ps.PodName, err))
				continue
			}
			gone, err := podGone(ctx, r.Client, ns, ps.PodName)
			if err != nil {
				ps.Message = fmt.Sprintf("checking pod: %v", err)
				waiting = append(waiting, fmt.Sprintf("%s: %v", ps.PodName, err))
				continue
			}
			if !gone {
				ps.Message = "waiting for pod deletion"
				waiting = append(waiting, fmt.Sprintf("%s still present", ps.PodName))
				continue
			}
			ps.Phase = fluidcrv1alpha1.CheckpointPodPhaseDeleted
			ps.Message = ""
		}
	}

	if len(waiting) > 0 {
		if expired(fc.Status.TeardownStartedTime, secondsOrDefault(fc.Spec.TeardownTimeoutSeconds, defaultFCTeardownTimeoutSec)) {
			msg := "timed out removing pod(s): " + strings.Join(waiting, "; ") +
				"; the CRIU archives can still be restored"
			if hint := archiveHint(fc); hint != "" {
				msg += " -- " + hint
			}
			return r.fcFailed(ctx, fc, msg)
		}
		fc.Status.Message = "tearing down: " + strings.Join(waiting, "; ")
		if err := r.saveCheckpointStatus(ctx, fc); err != nil {
			return ctrl.Result{}, err
		}
		return ctrl.Result{RequeueAfter: teardownPollInterval}, nil
	}

	return r.fcFinalize(ctx, fc, fluidcrv1alpha1.FCPhaseCompleted, "CheckpointCompleted",
		checkpointCompletedMessage(fc))
}

// SetupWithManager sets up the controller with the Manager.
func (r *FluidCRCheckpointReconciler) SetupWithManager(mgr ctrl.Manager) error {
	if r.ExecClient == nil {
		execClient, err := podexec.NewClient(mgr.GetConfig())
		if err != nil {
			return fmt.Errorf("building pod exec client: %w", err)
		}
		r.ExecClient = execClient
	}
	return ctrl.NewControllerManagedBy(mgr).
		For(&fluidcrv1alpha1.FluidCRCheckpoint{}).
		Named("fluidcrcheckpoint").
		Complete(r)
}

// checkpointCompletedMessage reports what the round produced, archives included.
func checkpointCompletedMessage(fc *fluidcrv1alpha1.FluidCRCheckpoint) string {
	msg := fmt.Sprintf("checkpointed and removed %d pod(s); the devices they held are free", len(fc.Status.Pods))
	if hint := archiveHint(fc); hint != "" {
		msg += "; " + hint
	}
	return msg
}

// archiveHint names the CRIU archives the round wrote. The paths are the only way
// back to the work, so a terminal message that omits them sends the reader digging
// through status.pods[].checkpointFiles[] for the one thing they came for.
func archiveHint(fc *fluidcrv1alpha1.FluidCRCheckpoint) string {
	type archive struct{ pod, path string }
	var found []archive
	for i := range fc.Status.Pods {
		ps := &fc.Status.Pods[i]
		for j := range ps.CheckpointFiles {
			if path := ps.CheckpointFiles[j].FilePath; path != "" {
				found = append(found, archive{pod: ps.PodName, path: path})
			}
		}
	}
	if len(found) == 0 {
		return ""
	}
	if len(found) == 1 {
		return "archive: " + found[0].path
	}
	pairs := make([]string, 0, len(found))
	for _, a := range found {
		pairs = append(pairs, a.pod+"="+a.path)
	}
	return "archives: " + strings.Join(pairs, ", ")
}

// ---- status transitions ----

// fcWaiting records a non-terminal Pending state and requeues.
func (r *FluidCRCheckpointReconciler) fcWaiting(ctx context.Context, fc *fluidcrv1alpha1.FluidCRCheckpoint, msg string) (ctrl.Result, error) {
	fc.Status.Phase = fluidcrv1alpha1.FCPhasePending
	fc.Status.Message = msg
	fc.Status.ObservedGeneration = fc.Generation
	setCheckpointCondition(fc, metav1.ConditionFalse, "WaitingForPods", msg)
	if err := r.saveCheckpointStatus(ctx, fc); err != nil {
		return ctrl.Result{}, err
	}
	return ctrl.Result{RequeueAfter: waitRequeueInterval}, nil
}

// fcFailed records a terminal failure.
func (r *FluidCRCheckpointReconciler) fcFailed(ctx context.Context, fc *fluidcrv1alpha1.FluidCRCheckpoint, msg string) (ctrl.Result, error) {
	return r.fcFinalize(ctx, fc, fluidcrv1alpha1.FCPhaseFailed, "CheckpointFailed", msg)
}

// fcFinalize writes the terminal phase, message and Ready condition.
func (r *FluidCRCheckpointReconciler) fcFinalize(ctx context.Context, fc *fluidcrv1alpha1.FluidCRCheckpoint, phase fluidcrv1alpha1.FluidCRCheckpointPhase, reason, msg string) (ctrl.Result, error) {
	if fc.Status.CompletionTime == nil {
		now := metav1.Now()
		fc.Status.CompletionTime = &now
	}
	fc.Status.Phase = phase
	fc.Status.Message = msg
	fc.Status.ObservedGeneration = fc.Generation
	status := metav1.ConditionFalse
	if phase == fluidcrv1alpha1.FCPhaseCompleted {
		status = metav1.ConditionTrue
	}
	setCheckpointCondition(fc, status, reason, msg)
	if err := r.saveCheckpointStatus(ctx, fc); err != nil {
		return ctrl.Result{}, err
	}
	return ctrl.Result{}, nil
}

// saveCheckpointStatus writes the status subresource, retrying on
// optimistic-lock conflicts.
func (r *FluidCRCheckpointReconciler) saveCheckpointStatus(ctx context.Context, fc *fluidcrv1alpha1.FluidCRCheckpoint) error {
	key := client.ObjectKeyFromObject(fc)
	for range statusUpdateAttempts {
		err := r.Status().Update(ctx, fc)
		if err == nil {
			return nil
		}
		if !apierrors.IsConflict(err) {
			return err
		}
		var latest fluidcrv1alpha1.FluidCRCheckpoint
		if gerr := r.Get(ctx, key, &latest); gerr != nil {
			return gerr
		}
		latest.Status = fc.Status
		*fc = latest
	}
	return fmt.Errorf("status update failed after %d conflict retries", statusUpdateAttempts)
}

// ---- helpers ----

// derefResult unwraps an optional step result. A step returns nil to mean "carry
// on in this pass", which is not the same as an empty result -- that would stop
// the round without requeueing it.
func derefResult(res *ctrl.Result) ctrl.Result {
	if res == nil {
		return ctrl.Result{}
	}
	return *res
}

// summarizeExecOutput folds command output into one status-field line.
func summarizeExecOutput(out string) string {
	var lines []string
	for _, l := range strings.Split(out, "\n") {
		if t := strings.TrimSpace(l); t != "" {
			lines = append(lines, t)
		}
	}
	s := strings.Join(lines, "; ")
	const max = 256
	if len(s) > max {
		return s[:max] + "..."
	}
	return s
}

func setCheckpointCondition(fc *fluidcrv1alpha1.FluidCRCheckpoint, status metav1.ConditionStatus, reason, msg string) {
	meta.SetStatusCondition(&fc.Status.Conditions, metav1.Condition{
		Type:               conditionReady,
		Status:             status,
		Reason:             reason,
		Message:            msg,
		ObservedGeneration: fc.Generation,
	})
}

func ensureCheckpointPodStatus(fc *fluidcrv1alpha1.FluidCRCheckpoint, podName, nodeName, podIP, container string) *fluidcrv1alpha1.PodCheckpointStatus {
	for i := range fc.Status.Pods {
		if fc.Status.Pods[i].PodName == podName {
			fc.Status.Pods[i].NodeName = nodeName
			fc.Status.Pods[i].PodIP = podIP
			fc.Status.Pods[i].ContainerName = container
			return &fc.Status.Pods[i]
		}
	}
	fc.Status.Pods = append(fc.Status.Pods, fluidcrv1alpha1.PodCheckpointStatus{
		PodName:       podName,
		NodeName:      nodeName,
		PodIP:         podIP,
		ContainerName: container,
		Phase:         fluidcrv1alpha1.CheckpointPodPhasePending,
	})
	return &fc.Status.Pods[len(fc.Status.Pods)-1]
}

// checkpointPodStatus finds the recorded status of one pod, or nil.
//
// Always resolved fresh rather than held: saveCheckpointStatus replaces the whole
// object on a conflict retry, so a pointer that outlives a save points into a
// slice nothing will persist.
func checkpointPodStatus(fc *fluidcrv1alpha1.FluidCRCheckpoint, podName string) *fluidcrv1alpha1.PodCheckpointStatus {
	for i := range fc.Status.Pods {
		if fc.Status.Pods[i].PodName == podName {
			return &fc.Status.Pods[i]
		}
	}
	return nil
}

// podPhaseRank is how far the recorded pod has got, for the step guards.
func podPhaseRank(fc *fluidcrv1alpha1.FluidCRCheckpoint, podName string) int {
	if ps := checkpointPodStatus(fc, podName); ps != nil {
		return checkpointPodRank(ps.Phase)
	}
	return 0
}

// checkpointPodsAwaitingDeletion returns the recorded pods whose objects are not
// confirmed gone yet.
func checkpointPodsAwaitingDeletion(fc *fluidcrv1alpha1.FluidCRCheckpoint) []*fluidcrv1alpha1.PodCheckpointStatus {
	var out []*fluidcrv1alpha1.PodCheckpointStatus
	for i := range fc.Status.Pods {
		if fc.Status.Pods[i].Phase != fluidcrv1alpha1.CheckpointPodPhaseDeleted {
			out = append(out, &fc.Status.Pods[i])
		}
	}
	return out
}

// teardownReached reports whether every recorded pod holds its CRIU archive, so
// the round is at or past the point where it started removing pods. A round with
// a failed pod never reaches it, which is what keeps a failure from deleting
// anything.
func teardownReached(fc *fluidcrv1alpha1.FluidCRCheckpoint) bool {
	if len(fc.Status.Pods) == 0 {
		return false
	}
	for i := range fc.Status.Pods {
		switch fc.Status.Pods[i].Phase {
		case fluidcrv1alpha1.CheckpointPodPhaseContainerCheckpointed, fluidcrv1alpha1.CheckpointPodPhaseDeleted:
		default:
			return false
		}
	}
	return true
}

// pausedHint explains what a failed round left behind, and is only appended once
// the trigger was actually delivered -- that call is what parks a process at its
// lock, so a round that failed before it left nothing to release.
func pausedHint(fc *fluidcrv1alpha1.FluidCRCheckpoint) string {
	for i := range fc.Status.Pods {
		if fc.Status.Pods[i].AppCheckpointResult != "" {
			return ". No pod was deleted and the workload is left PAUSED, still holding its devices: " +
				"run `fluidcr-ctrl resume --all` from any target pod once the cause is understood, " +
				"or delete the pods by hand to give the devices up anyway"
		}
	}
	return ". No pod was deleted"
}

func checkpointPodRank(p fluidcrv1alpha1.CheckpointPodPhase) int {
	switch p {
	case fluidcrv1alpha1.CheckpointPodPhaseAppCheckpointRequested:
		return 1
	case fluidcrv1alpha1.CheckpointPodPhaseAppCheckpointed:
		return 2
	case fluidcrv1alpha1.CheckpointPodPhaseContainerCheckpointed:
		return 3
	case fluidcrv1alpha1.CheckpointPodPhaseDeleted:
		return 4
	case fluidcrv1alpha1.CheckpointPodPhaseFailed:
		return -1
	default:
		return 0
	}
}

func isCheckpointTerminal(p fluidcrv1alpha1.FluidCRCheckpointPhase) bool {
	return p == fluidcrv1alpha1.FCPhaseCompleted || p == fluidcrv1alpha1.FCPhaseFailed
}
