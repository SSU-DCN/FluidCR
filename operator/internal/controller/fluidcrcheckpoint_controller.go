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
	"fmt"
	"strings"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	logf "sigs.k8s.io/controller-runtime/pkg/log"

	fluidcrv1alpha1 "github.com/lehuannhatrang/fluidcr/operator/api/v1alpha1"
	"github.com/lehuannhatrang/fluidcr/operator/internal/ctrlapi"
)

const (
	defaultFCAppCheckpointTimeoutSec = 300
	defaultFCKubeletTimeoutSec       = 600
	defaultFCTeardownTimeoutSec      = 300
)

// FluidCRCheckpointReconciler reconciles a FluidCRCheckpoint object.
type FluidCRCheckpointReconciler struct {
	client.Client
	Scheme        *runtime.Scheme
	CtrlClient    CtrlAPI
	KubeletClient KubeletAPI
}

// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=fluidcrcheckpoints,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=fluidcrcheckpoints/status,verbs=get;update;patch
// +kubebuilder:rbac:groups="",resources=pods,verbs=get;list;watch;delete
// +kubebuilder:rbac:groups="",resources=nodes/checkpoint,verbs=create
// +kubebuilder:rbac:groups=apps,resources=deployments;statefulsets,verbs=get;list;watch;update;patch
// +kubebuilder:rbac:groups=batch,resources=jobs,verbs=get;list;watch;update;patch

// Reconcile drives a FluidCRCheckpoint through checkpoint-then-remove.
func (r *FluidCRCheckpointReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	log := logf.FromContext(ctx)

	var fc fluidcrv1alpha1.FluidCRCheckpoint
	if err := r.Get(ctx, req.NamespacedName, &fc); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}

	// No finalizer, on purpose. FluidCRMigration needs one because it owes the
	// workload a resume; this resource owes it nothing. A round interrupted by a
	// delete leaves the pods exactly as it found them -- alive, parked at their
	// locks, still holding their GPUs -- which is what a failure leaves behind too,
	// and what `fluidcr-ctrl resume --all` exists to undo.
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

// reconcileWorkflow advances a round through its phases in a single pass,
// persisting status between phases so a controller restart can resume.
func (r *FluidCRCheckpointReconciler) reconcileWorkflow(ctx context.Context, fc *fluidcrv1alpha1.FluidCRCheckpoint) (ctrl.Result, error) {
	log := logf.FromContext(ctx)

	// Re-trigger: a terminal round whose spec advanced starts over.
	if isCheckpointTerminal(fc.Status.Phase) && fc.Status.ObservedGeneration != fc.Generation {
		fc.Status = fluidcrv1alpha1.FluidCRCheckpointStatus{}
	}

	// Past the CRIU dump, the recorded pod list -- not the cluster -- is the
	// round's record of what it targeted. The pods are being removed on purpose by
	// then, so resolving the workload again would find nothing eligible and stall
	// the round in Pending while its own teardown was the reason.
	if teardownReached(fc) {
		return r.teardown(ctx, fc)
	}

	pods, err := resolveWorkloadPods(ctx, r.Client, fc.Spec.WorkloadRef, fc.Namespace, isRunningPod)
	if err != nil {
		// Workload not found yet / transient list error: wait and retry.
		return r.fcWaiting(ctx, fc, fmt.Sprintf("waiting for workload pods: %v", err))
	}
	if len(pods) == 0 {
		return r.fcWaiting(ctx, fc, "no Running pods found for workload")
	}

	targets := make([]target, 0, len(pods))
	for i := range pods {
		pod := &pods[i]
		container, err := resolveContainerName(pod, fc.Spec.Container)
		if err != nil {
			// Configuration error: terminal, and nothing has been signalled yet.
			return r.fcFailed(ctx, fc, err.Error())
		}
		ps := ensureCheckpointPodStatus(fc, pod.Name, pod.Spec.NodeName, pod.Status.PodIP, container)
		if ps.Phase == "" {
			ps.Phase = fluidcrv1alpha1.CheckpointPodPhasePending
		}
		targets = append(targets, target{
			podName:   pod.Name,
			namespace: pod.Namespace,
			podIP:     pod.Status.PodIP,
			hostIP:    pod.Status.HostIP,
			container: container,
			port:      resolveCtrlPort(pod, container, fc.Spec.CtrlPort),
		})
	}

	if fc.Status.StartTime == nil {
		now := metav1.Now()
		fc.Status.StartTime = &now
	}
	fc.Status.ObservedGeneration = fc.Generation

	// Phase 1: application checkpoint. Every pod saves its state, releases its
	// GPU and parks at its lock.
	appTargets := filterCheckpointTargets(targets, fc, func(ps *fluidcrv1alpha1.PodCheckpointStatus) bool {
		return checkpointPodRank(ps.Phase) < checkpointPodRank(fluidcrv1alpha1.CheckpointPodPhaseAppCheckpointed)
	})
	if len(appTargets) > 0 {
		fc.Status.Phase = fluidcrv1alpha1.FCPhaseAppCheckpointing
		fc.Status.Message = fmt.Sprintf("signalling application checkpoint on %d pod(s)", len(appTargets))
		if err := r.saveCheckpointStatus(ctx, fc); err != nil {
			return ctrl.Result{}, err
		}
		outcomes := fanOutAppCheckpoint(ctx, r.CtrlClient, appTargets,
			secondsOrDefault(fc.Spec.AppCheckpointTimeoutSeconds, defaultFCAppCheckpointTimeoutSec))
		for _, t := range appTargets {
			ps := checkpointPodStatus(fc, t.podName)
			oc := outcomes[t.podName]
			if oc.err != nil {
				ps.Phase = fluidcrv1alpha1.CheckpointPodPhaseFailed
				ps.Message = fmt.Sprintf("app checkpoint: %v", oc.err)
				continue
			}
			ps.Phase = fluidcrv1alpha1.CheckpointPodPhaseAppCheckpointed
			ps.AppCheckpointResult = oc.summary
			ps.Message = ""
		}
		if err := r.saveCheckpointStatus(ctx, fc); err != nil {
			return ctrl.Result{}, err
		}
	}

	// Phase 2: CRIU container checkpoint, all-or-nothing. Skipped entirely if any
	// pod failed its application checkpoint, since a partial set is not a
	// consistent picture of the workload.
	if !anyCheckpointPodFailed(fc) {
		ckptTargets := filterCheckpointTargets(targets, fc, func(ps *fluidcrv1alpha1.PodCheckpointStatus) bool {
			return checkpointPodRank(ps.Phase) >= checkpointPodRank(fluidcrv1alpha1.CheckpointPodPhaseAppCheckpointed) &&
				checkpointPodRank(ps.Phase) < checkpointPodRank(fluidcrv1alpha1.CheckpointPodPhaseContainerCheckpointed)
		})
		if len(ckptTargets) > 0 {
			fc.Status.Phase = fluidcrv1alpha1.FCPhaseContainerCheckpointing
			fc.Status.Message = fmt.Sprintf("creating CRIU container checkpoint on %d pod(s)", len(ckptTargets))
			if err := r.saveCheckpointStatus(ctx, fc); err != nil {
				return ctrl.Result{}, err
			}
			outcomes := fanOutContainerCheckpoint(ctx, r.KubeletClient, ckptTargets,
				secondsOrDefault(fc.Spec.KubeletTimeoutSeconds, defaultFCKubeletTimeoutSec))
			for _, t := range ckptTargets {
				ps := checkpointPodStatus(fc, t.podName)
				oc := outcomes[t.podName]
				if oc.err != nil {
					ps.Phase = fluidcrv1alpha1.CheckpointPodPhaseFailed
					ps.Message = fmt.Sprintf("container checkpoint: %v", oc.err)
					continue
				}
				now := metav1.Now()
				ps.CheckpointFiles = append(ps.CheckpointFiles, fluidcrv1alpha1.CheckpointFile{
					ContainerName:  oc.container,
					FilePath:       oc.path,
					CheckpointTime: &now,
				})
				ps.Phase = fluidcrv1alpha1.CheckpointPodPhaseContainerCheckpointed
				ps.Message = ""
				// The archive lives on the node that held the pod, so the path alone
				// does not say where to look for it.
				log.Info("CRIU archive written", "pod", t.podName, "node", ps.NodeName,
					"container", oc.container, "archive", oc.path)
			}
			if err := r.saveCheckpointStatus(ctx, fc); err != nil {
				return ctrl.Result{}, err
			}
		}
	}

	// Nothing is removed unless every archive exists. Killing a pod whose dump
	// failed converts a bad archive into lost work, and killing only the pods that
	// succeeded leaves a workload nobody can restore as a whole.
	if anyCheckpointPodFailed(fc) {
		return r.fcFailed(ctx, fc, "checkpoint failed; see pod statuses"+pausedHint(fc))
	}

	// Phase 3: remove the pods, which is what actually frees the devices.
	return r.teardown(ctx, fc)
}

// teardown halts whatever would recreate the target pods, deletes them with
// grace period zero and waits for the pod objects to disappear.
//
// The order matters and the wait matters. Deleting before the owner is halted
// hands the device straight to a replacement pod; finishing before the objects
// are gone reports a free GPU that is still claimed by something Terminating.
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
		// Do not delete a single pod while its owner can still replace it.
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
	if r.CtrlClient == nil {
		r.CtrlClient = ctrlapi.NewClient()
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
//
// A single pod is reported as a bare path, since the resource already says which
// pod it targeted; a fan-out is reported as "pod=path" because one path per rank
// is no use unless you can tell the ranks apart.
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

func checkpointPodStatus(fc *fluidcrv1alpha1.FluidCRCheckpoint, podName string) *fluidcrv1alpha1.PodCheckpointStatus {
	for i := range fc.Status.Pods {
		if fc.Status.Pods[i].PodName == podName {
			return &fc.Status.Pods[i]
		}
	}
	return nil
}

func filterCheckpointTargets(targets []target, fc *fluidcrv1alpha1.FluidCRCheckpoint, keep func(*fluidcrv1alpha1.PodCheckpointStatus) bool) []target {
	var out []target
	for _, t := range targets {
		ps := checkpointPodStatus(fc, t.podName)
		if ps != nil && keep(ps) {
			out = append(out, t)
		}
	}
	return out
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

func anyCheckpointPodFailed(fc *fluidcrv1alpha1.FluidCRCheckpoint) bool {
	for i := range fc.Status.Pods {
		if fc.Status.Pods[i].Phase == fluidcrv1alpha1.CheckpointPodPhaseFailed {
			return true
		}
	}
	return false
}

// pausedHint explains what a failed round left behind, and is only appended once
// some pod actually took its application checkpoint -- that call is what parks a
// process at its lock, so a round that failed before it left nothing to release.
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
	case fluidcrv1alpha1.CheckpointPodPhaseAppCheckpointed:
		return 1
	case fluidcrv1alpha1.CheckpointPodPhaseContainerCheckpointed:
		return 2
	case fluidcrv1alpha1.CheckpointPodPhaseDeleted:
		return 3
	case fluidcrv1alpha1.CheckpointPodPhaseFailed:
		return -1
	default:
		return 0
	}
}

func isCheckpointTerminal(p fluidcrv1alpha1.FluidCRCheckpointPhase) bool {
	return p == fluidcrv1alpha1.FCPhaseCompleted || p == fluidcrv1alpha1.FCPhaseFailed
}
