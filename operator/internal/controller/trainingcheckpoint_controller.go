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
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	logf "sigs.k8s.io/controller-runtime/pkg/log"

	fluidcrv1alpha1 "github.com/lehuannhatrang/fluidcr/operator/api/v1alpha1"
	"github.com/lehuannhatrang/fluidcr/operator/internal/ctrlapi"
)

const (
	// TrainingCheckpointFinalizer guards in-flight rounds so a resource cannot
	// disappear while the training job is paused on its behalf.
	TrainingCheckpointFinalizer = "trainingcheckpoint.fluidcr.dcnlab.com/finalizer"

	// DefaultRankLabel is the pod label carrying the rank number.
	DefaultRankLabel = "fluidcr-rank"

	parkPollInterval      = 5 * time.Second
	scaleDownPollInterval = 3 * time.Second

	defaultParkTimeoutSecs     = 900
	defaultCRIUTimeoutSecs     = 600
	defaultScaleDownTimeoutSec = 300
	defaultStatusTimeoutSecs   = 30
	defaultParkLockSlackSecs   = 60
)

// TrainingCtrlAPI is the subset of the in-pod FluidCR control API the
// TrainingCheckpoint controller uses.
type TrainingCtrlAPI interface {
	CheckpointRanks(ctx context.Context, podIP string, port int, ranks []int32, timeout time.Duration) (map[string]string, error)
	Resume(ctx context.Context, podIP string, port int, timeout time.Duration) (map[string]string, error)
	Status(ctx context.Context, podIP string, port int, timeout time.Duration) (*ctrlapi.Status, error)
}

// TrainingCheckpointReconciler reconciles a TrainingCheckpoint object.
type TrainingCheckpointReconciler struct {
	client.Client
	Scheme        *runtime.Scheme
	CtrlClient    TrainingCtrlAPI
	KubeletClient KubeletAPI
}

// rankTarget is one target rank: its resolved identity plus, while it still
// exists, the live pod. The pod is nil once the rank has been scaled down.
//
// Identity is copied by value and the per-rank status is looked up by rank
// whenever it is read or written. Holding a *RankCheckpointStatus across a
// status update would dangle: the API write replaces the whole object, and with
// it the Ranks slice the pointer aimed into.
type rankTarget struct {
	rank      int32
	podName   string
	container string
	stsName   string
	pod       *corev1.Pod
	port      int
}

// coordinator is the pod that receives a coordinated control-API call.
type coordinator struct {
	pod  *corev1.Pod
	port int
}

// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=trainingcheckpoints,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=trainingcheckpoints/status,verbs=get;update;patch
// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=trainingcheckpoints/finalizers,verbs=update
// +kubebuilder:rbac:groups="",resources=pods,verbs=get;list;watch
// +kubebuilder:rbac:groups="",resources=nodes/checkpoint,verbs=create
// +kubebuilder:rbac:groups=apps,resources=statefulsets,verbs=get;list;watch;update;patch

// Reconcile drives a TrainingCheckpoint through its checkpoint workflow:
// coordinated application checkpoint, wait for the target ranks to park, CRIU
// archive, then scale each target rank's StatefulSet to zero.
func (r *TrainingCheckpointReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	log := logf.FromContext(ctx)

	var tc fluidcrv1alpha1.TrainingCheckpoint
	if err := r.Get(ctx, req.NamespacedName, &tc); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}

	if tc.DeletionTimestamp != nil {
		return r.reconcileTrainingCheckpointDelete(ctx, &tc)
	}

	if !controllerutil.ContainsFinalizer(&tc, TrainingCheckpointFinalizer) {
		controllerutil.AddFinalizer(&tc, TrainingCheckpointFinalizer)
		if err := r.Update(ctx, &tc); err != nil {
			return ctrl.Result{}, err
		}
		return ctrl.Result{Requeue: true}, nil
	}

	// Single-shot: do nothing once terminal for the current spec generation.
	if isTrainingCheckpointTerminal(tc.Status.Phase) && tc.Status.ObservedGeneration == tc.Generation {
		return ctrl.Result{}, nil
	}

	log.Info("reconciling TrainingCheckpoint", "ranks", tc.Spec.Ranks, "allRanks", tc.Spec.AllRanks != nil && *tc.Spec.AllRanks, "phase", tc.Status.Phase)
	return r.reconcileTrainingCheckpoint(ctx, &tc)
}

// workflowStep is one stage of the workflow. A non-nil result means "stop here
// and return it": either a wait/requeue or a terminal outcome.
type workflowStep func(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint, world map[int32]*corev1.Pod, targets []rankTarget) (*ctrl.Result, error)

// reconcileTrainingCheckpoint advances the workflow, persisting status between
// steps and requeueing whenever it has to wait, so a controller restart resumes
// where it left off instead of re-running a step.
func (r *TrainingCheckpointReconciler) reconcileTrainingCheckpoint(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint) (ctrl.Result, error) {
	// Re-trigger: a spec that advanced starts a new round, but only from a state
	// the controller is free to abandon. Terminal always is. So is a round that
	// has not declared its coordinated checkpoint yet: nothing was signalled in
	// the pods, so there is no in-flight state the status is protecting, and
	// everything in it is re-derived below.
	//
	// Keeping the old status there would be worse than useless. resolveRankTargets
	// appends a status entry per rank and never removes one, so a rank the new
	// spec dropped survives in status.ranks -- and from the moment the round is
	// declared, effectiveRanks takes the target set from status rather than spec.
	// A rank left over from a spec nobody asked for again then blocks the round on
	// a pod that is never going to appear.
	if tc.Status.ObservedGeneration != tc.Generation &&
		(isTrainingCheckpointTerminal(tc.Status.Phase) || tc.Status.AppCheckpointRequestedTime == nil) {
		tc.Status = fluidcrv1alpha1.TrainingCheckpointStatus{}
	}
	if tc.Status.StartTime == nil {
		now := metav1.Now()
		tc.Status.StartTime = &now
	}
	tc.Status.ObservedGeneration = tc.Generation

	world, err := r.discoverWorld(ctx, tc)
	if err != nil {
		// Invalid selector is the only non-transient case here and is caught by
		// CRD validation, so treat everything as worth retrying.
		return r.tcWaiting(ctx, tc, fmt.Sprintf("listing training pods: %v", err))
	}

	ranks := effectiveRanks(tc, world)

	targets, waitMsg, err := resolveRankTargets(tc, world, ranks)
	if err != nil {
		return r.tcFailed(ctx, tc, world, err.Error())
	}
	if waitMsg != "" {
		return r.tcWaiting(ctx, tc, waitMsg)
	}

	steps := []workflowStep{
		r.stepPreflight,
		r.stepAppCheckpoint,
		r.stepWaitForPark,
		r.stepCRIUCheckpoint,
		r.stepScaleDown,
	}
	for _, step := range steps {
		res, serr := step(ctx, tc, world, targets)
		if serr != nil {
			if res != nil {
				return *res, serr
			}
			return ctrl.Result{}, serr
		}
		if res != nil {
			return *res, nil
		}
	}

	if isFullCheckpoint(tc) {
		return r.tcFinalize(ctx, tc, fluidcrv1alpha1.TCPhaseCompleted, "CheckpointCompleted",
			fmt.Sprintf("full checkpoint: every rank (%s) was checkpointed and freed, so no rank is left holding "+
				"state in VRAM and the world exists only on disk until a restore brings it back",
				joinRanks(ranks)))
	}
	return r.tcFinalize(ctx, tc, fluidcrv1alpha1.TCPhaseCompleted, "CheckpointCompleted",
		fmt.Sprintf("rank(s) %s checkpointed and freed; the remaining ranks stay paused until a restore resumes them",
			joinRanks(ranks)))
}

// stepPreflight refuses to declare a round while the shared PVC still carries
// coordination state from an earlier one.
//
// This is not tidiness. A leftover lock is byte-for-byte what a parked rank looks
// like, and gpu_workers_alive also reads 0 in the window between one worker
// exiting and the next opening its GPU -- so with stale locks present the park
// barrier can pass immediately and the controller CRIU-dumps a container that is
// still training. Leftovers also mean some other actor may be mid-round, and
// resuming or dumping underneath it corrupts that round too.
func (r *TrainingCheckpointReconciler) stepPreflight(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint, world map[int32]*corev1.Pod, _ []rankTarget) (*ctrl.Result, error) {
	// Once the round is declared the locks are ours, so this can only run before.
	if tc.Status.AppCheckpointRequestedTime != nil {
		return nil, nil
	}
	if guardPolicy(tc.Spec.PreflightPolicy) == fluidcrv1alpha1.GuardPolicySkip {
		tc.Status.PreflightResult = "skipped by spec.preflightPolicy"
		return nil, nil
	}

	coord, err := r.pickCoordinator(tc, world)
	if err != nil {
		return wrapStep(r.tcWaiting(ctx, tc, err.Error()))
	}
	tc.Status.Phase = fluidcrv1alpha1.TCPhasePreflight
	tc.Status.Message = fmt.Sprintf("preflight via %s", coord.pod.Name)

	st, err := r.CtrlClient.Status(ctx, coord.pod.Status.PodIP, coord.port, statusTimeout(tc))
	if err != nil {
		// Nothing was declared yet, so waiting costs nothing and a pod that is
		// still starting its control API is the common case.
		return wrapStep(r.tcWaiting(ctx, tc, fmt.Sprintf("preflight /status via %s: %v", coord.pod.Name, err)))
	}

	if stale := st.StaleState(); stale != "" {
		msg := fmt.Sprintf(
			"the shared PVC still carries state from an earlier round (%s); a leftover lock is "+
				"indistinguishable from a rank parking for THIS round, so the CRIU dump could capture a "+
				"container that is still training. Clear it with "+
				"'kubectl exec %s -- fluidcr-ctrl resume --all', or set spec.preflightPolicy: Skip to "+
				"proceed anyway", stale, coord.pod.Name)
		if guardPolicy(tc.Spec.PreflightPolicy) == fluidcrv1alpha1.GuardPolicyWarn {
			tc.Status.PreflightResult = "warned: " + msg
			if err := r.saveTrainingStatus(ctx, tc); err != nil {
				return nil, err
			}
			return nil, nil
		}
		tc.Status.PreflightResult = msg
		// Deliberately no rollback resume here: AppCheckpointRequestedTime is
		// still nil, and clearing locks the controller did not create would
		// sabotage whatever round actually owns them.
		return wrapStep(r.tcFailed(ctx, tc, world, "preflight: "+msg))
	}

	tc.Status.PreflightResult = fmt.Sprintf("clean (generation %d)", st.Generation)
	if st.Generation > 0 {
		tc.Status.MigrationGeneration = st.Generation
	}
	if err := r.saveTrainingStatus(ctx, tc); err != nil {
		return nil, err
	}
	return nil, nil
}

// stepAppCheckpoint declares the coordinated application checkpoint, exactly
// once per round.
func (r *TrainingCheckpointReconciler) stepAppCheckpoint(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint, world map[int32]*corev1.Pod, targets []rankTarget) (*ctrl.Result, error) {
	if tc.Status.AppCheckpointRequestedTime != nil {
		return nil, nil
	}

	coord, err := r.pickCoordinator(tc, world)
	if err != nil {
		return wrapStep(r.tcWaiting(ctx, tc, err.Error()))
	}
	tc.Status.Phase = fluidcrv1alpha1.TCPhaseAppCheckpointing
	tc.Status.CoordinatorPod = coord.pod.Name
	tc.Status.Message = fmt.Sprintf("declaring coordinated checkpoint of rank(s) %s via %s",
		joinRanks(rankNumbers(targets)), coord.pod.Name)
	tc.Status.Survivors = recordSurvivors(tc, world)
	now := metav1.Now()
	tc.Status.AppCheckpointRequestedTime = &now
	// Persisted BEFORE the call on purpose: a crash between the write and the
	// response must never let a second pass re-declare the round, which would
	// advance the shared migration generation again and leave survivors
	// rebuilding on stale rendezvous keys.
	if err := r.saveTrainingStatus(ctx, tc); err != nil {
		return nil, err
	}

	results, err := r.CtrlClient.CheckpointRanks(ctx, coord.pod.Status.PodIP, coord.port,
		rankNumbers(targets), secondsOrDefault(tc.Spec.AppCheckpointTimeoutSeconds, defaultTimeoutSecs))
	if err != nil {
		return wrapStep(r.tcFailed(ctx, tc, world,
			fmt.Sprintf("coordinated checkpoint via %s: %v", coord.pod.Name, err)))
	}
	tc.Status.AppCheckpointResult = ctrlapi.SummarizeResults(results)
	if err := r.saveTrainingStatus(ctx, tc); err != nil {
		return nil, err
	}
	return nil, nil
}

// stepWaitForPark waits for every target rank to save its state, free its GPU
// and park at its lock. Dumping a rank that still holds GPU memory produces an
// archive CRIU cannot restore, so this is a barrier over all targets.
func (r *TrainingCheckpointReconciler) stepWaitForPark(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint, world map[int32]*corev1.Pod, targets []rankTarget) (*ctrl.Result, error) {
	pending := targetsBelow(tc, targets, fluidcrv1alpha1.RankPhaseParked)
	if len(pending) == 0 {
		return nil, nil
	}

	tc.Status.Phase = fluidcrv1alpha1.TCPhaseWaitingForPark
	if gone := missingPods(pending); gone != "" {
		return wrapStep(r.tcFailed(ctx, tc, world, "target pod disappeared before parking: "+gone))
	}

	// The lock must belong to THIS round, so its age is measured against how long
	// ago the round was declared.
	var elapsed time.Duration
	if tc.Status.AppCheckpointRequestedTime != nil {
		elapsed = time.Since(tc.Status.AppCheckpointRequestedTime.Time)
	}
	slack := secondsOrDefault(tc.Spec.ParkLockSlackSeconds, defaultParkLockSlackSecs)
	if tc.Spec.ParkLockSlackSeconds == 0 {
		// An explicit 0 is a valid choice (no tolerance at all); only an unset
		// field falls back. secondsOrDefault cannot tell the two apart.
		slack = defaultParkLockSlackSecs * time.Second
	}

	outcomes := r.pollPark(ctx, tc, pending, elapsed, slack)
	var notParked []string
	for _, t := range pending {
		rs := rankStatus(tc, t.rank)
		oc := outcomes[t.rank]
		switch {
		case oc.err != nil:
			rs.Message = fmt.Sprintf("waiting for park: %v", oc.err)
			notParked = append(notParked, fmt.Sprintf("rank %d: %v", t.rank, oc.err))
		case !oc.parked:
			rs.Message = "saving state and releasing GPU"
			notParked = append(notParked, fmt.Sprintf("rank %d: %s", t.rank, oc.detail))
		default:
			rs.Phase = fluidcrv1alpha1.RankPhaseParked
			rs.Message = ""
			// Captured now rather than at CRIU time: this is the step the archive
			// and the .pt both correspond to, and it is what a restore compares
			// across ranks before it resumes the world.
			rs.GlobalStep = oc.globalStep
		}
		if oc.generation > 0 {
			tc.Status.MigrationGeneration = oc.generation
		}
	}

	if len(notParked) > 0 {
		if expired(tc.Status.AppCheckpointRequestedTime, secondsOrDefault(tc.Spec.ParkTimeoutSeconds, defaultParkTimeoutSecs)) {
			return wrapStep(r.tcFailed(ctx, tc, world,
				"timed out waiting for rank(s) to park: "+strings.Join(notParked, "; ")))
		}
		tc.Status.Message = "waiting for rank(s) to park: " + strings.Join(notParked, "; ")
		if err := r.saveTrainingStatus(ctx, tc); err != nil {
			return nil, err
		}
		return &ctrl.Result{RequeueAfter: parkPollInterval}, nil
	}
	if err := r.saveTrainingStatus(ctx, tc); err != nil {
		return nil, err
	}
	return nil, nil
}

// stepCRIUCheckpoint archives all target ranks concurrently. All-or-nothing: a
// partially migrated set is not recoverable, because one resume call clears
// every lock on the shared PVC at once.
func (r *TrainingCheckpointReconciler) stepCRIUCheckpoint(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint, world map[int32]*corev1.Pod, targets []rankTarget) (*ctrl.Result, error) {
	pending := targetsBelow(tc, targets, fluidcrv1alpha1.RankPhaseContainerCheckpointed)
	if len(pending) == 0 {
		return nil, nil
	}

	tc.Status.Phase = fluidcrv1alpha1.TCPhaseContainerCheckpointing
	tc.Status.Message = fmt.Sprintf("creating CRIU archive for %d rank(s)", len(pending))
	if gone := missingPods(pending); gone != "" {
		return wrapStep(r.tcFailed(ctx, tc, world, "target pod disappeared before the CRIU checkpoint: "+gone))
	}
	if err := r.saveTrainingStatus(ctx, tc); err != nil {
		return nil, err
	}

	outcomes := r.criuDump(ctx, pending, secondsOrDefault(tc.Spec.KubeletTimeoutSeconds, defaultCRIUTimeoutSecs))
	var failures []string
	for _, t := range pending {
		rs := rankStatus(tc, t.rank)
		oc := outcomes[t.rank]
		if oc.err != nil {
			rs.Phase = fluidcrv1alpha1.RankPhaseFailed
			rs.Message = fmt.Sprintf("CRIU checkpoint: %v", oc.err)
			failures = append(failures, fmt.Sprintf("rank %d: %v", t.rank, oc.err))
			continue
		}
		now := metav1.Now()
		rs.ArchivePath = oc.path
		rs.CheckpointTime = &now
		rs.Phase = fluidcrv1alpha1.RankPhaseContainerCheckpointed
		rs.Message = ""
	}

	if len(failures) > 0 {
		return wrapStep(r.tcFailed(ctx, tc, world,
			"CRIU checkpoint failed, no rank scaled down: "+strings.Join(failures, "; ")))
	}
	if err := r.saveTrainingStatus(ctx, tc); err != nil {
		return nil, err
	}
	return nil, nil
}

// stepScaleDown scales each target rank's StatefulSet to zero and waits for the
// pod to disappear. Only then is the GPU actually free.
func (r *TrainingCheckpointReconciler) stepScaleDown(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint, world map[int32]*corev1.Pod, targets []rankTarget) (*ctrl.Result, error) {
	if !shouldScaleDown(tc) {
		return wrapStep(r.tcFinalize(ctx, tc, fluidcrv1alpha1.TCPhaseCompleted, "CheckpointCompleted",
			fmt.Sprintf("archived rank(s) %s; scaleDown disabled, the GPUs are still held",
				joinRanks(rankNumbers(targets)))))
	}

	pending := targetsBelow(tc, targets, fluidcrv1alpha1.RankPhaseScaledDown)
	if len(pending) == 0 {
		return nil, nil
	}

	tc.Status.Phase = fluidcrv1alpha1.TCPhaseScalingDown
	if tc.Status.ScaleDownStartedTime == nil {
		now := metav1.Now()
		tc.Status.ScaleDownStartedTime = &now
	}

	var waiting []string
	for _, t := range pending {
		rs := rankStatus(tc, t.rank)
		if err := r.scaleStatefulSetToZero(ctx, tc.Namespace, t.stsName); err != nil {
			rs.Message = fmt.Sprintf("scale down: %v", err)
			waiting = append(waiting, fmt.Sprintf("rank %d: %v", t.rank, err))
			continue
		}
		gone, err := r.podGone(ctx, tc.Namespace, t.podName)
		if err != nil {
			rs.Message = fmt.Sprintf("checking pod: %v", err)
			waiting = append(waiting, fmt.Sprintf("rank %d: %v", t.rank, err))
			continue
		}
		if !gone {
			rs.Message = "waiting for pod deletion"
			waiting = append(waiting, fmt.Sprintf("rank %d: pod %s still present", t.rank, t.podName))
			continue
		}
		rs.Phase = fluidcrv1alpha1.RankPhaseScaledDown
		rs.Message = ""
	}

	if len(waiting) > 0 {
		if expired(tc.Status.ScaleDownStartedTime, secondsOrDefault(tc.Spec.ScaleDownTimeoutSeconds, defaultScaleDownTimeoutSec)) {
			return wrapStep(r.tcFailed(ctx, tc, world, "timed out scaling down: "+strings.Join(waiting, "; ")))
		}
		tc.Status.Message = "scaling down: " + strings.Join(waiting, "; ")
		if err := r.saveTrainingStatus(ctx, tc); err != nil {
			return nil, err
		}
		return &ctrl.Result{RequeueAfter: scaleDownPollInterval}, nil
	}
	if err := r.saveTrainingStatus(ctx, tc); err != nil {
		return nil, err
	}
	return nil, nil
}

// wrapStep adapts a terminal (result, error) pair into a step return value.
func wrapStep(res ctrl.Result, err error) (*ctrl.Result, error) {
	return &res, err
}

// reconcileTrainingCheckpointDelete drops the finalizer, and first releases the
// checkpoint locks if spec.resumeOnFailure allows it (it does not by default).
// A completed round is left alone in any case: its paused world is the intended
// hand-off state for a restore.
//
// Deleting a resource mid-round therefore does NOT restart the job on its own.
// The locks outlive the object that created them, which is the honest outcome:
// the controller cannot tell a deletion that means "abandon this round" from one
// that means "get this object out of my way while I sort the cluster out", and
// only one of those wants the world resumed.
func (r *TrainingCheckpointReconciler) reconcileTrainingCheckpointDelete(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint) (ctrl.Result, error) {
	log := logf.FromContext(ctx)
	if controllerutil.ContainsFinalizer(tc, TrainingCheckpointFinalizer) {
		if tc.Status.Phase != fluidcrv1alpha1.TCPhaseCompleted &&
			tc.Status.AppCheckpointRequestedTime != nil && shouldResumeOnFailure(tc) {
			if world, err := r.discoverWorld(ctx, tc); err == nil {
				if err := r.rollbackResume(ctx, tc, world); err != nil {
					log.Error(err, "best-effort resume on delete failed")
				} else {
					log.Info("best-effort resume on delete succeeded")
				}
			}
		}
		controllerutil.RemoveFinalizer(tc, TrainingCheckpointFinalizer)
		if err := r.Update(ctx, tc); err != nil {
			return ctrl.Result{}, err
		}
	}
	return ctrl.Result{}, nil
}

// ---- discovery ----

// discoverWorld maps rank -> live pod for every Running pod of the job. Unlike
// FluidCRMigration this deliberately does NOT require the webhook injection
// annotation: distributed training pods wire the FluidCR launcher in their own
// command and never pass through the admission webhook.
func (r *TrainingCheckpointReconciler) discoverWorld(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint) (map[int32]*corev1.Pod, error) {
	world, err := listRankPods(ctx, r.Client, tc.Namespace, tc.Spec.Selector, rankLabel(tc))
	if err != nil {
		return nil, err
	}
	for rank, pod := range world {
		if pod.Status.Phase != corev1.PodRunning {
			delete(world, rank)
		}
	}
	return world, nil
}

// effectiveRanks is the rank set this round acts on, in one place so that every
// step agrees on it.
//
// Three inputs, in order of authority:
//
//   - Once the round is declared, status.ranks IS the set. Those entries were
//     created from the same list the control API was sent, and re-deriving it
//     later could shrink it: with spec.allRanks a pod that dies after the signal
//     would drop out of discovery, and the rank it belongs to has already saved
//     and exited -- it still needs its CRIU dump and its scale-down.
//   - spec.ranks, taken literally.
//   - spec.allRanks, expanded from the pods present right now. Empty when the
//     selector has found nothing yet, which the caller must treat as "wait", not
//     as "no targets".
func effectiveRanks(tc *fluidcrv1alpha1.TrainingCheckpoint, world map[int32]*corev1.Pod) []int32 {
	if tc.Status.AppCheckpointRequestedTime != nil && len(tc.Status.Ranks) > 0 {
		out := make([]int32, 0, len(tc.Status.Ranks))
		for i := range tc.Status.Ranks {
			out = append(out, tc.Status.Ranks[i].Rank)
		}
		slices.Sort(out)
		return out
	}
	if len(tc.Spec.Ranks) > 0 {
		return tc.Spec.Ranks
	}
	if tc.Spec.AllRanks == nil || !*tc.Spec.AllRanks {
		return nil
	}
	out := make([]int32, 0, len(world))
	for rank := range world {
		out = append(out, rank)
	}
	slices.Sort(out)
	return out
}

// isFullCheckpoint reports whether the round left no survivor, which changes
// what the world looks like afterwards: nothing holds training state in VRAM and
// no pod remains to answer the control API until a restore scales one back up.
//
// Read off the survivors recorded when the round was declared, not off the live
// world: by the time the last rank is scaled down there are no pods left to
// compare against, and every round would look full.
func isFullCheckpoint(tc *fluidcrv1alpha1.TrainingCheckpoint) bool {
	return tc.Status.AppCheckpointRequestedTime != nil && len(tc.Status.Survivors) == 0
}

// resolveRankTargets pairs every targeted rank with its status entry and, when it
// still exists, its live pod. It returns a wait message when a rank has neither
// a live pod nor recorded identity, and an error only for configuration
// problems that no amount of retrying will fix.
func resolveRankTargets(tc *fluidcrv1alpha1.TrainingCheckpoint, world map[int32]*corev1.Pod, ranks []int32) ([]rankTarget, string, error) {
	// spec.allRanks before the selector has matched anything: expanding it now
	// would declare a round with no targets at all.
	if len(ranks) == 0 {
		return nil, fmt.Sprintf("waiting for pod(s) labelled %s to appear before expanding spec.allRanks",
			rankLabel(tc)), nil
	}

	// Create every status entry first: appending to the slice reallocates it, so
	// the pointers taken in the second pass must outlive all appends.
	for _, rank := range ranks {
		ensureRankStatus(tc, rank)
	}

	targets := make([]rankTarget, 0, len(ranks))
	var missing []string
	for _, rank := range ranks {
		rs := rankStatus(tc, rank)
		pod := world[rank]

		// A rank with no live pod is expected once it has been scaled down, and
		// a scaled-down rank's recorded identity is never refreshed: the archive
		// only exists on the node that produced it, and a pod recreated later
		// may well land somewhere else.
		if pod == nil || rs.Phase == fluidcrv1alpha1.RankPhaseScaledDown {
			if rs.PodName == "" {
				missing = append(missing, fmt.Sprintf("rank %d", rank))
				continue
			}
			targets = append(targets, rankTarget{
				rank:      rank,
				podName:   rs.PodName,
				container: rs.ContainerName,
				stsName:   rs.StatefulSetName,
			})
			continue
		}

		container, err := resolveContainerName(pod, tc.Spec.Container)
		if err != nil {
			return nil, "", err
		}
		sts := statefulSetOwner(pod)
		if sts == "" && shouldScaleDown(tc) {
			return nil, "", fmt.Errorf("pod %s (rank %d) is not owned by a StatefulSet, so it cannot be scaled down; "+
				"set spec.scaleDown: false to checkpoint without freeing the GPU", pod.Name, rank)
		}

		rs.PodName = pod.Name
		rs.PodIP = pod.Status.PodIP
		rs.NodeName = pod.Spec.NodeName
		rs.ContainerName = container
		rs.StatefulSetName = sts
		if rs.Phase == "" {
			rs.Phase = fluidcrv1alpha1.RankPhasePending
		}
		targets = append(targets, rankTarget{
			rank:      rank,
			podName:   pod.Name,
			container: container,
			stsName:   sts,
			pod:       pod,
			port:      resolveCtrlPort(pod, container, tc.Spec.CtrlPort),
		})
	}

	if len(missing) > 0 {
		return nil, fmt.Sprintf("waiting for Running pod(s) labelled %s: %s",
			rankLabel(tc), strings.Join(missing, ", ")), nil
	}
	return targets, "", nil
}

// pickCoordinator returns the pod that receives a coordinated control-API call.
// Any pod of the job works, since the target manifest and the locks live on the
// shared PVC. Preference order: spec.coordinatorRank when its pod is present,
// then the lowest-numbered survivor (never scaled down, so it stays reachable
// for a later resume), then the lowest-numbered target still present.
func (r *TrainingCheckpointReconciler) pickCoordinator(tc *fluidcrv1alpha1.TrainingCheckpoint, world map[int32]*corev1.Pod) (*coordinator, error) {
	if len(world) == 0 {
		return nil, fmt.Errorf("no Running pod labelled %s found", rankLabel(tc))
	}

	isTarget := make(map[int32]bool, len(world))
	for _, rank := range effectiveRanks(tc, world) {
		isTarget[rank] = true
	}

	ranks := make([]int32, 0, len(world))
	for rank := range world {
		ranks = append(ranks, rank)
	}
	slices.Sort(ranks)

	var candidates []int32
	if tc.Spec.CoordinatorRank != nil {
		if _, ok := world[*tc.Spec.CoordinatorRank]; ok {
			candidates = append(candidates, *tc.Spec.CoordinatorRank)
		}
	}
	for _, rank := range ranks {
		if !isTarget[rank] {
			candidates = append(candidates, rank)
		}
	}
	for _, rank := range ranks {
		if isTarget[rank] {
			candidates = append(candidates, rank)
		}
	}

	var lastErr error
	for _, rank := range candidates {
		pod := world[rank]
		container, err := resolveContainerName(pod, tc.Spec.Container)
		if err != nil {
			lastErr = err
			continue
		}
		if pod.Status.PodIP == "" {
			lastErr = fmt.Errorf("pod %s has no IP yet", pod.Name)
			continue
		}
		return &coordinator{pod: pod, port: resolveCtrlPort(pod, container, tc.Spec.CtrlPort)}, nil
	}
	if lastErr != nil {
		return nil, fmt.Errorf("no usable coordinator pod: %w", lastErr)
	}
	return nil, fmt.Errorf("no usable coordinator pod found")
}

// statefulSetOwner returns the name of the StatefulSet owning the pod, or "".
func statefulSetOwner(pod *corev1.Pod) string {
	for i := range pod.OwnerReferences {
		ref := &pod.OwnerReferences[i]
		if ref.Kind == "StatefulSet" && strings.HasPrefix(ref.APIVersion, "apps/") {
			return ref.Name
		}
	}
	return ""
}

// ---- remote calls ----

type parkOutcome struct {
	parked     bool
	generation int64
	globalStep *int64
	detail     string
	err        error
}

// pollPark asks every pending target pod whether its rank has parked FOR THIS
// ROUND. elapsed is the time since the round was declared and slack the tolerance
// on the lock's age; a lock older than that predates the round, so treating it as
// a park would dump a container that never stopped training.
func (r *TrainingCheckpointReconciler) pollPark(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint, targets []rankTarget, elapsed, slack time.Duration) map[int32]parkOutcome {
	timeout := statusTimeout(tc)
	out := make(map[int32]parkOutcome, len(targets))
	var mu sync.Mutex
	var wg sync.WaitGroup
	for i := range targets {
		t := targets[i]
		wg.Add(1)
		go func() {
			defer wg.Done()
			st, err := r.CtrlClient.Status(ctx, t.pod.Status.PodIP, t.port, timeout)
			oc := parkOutcome{err: err}
			if err == nil {
				oc.parked = st.ParkedSince(elapsed, slack)
				oc.generation = st.Generation
				oc.globalStep = st.OwnGlobalStep
				oc.detail = fmt.Sprintf("own_lock=%t gpu_workers_alive=%d%s",
					st.OwnLock, st.GPUWorkersAlive, lockAgeDetail(st, oc.parked))
			}
			mu.Lock()
			out[t.rank] = oc
			mu.Unlock()
		}()
	}
	wg.Wait()
	return out
}

// lockAgeDetail explains a lock the freshness check rejected, which is otherwise
// indistinguishable in the status message from "no lock yet".
func lockAgeDetail(st *ctrlapi.Status, parked bool) string {
	if st.OwnLockAgeSeconds == nil {
		return ""
	}
	if !parked && st.Parked() {
		return fmt.Sprintf(" lock_age=%.0fs (predates this round, ignored)", *st.OwnLockAgeSeconds)
	}
	return fmt.Sprintf(" lock_age=%.0fs", *st.OwnLockAgeSeconds)
}

type dumpOutcome struct {
	path string
	err  error
}

// criuDump invokes the kubelet CRIU checkpoint API for every target rank
// concurrently: the pods are distinct, so nothing serializes them.
func (r *TrainingCheckpointReconciler) criuDump(ctx context.Context, targets []rankTarget, timeout time.Duration) map[int32]dumpOutcome {
	out := make(map[int32]dumpOutcome, len(targets))
	var mu sync.Mutex
	var wg sync.WaitGroup
	for i := range targets {
		t := targets[i]
		wg.Add(1)
		go func() {
			defer wg.Done()
			path, err := r.KubeletClient.Checkpoint(ctx, t.pod.Status.HostIP, t.pod.Namespace,
				t.pod.Name, t.container, timeout)
			mu.Lock()
			out[t.rank] = dumpOutcome{path: path, err: err}
			mu.Unlock()
		}()
	}
	wg.Wait()
	return out
}

// rollbackResume clears every lock so a job that cannot finish this round keeps
// training instead of staying paused forever. One call unblocks the whole world.
func (r *TrainingCheckpointReconciler) rollbackResume(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint, world map[int32]*corev1.Pod) error {
	coord, err := r.pickCoordinator(tc, world)
	if err != nil {
		return err
	}
	_, err = r.CtrlClient.Resume(ctx, coord.pod.Status.PodIP, coord.port,
		secondsOrDefault(tc.Spec.AppCheckpointTimeoutSeconds, defaultTimeoutSecs))
	return err
}

// ---- workload mutation ----

// scaleStatefulSetToZero is idempotent: an already-zeroed StatefulSet is left
// untouched so requeues do not generate pointless writes.
func (r *TrainingCheckpointReconciler) scaleStatefulSetToZero(ctx context.Context, namespace, name string) error {
	if name == "" {
		return fmt.Errorf("no StatefulSet recorded")
	}
	var sts appsv1.StatefulSet
	if err := r.Get(ctx, types.NamespacedName{Namespace: namespace, Name: name}, &sts); err != nil {
		return err
	}
	if sts.Spec.Replicas != nil && *sts.Spec.Replicas == 0 {
		return nil
	}
	patch := client.MergeFrom(sts.DeepCopy())
	zero := int32(0)
	sts.Spec.Replicas = &zero
	return r.Patch(ctx, &sts, patch)
}

// podGone reports whether the pod object has actually disappeared.
func (r *TrainingCheckpointReconciler) podGone(ctx context.Context, namespace, name string) (bool, error) {
	if name == "" {
		return true, nil
	}
	var pod corev1.Pod
	err := r.Get(ctx, types.NamespacedName{Namespace: namespace, Name: name}, &pod)
	if apierrors.IsNotFound(err) {
		return true, nil
	}
	if err != nil {
		return false, err
	}
	return false, nil
}

// ---- status transitions ----

// tcWaiting records a non-terminal Pending state and requeues.
func (r *TrainingCheckpointReconciler) tcWaiting(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint, msg string) (ctrl.Result, error) {
	tc.Status.Phase = fluidcrv1alpha1.TCPhasePending
	tc.Status.Message = msg
	tc.Status.ObservedGeneration = tc.Generation
	setTrainingCheckpointCondition(tc, metav1.ConditionFalse, "WaitingForPods", msg)
	if err := r.saveTrainingStatus(ctx, tc); err != nil {
		return ctrl.Result{}, err
	}
	return ctrl.Result{RequeueAfter: waitRequeueInterval}, nil
}

// tcFailed records the terminal failure. It leaves the world paused unless
// spec.resumeOnFailure asks otherwise: releasing the locks is global and
// irreversible, and a failure the controller does not understand is exactly the
// case where guessing is worst.
func (r *TrainingCheckpointReconciler) tcFailed(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint, world map[int32]*corev1.Pod, msg string) (ctrl.Result, error) {
	if tc.Status.AppCheckpointRequestedTime != nil {
		if shouldResumeOnFailure(tc) {
			if err := r.rollbackResume(ctx, tc, world); err != nil {
				msg = fmt.Sprintf("%s; rollback resume failed, the job may still be paused: %v", msg, err)
			} else {
				msg = msg + "; the workload was resumed (rolled back)"
			}
		} else {
			msg = msg + "; the workload is left PAUSED and nothing was scaled back up. " +
				"The survivors still hold model and optimizer state in VRAM, so fix the cause and retry, " +
				"or release the world with " + resumeHint(tc, world)
		}
	}
	return r.tcFinalize(ctx, tc, fluidcrv1alpha1.TCPhaseFailed, "CheckpointFailed", msg)
}

// resumeHint spells out the command that releases every lock, naming a pod that
// is actually there. A message that says "resume the job" without saying how is
// the kind that gets read at 3am.
func resumeHint(tc *fluidcrv1alpha1.TrainingCheckpoint, world map[int32]*corev1.Pod) string {
	pod := "<pod>"
	ranks := make([]int32, 0, len(world))
	for rank := range world {
		ranks = append(ranks, rank)
	}
	slices.Sort(ranks)
	for _, rank := range ranks {
		if p := world[rank]; p != nil && p.Name != "" {
			pod = p.Name
			break
		}
	}
	return fmt.Sprintf("'kubectl exec -n %s %s -- fluidcr-ctrl resume --all'", tc.Namespace, pod)
}

// tcFinalize writes the terminal phase, message and Ready condition.
func (r *TrainingCheckpointReconciler) tcFinalize(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint, phase fluidcrv1alpha1.TrainingCheckpointPhase, reason, msg string) (ctrl.Result, error) {
	tc.Status.Phase = phase
	tc.Status.Message = msg
	tc.Status.ObservedGeneration = tc.Generation
	if tc.Status.CompletionTime == nil {
		now := metav1.Now()
		tc.Status.CompletionTime = &now
	}
	status := metav1.ConditionFalse
	if phase == fluidcrv1alpha1.TCPhaseCompleted {
		status = metav1.ConditionTrue
	}
	setTrainingCheckpointCondition(tc, status, reason, msg)
	if err := r.saveTrainingStatus(ctx, tc); err != nil {
		return ctrl.Result{}, err
	}
	return ctrl.Result{}, nil
}

// saveTrainingStatus writes the status subresource, retrying on optimistic-lock
// conflicts.
func (r *TrainingCheckpointReconciler) saveTrainingStatus(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint) error {
	key := client.ObjectKeyFromObject(tc)
	for range statusUpdateAttempts {
		err := r.Status().Update(ctx, tc)
		if err == nil {
			return nil
		}
		if !apierrors.IsConflict(err) {
			return err
		}
		var latest fluidcrv1alpha1.TrainingCheckpoint
		if gerr := r.Get(ctx, key, &latest); gerr != nil {
			return gerr
		}
		latest.Status = tc.Status
		*tc = latest
	}
	return fmt.Errorf("status update failed after %d conflict retries", statusUpdateAttempts)
}

// SetupWithManager sets up the controller with the Manager.
func (r *TrainingCheckpointReconciler) SetupWithManager(mgr ctrl.Manager) error {
	if r.CtrlClient == nil {
		r.CtrlClient = ctrlapi.NewClient()
	}
	return ctrl.NewControllerManagedBy(mgr).
		For(&fluidcrv1alpha1.TrainingCheckpoint{}).
		Named("trainingcheckpoint").
		Complete(r)
}

// ---- helpers ----

func setTrainingCheckpointCondition(tc *fluidcrv1alpha1.TrainingCheckpoint, status metav1.ConditionStatus, reason, msg string) {
	meta.SetStatusCondition(&tc.Status.Conditions, metav1.Condition{
		Type:               conditionReady,
		Status:             status,
		Reason:             reason,
		Message:            msg,
		ObservedGeneration: tc.Generation,
	})
}

func ensureRankStatus(tc *fluidcrv1alpha1.TrainingCheckpoint, rank int32) {
	if rankStatus(tc, rank) != nil {
		return
	}
	tc.Status.Ranks = append(tc.Status.Ranks, fluidcrv1alpha1.RankCheckpointStatus{
		Rank:  rank,
		Phase: fluidcrv1alpha1.RankPhasePending,
	})
}

func rankStatus(tc *fluidcrv1alpha1.TrainingCheckpoint, rank int32) *fluidcrv1alpha1.RankCheckpointStatus {
	for i := range tc.Status.Ranks {
		if tc.Status.Ranks[i].Rank == rank {
			return &tc.Status.Ranks[i]
		}
	}
	return nil
}

// targetsBelow returns the targets that have not reached phase yet.
func targetsBelow(tc *fluidcrv1alpha1.TrainingCheckpoint, targets []rankTarget, phase fluidcrv1alpha1.RankPhase) []rankTarget {
	var out []rankTarget
	for _, t := range targets {
		rs := rankStatus(tc, t.rank)
		if rs != nil && rankPhaseRank(rs.Phase) < rankPhaseRank(phase) {
			out = append(out, t)
		}
	}
	return out
}

// missingPods describes the targets that need a live pod but no longer have one.
func missingPods(targets []rankTarget) string {
	var gone []string
	for _, t := range targets {
		if t.pod == nil {
			gone = append(gone, fmt.Sprintf("rank %d (%s)", t.rank, t.podName))
		}
	}
	return strings.Join(gone, ", ")
}

func rankPhaseRank(p fluidcrv1alpha1.RankPhase) int {
	switch p {
	case fluidcrv1alpha1.RankPhaseParked:
		return 1
	case fluidcrv1alpha1.RankPhaseContainerCheckpointed:
		return 2
	case fluidcrv1alpha1.RankPhaseScaledDown:
		return 3
	case fluidcrv1alpha1.RankPhaseFailed:
		return -1
	default:
		return 0
	}
}

func isTrainingCheckpointTerminal(p fluidcrv1alpha1.TrainingCheckpointPhase) bool {
	return p == fluidcrv1alpha1.TCPhaseCompleted || p == fluidcrv1alpha1.TCPhaseFailed
}

func rankLabel(tc *fluidcrv1alpha1.TrainingCheckpoint) string {
	if tc.Spec.RankLabel != "" {
		return tc.Spec.RankLabel
	}
	return DefaultRankLabel
}

func shouldScaleDown(tc *fluidcrv1alpha1.TrainingCheckpoint) bool {
	return tc.Spec.ScaleDown == nil || *tc.Spec.ScaleDown
}

func shouldResumeOnFailure(tc *fluidcrv1alpha1.TrainingCheckpoint) bool {
	return tc.Spec.ResumeOnFailure != nil && *tc.Spec.ResumeOnFailure
}

// guardPolicy resolves an unset policy to Enforce. The CRD defaults it too, but
// objects built in code (and CRs created before the field existed) reach here
// empty, and a safety check that silently turns itself off is worse than none.
func guardPolicy(p fluidcrv1alpha1.GuardPolicy) fluidcrv1alpha1.GuardPolicy {
	switch p {
	case fluidcrv1alpha1.GuardPolicyWarn, fluidcrv1alpha1.GuardPolicySkip:
		return p
	default:
		return fluidcrv1alpha1.GuardPolicyEnforce
	}
}

func statusTimeout(tc *fluidcrv1alpha1.TrainingCheckpoint) time.Duration {
	return secondsOrDefault(tc.Spec.StatusTimeoutSeconds, defaultStatusTimeoutSecs)
}

// recordSurvivors captures which ranks keep their GPU, and which exact pods hold
// the world's training state in VRAM for the duration of the round.
func recordSurvivors(tc *fluidcrv1alpha1.TrainingCheckpoint, world map[int32]*corev1.Pod) []fluidcrv1alpha1.SurvivorStatus {
	isTarget := make(map[int32]bool, len(world))
	for _, rank := range effectiveRanks(tc, world) {
		isTarget[rank] = true
	}
	ranks := make([]int32, 0, len(world))
	for rank := range world {
		if !isTarget[rank] {
			ranks = append(ranks, rank)
		}
	}
	slices.Sort(ranks)

	out := make([]fluidcrv1alpha1.SurvivorStatus, 0, len(ranks))
	for _, rank := range ranks {
		pod := world[rank]
		out = append(out, fluidcrv1alpha1.SurvivorStatus{
			Rank:    rank,
			PodName: pod.Name,
			PodUID:  string(pod.UID),
		})
	}
	return out
}

func joinRanks(ranks []int32) string {
	parts := make([]string, 0, len(ranks))
	for _, rank := range ranks {
		parts = append(parts, strconv.FormatInt(int64(rank), 10))
	}
	return strings.Join(parts, ",")
}

// rankNumbers is the rank set the round resolved to, read back off the targets
// rather than the spec: with spec.allRanks the spec holds no numbers at all, and
// this is the exact list the control API is sent.
func rankNumbers(targets []rankTarget) []int32 {
	out := make([]int32, 0, len(targets))
	for _, t := range targets {
		out = append(out, t.rank)
	}
	return out
}

// expired reports whether more than timeout has passed since start.
func expired(start *metav1.Time, timeout time.Duration) bool {
	if start == nil {
		return false
	}
	return time.Since(start.Time) > timeout
}

func secondsOrDefault(secs int32, fallback int32) time.Duration {
	if secs <= 0 {
		secs = fallback
	}
	return time.Duration(secs) * time.Second
}
