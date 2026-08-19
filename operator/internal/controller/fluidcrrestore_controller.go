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
	"maps"
	"sort"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	logf "sigs.k8s.io/controller-runtime/pkg/log"

	fluidcrv1alpha1 "github.com/lehuannhatrang/fluidcr/operator/api/v1alpha1"
	"github.com/lehuannhatrang/fluidcr/operator/internal/ctrlapi"
)

const (
	// LabelRestore marks a pod created by a FluidCRRestore, and names the
	// resource that created it.
	//
	// It stands in for the ownerReference this controller deliberately does not
	// set: the pod is a workload that has to outlive the record of the action
	// that brought it back, but a later reconcile still has to be able to tell
	// "the pod I created" from "a pod that happened to have this name".
	LabelRestore = "fluidcr.dcnlab.com/restore"

	defaultFRReadyTimeoutSec  = 900
	defaultFRResumeTimeoutSec = 300
)

// PodRestoreCtrlAPI is the subset of the in-pod FluidCR control API this
// controller uses. Restoring needs no kubelet call at all -- the container
// runtime performs the CRIU restore when it sees the annotation -- so the only
// call left is the one that lets the restored process out of its lock.
type PodRestoreCtrlAPI interface {
	Resume(ctx context.Context, podIP string, port int, timeout time.Duration) (map[string]string, error)
}

// FluidCRRestoreReconciler reconciles a FluidCRRestore object.
type FluidCRRestoreReconciler struct {
	client.Client
	Scheme     *runtime.Scheme
	CtrlClient PodRestoreCtrlAPI
}

// restorePlan is everything the round needs, resolved from the spec and checked
// against the cluster before a single object is created.
type restorePlan struct {
	podName   string
	container string
	node      string
	path      string
	port      int
	// warning is something true about this round that is not worth refusing but
	// is worth saying out loud, because its consequence shows up elsewhere.
	warning string
}

// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=fluidcrrestores,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=fluidcrrestores/status,verbs=get;update;patch
// +kubebuilder:rbac:groups="",resources=pods,verbs=get;list;watch;create;delete
// +kubebuilder:rbac:groups="",resources=nodes,verbs=get;list;watch

// Reconcile drives a FluidCRRestore from an archive on a node to a pod running
// again.
func (r *FluidCRRestoreReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	log := logf.FromContext(ctx)

	var fr fluidcrv1alpha1.FluidCRRestore
	if err := r.Get(ctx, req.NamespacedName, &fr); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}

	// No finalizer, on purpose, and for the same reason there is no
	// ownerReference: what this resource leaves behind is a running workload, and
	// deleting the record of a restore has no business stopping the job the
	// restore brought back.
	if fr.DeletionTimestamp != nil {
		return ctrl.Result{}, nil
	}

	// Single-shot: do nothing once terminal for the current spec generation.
	if isRestoreTerminal(fr.Status.Phase) && fr.Status.ObservedGeneration == fr.Generation {
		return ctrl.Result{}, nil
	}

	log.Info("Reconciling FluidCRRestore", "archive", fr.Spec.Archive.Path, "node", fr.Spec.Archive.Node, "phase", fr.Status.Phase)
	return r.reconcileWorkflow(ctx, &fr)
}

// reconcileWorkflow advances a round through create -> ready -> resume,
// persisting status between steps so a controller restart can pick it up.
func (r *FluidCRRestoreReconciler) reconcileWorkflow(ctx context.Context, fr *fluidcrv1alpha1.FluidCRRestore) (ctrl.Result, error) {
	// Re-trigger: a terminal round whose spec advanced starts over.
	if isRestoreTerminal(fr.Status.Phase) && fr.Status.ObservedGeneration != fr.Generation {
		fr.Status = fluidcrv1alpha1.FluidCRRestoreStatus{}
	}

	plan, res, err := r.plan(ctx, fr)
	if plan == nil {
		return *res, err
	}

	if fr.Status.StartTime == nil {
		now := metav1.Now()
		fr.Status.StartTime = &now
	}
	fr.Status.ObservedGeneration = fr.Generation
	fr.Status.PodName = plan.podName
	fr.Status.ContainerName = plan.container
	fr.Status.ArchivePath = plan.path
	fr.Status.AppliedAnnotation = RestoreAnnotationPrefix + plan.container
	fr.Status.Warning = plan.warning

	// Step 1: the pod. Creating it is what starts the CRIU restore; the runtime
	// does the rest when it sees the annotation.
	if fr.Status.PodCreatedTime == nil {
		if res, err := r.createPod(ctx, fr, plan); res != nil {
			return *res, err
		}
	}

	// Step 2: readiness, which is where a failed CRIU restore actually shows up.
	pod, res, err := r.waitReady(ctx, fr, plan)
	if pod == nil {
		return *res, err
	}

	// Step 3: let the restored process out of the lock it was dumped at.
	return r.resume(ctx, fr, plan, pod)
}

// plan resolves the round and refuses what cannot work, before anything exists
// to clean up. It returns a nil plan when the caller should return the result it
// also returns: either a wait, or a terminal failure already written to status.
func (r *FluidCRRestoreReconciler) plan(ctx context.Context, fr *fluidcrv1alpha1.FluidCRRestore) (*restorePlan, *ctrl.Result, error) {
	podName := fr.Spec.PodName
	if podName == "" {
		podName = fr.Name
	}

	// resolveContainerName and resolveCtrlPort read a pod; a template is a pod
	// without a name, so give it the name it is about to have and the errors come
	// out naming the right object.
	probe := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:        podName,
			Namespace:   fr.Namespace,
			Annotations: fr.Spec.Template.Metadata.Annotations,
		},
		Spec: *fr.Spec.Template.Spec.DeepCopy(),
	}

	container, err := resolveContainerName(probe, fr.Spec.Archive.Container)
	if err != nil {
		// A restore aimed at a container the template does not declare is the one
		// failure that does not announce itself: the runtime finds no such
		// container, starts the pod fresh from the image command, and the work
		// rewinds to the beginning looking perfectly healthy.
		res, err := r.frFailed(ctx, fr, err.Error()+
			"; a restore annotation keyed by a container that does not exist is ignored and the pod starts FRESH")
		return nil, &res, err
	}

	plan := &restorePlan{
		podName:   podName,
		container: container,
		node:      fr.Spec.Archive.Node,
		path:      fr.Spec.Archive.Path,
		port:      resolveCtrlPort(probe, container, fr.Spec.CtrlPort),
	}
	if !strings.HasSuffix(plan.path, ".tar") {
		plan.warning = fmt.Sprintf("archive path %q does not end in .tar; the kubelet checkpoint API writes a tar, "+
			"and a runtime handed anything else reports it as a container-create error rather than as a bad path", plan.path)
	}

	// The archive is a file on one machine's disk. Everything below exists to
	// make a pod that cannot reach it fail here, with a reason, rather than in
	// fifteen minutes as an unexplained readiness timeout.
	var node corev1.Node
	if err := r.Get(ctx, types.NamespacedName{Name: plan.node}, &node); err != nil {
		if !apierrors.IsNotFound(err) {
			return nil, &ctrl.Result{}, err
		}
		res, err := r.frWaiting(ctx, fr, fmt.Sprintf(
			"node %q holds the archive but is not registered in this cluster; nothing else can restore it", plan.node))
		return nil, &res, err
	}

	if conflict := placementConflict(&fr.Spec.Template.Spec, &node); conflict != "" {
		res, err := r.frFailed(ctx, fr, conflict)
		return nil, &res, err
	}

	return plan, nil, nil
}

// placementConflict reports why the template cannot be scheduled onto the node
// holding the archive, or "" when it can.
//
// The restore has exactly one node available to it, so a template that aims
// somewhere else is not expressing a preference the scheduler can weigh -- it is
// asking for a pod that will never be scheduled. Refusing it is the only way the
// caller finds out which of the two placements they actually meant.
func placementConflict(spec *corev1.PodSpec, node *corev1.Node) string {
	if spec.NodeName != "" && spec.NodeName != node.Name {
		return fmt.Sprintf("spec.template pins nodeName %q, but the archive only exists on node %q",
			spec.NodeName, node.Name)
	}
	keys := make([]string, 0, len(spec.NodeSelector))
	for k := range spec.NodeSelector {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		want := spec.NodeSelector[k]
		if k == HostnameLabelKey {
			if want != node.Name {
				return fmt.Sprintf("spec.template pins %s=%q, but the archive only exists on node %q",
					HostnameLabelKey, want, node.Name)
			}
			continue
		}
		if got, ok := node.Labels[k]; !ok || got != want {
			return fmt.Sprintf("spec.template requires nodeSelector %s=%q, which node %s -- the only node holding the archive -- does not satisfy; the pod would stay Pending",
				k, want, node.Name)
		}
	}
	return ""
}

// createPod creates the restore pod, or adopts one this resource already
// created. A non-nil result means the caller should stop this pass.
func (r *FluidCRRestoreReconciler) createPod(ctx context.Context, fr *fluidcrv1alpha1.FluidCRRestore, plan *restorePlan) (*ctrl.Result, error) {
	log := logf.FromContext(ctx)

	fr.Status.Phase = fluidcrv1alpha1.FRPhaseCreating
	fr.Status.Message = fmt.Sprintf("creating pod %s on node %s from %s", plan.podName, plan.node, plan.path)

	pod := buildRestorePod(fr, plan)
	err := r.Create(ctx, pod)
	switch {
	case err == nil:
		log.Info("Restore pod created", "pod", plan.podName, "node", plan.node,
			"container", plan.container, "archive", plan.path)
	case apierrors.IsAlreadyExists(err):
		// Either this round already created it and the status write lost the race,
		// or the name belongs to something else entirely. The label says which.
		var existing corev1.Pod
		if gerr := r.Get(ctx, types.NamespacedName{Namespace: fr.Namespace, Name: plan.podName}, &existing); gerr != nil {
			return &ctrl.Result{}, gerr
		}
		if existing.Labels[LabelRestore] != fr.Name {
			res, ferr := r.frFailed(ctx, fr, fmt.Sprintf(
				"pod %s already exists and was not created by this restore; "+
					"remove it or set spec.podName to a free name", plan.podName))
			return &res, ferr
		}
	default:
		res, ferr := r.frFailed(ctx, fr, fmt.Sprintf("creating pod %s: %v", plan.podName, err))
		return &res, ferr
	}

	now := metav1.Now()
	fr.Status.PodCreatedTime = &now
	if serr := r.saveRestoreStatus(ctx, fr); serr != nil {
		return &ctrl.Result{}, serr
	}
	return nil, nil
}

// buildRestorePod turns the template into the pod that gets created.
//
// Everything the controller adds is what the caller cannot know at write time
// and what a hand-written restore pod always ends up carrying anyway: the
// annotation naming the archive, the pin to its node, and a restart policy that
// will not silently undo the restore.
func buildRestorePod(fr *fluidcrv1alpha1.FluidCRRestore, plan *restorePlan) *corev1.Pod {
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      plan.podName,
			Namespace: fr.Namespace,
		},
		Spec: *fr.Spec.Template.Spec.DeepCopy(),
	}

	pod.Labels = maps.Clone(fr.Spec.Template.Metadata.Labels)
	if pod.Labels == nil {
		pod.Labels = map[string]string{}
	}
	pod.Labels[LabelRestore] = fr.Name

	pod.Annotations = maps.Clone(fr.Spec.Template.Metadata.Annotations)
	if pod.Annotations == nil {
		pod.Annotations = map[string]string{}
	}
	pod.Annotations[RestoreAnnotationPrefix+plan.container] = plan.path

	if pod.Spec.NodeSelector == nil {
		pod.Spec.NodeSelector = map[string]string{}
	}
	pod.Spec.NodeSelector[HostnameLabelKey] = plan.node

	// A restarted container re-runs the image's command, which starts the work
	// from scratch while reporting nothing worse than a restart.
	if pod.Spec.RestartPolicy == "" {
		pod.Spec.RestartPolicy = corev1.RestartPolicyNever
	}
	return pod
}

// waitReady polls the restored pod. A nil pod means the caller should stop this
// pass with the returned result.
func (r *FluidCRRestoreReconciler) waitReady(ctx context.Context, fr *fluidcrv1alpha1.FluidCRRestore, plan *restorePlan) (*corev1.Pod, *ctrl.Result, error) {
	var pod corev1.Pod
	err := r.Get(ctx, types.NamespacedName{Namespace: fr.Namespace, Name: plan.podName}, &pod)
	if apierrors.IsNotFound(err) {
		res, ferr := r.frFailed(ctx, fr, fmt.Sprintf(
			"restored pod %s disappeared after it was created; the archive at %s is untouched and can be restored again",
			plan.podName, plan.path))
		return nil, &res, ferr
	}
	if err != nil {
		return nil, &ctrl.Result{}, err
	}

	fr.Status.NodeName = pod.Spec.NodeName
	fr.Status.PodIP = pod.Status.PodIP

	if podReady(&pod) {
		return &pod, nil, nil
	}

	// A CRIU restore that cannot run does not make the pod unready in some
	// generic way -- it fails to create the container, and the reason names the
	// mount or the device that the target node could not provide.
	if pod.Status.Phase == corev1.PodFailed {
		res, ferr := r.frFailed(ctx, fr, "restored pod failed"+restoreFailureDetail(&pod))
		return nil, &res, ferr
	}

	if expired(fr.Status.PodCreatedTime, secondsOrDefault(fr.Spec.ReadyTimeoutSeconds, defaultFRReadyTimeoutSec)) {
		res, ferr := r.frFailed(ctx, fr, fmt.Sprintf(
			"timed out waiting for pod %s to become Ready (phase %s)", plan.podName, pod.Status.Phase)+
			restoreFailureDetail(&pod))
		return nil, &res, ferr
	}

	fr.Status.Phase = fluidcrv1alpha1.FRPhaseWaitingForReady
	fr.Status.Message = fmt.Sprintf("waiting for pod %s to restore and become Ready (phase %s)", plan.podName, pod.Status.Phase)
	setRestoreCondition(fr, metav1.ConditionFalse, "WaitingForReady", fr.Status.Message)
	if serr := r.saveRestoreStatus(ctx, fr); serr != nil {
		return nil, &ctrl.Result{}, serr
	}
	return nil, &ctrl.Result{RequeueAfter: readyPollInterval}, nil
}

// restoreFailureDetail pulls the runtime's own words out of the pod, because
// that is where a CRIU failure is actually described -- as a container-create
// error naming the mount, device or kernel feature the node could not provide.
// Without it the resource reports "not Ready" for a failure the node explained
// in full.
func restoreFailureDetail(pod *corev1.Pod) string {
	var parts []string
	for i := range pod.Status.ContainerStatuses {
		cs := &pod.Status.ContainerStatuses[i]
		switch {
		case cs.State.Waiting != nil && cs.State.Waiting.Reason != "":
			parts = append(parts, fmt.Sprintf("%s: %s: %s", cs.Name, cs.State.Waiting.Reason, cs.State.Waiting.Message))
		case cs.State.Terminated != nil && cs.State.Terminated.Reason != "":
			parts = append(parts, fmt.Sprintf("%s: %s (exit %d): %s",
				cs.Name, cs.State.Terminated.Reason, cs.State.Terminated.ExitCode, cs.State.Terminated.Message))
		}
	}
	if len(parts) == 0 {
		if pod.Status.Message != "" {
			return "; " + pod.Status.Message
		}
		return ""
	}
	return "; " + strings.Join(parts, "; ")
}

// resume releases the checkpoint lock, which is what makes the restored process
// leave the park it was dumped at.
func (r *FluidCRRestoreReconciler) resume(ctx context.Context, fr *fluidcrv1alpha1.FluidCRRestore, plan *restorePlan, pod *corev1.Pod) (ctrl.Result, error) {
	if fr.Spec.Resume != nil && !*fr.Spec.Resume {
		return r.frFinalize(ctx, fr, fluidcrv1alpha1.FRPhaseCompleted, "RestoreCompleted", fmt.Sprintf(
			"pod %s is Ready on node %s, restored from %s; spec.resume is false, so it is still PAUSED at its lock -- "+
				"run `fluidcr-ctrl resume --all` from the pod to continue", plan.podName, pod.Spec.NodeName, plan.path))
	}

	// Already resumed: a requeue after the call succeeded must not release a lock
	// the workload has since taken again.
	if fr.Status.ResumeResult != "" {
		return r.frFinalize(ctx, fr, fluidcrv1alpha1.FRPhaseCompleted, "RestoreCompleted", restoreCompletedMessage(fr, plan))
	}

	if pod.Status.PodIP == "" {
		fr.Status.Phase = fluidcrv1alpha1.FRPhaseResuming
		fr.Status.Message = fmt.Sprintf("waiting for pod %s to report an IP before resuming", plan.podName)
		if err := r.saveRestoreStatus(ctx, fr); err != nil {
			return ctrl.Result{}, err
		}
		return ctrl.Result{RequeueAfter: readyPollInterval}, nil
	}

	fr.Status.Phase = fluidcrv1alpha1.FRPhaseResuming
	fr.Status.Message = fmt.Sprintf("releasing the checkpoint lock on %s", plan.podName)
	if err := r.saveRestoreStatus(ctx, fr); err != nil {
		return ctrl.Result{}, err
	}

	results, err := r.CtrlClient.Resume(ctx, pod.Status.PodIP, plan.port,
		secondsOrDefault(fr.Spec.ResumeTimeoutSeconds, defaultFRResumeTimeoutSec))
	if err != nil {
		// The restore itself worked; only the last step did not. Say so, because
		// the fix is one command rather than another round from the archive.
		return r.frFailed(ctx, fr, fmt.Sprintf(
			"resume: %v; pod %s is Ready and holds the restored process, still PAUSED at its lock -- "+
				"run `fluidcr-ctrl resume --all` from the pod once the cause is understood", err, plan.podName))
	}
	fr.Status.ResumeResult = ctrlapi.SummarizeResults(results)

	return r.frFinalize(ctx, fr, fluidcrv1alpha1.FRPhaseCompleted, "RestoreCompleted", restoreCompletedMessage(fr, plan))
}

// restoreCompletedMessage reports what the round produced.
func restoreCompletedMessage(fr *fluidcrv1alpha1.FluidCRRestore, plan *restorePlan) string {
	msg := fmt.Sprintf("pod %s is Ready on node %s, restored from %s and resumed",
		plan.podName, fr.Status.NodeName, plan.path)
	if fr.Status.ResumeResult != "" {
		msg += "; " + fr.Status.ResumeResult
	}
	return msg
}

// SetupWithManager sets up the controller with the Manager.
func (r *FluidCRRestoreReconciler) SetupWithManager(mgr ctrl.Manager) error {
	if r.CtrlClient == nil {
		r.CtrlClient = ctrlapi.NewClient()
	}
	return ctrl.NewControllerManagedBy(mgr).
		For(&fluidcrv1alpha1.FluidCRRestore{}).
		Named("fluidcrrestore").
		Complete(r)
}

// ---- status transitions ----

// frWaiting records a non-terminal Pending state and requeues.
func (r *FluidCRRestoreReconciler) frWaiting(ctx context.Context, fr *fluidcrv1alpha1.FluidCRRestore, msg string) (ctrl.Result, error) {
	fr.Status.Phase = fluidcrv1alpha1.FRPhasePending
	fr.Status.Message = msg
	fr.Status.ObservedGeneration = fr.Generation
	setRestoreCondition(fr, metav1.ConditionFalse, "WaitingForNode", msg)
	if err := r.saveRestoreStatus(ctx, fr); err != nil {
		return ctrl.Result{}, err
	}
	return ctrl.Result{RequeueAfter: waitRequeueInterval}, nil
}

// frFailed records a terminal failure.
func (r *FluidCRRestoreReconciler) frFailed(ctx context.Context, fr *fluidcrv1alpha1.FluidCRRestore, msg string) (ctrl.Result, error) {
	return r.frFinalize(ctx, fr, fluidcrv1alpha1.FRPhaseFailed, "RestoreFailed", msg)
}

// frFinalize writes the terminal phase, message and Ready condition.
func (r *FluidCRRestoreReconciler) frFinalize(ctx context.Context, fr *fluidcrv1alpha1.FluidCRRestore, phase fluidcrv1alpha1.FluidCRRestorePhase, reason, msg string) (ctrl.Result, error) {
	if fr.Status.CompletionTime == nil {
		now := metav1.Now()
		fr.Status.CompletionTime = &now
	}
	fr.Status.Phase = phase
	fr.Status.Message = msg
	fr.Status.ObservedGeneration = fr.Generation
	status := metav1.ConditionFalse
	if phase == fluidcrv1alpha1.FRPhaseCompleted {
		status = metav1.ConditionTrue
	}
	setRestoreCondition(fr, status, reason, msg)
	if err := r.saveRestoreStatus(ctx, fr); err != nil {
		return ctrl.Result{}, err
	}
	return ctrl.Result{}, nil
}

// saveRestoreStatus writes the status subresource, retrying on optimistic-lock
// conflicts.
func (r *FluidCRRestoreReconciler) saveRestoreStatus(ctx context.Context, fr *fluidcrv1alpha1.FluidCRRestore) error {
	key := client.ObjectKeyFromObject(fr)
	for range statusUpdateAttempts {
		err := r.Status().Update(ctx, fr)
		if err == nil {
			return nil
		}
		if !apierrors.IsConflict(err) {
			return err
		}
		var latest fluidcrv1alpha1.FluidCRRestore
		if gerr := r.Get(ctx, key, &latest); gerr != nil {
			return gerr
		}
		latest.Status = fr.Status
		*fr = latest
	}
	return fmt.Errorf("status update failed after %d conflict retries", statusUpdateAttempts)
}

// ---- helpers ----

func setRestoreCondition(fr *fluidcrv1alpha1.FluidCRRestore, status metav1.ConditionStatus, reason, msg string) {
	meta.SetStatusCondition(&fr.Status.Conditions, metav1.Condition{
		Type:               conditionReady,
		Status:             status,
		Reason:             reason,
		Message:            msg,
		ObservedGeneration: fr.Generation,
	})
}

func isRestoreTerminal(p fluidcrv1alpha1.FluidCRRestorePhase) bool {
	return p == fluidcrv1alpha1.FRPhaseCompleted || p == fluidcrv1alpha1.FRPhaseFailed
}
