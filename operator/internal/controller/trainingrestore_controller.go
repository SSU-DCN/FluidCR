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
	"slices"
	"strconv"
	"strings"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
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
	// TrainingRestoreFinalizer guards a restore in flight so the resource cannot
	// disappear while a pod template still carries a restore annotation.
	TrainingRestoreFinalizer = "trainingrestore.fluidcr.dcnlab.com/finalizer"

	// RestoreAnnotationPrefix is the CRI-O annotation that makes the kubelet
	// restore a container from a CRIU archive instead of starting it fresh. The
	// container name is appended to it.
	RestoreAnnotationPrefix = "checkpoint-restore.crio.io/"

	// HostnameLabelKey pins a pod to the node holding its CRIU archive.
	HostnameLabelKey = "kubernetes.io/hostname"

	readyPollInterval = 10 * time.Second

	defaultReadyTimeoutSecs  = 900
	defaultResumeTimeoutSecs = 300
)

// RestoreCtrlAPI is the subset of the in-pod FluidCR control API the
// TrainingRestore controller uses. Restoring needs no kubelet call at all: the
// container runtime performs the CRIU restore when it sees the annotation.
type RestoreCtrlAPI interface {
	Resume(ctx context.Context, podIP string, port int, timeout time.Duration) (map[string]string, error)
	Status(ctx context.Context, podIP string, port int, timeout time.Duration) (*ctrlapi.Status, error)
}

// TrainingRestoreReconciler reconciles a TrainingRestore object.
type TrainingRestoreReconciler struct {
	client.Client
	Scheme     *runtime.Scheme
	CtrlClient RestoreCtrlAPI
}

// restoreTarget is one rank to bring back, resolved from the checkpoint status
// and the restore spec.
type restoreTarget struct {
	rank int32
	// stsName is the StatefulSet this rank is restored into: the one that
	// checkpointed it, or the spec.placements entry that replaced it.
	stsName   string
	container string
	// archivePath is the archive this rank is actually restored from: the one the
	// dump recorded, or the spec.placements entry that named another.
	archivePath string
	// pathFromPlacement means archivePath came from the caller rather than the
	// checkpoint, so nothing has verified that the file exists.
	pathFromPlacement bool
	// archiveNode is the node that produced the archive, and therefore the only
	// node holding it unless the caller says otherwise.
	archiveNode string
	// restoreNode is the node this rank is pinned to. It is archiveNode unless a
	// placement named both another host and an archivePath readable there, which
	// is the only way the archive can be read off the node that wrote it.
	restoreNode string
	// placement is the caller's entry for this rank, or nil.
	placement *fluidcrv1alpha1.RankPlacement
}

// restoreStep is one stage of the workflow. A non-nil result means "stop here
// and return it".
type restoreStep func(ctx context.Context, tr *fluidcrv1alpha1.TrainingRestore, tc *fluidcrv1alpha1.TrainingCheckpoint, targets []restoreTarget) (*ctrl.Result, error)

// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=trainingrestores,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=trainingrestores/status,verbs=get;update;patch
// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=trainingrestores/finalizers,verbs=update
// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=trainingcheckpoints,verbs=get;list;watch
// +kubebuilder:rbac:groups="",resources=pods,verbs=get;list;watch
// +kubebuilder:rbac:groups="",resources=nodes,verbs=get;list;watch
// +kubebuilder:rbac:groups=apps,resources=statefulsets,verbs=get;list;watch;update;patch

// Reconcile drives a TrainingRestore: prepare each rank's pod template, scale it
// back up, wait for every rank to be Ready, strip the restore annotation, then
// release the checkpoint locks once so the whole world continues.
func (r *TrainingRestoreReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	log := logf.FromContext(ctx)

	var tr fluidcrv1alpha1.TrainingRestore
	if err := r.Get(ctx, req.NamespacedName, &tr); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}

	if tr.DeletionTimestamp != nil {
		return r.reconcileTrainingRestoreDelete(ctx, &tr)
	}

	if !controllerutil.ContainsFinalizer(&tr, TrainingRestoreFinalizer) {
		controllerutil.AddFinalizer(&tr, TrainingRestoreFinalizer)
		if err := r.Update(ctx, &tr); err != nil {
			return ctrl.Result{}, err
		}
		return ctrl.Result{Requeue: true}, nil
	}

	if isTrainingRestoreTerminal(tr.Status.Phase) && tr.Status.ObservedGeneration == tr.Generation {
		return ctrl.Result{}, nil
	}

	log.Info("reconciling TrainingRestore", "checkpoint", tr.Spec.CheckpointRef.Name, "phase", tr.Status.Phase)
	return r.reconcileTrainingRestore(ctx, &tr)
}

func (r *TrainingRestoreReconciler) reconcileTrainingRestore(ctx context.Context, tr *fluidcrv1alpha1.TrainingRestore) (ctrl.Result, error) {
	if isTrainingRestoreTerminal(tr.Status.Phase) && tr.Status.ObservedGeneration != tr.Generation {
		tr.Status = fluidcrv1alpha1.TrainingRestoreStatus{}
	}
	if tr.Status.StartTime == nil {
		now := metav1.Now()
		tr.Status.StartTime = &now
	}
	tr.Status.ObservedGeneration = tr.Generation

	var tc fluidcrv1alpha1.TrainingCheckpoint
	key := types.NamespacedName{Namespace: tr.Namespace, Name: tr.Spec.CheckpointRef.Name}
	if err := r.Get(ctx, key, &tc); err != nil {
		if apierrors.IsNotFound(err) {
			return r.trWaiting(ctx, tr, fmt.Sprintf("waiting for TrainingCheckpoint %q", tr.Spec.CheckpointRef.Name))
		}
		return ctrl.Result{}, err
	}
	switch {
	case tc.Status.Phase == fluidcrv1alpha1.TCPhaseFailed:
		return r.trFailed(ctx, tr, fmt.Sprintf(
			"TrainingCheckpoint %q failed, there is nothing consistent to restore", tc.Name))
	case tc.Status.Phase != fluidcrv1alpha1.TCPhaseCompleted:
		return r.trWaiting(ctx, tr, fmt.Sprintf(
			"waiting for TrainingCheckpoint %q to complete (phase %q)", tc.Name, tc.Status.Phase))
	case len(tc.Status.Ranks) == 0:
		return r.trWaiting(ctx, tr, fmt.Sprintf("TrainingCheckpoint %q recorded no ranks", tc.Name))
	}

	live, err := listRankPods(ctx, r.Client, tr.Namespace, tc.Spec.Selector, rankLabel(&tc))
	if err != nil {
		return r.trWaiting(ctx, tr, fmt.Sprintf("listing training pods: %v", err))
	}

	targets, err := buildRestoreTargets(tr, &tc, live)
	if err != nil {
		return r.trFailed(ctx, tr, err.Error())
	}

	steps := []restoreStep{
		r.stepPrepareTemplates,
		r.stepScaleUp,
		r.stepWaitForReady,
		r.stepCleanupTemplates,
		r.stepVerifyConsistency,
		r.stepResume,
	}
	for _, step := range steps {
		res, serr := step(ctx, tr, &tc, targets)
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

	return r.trFinalize(ctx, tr, fluidcrv1alpha1.TRPhaseCompleted, "RestoreCompleted",
		fmt.Sprintf("rank(s) %s restored and the workload resumed", joinRanks(targetRanks(targets))))
}

// reconcileTrainingRestoreDelete strips any restore annotation the controller
// added before letting the resource go. Leaving one behind is the dangerous
// state: the next recreation of that rank would restore the OLD memory image
// and the rank would silently rewind. It deliberately does NOT resume -- the
// world being paused is the checkpoint's doing, not the restore's.
func (r *TrainingRestoreReconciler) reconcileTrainingRestoreDelete(ctx context.Context, tr *fluidcrv1alpha1.TrainingRestore) (ctrl.Result, error) {
	log := logf.FromContext(ctx)
	if controllerutil.ContainsFinalizer(tr, TrainingRestoreFinalizer) {
		if tr.Status.Phase != fluidcrv1alpha1.TRPhaseCompleted {
			for i := range tr.Status.Ranks {
				rs := &tr.Status.Ranks[i]
				if err := r.stripRestoreTemplate(ctx, tr.Namespace, rs); err != nil {
					log.Error(err, "best-effort template cleanup on delete failed", "rank", rs.Rank)
				}
			}
		}
		controllerutil.RemoveFinalizer(tr, TrainingRestoreFinalizer)
		if err := r.Update(ctx, tr); err != nil {
			return ctrl.Result{}, err
		}
	}
	return ctrl.Result{}, nil
}

// ---- resolution ----

// buildRestoreTargets pairs each requested rank with what the checkpoint
// recorded for it. Errors here are configuration problems: no amount of
// retrying fixes a rank that is not in the checkpoint.
func buildRestoreTargets(tr *fluidcrv1alpha1.TrainingRestore, tc *fluidcrv1alpha1.TrainingCheckpoint, live map[int32]*corev1.Pod) ([]restoreTarget, error) {
	placements := make(map[int32]*fluidcrv1alpha1.RankPlacement, len(tr.Spec.Placements))
	for i := range tr.Spec.Placements {
		p := &tr.Spec.Placements[i]
		if _, dup := placements[p.Rank]; dup {
			return nil, fmt.Errorf("spec.placements names rank %d twice, so there is no single answer to where it goes", p.Rank)
		}
		placements[p.Rank] = p
	}

	wanted := tr.Spec.Ranks
	if len(wanted) == 0 {
		for i := range tc.Status.Ranks {
			wanted = append(wanted, tc.Status.Ranks[i].Rank)
		}
		slices.Sort(wanted)
	}

	// Create every status entry before taking pointers: appending reallocates
	// the slice, and a status update replaces it outright.
	for _, rank := range wanted {
		ensureRestoreRankStatus(tr, rank)
	}

	targets := make([]restoreTarget, 0, len(wanted))
	claimedBy := make(map[string]int32, len(wanted))
	for _, rank := range wanted {
		cs := checkpointRankStatus(tc, rank)
		if cs == nil {
			return nil, fmt.Errorf("rank %d is not part of TrainingCheckpoint %q", rank, tc.Name)
		}
		if cs.StatefulSetName == "" {
			return nil, fmt.Errorf("rank %d has no StatefulSet recorded in TrainingCheckpoint %q", rank, tc.Name)
		}

		// The archive is the whole checkpoint -- the process image holds the
		// weights, so there is no second source to fall back to. Missing archive
		// metadata is therefore terminal, not a reason to try something else.
		if cs.ArchivePath == "" || cs.NodeName == "" || cs.ContainerName == "" {
			return nil, fmt.Errorf("rank %d cannot be restored: archive path, node or container missing "+
				"in TrainingCheckpoint %q, and the checkpoint exists nowhere else", rank, tc.Name)
		}

		placement := placements[rank]
		stsName := cs.StatefulSetName
		if override := placementStatefulSet(placement); override != "" {
			// A rank still running somewhere ELSE has nothing to move: its process
			// is alive in that pod and the archive is a copy of it, not a
			// substitute, so restoring the copy here would put one rank in the
			// world twice. A pod the target itself created is this restore's own
			// work on an earlier pass, which is why ownership is the question and
			// not merely whether some pod is running.
			if pod := live[rank]; pod != nil && pod.Status.Phase == corev1.PodRunning &&
				statefulSetOwner(pod) != override {
				return nil, fmt.Errorf("rank %d is still running as pod %s, so it cannot be moved into %q: "+
					"scale it down first, or drop the target and let the resume reach the process already there",
					rank, pod.Name, override)
			}
			stsName = override
		}
		if prev, ok := claimedBy[stsName]; ok {
			return nil, fmt.Errorf("rank %d and rank %d are both restored into StatefulSet %q, which runs one pod, "+
				"so the second rank would never come back", prev, rank, stsName)
		}
		claimedBy[stsName] = rank

		// The archive the dump wrote is the default and the only path anything has
		// verified. A placement may name another, which is also the assertion that
		// the archive is readable off the node that produced it.
		archivePath := cs.ArchivePath
		pathFromPlacement := false
		if placement != nil && placement.ArchivePath != "" {
			archivePath = placement.ArchivePath
			pathFromPlacement = true
		}
		restoreNode := cs.NodeName
		if placement != nil {
			if host, ok := placement.NodeSelector[HostnameLabelKey]; ok && host != cs.NodeName {
				if !pathFromPlacement {
					return nil, fmt.Errorf("placement for rank %d asks for %s=%s, but that rank's archive was "+
						"written on %s and nothing stages it across nodes: give placements[].archivePath the path "+
						"the archive is readable at on %s, or drop the selector and let the rank come back where "+
						"it was dumped", rank, HostnameLabelKey, host, cs.NodeName, host)
				}
				restoreNode = host
			}
		}

		rs := restoreRankStatus(tr, rank)
		rs.StatefulSetName = stsName
		rs.ArchivePath = archivePath
		if rs.Phase == "" {
			rs.Phase = fluidcrv1alpha1.RankRestorePhasePending
		}
		// A rank whose pod never went away (the checkpoint ran with
		// scaleDown: false) needs no template change and no scale-up: its
		// process is alive, only parked. Skip straight to the readiness check.
		if pod := live[rank]; pod != nil && pod.Status.Phase == corev1.PodRunning &&
			rankRestorePhaseRank(rs.Phase) < rankRestorePhaseRank(fluidcrv1alpha1.RankRestorePhaseScaledUp) {
			rs.Phase = fluidcrv1alpha1.RankRestorePhaseScaledUp
			rs.Message = "pod still running, only a resume is required"
		}

		targets = append(targets, restoreTarget{
			rank:              rank,
			stsName:           stsName,
			container:         cs.ContainerName,
			archivePath:       archivePath,
			pathFromPlacement: pathFromPlacement,
			archiveNode:       cs.NodeName,
			restoreNode:       restoreNode,
			placement:         placement,
		})
	}

	for rank := range placements {
		if !slices.Contains(wanted, rank) {
			return nil, fmt.Errorf("spec.placements names rank %d, which this restore is not bringing back", rank)
		}
	}
	return targets, nil
}

// ---- steps ----

// stepPrepareTemplates writes everything the restore needs into each rank's pod
// template. Under updateStrategy: OnDelete this is inert until the pod is
// (re)created, which is exactly why the annotation can be staged safely.
func (r *TrainingRestoreReconciler) stepPrepareTemplates(ctx context.Context, tr *fluidcrv1alpha1.TrainingRestore, tc *fluidcrv1alpha1.TrainingCheckpoint, targets []restoreTarget) (*ctrl.Result, error) {
	pending := restoreTargetsBelow(tr, targets, fluidcrv1alpha1.RankRestorePhasePrepared)
	if len(pending) == 0 {
		return nil, nil
	}

	tr.Status.Phase = fluidcrv1alpha1.TRPhasePreparing
	tr.Status.Message = fmt.Sprintf("staging the archive of %d rank(s): %s", len(pending), describeRestoreTargets(pending))
	for _, t := range pending {
		rs := restoreRankStatus(tr, t.rank)
		warning, err := r.prepareTemplate(ctx, tc, t, rs)
		if err != nil {
			rs.Phase = fluidcrv1alpha1.RankRestorePhaseFailed
			rs.Message = fmt.Sprintf("prepare: %v", err)
			return wrapRestoreStep(r.trFailed(ctx, tr, fmt.Sprintf("rank %d: prepare: %v", t.rank, err)))
		}
		rs.Phase = fluidcrv1alpha1.RankRestorePhasePrepared
		rs.Message = ""
		// A warning is not a failure: the template is staged either way. It
		// outlives this phase because what it predicts -- a rank that cannot be
		// scheduled where it was sent -- surfaces much later, as a readiness
		// timeout that otherwise says nothing about why.
		rs.Warning = warning
	}
	if err := r.saveRestoreStatus(ctx, tr); err != nil {
		return nil, err
	}
	return nil, nil
}

// prepareTemplate patches one StatefulSet's pod template for this rank's own
// mode and records on the status exactly what it changed, so cleanup can undo
// that and nothing else. The returned string is a warning for the rank status,
// not a failure.
func (r *TrainingRestoreReconciler) prepareTemplate(ctx context.Context, tc *fluidcrv1alpha1.TrainingCheckpoint, t restoreTarget, rs *fluidcrv1alpha1.RankRestoreStatus) (string, error) {
	var sts appsv1.StatefulSet
	if err := r.Get(ctx, types.NamespacedName{Namespace: tc.Namespace, Name: t.stsName}, &sts); err != nil {
		return "", err
	}
	patch := client.MergeFrom(sts.DeepCopy())
	tmpl := &sts.Spec.Template
	if err := checkRestoreTemplate(tmpl, t, tc); err != nil {
		return "", err
	}
	var warnings []string

	// The caller's placement goes on first, so the archive pin below sees a
	// hostname the caller stated and agrees with it instead of replacing it.
	if p := t.placement; p != nil {
		if len(p.NodeSelector) > 0 {
			if err := r.checkPlacementReachesArchive(ctx, t); err != nil {
				return "", err
			}
			if tmpl.Spec.NodeSelector == nil {
				tmpl.Spec.NodeSelector = map[string]string{}
			}
			maps.Copy(tmpl.Spec.NodeSelector, p.NodeSelector)
		}
		if p.ResourceClaimTemplateName != "" {
			changed, err := setClaimTemplate(tmpl, p.ResourceClaimTemplateName)
			if err != nil {
				return "", err
			}
			// Only an actual change is worth warning about. Naming the template the
			// pod already uses is how a placement writes down where a rank is
			// going, and a warning there would cry wolf on the common case.
			if changed {
				warnings = append(warnings, fmt.Sprintf(
					"resource claim repointed at %q; the restored process resumes a CUDA context dumped against the "+
						"device it had, so an allocation that is not equivalent fails the restore rather than moving the rank",
					p.ResourceClaimTemplateName))
			}
		}
	}

	// A restore annotation for a container this rank no longer runs would make
	// the runtime resurrect an unrelated image, so the key this round needs is
	// written and every other one is dropped.
	if tmpl.Annotations == nil {
		tmpl.Annotations = map[string]string{}
	}
	key := RestoreAnnotationPrefix + t.container
	for existing := range tmpl.Annotations {
		if existing != key && strings.HasPrefix(existing, RestoreAnnotationPrefix) {
			delete(tmpl.Annotations, existing)
		}
	}
	tmpl.Annotations[key] = t.archivePath
	rs.AppliedAnnotation = key

	// Pin to the node the archive is being read on. nodeSelector, never
	// spec.nodeName: nodeName bypasses the scheduler, and DRA allocates
	// ResourceClaimTemplate-derived claims during scheduling, so the kubelet
	// would wait forever for a claim nobody created.
	if tmpl.Spec.NodeSelector == nil {
		tmpl.Spec.NodeSelector = map[string]string{}
	}
	switch existing, ok := tmpl.Spec.NodeSelector[HostnameLabelKey]; {
	case !ok:
		tmpl.Spec.NodeSelector[HostnameLabelKey] = t.restoreNode
		// Only a key this controller introduced may be deleted later.
		rs.AppliedNodeSelectorKeys = []string{HostnameLabelKey}
	case existing != t.restoreNode:
		// The template pins the rank somewhere else. The node that can read the
		// archive wins for the length of the restore, but the old value is recorded
		// so cleanup gives the rank its original home back instead of renailing it
		// here forever.
		tmpl.Spec.NodeSelector[HostnameLabelKey] = t.restoreNode
		rs.OverwrittenNodeSelector = map[string]string{HostnameLabelKey: existing}
		warnings = append(warnings, fmt.Sprintf(
			"pinned to %s to read the archive, replacing the template's %s=%s, which cleanup restores",
			t.restoreNode, HostnameLabelKey, existing))
	}

	// A path the caller supplied is the one thing here nothing has checked: the
	// controller reads Kubernetes objects, not node filesystems, so a file that is
	// absent where the pod lands only speaks up as a container-create failure
	// halfway through the round. Say so once, on the rank, where the readiness
	// timeout will later be read.
	if t.pathFromPlacement {
		recorded := ""
		if cs := checkpointRankStatus(tc, t.rank); cs != nil {
			recorded = cs.ArchivePath
		}
		warnings = append(warnings, fmt.Sprintf(
			"restoring from the placement's archivePath %q instead of the %q the dump recorded; nothing verifies "+
				"that file exists on %s, and a path that is not there fails the CRIU restore at container create",
			t.archivePath, recorded, t.restoreNode))
	}
	if t.restoreNode != t.archiveNode {
		warnings = append(warnings, fmt.Sprintf(
			"moved off %s, the node that dumped this rank, onto %s: beyond the archive being readable there, a "+
				"restore across machines also needs a compatible GPU and kernel, and a mismatch fails the restore "+
				"rather than moving the rank", t.archiveNode, t.restoreNode))
	}

	return strings.Join(warnings, "; "), r.Patch(ctx, &sts, patch)
}

// checkRestoreTemplate refuses a pod template the archive could not actually be
// restored into. Both conditions fail silently at runtime, which is why they are
// worth a Get before anything is scaled:
//
//   - No container by the checkpointed name. The restore annotation is keyed by
//     container name, so a runtime that finds no match ignores it and starts the
//     pod FRESH. The rank rewinds to step 0 and nothing reports an error.
//   - Labels the checkpoint's selector does not match, or the wrong rank label.
//     The controller finds restored pods by that selector, so the pod would be
//     invisible to it: the round would sit in WaitingForReady until the timeout
//     and then blame a pod that was running the whole time.
//
// Checked for every rank, not only redirected ones: an edited original template
// fails the same way.
func checkRestoreTemplate(tmpl *corev1.PodTemplateSpec, t restoreTarget, tc *fluidcrv1alpha1.TrainingCheckpoint) error {
	found := false
	for i := range tmpl.Spec.Containers {
		if tmpl.Spec.Containers[i].Name == t.container {
			found = true
			break
		}
	}
	if !found {
		return fmt.Errorf("StatefulSet %q declares no container named %q, which is the container the archive holds: "+
			"the restore annotation would be ignored, the pod would start fresh and the rank would rewind to step 0",
			t.stsName, t.container)
	}

	sel, err := metav1.LabelSelectorAsSelector(tc.Spec.Selector)
	if err != nil {
		return fmt.Errorf("invalid selector on TrainingCheckpoint %q: %w", tc.Name, err)
	}
	if !sel.Matches(labels.Set(tmpl.Labels)) {
		return fmt.Errorf("the pod template of StatefulSet %q does not match the checkpoint's selector (%s), "+
			"so the restored pod would be invisible to this controller", t.stsName, sel.String())
	}
	key := rankLabel(tc)
	want := strconv.FormatInt(int64(t.rank), 10)
	if got := tmpl.Labels[key]; got != want {
		return fmt.Errorf("the pod template of StatefulSet %q carries %s=%q, but it is being given the archive of "+
			"rank %s: the restored pod would be discovered as the wrong rank", t.stsName, key, got, want)
	}
	return nil
}

// checkPlacementReachesArchive refuses a nodeSelector the node reading the archive
// cannot satisfy. That node is the one that dumped the rank, unless the placement
// named another host together with an archivePath readable there -- a choice
// buildRestoreTargets has already accepted or refused, since a move without a path
// is a move to a node that cannot read the checkpoint.
//
// What is left to check is the rest of the selector: a GPU label the target node
// does not carry does not send the rank to hardware that has one, it only makes
// the pod unschedulable and the round die at the readiness timeout with nothing
// saying why.
func (r *TrainingRestoreReconciler) checkPlacementReachesArchive(ctx context.Context, t restoreTarget) error {
	sel := t.placement.NodeSelector

	var node corev1.Node
	if err := r.Get(ctx, types.NamespacedName{Name: t.restoreNode}, &node); err != nil {
		return fmt.Errorf("reading node %s, where rank %d is being restored: %w", t.restoreNode, t.rank, err)
	}
	for key, want := range sel {
		got, ok := node.Labels[key]
		if !ok {
			return fmt.Errorf("placement for rank %d asks for %s=%s, but node %s -- the node that rank's archive "+
				"is read on -- has no %s label, so the pod would never be scheduled",
				t.rank, key, want, t.restoreNode, key)
		}
		if got != want {
			return fmt.Errorf("placement for rank %d asks for %s=%s, but node %s -- the node that rank's archive "+
				"is read on -- has %s=%s, so the pod would never be scheduled",
				t.rank, key, want, t.restoreNode, key, got)
		}
	}
	return nil
}

// setClaimTemplate repoints the pod's resource claim at another template, which
// is what actually changes the GPU allocation a rank comes back with. Reports
// whether that changed anything, so naming the template already in use stays
// silent.
func setClaimTemplate(tmpl *corev1.PodTemplateSpec, name string) (bool, error) {
	claims := tmpl.Spec.ResourceClaims
	if len(claims) != 1 {
		return false, fmt.Errorf("expected exactly one resourceClaim in the pod template to repoint, found %d; "+
			"edit the StatefulSet directly instead", len(claims))
	}
	if current := claims[0].ResourceClaimTemplateName; current != nil && *current == name {
		return false, nil
	}
	claims[0].ResourceClaimTemplateName = &name
	claims[0].ResourceClaimName = nil
	return true, nil
}

// placementStatefulSet returns the resource override a placement carries, or "".
func placementStatefulSet(p *fluidcrv1alpha1.RankPlacement) string {
	if p == nil {
		return ""
	}
	return p.StatefulSetName
}

// describeRestoreTargets renders "rank 1 -> fluidcr-ddp-rank1", naming the
// resource each rank is staged into, which is a choice now rather than a given.
func describeRestoreTargets(targets []restoreTarget) string {
	parts := make([]string, 0, len(targets))
	for _, t := range targets {
		parts = append(parts, fmt.Sprintf("rank %d -> %s", t.rank, t.stsName))
	}
	return strings.Join(parts, ", ")
}

// stepScaleUp returns each rank's StatefulSet to one replica.
func (r *TrainingRestoreReconciler) stepScaleUp(ctx context.Context, tr *fluidcrv1alpha1.TrainingRestore, _ *fluidcrv1alpha1.TrainingCheckpoint, targets []restoreTarget) (*ctrl.Result, error) {
	pending := restoreTargetsBelow(tr, targets, fluidcrv1alpha1.RankRestorePhaseScaledUp)
	if len(pending) == 0 {
		return nil, nil
	}

	tr.Status.Phase = fluidcrv1alpha1.TRPhaseScalingUp
	tr.Status.Message = fmt.Sprintf("scaling %d rank(s) back up", len(pending))
	if tr.Status.ScaleUpStartedTime == nil {
		now := metav1.Now()
		tr.Status.ScaleUpStartedTime = &now
	}
	for _, t := range pending {
		rs := restoreRankStatus(tr, t.rank)
		if err := r.scaleStatefulSetToOne(ctx, tr.Namespace, t.stsName); err != nil {
			rs.Message = fmt.Sprintf("scale up: %v", err)
			return wrapRestoreStep(r.trFailed(ctx, tr, fmt.Sprintf("rank %d: scale up: %v", t.rank, err)))
		}
		rs.Phase = fluidcrv1alpha1.RankRestorePhaseScaledUp
		rs.Message = ""
	}
	if err := r.saveRestoreStatus(ctx, tr); err != nil {
		return nil, err
	}
	return nil, nil
}

// stepWaitForReady is a barrier: every rank must be back before the locks are
// released. Resuming while one rank is still missing blocks each survivor
// inside init_process_group until the NCCL timeout takes the job down.
func (r *TrainingRestoreReconciler) stepWaitForReady(ctx context.Context, tr *fluidcrv1alpha1.TrainingRestore, tc *fluidcrv1alpha1.TrainingCheckpoint, targets []restoreTarget) (*ctrl.Result, error) {
	pending := restoreTargetsBelow(tr, targets, fluidcrv1alpha1.RankRestorePhaseReady)
	if len(pending) == 0 {
		return nil, nil
	}

	tr.Status.Phase = fluidcrv1alpha1.TRPhaseWaitingForReady
	if tr.Status.ScaleUpStartedTime == nil {
		// Nothing needed scaling (every pod was still running), so time the
		// readiness wait from here instead.
		now := metav1.Now()
		tr.Status.ScaleUpStartedTime = &now
	}

	live, err := listRankPods(ctx, r.Client, tr.Namespace, tc.Spec.Selector, rankLabel(tc))
	if err != nil {
		return nil, err
	}

	var waiting []string
	for _, t := range pending {
		rs := restoreRankStatus(tr, t.rank)
		pod := live[t.rank]
		if pod == nil {
			rs.Message = "waiting for the pod to be created"
			waiting = append(waiting, fmt.Sprintf("rank %d: no pod yet", t.rank))
			continue
		}
		rs.PodName = pod.Name
		rs.NodeName = pod.Spec.NodeName
		if !podReady(pod) {
			rs.Message = fmt.Sprintf("pod %s is %s, not Ready", pod.Name, pod.Status.Phase)
			waiting = append(waiting, fmt.Sprintf("rank %d: pod %s not Ready", t.rank, pod.Name))
			continue
		}
		port := resolveCtrlPort(pod, t.container, restoreCtrlPort(tr, tc))
		if _, err := r.CtrlClient.Status(ctx, pod.Status.PodIP, port, restoreStatusTimeout(tr, tc)); err != nil {
			rs.Message = fmt.Sprintf("control API not answering yet: %v", err)
			waiting = append(waiting, fmt.Sprintf("rank %d: %v", t.rank, err))
			continue
		}
		rs.Phase = fluidcrv1alpha1.RankRestorePhaseReady
		rs.Message = ""
	}

	if len(waiting) > 0 {
		if expired(tr.Status.ScaleUpStartedTime, secondsOrDefault(tr.Spec.ReadyTimeoutSeconds, defaultReadyTimeoutSecs)) {
			return wrapRestoreStep(r.trFailed(ctx, tr,
				"timed out waiting for restored rank(s): "+strings.Join(waiting, "; ")))
		}
		tr.Status.Message = "waiting for rank(s) to be Ready: " + strings.Join(waiting, "; ")
		if err := r.saveRestoreStatus(ctx, tr); err != nil {
			return nil, err
		}
		return &ctrl.Result{RequeueAfter: readyPollInterval}, nil
	}
	if err := r.saveRestoreStatus(ctx, tr); err != nil {
		return nil, err
	}
	return nil, nil
}

// stepCleanupTemplates removes the restore annotation and undoes the pin the
// controller made, before the resume. Leaving the annotation would make the
// next recreation of that rank rewind to the old memory image; the pin would
// keep a rank nailed to a node for an archive that no longer matters, or leave
// it stranded away from the node its own template asked for. Placement the user
// asked for through spec.placements is never touched.
func (r *TrainingRestoreReconciler) stepCleanupTemplates(ctx context.Context, tr *fluidcrv1alpha1.TrainingRestore, _ *fluidcrv1alpha1.TrainingCheckpoint, targets []restoreTarget) (*ctrl.Result, error) {
	pending := restoreTargetsBelow(tr, targets, fluidcrv1alpha1.RankRestorePhaseCleaned)
	if len(pending) == 0 {
		return nil, nil
	}

	tr.Status.Phase = fluidcrv1alpha1.TRPhaseCleanup
	tr.Status.Message = "removing restore annotations"
	for _, t := range pending {
		rs := restoreRankStatus(tr, t.rank)
		if err := r.stripRestoreTemplate(ctx, tr.Namespace, rs); err != nil {
			rs.Message = fmt.Sprintf("cleanup: %v", err)
			return wrapRestoreStep(r.trFailed(ctx, tr, fmt.Sprintf(
				"rank %d: removing the restore annotation failed, so the rank would rewind on its next recreation: %v",
				t.rank, err)))
		}
		rs.Phase = fluidcrv1alpha1.RankRestorePhaseCleaned
		rs.Message = ""
	}
	if err := r.saveRestoreStatus(ctx, tr); err != nil {
		return nil, err
	}
	return nil, nil
}

// stepVerifyConsistency is the last gate before the locks are released: is the
// world about to resume actually one world?
//
// Two ways it might not be, neither of which announces itself. DDP only requires
// matching gradient SHAPES, so ranks sitting at different training steps keep
// all-reducing happily and the job silently trains on inconsistent state:
//
//   - A survivor was replaced. Its state lived in VRAM, so a new pod for that
//     rank starts from whatever is on disk -- and a survivor never wrote a .pt,
//     so that is step zero while the restored ranks come back at step N. Pod
//     identity is the check, because a survivor's in-memory step is not readable
//     from outside the process. Same pod means same state.
//   - The ranks being restored disagree about their step, or a rank's .pt was
//     overwritten since the checkpoint (something trained that rank on its own).
func (r *TrainingRestoreReconciler) stepVerifyConsistency(ctx context.Context, tr *fluidcrv1alpha1.TrainingRestore, tc *fluidcrv1alpha1.TrainingCheckpoint, targets []restoreTarget) (*ctrl.Result, error) {
	if tr.Status.ConsistencyResult != "" {
		return nil, nil
	}
	policy := guardPolicy(tr.Spec.ConsistencyPolicy)
	if policy == fluidcrv1alpha1.GuardPolicySkip {
		tr.Status.ConsistencyResult = "skipped by spec.consistencyPolicy"
		if err := r.saveRestoreStatus(ctx, tr); err != nil {
			return nil, err
		}
		return nil, nil
	}

	tr.Status.Phase = fluidcrv1alpha1.TRPhaseVerifying
	tr.Status.Message = "verifying that every rank agrees on the training step"

	live, err := listRankPods(ctx, r.Client, tr.Namespace, tc.Spec.Selector, rankLabel(tc))
	if err != nil {
		return nil, err
	}

	problems := append(
		survivorProblems(tc, targets, live),
		r.stepProblems(tr, tc, targets)...,
	)

	if len(problems) == 0 {
		tr.Status.ConsistencyResult = fmt.Sprintf("consistent: %d survivor(s) intact, %s",
			len(tc.Status.Survivors), describeSteps(tr, targets))
		if err := r.saveRestoreStatus(ctx, tr); err != nil {
			return nil, err
		}
		return nil, nil
	}

	summary := strings.Join(problems, "; ")
	if policy == fluidcrv1alpha1.GuardPolicyWarn {
		tr.Status.ConsistencyResult = "warned: " + summary
		if err := r.saveRestoreStatus(ctx, tr); err != nil {
			return nil, err
		}
		return nil, nil
	}
	tr.Status.ConsistencyResult = summary
	return wrapRestoreStep(r.trFailed(ctx, tr, fmt.Sprintf(
		"consistency check failed, the workload was NOT resumed: %s. Resuming a diverged world is silent -- "+
			"DDP keeps all-reducing across ranks at different steps. Restart the job from "+
			"<base>/rankN/latest.pt, or set spec.consistencyPolicy: Warn to resume anyway", summary)))
}

// survivorProblems reports every recorded survivor that is no longer the pod that
// held the world's state.
func survivorProblems(tc *fluidcrv1alpha1.TrainingCheckpoint, targets []restoreTarget, live map[int32]*corev1.Pod) []string {
	restored := targetRanks(targets)
	var problems []string
	for i := range tc.Status.Survivors {
		s := &tc.Status.Survivors[i]
		// A survivor that is itself being restored is not a survivor any more:
		// this restore is bringing its state back from disk on purpose.
		if slices.Contains(restored, s.Rank) {
			continue
		}
		pod := live[s.Rank]
		switch {
		case pod == nil:
			problems = append(problems, fmt.Sprintf(
				"survivor rank %d (pod %s) is gone, and the model state it held in VRAM went with it",
				s.Rank, s.PodName))
		case s.PodUID != "" && string(pod.UID) != s.PodUID:
			problems = append(problems, fmt.Sprintf(
				"survivor rank %d was replaced (pod %s is not the %s that was paused), so it restarted from disk "+
					"while the restored ranks resume from the checkpoint", s.Rank, pod.Name, s.PodName))
		case !podReady(pod):
			problems = append(problems, fmt.Sprintf(
				"survivor rank %d (pod %s) is not Ready, so it cannot rebuild its process group", s.Rank, pod.Name))
		}
	}
	return problems
}

// stepProblems compares the training step of every rank being restored against
// the others, and records each rank's step on the status. The step comes from the
// metadata sidecar the round wrote, which is the only part of a checkpoint that
// is readable from outside the process image.
func (r *TrainingRestoreReconciler) stepProblems(tr *fluidcrv1alpha1.TrainingRestore, tc *fluidcrv1alpha1.TrainingCheckpoint, targets []restoreTarget) []string {
	var problems []string
	steps := map[int32]int64{}
	for _, t := range targets {
		cs := checkpointRankStatus(tc, t.rank)
		if cs == nil || cs.GlobalStep == nil {
			continue
		}
		steps[t.rank] = *cs.GlobalStep
		if rs := restoreRankStatus(tr, t.rank); rs != nil {
			rs.GlobalStep = cs.GlobalStep
		}
	}

	if len(steps) > 1 {
		var first int64
		firstSet := false
		diverged := false
		for _, step := range steps {
			if !firstSet {
				first, firstSet = step, true
				continue
			}
			if step != first {
				diverged = true
			}
		}
		if diverged {
			problems = append(problems, "the ranks were checkpointed at different steps ("+
				describeRankSteps(steps)+"), so the round itself was not consistent")
		}
	}

	return problems
}

// stepResume releases every lock with a single call, which is what unblocks the
// paused survivors and lets them rebuild their process group.
func (r *TrainingRestoreReconciler) stepResume(ctx context.Context, tr *fluidcrv1alpha1.TrainingRestore, tc *fluidcrv1alpha1.TrainingCheckpoint, targets []restoreTarget) (*ctrl.Result, error) {
	if !shouldRestoreResume(tr) {
		return wrapRestoreStep(r.trFinalize(ctx, tr, fluidcrv1alpha1.TRPhaseCompleted, "RestoreCompleted",
			fmt.Sprintf("rank(s) %s restored; resume disabled, the workload is still paused",
				joinRanks(targetRanks(targets)))))
	}
	if tr.Status.ResumeResult != "" {
		return nil, nil
	}

	tr.Status.Phase = fluidcrv1alpha1.TRPhaseResuming
	pod, port, err := r.pickResumePod(ctx, tr, tc, targets)
	if err != nil {
		return wrapRestoreStep(r.trFailed(ctx, tr, fmt.Sprintf("no pod to resume through: %v", err)))
	}
	tr.Status.ResumePod = pod.Name
	tr.Status.Message = fmt.Sprintf("resuming the workload via %s", pod.Name)
	if err := r.saveRestoreStatus(ctx, tr); err != nil {
		return nil, err
	}

	results, err := r.CtrlClient.Resume(ctx, pod.Status.PodIP, port,
		secondsOrDefault(tr.Spec.ResumeTimeoutSeconds, defaultResumeTimeoutSecs))
	if err != nil {
		return wrapRestoreStep(r.trFailed(ctx, tr, fmt.Sprintf("resume via %s: %v", pod.Name, err)))
	}
	tr.Status.ResumeResult = ctrlapi.SummarizeResults(results)
	if err := r.saveRestoreStatus(ctx, tr); err != nil {
		return nil, err
	}
	return nil, nil
}

// pickResumePod prefers a survivor: it never left, so its control API has been
// up the whole time. A restored rank is the fallback when every rank moved.
func (r *TrainingRestoreReconciler) pickResumePod(ctx context.Context, tr *fluidcrv1alpha1.TrainingRestore, tc *fluidcrv1alpha1.TrainingCheckpoint, targets []restoreTarget) (*corev1.Pod, int, error) {
	live, err := listRankPods(ctx, r.Client, tr.Namespace, tc.Spec.Selector, rankLabel(tc))
	if err != nil {
		return nil, 0, err
	}
	restored := targetRanks(targets)

	ranks := make([]int32, 0, len(live))
	for rank := range live {
		ranks = append(ranks, rank)
	}
	slices.Sort(ranks)

	var candidates []int32
	for _, rank := range ranks {
		if !slices.Contains(restored, rank) {
			candidates = append(candidates, rank)
		}
	}
	candidates = append(candidates, ranks...)

	var lastErr error
	for _, rank := range candidates {
		pod := live[rank]
		if !podReady(pod) || pod.Status.PodIP == "" {
			lastErr = fmt.Errorf("pod %s is not ready to take the call", pod.Name)
			continue
		}
		container, err := resolveContainerName(pod, tc.Spec.Container)
		if err != nil {
			lastErr = err
			continue
		}
		return pod, resolveCtrlPort(pod, container, restoreCtrlPort(tr, tc)), nil
	}
	if lastErr != nil {
		return nil, 0, lastErr
	}
	return nil, 0, fmt.Errorf("no Running pod labelled %s found", rankLabel(tc))
}

// ---- workload mutation ----

func (r *TrainingRestoreReconciler) scaleStatefulSetToOne(ctx context.Context, namespace, name string) error {
	var sts appsv1.StatefulSet
	if err := r.Get(ctx, types.NamespacedName{Namespace: namespace, Name: name}, &sts); err != nil {
		return err
	}
	if sts.Spec.Replicas != nil && *sts.Spec.Replicas == 1 {
		return nil
	}
	patch := client.MergeFrom(sts.DeepCopy())
	one := int32(1)
	sts.Spec.Replicas = &one
	return r.Patch(ctx, &sts, patch)
}

// stripRestoreTemplate removes exactly what prepareTemplate recorded. It is
// idempotent, so it is safe from both the cleanup step and the finalizer.
func (r *TrainingRestoreReconciler) stripRestoreTemplate(ctx context.Context, namespace string, rs *fluidcrv1alpha1.RankRestoreStatus) error {
	if rs.StatefulSetName == "" ||
		(rs.AppliedAnnotation == "" && len(rs.AppliedNodeSelectorKeys) == 0 && len(rs.OverwrittenNodeSelector) == 0) {
		return nil
	}
	var sts appsv1.StatefulSet
	if err := r.Get(ctx, types.NamespacedName{Namespace: namespace, Name: rs.StatefulSetName}, &sts); err != nil {
		if apierrors.IsNotFound(err) {
			return nil
		}
		return err
	}
	patch := client.MergeFrom(sts.DeepCopy())
	tmpl := &sts.Spec.Template
	if rs.AppliedAnnotation != "" {
		delete(tmpl.Annotations, rs.AppliedAnnotation)
	}
	for _, key := range rs.AppliedNodeSelectorKeys {
		delete(tmpl.Spec.NodeSelector, key)
	}
	if len(rs.OverwrittenNodeSelector) > 0 {
		if tmpl.Spec.NodeSelector == nil {
			tmpl.Spec.NodeSelector = map[string]string{}
		}
		maps.Copy(tmpl.Spec.NodeSelector, rs.OverwrittenNodeSelector)
	}
	if err := r.Patch(ctx, &sts, patch); err != nil {
		return err
	}
	rs.AppliedAnnotation = ""
	rs.AppliedNodeSelectorKeys = nil
	rs.OverwrittenNodeSelector = nil
	return nil
}

// ---- status transitions ----

func (r *TrainingRestoreReconciler) trWaiting(ctx context.Context, tr *fluidcrv1alpha1.TrainingRestore, msg string) (ctrl.Result, error) {
	tr.Status.Phase = fluidcrv1alpha1.TRPhasePending
	tr.Status.Message = msg
	tr.Status.ObservedGeneration = tr.Generation
	setTrainingRestoreCondition(tr, metav1.ConditionFalse, "WaitingForCheckpoint", msg)
	if err := r.saveRestoreStatus(ctx, tr); err != nil {
		return ctrl.Result{}, err
	}
	return ctrl.Result{RequeueAfter: waitRequeueInterval}, nil
}

// trFailed records a terminal failure. It deliberately neither resumes nor
// scales anything back down: the survivors still hold their state in VRAM and
// the archives still exist, so the situation stays fixable and retryable.
func (r *TrainingRestoreReconciler) trFailed(ctx context.Context, tr *fluidcrv1alpha1.TrainingRestore, msg string) (ctrl.Result, error) {
	if tr.Status.ScaleUpStartedTime != nil {
		msg += "; the workload is still paused, nothing was scaled back down"
	}
	return r.trFinalize(ctx, tr, fluidcrv1alpha1.TRPhaseFailed, "RestoreFailed", msg)
}

func (r *TrainingRestoreReconciler) trFinalize(ctx context.Context, tr *fluidcrv1alpha1.TrainingRestore, phase fluidcrv1alpha1.TrainingRestorePhase, reason, msg string) (ctrl.Result, error) {
	tr.Status.Phase = phase
	tr.Status.Message = msg
	tr.Status.ObservedGeneration = tr.Generation
	if tr.Status.CompletionTime == nil {
		now := metav1.Now()
		tr.Status.CompletionTime = &now
	}
	status := metav1.ConditionFalse
	if phase == fluidcrv1alpha1.TRPhaseCompleted {
		status = metav1.ConditionTrue
	}
	setTrainingRestoreCondition(tr, status, reason, msg)
	if err := r.saveRestoreStatus(ctx, tr); err != nil {
		return ctrl.Result{}, err
	}
	return ctrl.Result{}, nil
}

func (r *TrainingRestoreReconciler) saveRestoreStatus(ctx context.Context, tr *fluidcrv1alpha1.TrainingRestore) error {
	key := client.ObjectKeyFromObject(tr)
	for range statusUpdateAttempts {
		err := r.Status().Update(ctx, tr)
		if err == nil {
			return nil
		}
		if !apierrors.IsConflict(err) {
			return err
		}
		var latest fluidcrv1alpha1.TrainingRestore
		if gerr := r.Get(ctx, key, &latest); gerr != nil {
			return gerr
		}
		latest.Status = tr.Status
		*tr = latest
	}
	return fmt.Errorf("status update failed after %d conflict retries", statusUpdateAttempts)
}

// SetupWithManager sets up the controller with the Manager.
func (r *TrainingRestoreReconciler) SetupWithManager(mgr ctrl.Manager) error {
	if r.CtrlClient == nil {
		r.CtrlClient = ctrlapi.NewClient()
	}
	return ctrl.NewControllerManagedBy(mgr).
		For(&fluidcrv1alpha1.TrainingRestore{}).
		Named("trainingrestore").
		Complete(r)
}

// ---- helpers ----

func wrapRestoreStep(res ctrl.Result, err error) (*ctrl.Result, error) {
	return &res, err
}

func setTrainingRestoreCondition(tr *fluidcrv1alpha1.TrainingRestore, status metav1.ConditionStatus, reason, msg string) {
	meta.SetStatusCondition(&tr.Status.Conditions, metav1.Condition{
		Type:               conditionReady,
		Status:             status,
		Reason:             reason,
		Message:            msg,
		ObservedGeneration: tr.Generation,
	})
}

func ensureRestoreRankStatus(tr *fluidcrv1alpha1.TrainingRestore, rank int32) {
	if restoreRankStatus(tr, rank) != nil {
		return
	}
	tr.Status.Ranks = append(tr.Status.Ranks, fluidcrv1alpha1.RankRestoreStatus{
		Rank:  rank,
		Phase: fluidcrv1alpha1.RankRestorePhasePending,
	})
}

func restoreRankStatus(tr *fluidcrv1alpha1.TrainingRestore, rank int32) *fluidcrv1alpha1.RankRestoreStatus {
	for i := range tr.Status.Ranks {
		if tr.Status.Ranks[i].Rank == rank {
			return &tr.Status.Ranks[i]
		}
	}
	return nil
}

func checkpointRankStatus(tc *fluidcrv1alpha1.TrainingCheckpoint, rank int32) *fluidcrv1alpha1.RankCheckpointStatus {
	for i := range tc.Status.Ranks {
		if tc.Status.Ranks[i].Rank == rank {
			return &tc.Status.Ranks[i]
		}
	}
	return nil
}

func restoreTargetsBelow(tr *fluidcrv1alpha1.TrainingRestore, targets []restoreTarget, phase fluidcrv1alpha1.RankRestorePhase) []restoreTarget {
	var out []restoreTarget
	for _, t := range targets {
		rs := restoreRankStatus(tr, t.rank)
		if rs != nil && rankRestorePhaseRank(rs.Phase) < rankRestorePhaseRank(phase) {
			out = append(out, t)
		}
	}
	return out
}

func rankRestorePhaseRank(p fluidcrv1alpha1.RankRestorePhase) int {
	switch p {
	case fluidcrv1alpha1.RankRestorePhasePrepared:
		return 1
	case fluidcrv1alpha1.RankRestorePhaseScaledUp:
		return 2
	case fluidcrv1alpha1.RankRestorePhaseReady:
		return 3
	case fluidcrv1alpha1.RankRestorePhaseCleaned:
		return 4
	case fluidcrv1alpha1.RankRestorePhaseFailed:
		return -1
	default:
		return 0
	}
}

func targetRanks(targets []restoreTarget) []int32 {
	out := make([]int32, 0, len(targets))
	for _, t := range targets {
		out = append(out, t.rank)
	}
	return out
}

func isTrainingRestoreTerminal(p fluidcrv1alpha1.TrainingRestorePhase) bool {
	return p == fluidcrv1alpha1.TRPhaseCompleted || p == fluidcrv1alpha1.TRPhaseFailed
}

func shouldRestoreResume(tr *fluidcrv1alpha1.TrainingRestore) bool {
	return tr.Spec.Resume == nil || *tr.Spec.Resume
}

// restoreCtrlPort prefers the restore's own override, then the checkpoint's.
func restoreCtrlPort(tr *fluidcrv1alpha1.TrainingRestore, tc *fluidcrv1alpha1.TrainingCheckpoint) int32 {
	if tr.Spec.CtrlPort > 0 {
		return tr.Spec.CtrlPort
	}
	return tc.Spec.CtrlPort
}

// restoreStatusTimeout prefers the restore's own override, then the checkpoint's.
func restoreStatusTimeout(tr *fluidcrv1alpha1.TrainingRestore, tc *fluidcrv1alpha1.TrainingCheckpoint) time.Duration {
	if tr.Spec.StatusTimeoutSeconds > 0 {
		return time.Duration(tr.Spec.StatusTimeoutSeconds) * time.Second
	}
	return statusTimeout(tc)
}

// describeRankSteps renders "rank 1 at 14270, rank 2 at 720" deterministically.
func describeRankSteps(steps map[int32]int64) string {
	ranks := make([]int32, 0, len(steps))
	for rank := range steps {
		ranks = append(ranks, rank)
	}
	slices.Sort(ranks)
	parts := make([]string, 0, len(ranks))
	for _, rank := range ranks {
		parts = append(parts, fmt.Sprintf("rank %d at %d", rank, steps[rank]))
	}
	return strings.Join(parts, ", ")
}

// describeSteps summarizes the steps recorded on the restore status. Checkpoints
// taken before the metadata sidecar existed record no step at all, which is worth
// saying out loud rather than reporting as agreement.
func describeSteps(tr *fluidcrv1alpha1.TrainingRestore, targets []restoreTarget) string {
	steps := map[int32]int64{}
	for i := range tr.Status.Ranks {
		if rs := &tr.Status.Ranks[i]; rs.GlobalStep != nil {
			steps[rs.Rank] = *rs.GlobalStep
		}
	}
	if len(steps) == 0 {
		return fmt.Sprintf("rank(s) %s at an unrecorded step", joinRanks(targetRanks(targets)))
	}
	return describeRankSteps(steps)
}
