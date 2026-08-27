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
	"strings"
	"testing"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	fluidcrv1alpha1 "github.com/lehuannhatrang/fluidcr/operator/api/v1alpha1"
)

var trainingRestoreKey = types.NamespacedName{Namespace: "default", Name: "tr"}

// nodeGPU1 is the node that produced rank 1's archive in these fixtures, which is
// therefore the only node rank 1 can be restored on.
const nodeGPU1 = "gpu-1"

// completedCheckpoint is a TrainingCheckpoint that already freed ranks 1 and 2,
// i.e. exactly the hand-off state a restore consumes.
func completedCheckpoint(ranks ...int32) *fluidcrv1alpha1.TrainingCheckpoint {
	tc := newTrainingCheckpoint(ranks...)
	tc.Status.Phase = fluidcrv1alpha1.TCPhaseCompleted
	tc.Status.ObservedGeneration = 1
	for _, rank := range ranks {
		sts := fmt.Sprintf("fluidcr-ddp-rank%d", rank)
		tc.Status.Ranks = append(tc.Status.Ranks, fluidcrv1alpha1.RankCheckpointStatus{
			Rank:            rank,
			PodName:         sts + "-0",
			NodeName:        fmt.Sprintf("gpu-%d", rank),
			StatefulSetName: sts,
			ContainerName:   "trainer",
			ArchivePath:     fmt.Sprintf("/var/lib/kubelet/checkpoints/checkpoint-%s-0_default-trainer-2026.tar", sts),
			Phase:           fluidcrv1alpha1.RankPhaseScaledDown,
		})
	}
	return tc
}

// scaledDownStatefulSet is a rank whose pod was removed by the checkpoint.
func scaledDownStatefulSet(rank int32) *appsv1.StatefulSet {
	sts := newRankStatefulSet(rank)
	zero := int32(0)
	sts.Spec.Replicas = &zero
	sts.Spec.Template.Spec.ResourceClaims = []corev1.PodResourceClaim{{
		Name:                      "gpu",
		ResourceClaimTemplateName: ptrTo("fluidcr-ddp-gpu-template"),
	}}
	return sts
}

func ptrTo[T any](v T) *T { return &v }

func newTrainingRestore(ranks ...int32) *fluidcrv1alpha1.TrainingRestore {
	return &fluidcrv1alpha1.TrainingRestore{
		ObjectMeta: metav1.ObjectMeta{Name: "tr", Namespace: "default", Generation: 1},
		Spec: fluidcrv1alpha1.TrainingRestoreSpec{
			CheckpointRef: fluidcrv1alpha1.CheckpointReference{Name: "tc"},
			Ranks:         ranks,
		},
	}
}

func newRestoreClient(t *testing.T, objs ...client.Object) client.Client {
	t.Helper()
	return fake.NewClientBuilder().WithScheme(newTestScheme(t)).
		WithObjects(objs...).
		WithStatusSubresource(&fluidcrv1alpha1.TrainingRestore{}, &fluidcrv1alpha1.TrainingCheckpoint{}).
		Build()
}

// readyRankPod is a pod that has come back and passes its readiness probe.
func readyRankPod(rank int32, podIP, node string) *corev1.Pod {
	pod := newRankPod(rank, podIP, "192.168.0.1")
	pod.Spec.NodeName = node
	pod.Status.Conditions = []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}}
	return pod
}

// driveTrainingRestore reconciles until a terminal phase, standing in for the
// StatefulSet controller: a StatefulSet scaled to 1 gets its pod created, on the
// node its template pins (mirroring what the scheduler would honour).
func driveTrainingRestore(t *testing.T, r *TrainingRestoreReconciler, c client.Client, maxIters int) fluidcrv1alpha1.TrainingRestore {
	t.Helper()
	ctx := context.Background()
	req := reconcile.Request{NamespacedName: trainingRestoreKey}
	var got fluidcrv1alpha1.TrainingRestore
	for i := 0; i < maxIters; i++ {
		if _, err := r.Reconcile(ctx, req); err != nil {
			t.Fatalf("reconcile iteration %d: %v", i, err)
		}
		if err := c.Get(ctx, req.NamespacedName, &got); err != nil {
			t.Fatalf("get trainingrestore: %v", err)
		}
		if isTrainingRestoreTerminal(got.Status.Phase) {
			return got
		}
		createScaledUpPods(t, c)
	}
	t.Fatalf("restore did not reach a terminal phase, last phase=%q message=%q", got.Status.Phase, got.Status.Message)
	return got
}

func createScaledUpPods(t *testing.T, c client.Client) {
	t.Helper()
	ctx := context.Background()
	var sets appsv1.StatefulSetList
	if err := c.List(ctx, &sets, client.InNamespace("default")); err != nil {
		t.Fatalf("list statefulsets: %v", err)
	}
	for i := range sets.Items {
		sts := &sets.Items[i]
		if sts.Spec.Replicas == nil || *sts.Spec.Replicas != 1 {
			continue
		}
		rank := sts.Spec.Selector.MatchLabels[DefaultRankLabel]
		name := sts.Name + "-0"
		var existing corev1.Pod
		if err := c.Get(ctx, types.NamespacedName{Namespace: "default", Name: name}, &existing); err == nil {
			continue
		}
		var rankNum int32
		if _, err := fmt.Sscanf(rank, "%d", &rankNum); err != nil {
			t.Fatalf("parse rank %q: %v", rank, err)
		}
		node := sts.Spec.Template.Spec.NodeSelector[HostnameLabelKey]
		if node == "" {
			node = "scheduler-choice"
		}
		pod := readyRankPod(rankNum, fmt.Sprintf("10.1.0.%d", rankNum+10), node)
		// A StatefulSet names its pods after itself, which is how a redirected
		// rank is told apart from one that came back where it left.
		pod.Name = name
		pod.OwnerReferences[0].Name = sts.Name
		if err := c.Create(ctx, pod); err != nil {
			t.Fatalf("create pod %s: %v", pod.Name, err)
		}
	}
}

func templateOf(t *testing.T, c client.Client, name string) *corev1.PodTemplateSpec {
	t.Helper()
	var sts appsv1.StatefulSet
	if err := c.Get(context.Background(), types.NamespacedName{Namespace: "default", Name: name}, &sts); err != nil {
		t.Fatalf("get statefulset %s: %v", name, err)
	}
	return &sts.Spec.Template
}

func TestTrainingRestore_CRIUHappyPath(t *testing.T) {
	s := newTestScheme(t)
	c := newRestoreClient(t,
		completedCheckpoint(1, 2),
		newRankStatefulSet(0), scaledDownStatefulSet(1), scaledDownStatefulSet(2),
		readyRankPod(0, "10.0.0.10", "gpu-0"), // the paused survivor
		newTrainingRestore(),
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	// Both ranks came back on the node holding their archive.
	for _, rank := range []int32{1, 2} {
		name := fmt.Sprintf("fluidcr-ddp-rank%d", rank)
		if n := replicasOf(t, c, name); n != 1 {
			t.Errorf("%s replicas = %d, want 1", name, n)
		}
		tmpl := templateOf(t, c, name)
		// The annotation MUST be gone, or the next recreation rewinds the rank.
		for key := range tmpl.Annotations {
			if key == RestoreAnnotationPrefix+"trainer" {
				t.Errorf("%s still carries %s", name, key)
			}
		}
		if _, ok := tmpl.Spec.NodeSelector[HostnameLabelKey]; ok {
			t.Errorf("%s still carries the hostname pin the controller added", name)
		}
	}
	// Exactly one resume, sent through the survivor.
	_, resumes := fc.snapshot()
	if len(resumes) != 1 || resumes[0] != "10.0.0.10" {
		t.Errorf("resume calls = %v, want one via the rank-0 survivor", resumes)
	}
	if got.Status.ResumePod != rank0PodName || got.Status.ResumeResult == "" {
		t.Errorf("resume status = %q/%q, want the survivor and a result", got.Status.ResumePod, got.Status.ResumeResult)
	}
	for _, rs := range got.Status.Ranks {
		if rs.Phase != fluidcrv1alpha1.RankRestorePhaseCleaned {
			t.Errorf("rank %d phase = %q, want Cleaned", rs.Rank, rs.Phase)
		}
		if rs.NodeName != fmt.Sprintf("gpu-%d", rs.Rank) {
			t.Errorf("rank %d landed on %q, want its archive node", rs.Rank, rs.NodeName)
		}
	}
}

// The annotation has to be staged before the pod is created, otherwise the
// runtime starts a fresh container instead of restoring the archive.
func TestTrainingRestore_AnnotationStagedBeforeScaleUp(t *testing.T) {
	s := newTestScheme(t)
	tr := newTrainingRestore()
	// Pre-set so the single reconcile below does real work: the first pass on a
	// fresh resource only adds the finalizer and requeues.
	tr.Finalizers = []string{TrainingRestoreFinalizer}
	c := newRestoreClient(t,
		completedCheckpoint(1),
		newRankStatefulSet(0), scaledDownStatefulSet(1),
		readyRankPod(0, "10.0.0.10", "gpu-0"),
		tr,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	// One pass, with no pod appearing: prepare + scale-up must have happened.
	if _, err := r.Reconcile(context.Background(), reconcile.Request{NamespacedName: trainingRestoreKey}); err != nil {
		t.Fatalf("reconcile: %v", err)
	}

	tmpl := templateOf(t, c, "fluidcr-ddp-rank1")
	if got := tmpl.Annotations[RestoreAnnotationPrefix+"trainer"]; got == "" {
		t.Errorf("annotations = %v, want the CRIU restore annotation", tmpl.Annotations)
	}
	if got := tmpl.Spec.NodeSelector[HostnameLabelKey]; got != nodeGPU1 {
		t.Errorf("node pin = %q, want gpu-1 (the node holding the archive)", got)
	}
	if n := replicasOf(t, c, "fluidcr-ddp-rank1"); n != 1 {
		t.Errorf("replicas = %d, want 1", n)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none before the rank is Ready", resumes)
	}
}

// Resuming while a rank is still missing would block every survivor inside
// init_process_group, so the resume is a barrier over all ranks.
func TestTrainingRestore_NoResumeUntilEveryRankReady(t *testing.T) {
	s := newTestScheme(t)
	c := newRestoreClient(t,
		completedCheckpoint(1, 2),
		newRankStatefulSet(0), scaledDownStatefulSet(1), scaledDownStatefulSet(2),
		readyRankPod(0, "10.0.0.10", "gpu-0"),
		newTrainingRestore(),
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}
	ctx := context.Background()
	req := reconcile.Request{NamespacedName: trainingRestoreKey}

	if _, err := r.Reconcile(ctx, req); err != nil {
		t.Fatalf("reconcile: %v", err)
	}
	// Only rank 1 comes back.
	if err := c.Create(ctx, readyRankPod(1, "10.1.0.11", nodeGPU1)); err != nil {
		t.Fatalf("create rank1 pod: %v", err)
	}
	for i := 0; i < 3; i++ {
		if _, err := r.Reconcile(ctx, req); err != nil {
			t.Fatalf("reconcile: %v", err)
		}
	}

	var got fluidcrv1alpha1.TrainingRestore
	if err := c.Get(ctx, trainingRestoreKey, &got); err != nil {
		t.Fatalf("get trainingrestore: %v", err)
	}
	if got.Status.Phase != fluidcrv1alpha1.TRPhaseWaitingForReady {
		t.Errorf("phase = %q, want WaitingForReady (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none while rank 2 is missing", resumes)
	}
}

func TestTrainingRestore_ReadyTimeoutFailsWithoutResume(t *testing.T) {
	s := newTestScheme(t)
	tr := newTrainingRestore()
	tr.Spec.ReadyTimeoutSeconds = 1
	tr.Finalizers = []string{TrainingRestoreFinalizer}
	tr.Status = fluidcrv1alpha1.TrainingRestoreStatus{
		Phase:              fluidcrv1alpha1.TRPhaseWaitingForReady,
		ObservedGeneration: 1,
		ScaleUpStartedTime: &metav1.Time{Time: time.Now().Add(-time.Minute)},
		Ranks: []fluidcrv1alpha1.RankRestoreStatus{{
			Rank:            1,
			StatefulSetName: "fluidcr-ddp-rank1",
			Phase:           fluidcrv1alpha1.RankRestorePhaseScaledUp,
		}},
	}
	c := newRestoreClient(t,
		completedCheckpoint(1),
		newRankStatefulSet(0), scaledDownStatefulSet(1),
		readyRankPod(0, "10.0.0.10", "gpu-0"),
		tr,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	if _, err := r.Reconcile(context.Background(), reconcile.Request{NamespacedName: trainingRestoreKey}); err != nil {
		t.Fatalf("reconcile: %v", err)
	}

	var got fluidcrv1alpha1.TrainingRestore
	if err := c.Get(context.Background(), trainingRestoreKey, &got); err != nil {
		t.Fatalf("get trainingrestore: %v", err)
	}
	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none: resuming with a rank missing kills the job", resumes)
	}
	if n := replicasOf(t, c, "fluidcr-ddp-rank1"); n != 0 {
		// The StatefulSet was never scaled up in this fixture; a failure must not
		// scale anything either way.
		t.Errorf("replicas = %d, want them left untouched at 0", n)
	}
}

// ---- consistency: is the world about to be resumed still one world? ----

// withSurvivor records rank 0 -- the survivor of the DDP fixture -- by identity,
// exactly as the checkpoint controller does.
func withSurvivor(tc *fluidcrv1alpha1.TrainingCheckpoint, uid string) *fluidcrv1alpha1.TrainingCheckpoint {
	tc.Status.Survivors = append(tc.Status.Survivors, fluidcrv1alpha1.SurvivorStatus{
		Rank: 0, PodName: rank0PodName, PodUID: uid,
	})
	return tc
}

// withStep records the training step each checkpointed rank holds.
func withStep(tc *fluidcrv1alpha1.TrainingCheckpoint, steps map[int32]int64) *fluidcrv1alpha1.TrainingCheckpoint {
	for i := range tc.Status.Ranks {
		if step, ok := steps[tc.Status.Ranks[i].Rank]; ok {
			tc.Status.Ranks[i].GlobalStep = ptrTo(step)
		}
	}
	return tc
}

// survivorPod is the paused rank that holds the world's state in VRAM, with the
// identity the checkpoint recorded for it.
func survivorPod(uid string) *corev1.Pod {
	pod := readyRankPod(0, "10.0.0.10", "gpu-0")
	pod.UID = types.UID(uid)
	return pod
}

func TestTrainingRestore_ConsistentWorldResumes(t *testing.T) {
	s := newTestScheme(t)
	tc := withStep(withSurvivor(completedCheckpoint(1, 2), "survivor-uid"),
		map[int32]int64{1: 14270, 2: 14270})
	c := newRestoreClient(t,
		tc,
		newRankStatefulSet(0), scaledDownStatefulSet(1), scaledDownStatefulSet(2),
		survivorPod("survivor-uid"),
		newTrainingRestore(),
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if !strings.HasPrefix(got.Status.ConsistencyResult, "consistent") {
		t.Errorf("consistencyResult = %q, want it to record the check passing", got.Status.ConsistencyResult)
	}
	for _, rs := range got.Status.Ranks {
		if rs.GlobalStep == nil || *rs.GlobalStep != 14270 {
			t.Errorf("rank %d globalStep = %v, want 14270 carried over from the checkpoint", rs.Rank, rs.GlobalStep)
		}
	}
	if _, resumes := fc.snapshot(); len(resumes) != 1 {
		t.Errorf("resume calls = %v, want exactly one", resumes)
	}
}

// The exact failure observed in practice: everything was torn down, so the
// survivor's VRAM is gone. Resuming would leave rank 0 at step 0 while the
// restored ranks come back at 14270, and DDP would keep all-reducing regardless.
func TestTrainingRestore_MissingSurvivorBlocksResume(t *testing.T) {
	s := newTestScheme(t)
	tc := withStep(withSurvivor(completedCheckpoint(1), "survivor-uid"),
		map[int32]int64{1: 14270})
	c := newRestoreClient(t,
		tc,
		// The whole job was torn down, so rank 0 is at zero replicas and has no pod:
		// nothing holds the state any more.
		scaledDownStatefulSet(0), scaledDownStatefulSet(1),
		newTrainingRestore(),
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none: resuming a diverged world is silent corruption", resumes)
	}
	if !strings.Contains(got.Status.Message, "VRAM") {
		t.Errorf("message = %q, want it to explain the lost survivor state", got.Status.Message)
	}
}

func TestTrainingRestore_ReplacedSurvivorBlocksResume(t *testing.T) {
	s := newTestScheme(t)
	tc := withStep(withSurvivor(completedCheckpoint(1), "old-uid"),
		map[int32]int64{1: 14270})
	c := newRestoreClient(t,
		tc,
		newRankStatefulSet(0), scaledDownStatefulSet(1),
		// Same name, different instance: the pod was recreated, so its VRAM is new.
		survivorPod("new-uid"),
		newTrainingRestore(),
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.ConsistencyResult, "replaced") {
		t.Errorf("consistencyResult = %q, want it to name the replaced survivor", got.Status.ConsistencyResult)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none", resumes)
	}
}

func TestTrainingRestore_DivergedCheckpointStepsBlockResume(t *testing.T) {
	s := newTestScheme(t)
	tc := withStep(withSurvivor(completedCheckpoint(1, 2), "survivor-uid"),
		map[int32]int64{1: 14270, 2: 720})
	c := newRestoreClient(t,
		tc,
		newRankStatefulSet(0), scaledDownStatefulSet(1), scaledDownStatefulSet(2),
		survivorPod("survivor-uid"),
		newTrainingRestore(),
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.ConsistencyResult, "rank 1 at 14270") ||
		!strings.Contains(got.Status.ConsistencyResult, "rank 2 at 720") {
		t.Errorf("consistencyResult = %q, want both steps reported", got.Status.ConsistencyResult)
	}
}

// A CRIU rank comes back from its memory image, so what sits in the .pt on the
// PVC is irrelevant to it and must not be treated as divergence.
func TestTrainingRestore_CRIUIgnoresThePVCCheckpointStep(t *testing.T) {
	s := newTestScheme(t)
	tc := withStep(withSurvivor(completedCheckpoint(1), "survivor-uid"),
		map[int32]int64{1: 14270})
	c := newRestoreClient(t,
		tc,
		newRankStatefulSet(0), scaledDownStatefulSet(1),
		survivorPod("survivor-uid"),
		newTrainingRestore(),
	)
	fc := &fakeTrainingCtrl{worldSteps: map[string]int64{"rank1": 30000}}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
}

func TestTrainingRestore_ConsistencyWarnResumesAnyway(t *testing.T) {
	s := newTestScheme(t)
	tc := withStep(withSurvivor(completedCheckpoint(1), "survivor-uid"),
		map[int32]int64{1: 14270})
	tr := newTrainingRestore()
	tr.Spec.ConsistencyPolicy = fluidcrv1alpha1.GuardPolicyWarn
	c := newRestoreClient(t,
		tc,
		newRankStatefulSet(0), scaledDownStatefulSet(1),
		tr,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if !strings.HasPrefix(got.Status.ConsistencyResult, "warned:") {
		t.Errorf("consistencyResult = %q, want the tolerated finding recorded", got.Status.ConsistencyResult)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 1 {
		t.Errorf("resume calls = %v, want one: Warn resumes anyway", resumes)
	}
}

func TestTrainingRestore_ConsistencySkipped(t *testing.T) {
	s := newTestScheme(t)
	tc := withStep(withSurvivor(completedCheckpoint(1), "survivor-uid"),
		map[int32]int64{1: 14270})
	tr := newTrainingRestore()
	tr.Spec.ConsistencyPolicy = fluidcrv1alpha1.GuardPolicySkip
	c := newRestoreClient(t,
		tc,
		newRankStatefulSet(0), scaledDownStatefulSet(1),
		tr,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.ConsistencyResult, "skipped") {
		t.Errorf("consistencyResult = %q, want it to say the check was skipped", got.Status.ConsistencyResult)
	}
}

func TestTrainingRestore_WaitsForCheckpointToComplete(t *testing.T) {
	s := newTestScheme(t)
	tc := newTrainingCheckpoint(1)
	tc.Status.Phase = fluidcrv1alpha1.TCPhaseWaitingForPark
	c := newRestoreClient(t, tc, scaledDownStatefulSet(1), newTrainingRestore())
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: &fakeTrainingCtrl{}}

	if _, err := r.Reconcile(context.Background(), reconcile.Request{NamespacedName: trainingRestoreKey}); err != nil {
		t.Fatalf("reconcile: %v", err)
	}
	if _, err := r.Reconcile(context.Background(), reconcile.Request{NamespacedName: trainingRestoreKey}); err != nil {
		t.Fatalf("reconcile: %v", err)
	}

	var got fluidcrv1alpha1.TrainingRestore
	if err := c.Get(context.Background(), trainingRestoreKey, &got); err != nil {
		t.Fatalf("get trainingrestore: %v", err)
	}
	if got.Status.Phase != fluidcrv1alpha1.TRPhasePending {
		t.Errorf("phase = %q, want Pending", got.Status.Phase)
	}
	if n := replicasOf(t, c, "fluidcr-ddp-rank1"); n != 0 {
		t.Errorf("replicas = %d, want 0 until the checkpoint completes", n)
	}
}

func TestTrainingRestore_FailedCheckpointIsTerminal(t *testing.T) {
	s := newTestScheme(t)
	tc := newTrainingCheckpoint(1)
	tc.Status.Phase = fluidcrv1alpha1.TCPhaseFailed
	c := newRestoreClient(t, tc, scaledDownStatefulSet(1), newTrainingRestore())
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: &fakeTrainingCtrl{}}

	got := driveTrainingRestore(t, r, c, 3)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Errorf("phase = %q, want Failed", got.Status.Phase)
	}
}

// A checkpoint taken with scaleDown: false leaves the pod running and merely
// paused, so the restore is nothing but the resume.
func TestTrainingRestore_RunningRankOnlyNeedsResume(t *testing.T) {
	s := newTestScheme(t)
	tc := completedCheckpoint(1)
	tc.Status.Ranks[0].Phase = fluidcrv1alpha1.RankPhaseContainerCheckpointed
	c := newRestoreClient(t,
		tc, newRankStatefulSet(0), newRankStatefulSet(1),
		readyRankPod(0, "10.0.0.10", "gpu-0"),
		readyRankPod(1, "10.0.0.11", nodeGPU1),
		newTrainingRestore(),
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 6)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	// No template change was needed, so nothing was staged and nothing cleaned.
	tmpl := templateOf(t, c, "fluidcr-ddp-rank1")
	if len(tmpl.Annotations) != 0 {
		t.Errorf("annotations = %v, want none for a rank that never went away", tmpl.Annotations)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 1 {
		t.Errorf("resume calls = %v, want exactly one", resumes)
	}
}

func TestTrainingRestore_RestoresRankSubset(t *testing.T) {
	s := newTestScheme(t)
	c := newRestoreClient(t,
		completedCheckpoint(1, 2),
		newRankStatefulSet(0), scaledDownStatefulSet(1), scaledDownStatefulSet(2),
		readyRankPod(0, "10.0.0.10", "gpu-0"),
		newTrainingRestore(1),
	)
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: &fakeTrainingCtrl{}}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if len(got.Status.Ranks) != 1 || got.Status.Ranks[0].Rank != 1 {
		t.Errorf("ranks = %+v, want only rank 1", got.Status.Ranks)
	}
	if n := replicasOf(t, c, "fluidcr-ddp-rank2"); n != 0 {
		t.Errorf("rank2 replicas = %d, want 0: it was not requested", n)
	}
}

// Deleting the resource mid-restore must not leave a restore annotation behind:
// it would silently rewind the rank on its next recreation.
func TestTrainingRestore_DeleteStripsStagedAnnotation(t *testing.T) {
	s := newTestScheme(t)
	sts := scaledDownStatefulSet(1)
	sts.Spec.Template.Annotations = map[string]string{RestoreAnnotationPrefix + "trainer": "/var/lib/kubelet/checkpoints/x.tar"}
	sts.Spec.Template.Spec.NodeSelector = map[string]string{HostnameLabelKey: nodeGPU1}
	tr := newTrainingRestore()
	tr.Finalizers = []string{TrainingRestoreFinalizer}
	tr.DeletionTimestamp = &metav1.Time{Time: time.Now()}
	tr.Status = fluidcrv1alpha1.TrainingRestoreStatus{
		Phase: fluidcrv1alpha1.TRPhaseWaitingForReady,
		Ranks: []fluidcrv1alpha1.RankRestoreStatus{{
			Rank:                    1,
			StatefulSetName:         "fluidcr-ddp-rank1",
			AppliedAnnotation:       RestoreAnnotationPrefix + "trainer",
			AppliedNodeSelectorKeys: []string{HostnameLabelKey},
			Phase:                   fluidcrv1alpha1.RankRestorePhaseScaledUp,
		}},
	}
	c := newRestoreClient(t, completedCheckpoint(1), sts, tr)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	if _, err := r.Reconcile(context.Background(), reconcile.Request{NamespacedName: trainingRestoreKey}); err != nil {
		t.Fatalf("reconcile: %v", err)
	}

	tmpl := templateOf(t, c, "fluidcr-ddp-rank1")
	if _, ok := tmpl.Annotations[RestoreAnnotationPrefix+"trainer"]; ok {
		t.Errorf("annotation survived deletion: %v", tmpl.Annotations)
	}
	if _, ok := tmpl.Spec.NodeSelector[HostnameLabelKey]; ok {
		t.Errorf("node pin survived deletion: %v", tmpl.Spec.NodeSelector)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none: a paused world is not the restore's doing", resumes)
	}
}

func TestTrainingRestore_ResumeDisabledLeavesWorldPaused(t *testing.T) {
	s := newTestScheme(t)
	tr := newTrainingRestore()
	noResume := false
	tr.Spec.Resume = &noResume
	c := newRestoreClient(t,
		completedCheckpoint(1), newRankStatefulSet(0), scaledDownStatefulSet(1),
		readyRankPod(0, "10.0.0.10", "gpu-0"), tr,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none when resume is disabled", resumes)
	}
}

// ---- where a rank comes back: dictated by its archive, never chosen ----

// TestTrainingRestore_CRIUGivesBackAnOverwrittenPin: a CRIU restore has to send
// the rank to the node holding the archive, even when the template asks for
// another one. Borrowing that pin is fine; keeping it is not -- the rank would
// stay nailed to a node it was never meant to live on, for an archive that is
// spent the moment the process is back.
func TestTrainingRestore_CRIUGivesBackAnOverwrittenPin(t *testing.T) {
	s := newTestScheme(t)
	sts := scaledDownStatefulSet(1)
	sts.Spec.Template.Spec.NodeSelector = map[string]string{HostnameLabelKey: "gpu-9"}
	c := newRestoreClient(t,
		completedCheckpoint(1), newRankStatefulSet(0), sts,
		readyRankPod(0, "10.0.0.10", "gpu-0"), newTrainingRestore(),
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	// It really did come back where the archive is.
	if node := podNodeOf(t, c, "fluidcr-ddp-rank1-0"); node != nodeGPU1 {
		t.Errorf("rank 1 landed on %q, want gpu-1", node)
	}
	// And the template is exactly as it was found.
	if v := templateOf(t, c, "fluidcr-ddp-rank1").Spec.NodeSelector[HostnameLabelKey]; v != "gpu-9" {
		t.Errorf("%s = %q, want the template's own gpu-9 back", HostnameLabelKey, v)
	}
	rs := restoreRankStatus(&got, 1)
	if rs == nil || !strings.Contains(rs.Warning, "gpu-9") {
		t.Errorf("rank 1 warning = %q, want it to say the pin was replaced and restored", rs.Warning)
	}
}

func podNodeOf(t *testing.T, c client.Client, name string) string {
	t.Helper()
	var pod corev1.Pod
	if err := c.Get(context.Background(), types.NamespacedName{Namespace: "default", Name: name}, &pod); err != nil {
		t.Fatalf("get pod %s: %v", name, err)
	}
	return pod.Spec.NodeName
}

// TestTrainingRestore_MissingArchiveIsTerminal: the CRIU archive is the whole
// checkpoint now -- the process image carries the weights, and no .pt is written
// to the volume -- so a rank the round recorded without one cannot be brought
// back by any other route. It has to fail before anything is scaled.
func TestTrainingRestore_MissingArchiveIsTerminal(t *testing.T) {
	s := newTestScheme(t)
	tc := completedCheckpoint(1)
	tc.Status.Ranks[0].ArchivePath = ""
	c := newRestoreClient(t,
		tc, newRankStatefulSet(0), scaledDownStatefulSet(1),
		readyRankPod(0, "10.0.0.10", "gpu-0"), newTrainingRestore(),
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 3)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, "nowhere else") {
		t.Errorf("message = %q, want it to say the checkpoint exists nowhere else", got.Status.Message)
	}
	if n := replicasOf(t, c, "fluidcr-ddp-rank1"); n != 0 {
		t.Errorf("replicas = %d, want 0: nothing may be scaled on a dead end", n)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none", resumes)
	}
}

// spareStatefulSet is a second resource a rank can be restored into: its own
// name, but the rank labels and container name the archive needs.
func spareStatefulSet(name string, rank int32) *appsv1.StatefulSet {
	sts := scaledDownStatefulSet(rank)
	sts.Name = name
	return sts
}

// TestTrainingRestore_PlacementRestoresRankIntoAnotherStatefulSet is the shape the
// feature exists for: the checkpoint chose which rank leaves, and the restore
// chooses which resource it comes back into.
func TestTrainingRestore_PlacementRestoresRankIntoAnotherStatefulSet(t *testing.T) {
	s := newTestScheme(t)
	spare := spareStatefulSet("fluidcr-ddp-rank2-spare", 2)
	tr := newTrainingRestore()
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{{Rank: 2, StatefulSetName: spare.Name}}
	c := newRestoreClient(t,
		completedCheckpoint(1, 2),
		newRankStatefulSet(0), scaledDownStatefulSet(1), scaledDownStatefulSet(2), spare,
		readyRankPod(0, "10.0.0.10", "gpu-0"), // the paused survivor
		tr,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	// The spare ran the rank: scaled up, pinned at the archive while it came back.
	if n := replicasOf(t, c, spare.Name); n != 1 {
		t.Errorf("%s replicas = %d, want 1", spare.Name, n)
	}
	if node := podNodeOf(t, c, spare.Name+"-0"); node != "gpu-2" {
		t.Errorf("rank 2 landed on %q, want gpu-2, the node holding its archive", node)
	}
	// The original is left alone: still down, and never annotated -- an annotation
	// there would restore this same archive again on any later recreation.
	if n := replicasOf(t, c, "fluidcr-ddp-rank2"); n != 0 {
		t.Errorf("fluidcr-ddp-rank2 replicas = %d, want it left at 0", n)
	}
	if v, ok := templateOf(t, c, "fluidcr-ddp-rank2").Annotations[RestoreAnnotationPrefix+"trainer"]; ok {
		t.Errorf("the original StatefulSet was annotated with %q", v)
	}
	// And the spare is cleaned up like any other restored rank.
	spareTmpl := templateOf(t, c, spare.Name)
	if v, ok := spareTmpl.Annotations[RestoreAnnotationPrefix+"trainer"]; ok {
		t.Errorf("%s still carries %q, so its next recreation would rewind", spare.Name, v)
	}
	if _, ok := spareTmpl.Spec.NodeSelector[HostnameLabelKey]; ok {
		t.Errorf("%s still carries the pin the controller added: %v", spare.Name, spareTmpl.Spec.NodeSelector)
	}
	// The status has to name the resource actually used, or cleanup and the
	// finalizer would undo the wrong one.
	if rs := restoreRankStatus(&got, 2); rs == nil || rs.StatefulSetName != spare.Name {
		t.Errorf("rank 2 status = %+v, want statefulSetName %q", rs, spare.Name)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 1 {
		t.Errorf("resume calls = %v, want exactly one", resumes)
	}
}

// A target without the checkpointed container is the dangerous case: the runtime
// ignores an annotation it cannot match, starts the pod fresh, and the rank
// rewinds to step 0 with nothing reporting an error. It has to be refused.
func TestTrainingRestore_PlacementMissingTheCheckpointedContainerIsRejected(t *testing.T) {
	s := newTestScheme(t)
	spare := spareStatefulSet("fluidcr-ddp-rank1-spare", 1)
	spare.Spec.Template.Spec.Containers[0].Name = "worker"
	tr := newTrainingRestore()
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{{Rank: 1, StatefulSetName: spare.Name}}
	c := newRestoreClient(t,
		completedCheckpoint(1),
		newRankStatefulSet(0), scaledDownStatefulSet(1), spare,
		readyRankPod(0, "10.0.0.10", "gpu-0"), tr,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 3)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, "step 0") {
		t.Errorf("message = %q, want it to say the rank would rewind", got.Status.Message)
	}
	if n := replicasOf(t, c, spare.Name); n != 0 {
		t.Errorf("%s replicas = %d, want 0: nothing may be scaled on a config error", spare.Name, n)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none", resumes)
	}
}

// A target labelled as another rank produces a pod this controller reads as that
// other rank. Left unchecked the round would sit in WaitingForReady until the
// timeout and then blame a pod that was running the whole time.
func TestTrainingRestore_PlacementWithTheWrongRankLabelIsRejected(t *testing.T) {
	s := newTestScheme(t)
	spare := spareStatefulSet("fluidcr-ddp-rank1-spare", 1)
	spare.Spec.Template.Labels[DefaultRankLabel] = "3"
	tr := newTrainingRestore()
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{{Rank: 1, StatefulSetName: spare.Name}}
	c := newRestoreClient(t,
		completedCheckpoint(1),
		newRankStatefulSet(0), scaledDownStatefulSet(1), spare,
		readyRankPod(0, "10.0.0.10", "gpu-0"), tr,
	)
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: &fakeTrainingCtrl{}}

	got := driveTrainingRestore(t, r, c, 3)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, DefaultRankLabel) {
		t.Errorf("message = %q, want it to name the rank label", got.Status.Message)
	}
}

// One StatefulSet runs one pod, so two ranks aimed at it means the second never
// comes back -- and the readiness barrier would wait for it forever.
func TestTrainingRestore_TwoRanksCannotShareOneStatefulSet(t *testing.T) {
	s := newTestScheme(t)
	spare := spareStatefulSet("fluidcr-ddp-shared", 1)
	tr := newTrainingRestore()
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{
		{Rank: 1, StatefulSetName: spare.Name},
		{Rank: 2, StatefulSetName: spare.Name},
	}
	c := newRestoreClient(t,
		completedCheckpoint(1, 2),
		newRankStatefulSet(0), scaledDownStatefulSet(1), scaledDownStatefulSet(2), spare,
		readyRankPod(0, "10.0.0.10", "gpu-0"), tr,
	)
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: &fakeTrainingCtrl{}}

	got := driveTrainingRestore(t, r, c, 3)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if n := replicasOf(t, c, spare.Name); n != 0 {
		t.Errorf("%s replicas = %d, want 0", spare.Name, n)
	}
}

// A rank whose pod never went away (the checkpoint ran with scaleDown: false) is
// alive, not archived-and-absent. Restoring its archive into a second resource
// would put the same rank in the world twice.
func TestTrainingRestore_PlacementForARunningRankIsRejected(t *testing.T) {
	s := newTestScheme(t)
	spare := spareStatefulSet("fluidcr-ddp-rank1-spare", 1)
	tr := newTrainingRestore()
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{{Rank: 1, StatefulSetName: spare.Name}}
	c := newRestoreClient(t,
		completedCheckpoint(1),
		newRankStatefulSet(0), newRankStatefulSet(1), spare,
		readyRankPod(0, "10.0.0.10", "gpu-0"),
		readyRankPod(1, "10.0.0.11", nodeGPU1), // still parked, never scaled down
		tr,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 3)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, "still running") {
		t.Errorf("message = %q, want it to say the rank is still running", got.Status.Message)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none: the world was left as found", resumes)
	}
}

// A target for a rank the restore is not bringing back reads as a move that
// silently never happened.
func TestTrainingRestore_PlacementForAnUnrestoredRankIsRejected(t *testing.T) {
	s := newTestScheme(t)
	spare := spareStatefulSet("fluidcr-ddp-rank2-spare", 2)
	tr := newTrainingRestore(1)
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{{Rank: 2, StatefulSetName: spare.Name}}
	c := newRestoreClient(t,
		completedCheckpoint(1, 2),
		newRankStatefulSet(0), scaledDownStatefulSet(1), scaledDownStatefulSet(2), spare,
		readyRankPod(0, "10.0.0.10", "gpu-0"), tr,
	)
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: &fakeTrainingCtrl{}}

	got := driveTrainingRestore(t, r, c, 3)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, "not bringing back") {
		t.Errorf("message = %q, want it to say rank 2 is not part of this restore", got.Status.Message)
	}
}

// gpuNode is a node of the demo cluster: what a placement's nodeSelector is
// actually checked against, since the archive fixes which node that is.
func gpuNode(name string, labels map[string]string) *corev1.Node {
	all := map[string]string{HostnameLabelKey: name}
	maps.Copy(all, labels)
	return &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: name, Labels: all}}
}

// TestTrainingRestore_PlacementAppliesNodeSelectorAndClaim: a placement states
// where the rank goes and what it asks for. Stating the archive's own node is
// valid and is the normal way to write it down.
func TestTrainingRestore_PlacementAppliesNodeSelectorAndClaim(t *testing.T) {
	s := newTestScheme(t)
	tr := newTrainingRestore()
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{{
		Rank: 1,
		NodeSelector: map[string]string{
			HostnameLabelKey:         nodeGPU1,
			"nvidia.com/gpu.product": "Tesla-V100-PCIE-32GB",
		},
		ResourceClaimTemplateName: "fluidcr-ddp-gpu-v100",
	}}
	c := newRestoreClient(t,
		completedCheckpoint(1),
		gpuNode(nodeGPU1, map[string]string{"nvidia.com/gpu.product": "Tesla-V100-PCIE-32GB"}),
		newRankStatefulSet(0), scaledDownStatefulSet(1),
		readyRankPod(0, "10.0.0.10", "gpu-0"),
		tr,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	tmpl := templateOf(t, c, "fluidcr-ddp-rank1")
	// Keys the caller wrote are the caller's: they outlive the restore, including
	// the hostname, which Cleanup only removes when the controller added it itself.
	if v := tmpl.Spec.NodeSelector["nvidia.com/gpu.product"]; v != "Tesla-V100-PCIE-32GB" {
		t.Errorf("nodeSelector = %v, want the requested GPU product to survive", tmpl.Spec.NodeSelector)
	}
	if v := tmpl.Spec.NodeSelector[HostnameLabelKey]; v != nodeGPU1 {
		t.Errorf("%s = %q, want the caller's own pin left in place", HostnameLabelKey, v)
	}
	claims := tmpl.Spec.ResourceClaims
	if len(claims) != 1 || claims[0].ResourceClaimTemplateName == nil ||
		*claims[0].ResourceClaimTemplateName != "fluidcr-ddp-gpu-v100" {
		t.Errorf("resourceClaims = %+v, want the claim template repointed", claims)
	}
	// Repointing a claim cannot be validated, so a real change has to be reported.
	rs := restoreRankStatus(&got, 1)
	if rs == nil || !strings.Contains(rs.Warning, "CUDA context") {
		t.Errorf("rank 1 warning = %q, want the claim repoint reported", rs.Warning)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 1 {
		t.Errorf("resume calls = %v, want exactly one", resumes)
	}
}

// Naming another host without saying where the archive is readable there does not
// move the rank: the archive is on one node's disk and nothing stages it. Refused
// up front, because applied it would only make the pod unschedulable.
func TestTrainingRestore_PlacementCannotNameAnotherNode(t *testing.T) {
	s := newTestScheme(t)
	tr := newTrainingRestore()
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{{
		Rank:         1,
		NodeSelector: map[string]string{HostnameLabelKey: "gpu-3"},
	}}
	c := newRestoreClient(t,
		completedCheckpoint(1),
		gpuNode(nodeGPU1, nil), gpuNode("gpu-3", nil),
		newRankStatefulSet(0), scaledDownStatefulSet(1),
		readyRankPod(0, "10.0.0.10", "gpu-0"), tr,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 3)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, nodeGPU1) {
		t.Errorf("message = %q, want it to name the node holding the archive", got.Status.Message)
	}
	// The refusal has to name the one field that would make the move legitimate,
	// or it reads as "moving is impossible" when it is now merely unstated.
	if !strings.Contains(got.Status.Message, "archivePath") {
		t.Errorf("message = %q, want it to point at placements[].archivePath", got.Status.Message)
	}
	if n := replicasOf(t, c, "fluidcr-ddp-rank1"); n != 0 {
		t.Errorf("replicas = %d, want 0: nothing may be scaled on a config error", n)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none", resumes)
	}
}

// Asking for hardware the archive's node does not have is the same mistake said
// differently, and it is the one a GPU label makes easy to write by accident.
func TestTrainingRestore_PlacementRefusedWhenTheArchiveNodeLacksTheLabel(t *testing.T) {
	s := newTestScheme(t)
	tr := newTrainingRestore()
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{{
		Rank:                      1,
		NodeSelector:              map[string]string{"nvidia.com/gpu.product": "NVIDIA-GeForce-RTX-5090"},
		ResourceClaimTemplateName: "fluidcr-ddp-gpu-5090",
	}}
	c := newRestoreClient(t,
		completedCheckpoint(1),
		gpuNode(nodeGPU1, map[string]string{"nvidia.com/gpu.product": "Tesla-V100-PCIE-32GB"}),
		newRankStatefulSet(0), scaledDownStatefulSet(1),
		readyRankPod(0, "10.0.0.10", "gpu-0"), tr,
	)
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: &fakeTrainingCtrl{}}

	got := driveTrainingRestore(t, r, c, 3)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, nodeGPU1) ||
		!strings.Contains(got.Status.Message, "nvidia.com/gpu.product") {
		t.Errorf("message = %q, want it to name the node and the label it does not have", got.Status.Message)
	}
	// The claim must not have been repointed either: the refusal happens before
	// the template is patched at all.
	claims := templateOf(t, c, "fluidcr-ddp-rank1").Spec.ResourceClaims
	if len(claims) != 1 || *claims[0].ResourceClaimTemplateName != "fluidcr-ddp-gpu-template" {
		t.Errorf("resourceClaims = %+v, want them untouched", claims)
	}
}

// Naming the claim template the pod already uses is how a placement writes down
// where a rank is going. Warning there would cry wolf on the common case.
func TestTrainingRestore_UnchangedClaimTemplateIsNotWarnedAbout(t *testing.T) {
	s := newTestScheme(t)
	tr := newTrainingRestore()
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{{
		Rank:                      1,
		NodeSelector:              map[string]string{HostnameLabelKey: nodeGPU1},
		ResourceClaimTemplateName: "fluidcr-ddp-gpu-template", // what the fixture already has
	}}
	c := newRestoreClient(t,
		completedCheckpoint(1),
		gpuNode(nodeGPU1, nil),
		newRankStatefulSet(0), scaledDownStatefulSet(1),
		readyRankPod(0, "10.0.0.10", "gpu-0"), tr,
	)
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: &fakeTrainingCtrl{}}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if rs := restoreRankStatus(&got, 1); rs == nil || rs.Warning != "" {
		t.Errorf("rank 1 warning = %q, want none: nothing about the claim changed", rs.Warning)
	}
}

// The path a placement names replaces the one the dump recorded, without moving
// the rank: the annotation carries it and the archive's own node still holds the
// pin. Unverifiable by definition, so it has to be reported. Asserted on the
// staging pass, because Cleanup strips both again once the rank is back.
func TestTrainingRestore_PlacementArchivePathOverridesTheAnnotation(t *testing.T) {
	const staged = "/checkpoint/archives/rank1-step500.tar"
	s := newTestScheme(t)
	tr := newTrainingRestore()
	tr.Finalizers = []string{TrainingRestoreFinalizer}
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{{
		Rank:        1,
		ArchivePath: staged,
	}}
	c := newRestoreClient(t,
		completedCheckpoint(1),
		gpuNode(nodeGPU1, nil),
		newRankStatefulSet(0), scaledDownStatefulSet(1),
		readyRankPod(0, "10.0.0.10", "gpu-0"), tr,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	if _, err := r.Reconcile(context.Background(), reconcile.Request{NamespacedName: trainingRestoreKey}); err != nil {
		t.Fatalf("reconcile: %v", err)
	}

	tmpl := templateOf(t, c, "fluidcr-ddp-rank1")
	if v := tmpl.Annotations[RestoreAnnotationPrefix+"trainer"]; v != staged {
		t.Errorf("restore annotation = %q, want the placement's path %q", v, staged)
	}
	// Nothing about the node changed: an archive under a different name is still
	// only readable where it was written unless the caller moves the rank too.
	if v := tmpl.Spec.NodeSelector[HostnameLabelKey]; v != nodeGPU1 {
		t.Errorf("%s = %q, want the archive's own node %q", HostnameLabelKey, v, nodeGPU1)
	}

	var got fluidcrv1alpha1.TrainingRestore
	if err := c.Get(context.Background(), trainingRestoreKey, &got); err != nil {
		t.Fatalf("get trainingrestore: %v", err)
	}
	rs := restoreRankStatus(&got, 1)
	if rs == nil || rs.ArchivePath != staged {
		t.Fatalf("status archivePath = %+v, want %q", rs, staged)
	}
	if !strings.Contains(rs.Warning, "nothing verifies") {
		t.Errorf("rank 1 warning = %q, want the unverifiable path reported", rs.Warning)
	}
}

// A path is what makes another node possible, because it is the caller stating
// that the archive is readable there. With one, the rank is pinned where it was
// sent instead of where it was dumped, and the round completes.
func TestTrainingRestore_PlacementArchivePathUnlocksAnotherNode(t *testing.T) {
	const shared = "/checkpoint/archives/rank1.tar"
	s := newTestScheme(t)
	tr := newTrainingRestore()
	tr.Finalizers = []string{TrainingRestoreFinalizer}
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{{
		Rank:         1,
		NodeSelector: map[string]string{HostnameLabelKey: "gpu-3"},
		ArchivePath:  shared,
	}}
	c := newRestoreClient(t,
		completedCheckpoint(1),
		gpuNode(nodeGPU1, nil), gpuNode("gpu-3", nil),
		newRankStatefulSet(0), scaledDownStatefulSet(1),
		readyRankPod(0, "10.0.0.10", "gpu-0"), tr,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	// The staging pass: what the runtime will act on has to say gpu-3 and the
	// path readable there, not the node that wrote the archive.
	if _, err := r.Reconcile(context.Background(), reconcile.Request{NamespacedName: trainingRestoreKey}); err != nil {
		t.Fatalf("reconcile: %v", err)
	}
	tmpl := templateOf(t, c, "fluidcr-ddp-rank1")
	if v := tmpl.Spec.NodeSelector[HostnameLabelKey]; v != "gpu-3" {
		t.Errorf("%s = %q, want the rank pinned where it was sent", HostnameLabelKey, v)
	}
	if v := tmpl.Annotations[RestoreAnnotationPrefix+"trainer"]; v != shared {
		t.Errorf("restore annotation = %q, want the path readable on gpu-3", v)
	}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	rs := restoreRankStatus(&got, 1)
	if rs == nil || rs.NodeName != "gpu-3" {
		t.Fatalf("status = %+v, want the rank recorded on gpu-3", rs)
	}
	// A move across machines is the case that fails inside CRIU rather than in
	// scheduling, so it is stated rather than checked.
	if !strings.Contains(rs.Warning, nodeGPU1) || !strings.Contains(rs.Warning, "gpu-3") {
		t.Errorf("rank 1 warning = %q, want the move reported", rs.Warning)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 1 {
		t.Errorf("resume calls = %v, want exactly one", resumes)
	}
}

// The rest of the selector is still checked, now against the node the rank is
// actually restored on: a shared archive says nothing about that node's GPU.
func TestTrainingRestore_PlacementArchivePathStillChecksTheTargetNodeLabels(t *testing.T) {
	s := newTestScheme(t)
	tr := newTrainingRestore()
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{{
		Rank: 1,
		NodeSelector: map[string]string{
			HostnameLabelKey:         "gpu-3",
			"nvidia.com/gpu.product": "Tesla-V100-PCIE-32GB",
		},
		ArchivePath: "/checkpoint/archives/rank1.tar",
	}}
	c := newRestoreClient(t,
		completedCheckpoint(1),
		gpuNode(nodeGPU1, map[string]string{"nvidia.com/gpu.product": "Tesla-V100-PCIE-32GB"}),
		gpuNode("gpu-3", map[string]string{"nvidia.com/gpu.product": "NVIDIA-GeForce-RTX-5090"}),
		newRankStatefulSet(0), scaledDownStatefulSet(1),
		readyRankPod(0, "10.0.0.10", "gpu-0"), tr,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 3)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, "gpu-3") ||
		!strings.Contains(got.Status.Message, "nvidia.com/gpu.product") {
		t.Errorf("message = %q, want the target node and the label it lacks", got.Status.Message)
	}
	if n := replicasOf(t, c, "fluidcr-ddp-rank1"); n != 0 {
		t.Errorf("replicas = %d, want 0: nothing may be scaled on a config error", n)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none", resumes)
	}
}
