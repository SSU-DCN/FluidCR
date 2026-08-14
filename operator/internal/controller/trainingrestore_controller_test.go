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
	if got := tmpl.Spec.NodeSelector[HostnameLabelKey]; got != "gpu-1" {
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
	if err := c.Create(ctx, readyRankPod(1, "10.1.0.11", "gpu-1")); err != nil {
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

func TestTrainingRestore_ReloadModeStripsAnnotationAndAppliesPlacement(t *testing.T) {
	s := newTestScheme(t)
	sts := scaledDownStatefulSet(1)
	// A leftover annotation from an earlier CRIU restore.
	sts.Spec.Template.Annotations = map[string]string{RestoreAnnotationPrefix + "trainer": "/var/lib/kubelet/checkpoints/stale.tar"}
	tr := newTrainingRestore()
	tr.Spec.Mode = fluidcrv1alpha1.RestoreModeReload
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{{
		Rank:                      1,
		NodeSelector:              map[string]string{"nvidia.com/gpu.product": "NVIDIA-GeForce-RTX-5090"},
		ResourceClaimTemplateName: "fluidcr-ddp-gpu-5090",
	}}
	c := newRestoreClient(t,
		completedCheckpoint(1),
		newRankStatefulSet(0), sts,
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
	// A stale annotation would resurrect the old memory image instead of loading
	// the .pt, defeating the whole point of Reload.
	if v, ok := tmpl.Annotations[RestoreAnnotationPrefix+"trainer"]; ok {
		t.Errorf("stale restore annotation survived: %q", v)
	}
	// Placement is the user's decision, so it stays after the restore.
	if got := tmpl.Spec.NodeSelector["nvidia.com/gpu.product"]; got != "NVIDIA-GeForce-RTX-5090" {
		t.Errorf("nodeSelector = %v, want the requested GPU product", tmpl.Spec.NodeSelector)
	}
	if _, ok := tmpl.Spec.NodeSelector[HostnameLabelKey]; ok {
		t.Errorf("Reload must not pin a hostname: %v", tmpl.Spec.NodeSelector)
	}
	claims := tmpl.Spec.ResourceClaims
	if len(claims) != 1 || claims[0].ResourceClaimTemplateName == nil ||
		*claims[0].ResourceClaimTemplateName != "fluidcr-ddp-gpu-5090" {
		t.Errorf("resourceClaims = %+v, want the template repointed", claims)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 1 {
		t.Errorf("resume calls = %v, want exactly one", resumes)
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

// Reload is the only mode where the .pt on the PVC is what actually gets loaded,
// so a file rewritten since the checkpoint means some other process trained it.
func TestTrainingRestore_ReloadRewrittenCheckpointBlocksResume(t *testing.T) {
	s := newTestScheme(t)
	tc := withStep(withSurvivor(completedCheckpoint(1), "survivor-uid"),
		map[int32]int64{1: 14270})
	tr := newTrainingRestore()
	tr.Spec.Mode = fluidcrv1alpha1.RestoreModeReload
	c := newRestoreClient(t,
		tc,
		newRankStatefulSet(0), scaledDownStatefulSet(1),
		survivorPod("survivor-uid"),
		tr,
	)
	fc := &fakeTrainingCtrl{worldSteps: map[string]int64{"rank1": 30000}}
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}

	got := driveTrainingRestore(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if !strings.Contains(got.Status.ConsistencyResult, "rewritten") {
		t.Errorf("consistencyResult = %q, want it to report the rewritten .pt", got.Status.ConsistencyResult)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none", resumes)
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

func TestTrainingRestore_PlacementsRejectedInCRIUMode(t *testing.T) {
	s := newTestScheme(t)
	tr := newTrainingRestore()
	tr.Spec.Placements = []fluidcrv1alpha1.RankPlacement{{Rank: 1, NodeSelector: map[string]string{"a": "b"}}}
	c := newRestoreClient(t,
		completedCheckpoint(1), newRankStatefulSet(0), scaledDownStatefulSet(1),
		readyRankPod(0, "10.0.0.10", "gpu-0"), tr,
	)
	r := &TrainingRestoreReconciler{Client: c, Scheme: s, CtrlClient: &fakeTrainingCtrl{}}

	got := driveTrainingRestore(t, r, c, 3)

	if got.Status.Phase != fluidcrv1alpha1.TRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if n := replicasOf(t, c, "fluidcr-ddp-rank1"); n != 0 {
		t.Errorf("replicas = %d, want 0: nothing may happen on a config error", n)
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
		readyRankPod(1, "10.0.0.11", "gpu-1"),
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
	sts.Spec.Template.Spec.NodeSelector = map[string]string{HostnameLabelKey: "gpu-1"}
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
