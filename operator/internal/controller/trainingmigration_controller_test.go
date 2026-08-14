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
	"testing"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	fluidcrv1alpha1 "github.com/lehuannhatrang/fluidcr/operator/api/v1alpha1"
)

var (
	trainingMigrationKey = types.NamespacedName{Namespace: "default", Name: "tm"}
	migCheckpointKey     = types.NamespacedName{Namespace: "default", Name: "tm-checkpoint"}
	migRestoreKey        = types.NamespacedName{Namespace: "default", Name: "tm-restore"}
)

func newTrainingMigration(ranks ...int32) *fluidcrv1alpha1.TrainingMigration {
	return &fluidcrv1alpha1.TrainingMigration{
		ObjectMeta: metav1.ObjectMeta{Name: "tm", Namespace: "default", Generation: 1},
		Spec: fluidcrv1alpha1.TrainingMigrationSpec{
			Checkpoint: fluidcrv1alpha1.TrainingCheckpointSpec{
				Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "fluidcr-ddp-sts"}},
				Ranks:    ranks,
			},
		},
	}
}

func newMigrationClient(t *testing.T, objs ...client.Object) client.Client {
	t.Helper()
	return fake.NewClientBuilder().WithScheme(newTestScheme(t)).
		WithObjects(objs...).
		WithStatusSubresource(
			&fluidcrv1alpha1.TrainingMigration{},
			&fluidcrv1alpha1.TrainingCheckpoint{},
			&fluidcrv1alpha1.TrainingRestore{},
		).
		Build()
}

func reconcileMigration(t *testing.T, r *TrainingMigrationReconciler, c client.Client) fluidcrv1alpha1.TrainingMigration {
	t.Helper()
	ctx := context.Background()
	if _, err := r.Reconcile(ctx, reconcile.Request{NamespacedName: trainingMigrationKey}); err != nil {
		t.Fatalf("reconcile: %v", err)
	}
	var got fluidcrv1alpha1.TrainingMigration
	if err := c.Get(ctx, trainingMigrationKey, &got); err != nil {
		t.Fatalf("get trainingmigration: %v", err)
	}
	return got
}

// completeChild moves the owned TrainingCheckpoint to Completed, standing in for
// the checkpoint controller.
func completeChildCheckpoint(t *testing.T, c client.Client, completedAgo time.Duration) {
	t.Helper()
	ctx := context.Background()
	var tc fluidcrv1alpha1.TrainingCheckpoint
	if err := c.Get(ctx, migCheckpointKey, &tc); err != nil {
		t.Fatalf("get child checkpoint: %v", err)
	}
	tc.Status.Phase = fluidcrv1alpha1.TCPhaseCompleted
	tc.Status.CompletionTime = &metav1.Time{Time: time.Now().Add(-completedAgo)}
	tc.Status.Ranks = []fluidcrv1alpha1.RankCheckpointStatus{{Rank: 1, Phase: fluidcrv1alpha1.RankPhaseScaledDown}}
	if err := c.Status().Update(ctx, &tc); err != nil {
		t.Fatalf("update child checkpoint status: %v", err)
	}
}

func setChildRestorePhase(t *testing.T, c client.Client, phase fluidcrv1alpha1.TrainingRestorePhase, msg string) {
	t.Helper()
	ctx := context.Background()
	var tr fluidcrv1alpha1.TrainingRestore
	if err := c.Get(ctx, migRestoreKey, &tr); err != nil {
		t.Fatalf("get child restore: %v", err)
	}
	tr.Status.Phase = phase
	tr.Status.Message = msg
	if err := c.Status().Update(ctx, &tr); err != nil {
		t.Fatalf("update child restore status: %v", err)
	}
}

func TestTrainingMigration_CreatesCheckpointFirst(t *testing.T) {
	s := newTestScheme(t)
	c := newMigrationClient(t, newTrainingMigration(1, 2))
	r := &TrainingMigrationReconciler{Client: c, Scheme: s}

	got := reconcileMigration(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.TMPhaseCheckpointing {
		t.Fatalf("phase = %q, want Checkpointing (message: %s)", got.Status.Phase, got.Status.Message)
	}
	var tc fluidcrv1alpha1.TrainingCheckpoint
	if err := c.Get(context.Background(), migCheckpointKey, &tc); err != nil {
		t.Fatalf("child checkpoint not created: %v", err)
	}
	if len(tc.Spec.Ranks) != 2 || tc.Spec.Ranks[0] != 1 || tc.Spec.Ranks[1] != 2 {
		t.Errorf("child ranks = %v, want the migration's ranks passed through", tc.Spec.Ranks)
	}
	// Ownership is what makes deleting the migration undo both halves: the children
	// are garbage-collected and their own finalizers run.
	if len(tc.OwnerReferences) != 1 || tc.OwnerReferences[0].Kind != "TrainingMigration" ||
		tc.OwnerReferences[0].Controller == nil || !*tc.OwnerReferences[0].Controller {
		t.Errorf("ownerReferences = %+v, want a controller reference to the migration", tc.OwnerReferences)
	}
	// The restore must not exist yet: it would start patching templates while the
	// ranks are still being checkpointed.
	if err := c.Get(context.Background(), migRestoreKey, &fluidcrv1alpha1.TrainingRestore{}); !apierrors.IsNotFound(err) {
		t.Errorf("restore child exists before the checkpoint completed (err=%v)", err)
	}
}

func TestTrainingMigration_ReconcileIsIdempotent(t *testing.T) {
	s := newTestScheme(t)
	c := newMigrationClient(t, newTrainingMigration(1))
	r := &TrainingMigrationReconciler{Client: c, Scheme: s}

	reconcileMigration(t, r, c)
	reconcileMigration(t, r, c)
	reconcileMigration(t, r, c)

	var list fluidcrv1alpha1.TrainingCheckpointList
	if err := c.List(context.Background(), &list, client.InNamespace("default")); err != nil {
		t.Fatalf("list checkpoints: %v", err)
	}
	if len(list.Items) != 1 {
		t.Errorf("got %d checkpoints, want exactly 1 across three reconciles", len(list.Items))
	}
}

// A running child has already acted on the cluster -- ranks parked, archives
// taken -- so retargeting it mid-round would leave its recorded state describing
// a round that no longer matches.
func TestTrainingMigration_DoesNotRewriteARunningChild(t *testing.T) {
	s := newTestScheme(t)
	tm := newTrainingMigration(1)
	c := newMigrationClient(t, tm)
	r := &TrainingMigrationReconciler{Client: c, Scheme: s}

	reconcileMigration(t, r, c)

	ctx := context.Background()
	var live fluidcrv1alpha1.TrainingMigration
	if err := c.Get(ctx, trainingMigrationKey, &live); err != nil {
		t.Fatalf("get migration: %v", err)
	}
	live.Spec.Checkpoint.Ranks = []int32{2}
	live.Generation = 2
	if err := c.Update(ctx, &live); err != nil {
		t.Fatalf("update migration spec: %v", err)
	}
	reconcileMigration(t, r, c)

	var tc fluidcrv1alpha1.TrainingCheckpoint
	if err := c.Get(ctx, migCheckpointKey, &tc); err != nil {
		t.Fatalf("get child checkpoint: %v", err)
	}
	if len(tc.Spec.Ranks) != 1 || tc.Spec.Ranks[0] != 1 {
		t.Errorf("child ranks = %v, want the original [1]", tc.Spec.Ranks)
	}
}

func TestTrainingMigration_CreatesRestoreAfterCheckpoint(t *testing.T) {
	s := newTestScheme(t)
	tm := newTrainingMigration(1)
	tm.Spec.Restore = &fluidcrv1alpha1.MigrationRestoreSpec{
		Mode: fluidcrv1alpha1.RestoreModeReload,
		Placements: []fluidcrv1alpha1.RankPlacement{{
			Rank:                      1,
			NodeSelector:              map[string]string{"nvidia.com/gpu.product": "NVIDIA-GeForce-RTX-5090"},
			ResourceClaimTemplateName: "fluidcr-ddp-gpu-5090",
		}},
		ConsistencyPolicy: fluidcrv1alpha1.GuardPolicyWarn,
	}
	c := newMigrationClient(t, tm)
	r := &TrainingMigrationReconciler{Client: c, Scheme: s}

	reconcileMigration(t, r, c)
	completeChildCheckpoint(t, c, 0)
	got := reconcileMigration(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.TMPhaseRestoring {
		t.Fatalf("phase = %q, want Restoring (message: %s)", got.Status.Phase, got.Status.Message)
	}
	var tr fluidcrv1alpha1.TrainingRestore
	if err := c.Get(context.Background(), migRestoreKey, &tr); err != nil {
		t.Fatalf("child restore not created: %v", err)
	}
	if tr.Spec.CheckpointRef.Name != migCheckpointKey.Name {
		t.Errorf("checkpointRef = %q, want the child checkpoint", tr.Spec.CheckpointRef.Name)
	}
	if tr.Spec.Mode != fluidcrv1alpha1.RestoreModeReload {
		t.Errorf("mode = %q, want Reload passed through", tr.Spec.Mode)
	}
	if len(tr.Spec.Placements) != 1 || tr.Spec.Placements[0].ResourceClaimTemplateName != "fluidcr-ddp-gpu-5090" {
		t.Errorf("placements = %+v, want the claim template passed through", tr.Spec.Placements)
	}
	if tr.Spec.ConsistencyPolicy != fluidcrv1alpha1.GuardPolicyWarn {
		t.Errorf("consistencyPolicy = %q, want Warn passed through", tr.Spec.ConsistencyPolicy)
	}
	if got.Status.CheckpointPhase != fluidcrv1alpha1.TCPhaseCompleted {
		t.Errorf("checkpointPhase = %q, want it mirrored", got.Status.CheckpointPhase)
	}
}

func TestTrainingMigration_CompletesWhenRestoreCompletes(t *testing.T) {
	s := newTestScheme(t)
	c := newMigrationClient(t, newTrainingMigration(1))
	r := &TrainingMigrationReconciler{Client: c, Scheme: s}

	reconcileMigration(t, r, c)
	completeChildCheckpoint(t, c, 0)
	reconcileMigration(t, r, c)
	setChildRestorePhase(t, c, fluidcrv1alpha1.TRPhaseCompleted, "rank(s) 1 restored and the workload resumed")
	got := reconcileMigration(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.TMPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if got.Status.CompletionTime == nil {
		t.Error("completionTime is nil, want it set on a terminal phase")
	}
	if got.Status.RestorePhase != fluidcrv1alpha1.TRPhaseCompleted {
		t.Errorf("restorePhase = %q, want it mirrored", got.Status.RestorePhase)
	}
}

func TestTrainingMigration_FailedCheckpointStopsBeforeRestore(t *testing.T) {
	s := newTestScheme(t)
	c := newMigrationClient(t, newTrainingMigration(1))
	r := &TrainingMigrationReconciler{Client: c, Scheme: s}

	reconcileMigration(t, r, c)
	ctx := context.Background()
	var tc fluidcrv1alpha1.TrainingCheckpoint
	if err := c.Get(ctx, migCheckpointKey, &tc); err != nil {
		t.Fatalf("get child checkpoint: %v", err)
	}
	tc.Status.Phase = fluidcrv1alpha1.TCPhaseFailed
	tc.Status.Message = "preflight: the shared PVC still carries state from an earlier round"
	if err := c.Status().Update(ctx, &tc); err != nil {
		t.Fatalf("update child status: %v", err)
	}

	got := reconcileMigration(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.TMPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if err := c.Get(ctx, migRestoreKey, &fluidcrv1alpha1.TrainingRestore{}); !apierrors.IsNotFound(err) {
		t.Errorf("restore child exists after a failed checkpoint (err=%v)", err)
	}
	if got.Status.Message == "" {
		t.Error("message is empty, want the child's failure surfaced")
	}
}

func TestTrainingMigration_FailedRestoreFails(t *testing.T) {
	s := newTestScheme(t)
	c := newMigrationClient(t, newTrainingMigration(1))
	r := &TrainingMigrationReconciler{Client: c, Scheme: s}

	reconcileMigration(t, r, c)
	completeChildCheckpoint(t, c, 0)
	reconcileMigration(t, r, c)
	setChildRestorePhase(t, c, fluidcrv1alpha1.TRPhaseFailed, "consistency check failed")
	got := reconcileMigration(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.TMPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
}

// skipRestore is the "lend me these GPUs until further notice" case: the ranks
// stay down and the world stays paused on purpose.
func TestTrainingMigration_SkipRestoreCompletesAfterCheckpoint(t *testing.T) {
	s := newTestScheme(t)
	tm := newTrainingMigration(1)
	tm.Spec.SkipRestore = ptrTo(true)
	c := newMigrationClient(t, tm)
	r := &TrainingMigrationReconciler{Client: c, Scheme: s}

	reconcileMigration(t, r, c)
	completeChildCheckpoint(t, c, 0)
	got := reconcileMigration(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.TMPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if err := c.Get(context.Background(), migRestoreKey, &fluidcrv1alpha1.TrainingRestore{}); !apierrors.IsNotFound(err) {
		t.Errorf("restore child exists although skipRestore is set (err=%v)", err)
	}
}

func TestTrainingMigration_HoldDelaysTheRestore(t *testing.T) {
	s := newTestScheme(t)
	tm := newTrainingMigration(1)
	tm.Spec.HoldSeconds = 600
	c := newMigrationClient(t, tm)
	r := &TrainingMigrationReconciler{Client: c, Scheme: s}

	reconcileMigration(t, r, c)
	completeChildCheckpoint(t, c, 0)
	got := reconcileMigration(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.TMPhaseHolding {
		t.Fatalf("phase = %q, want Holding (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if got.Status.HoldUntil == nil || time.Until(got.Status.HoldUntil.Time) <= 0 {
		t.Errorf("holdUntil = %v, want a future deadline", got.Status.HoldUntil)
	}
	if err := c.Get(context.Background(), migRestoreKey, &fluidcrv1alpha1.TrainingRestore{}); !apierrors.IsNotFound(err) {
		t.Errorf("restore child created during the hold window (err=%v)", err)
	}
}

func TestTrainingMigration_RestoresOnceTheHoldExpires(t *testing.T) {
	s := newTestScheme(t)
	tm := newTrainingMigration(1)
	tm.Spec.HoldSeconds = 60
	c := newMigrationClient(t, tm)
	r := &TrainingMigrationReconciler{Client: c, Scheme: s}

	reconcileMigration(t, r, c)
	// The checkpoint finished two minutes ago, so a 60s window is over.
	completeChildCheckpoint(t, c, 2*time.Minute)
	got := reconcileMigration(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.TMPhaseRestoring {
		t.Fatalf("phase = %q, want Restoring (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if got.Status.HoldUntil != nil {
		t.Errorf("holdUntil = %v, want it cleared once the window closed", got.Status.HoldUntil)
	}
	if err := c.Get(context.Background(), migRestoreKey, &fluidcrv1alpha1.TrainingRestore{}); err != nil {
		t.Errorf("restore child missing after the hold expired: %v", err)
	}
}

func TestTrainingMigration_TerminalIsSingleShot(t *testing.T) {
	s := newTestScheme(t)
	tm := newTrainingMigration(1)
	tm.Status = fluidcrv1alpha1.TrainingMigrationStatus{
		Phase:              fluidcrv1alpha1.TMPhaseCompleted,
		ObservedGeneration: 1,
	}
	c := newMigrationClient(t, tm)
	r := &TrainingMigrationReconciler{Client: c, Scheme: s}

	reconcileMigration(t, r, c)

	var list fluidcrv1alpha1.TrainingCheckpointList
	if err := c.List(context.Background(), &list, client.InNamespace("default")); err != nil {
		t.Fatalf("list checkpoints: %v", err)
	}
	if len(list.Items) != 0 {
		t.Errorf("got %d checkpoints, want none: a completed migration does nothing", len(list.Items))
	}
}

func TestHoldRemaining(t *testing.T) {
	tm := newTrainingMigration(1)
	tc := newTrainingCheckpoint(1)

	if got := holdRemaining(tm, tc); got != 0 {
		t.Errorf("holdRemaining with no hold = %s, want 0", got)
	}
	tm.Spec.HoldSeconds = 60
	if got := holdRemaining(tm, tc); got != 0 {
		t.Errorf("holdRemaining before completion = %s, want 0", got)
	}
	tc.Status.CompletionTime = &metav1.Time{Time: time.Now().Add(-30 * time.Second)}
	if got := holdRemaining(tm, tc); got <= 0 || got > 30*time.Second {
		t.Errorf("holdRemaining mid-window = %s, want ~30s", got)
	}
	tc.Status.CompletionTime = &metav1.Time{Time: time.Now().Add(-2 * time.Minute)}
	if got := holdRemaining(tm, tc); got != 0 {
		t.Errorf("holdRemaining after the window = %s, want 0", got)
	}
}
