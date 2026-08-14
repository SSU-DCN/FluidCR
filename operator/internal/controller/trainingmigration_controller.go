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
	"time"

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
)

const (
	// checkpointChildSuffix and restoreChildSuffix name the owned resources. They
	// are derived from the migration name so the pair is obvious in kubectl output
	// and so a second reconcile finds the same children instead of making more.
	checkpointChildSuffix = "-checkpoint"
	restoreChildSuffix    = "-restore"

	// childPollInterval is a safety net only: the controller watches its children,
	// so progress is event-driven.
	childPollInterval = 15 * time.Second
)

// TrainingMigrationReconciler reconciles a TrainingMigration object.
type TrainingMigrationReconciler struct {
	client.Client
	Scheme *runtime.Scheme
}

// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=trainingmigrations,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=trainingmigrations/status,verbs=get;update;patch
// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=trainingmigrations/finalizers,verbs=update
// +kubebuilder:rbac:groups=fluidcr.dcnlab.com,resources=trainingcheckpoints;trainingrestores,verbs=get;list;watch;create;update;patch;delete

// Reconcile drives a TrainingMigration by creating and watching its two children:
// a TrainingCheckpoint, then (after an optional hold) a TrainingRestore.
//
// It deliberately owns no workload logic of its own. Everything that can go wrong
// during a checkpoint or a restore is already handled -- and reported -- by those
// controllers, and duplicating any of it here would mean two places to keep right.
func (r *TrainingMigrationReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	log := logf.FromContext(ctx)

	var tm fluidcrv1alpha1.TrainingMigration
	if err := r.Get(ctx, req.NamespacedName, &tm); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}
	if tm.DeletionTimestamp != nil {
		// The children are owned, so garbage collection removes them and their own
		// finalizers do the undoing. Nothing to add here.
		return ctrl.Result{}, nil
	}
	if isTrainingMigrationTerminal(tm.Status.Phase) && tm.Status.ObservedGeneration == tm.Generation {
		return ctrl.Result{}, nil
	}

	log.Info("reconciling TrainingMigration", "ranks", tm.Spec.Checkpoint.Ranks, "phase", tm.Status.Phase)
	return r.reconcileTrainingMigration(ctx, &tm)
}

func (r *TrainingMigrationReconciler) reconcileTrainingMigration(ctx context.Context, tm *fluidcrv1alpha1.TrainingMigration) (ctrl.Result, error) {
	if isTrainingMigrationTerminal(tm.Status.Phase) && tm.Status.ObservedGeneration != tm.Generation {
		tm.Status = fluidcrv1alpha1.TrainingMigrationStatus{}
	}
	if tm.Status.StartTime == nil {
		now := metav1.Now()
		tm.Status.StartTime = &now
	}
	tm.Status.ObservedGeneration = tm.Generation

	tc, err := r.ensureCheckpoint(ctx, tm)
	if err != nil {
		return ctrl.Result{}, err
	}
	tm.Status.CheckpointName = tc.Name
	tm.Status.CheckpointPhase = tc.Status.Phase

	switch tc.Status.Phase {
	case fluidcrv1alpha1.TCPhaseFailed:
		return r.tmFinalize(ctx, tm, fluidcrv1alpha1.TMPhaseFailed, "CheckpointFailed",
			fmt.Sprintf("TrainingCheckpoint %s failed: %s", tc.Name, tc.Status.Message))
	case fluidcrv1alpha1.TCPhaseCompleted:
		// Fall through to the restore half.
	default:
		return r.tmWaiting(ctx, tm, fluidcrv1alpha1.TMPhaseCheckpointing,
			fmt.Sprintf("TrainingCheckpoint %s is %s: %s", tc.Name, phaseOrPending(tc.Status.Phase), tc.Status.Message))
	}

	if skipRestore(tm) {
		return r.tmFinalize(ctx, tm, fluidcrv1alpha1.TMPhaseCompleted, "CheckpointCompleted",
			fmt.Sprintf("rank(s) %s checkpointed and their GPUs freed; skipRestore is set, so they stay down and "+
				"the world stays paused", joinRanks(tm.Spec.Checkpoint.Ranks)))
	}

	// Hold measured from the checkpoint's completion, not from the migration's
	// start: the point of the window is how long the GPUs are actually free.
	if remaining := holdRemaining(tm, tc); remaining > 0 {
		until := metav1.NewTime(time.Now().Add(remaining))
		tm.Status.HoldUntil = &until
		return r.tmWaiting(ctx, tm, fluidcrv1alpha1.TMPhaseHolding,
			fmt.Sprintf("holding rank(s) %s down for another %s before restoring",
				joinRanks(tm.Spec.Checkpoint.Ranks), remaining.Round(time.Second)))
	}
	tm.Status.HoldUntil = nil

	tr, err := r.ensureRestore(ctx, tm, tc)
	if err != nil {
		return ctrl.Result{}, err
	}
	tm.Status.RestoreName = tr.Name
	tm.Status.RestorePhase = tr.Status.Phase

	switch tr.Status.Phase {
	case fluidcrv1alpha1.TRPhaseFailed:
		return r.tmFinalize(ctx, tm, fluidcrv1alpha1.TMPhaseFailed, "RestoreFailed",
			fmt.Sprintf("TrainingRestore %s failed: %s", tr.Name, tr.Status.Message))
	case fluidcrv1alpha1.TRPhaseCompleted:
		return r.tmFinalize(ctx, tm, fluidcrv1alpha1.TMPhaseCompleted, "MigrationCompleted",
			fmt.Sprintf("rank(s) %s migrated and the workload resumed", joinRanks(tm.Spec.Checkpoint.Ranks)))
	default:
		return r.tmWaiting(ctx, tm, fluidcrv1alpha1.TMPhaseRestoring,
			fmt.Sprintf("TrainingRestore %s is %s: %s", tr.Name, phaseOrPending(tr.Status.Phase), tr.Status.Message))
	}
}

// ---- children ----

// ensureCheckpoint returns the owned TrainingCheckpoint, creating it once.
//
// An existing child's spec is never rewritten. Its workflow has already acted on
// the cluster -- ranks parked, archives taken -- so retargeting it mid-round would
// leave the recorded state describing a round that no longer matches. Editing a
// migration after the fact is a new migration.
func (r *TrainingMigrationReconciler) ensureCheckpoint(ctx context.Context, tm *fluidcrv1alpha1.TrainingMigration) (*fluidcrv1alpha1.TrainingCheckpoint, error) {
	name := tm.Name + checkpointChildSuffix
	var tc fluidcrv1alpha1.TrainingCheckpoint
	err := r.Get(ctx, types.NamespacedName{Namespace: tm.Namespace, Name: name}, &tc)
	if err == nil {
		return &tc, nil
	}
	if !apierrors.IsNotFound(err) {
		return nil, err
	}

	tc = fluidcrv1alpha1.TrainingCheckpoint{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: tm.Namespace,
			Labels:    childLabels(tm),
		},
		Spec: *tm.Spec.Checkpoint.DeepCopy(),
	}
	if err := controllerutil.SetControllerReference(tm, &tc, r.Scheme); err != nil {
		return nil, err
	}
	if err := r.Create(ctx, &tc); err != nil {
		if !apierrors.IsAlreadyExists(err) {
			return nil, err
		}
		if err := r.Get(ctx, types.NamespacedName{Namespace: tm.Namespace, Name: name}, &tc); err != nil {
			return nil, err
		}
	}
	return &tc, nil
}

// ensureRestore returns the owned TrainingRestore, creating it once the checkpoint
// has completed.
func (r *TrainingMigrationReconciler) ensureRestore(ctx context.Context, tm *fluidcrv1alpha1.TrainingMigration, tc *fluidcrv1alpha1.TrainingCheckpoint) (*fluidcrv1alpha1.TrainingRestore, error) {
	name := tm.Name + restoreChildSuffix
	var tr fluidcrv1alpha1.TrainingRestore
	err := r.Get(ctx, types.NamespacedName{Namespace: tm.Namespace, Name: name}, &tr)
	if err == nil {
		return &tr, nil
	}
	if !apierrors.IsNotFound(err) {
		return nil, err
	}

	tr = fluidcrv1alpha1.TrainingRestore{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: tm.Namespace,
			Labels:    childLabels(tm),
		},
		Spec: fluidcrv1alpha1.TrainingRestoreSpec{
			CheckpointRef: fluidcrv1alpha1.CheckpointReference{Name: tc.Name},
			// The control port is not part of MigrationRestoreSpec: the restore
			// inherits it from the checkpoint, which is where the migration set it.
			CtrlPort: tm.Spec.Checkpoint.CtrlPort,
		},
	}
	if rs := tm.Spec.Restore; rs != nil {
		tr.Spec.Mode = rs.Mode
		tr.Spec.Ranks = rs.Ranks
		tr.Spec.Placements = rs.Placements
		tr.Spec.Resume = rs.Resume
		tr.Spec.ConsistencyPolicy = rs.ConsistencyPolicy
		tr.Spec.ReadyTimeoutSeconds = rs.ReadyTimeoutSeconds
		tr.Spec.ResumeTimeoutSeconds = rs.ResumeTimeoutSeconds
	}
	tr.Spec.StatusTimeoutSeconds = tm.Spec.Checkpoint.StatusTimeoutSeconds

	if err := controllerutil.SetControllerReference(tm, &tr, r.Scheme); err != nil {
		return nil, err
	}
	if err := r.Create(ctx, &tr); err != nil {
		if !apierrors.IsAlreadyExists(err) {
			return nil, err
		}
		if err := r.Get(ctx, types.NamespacedName{Namespace: tm.Namespace, Name: name}, &tr); err != nil {
			return nil, err
		}
	}
	return &tr, nil
}

// ---- status transitions ----

func (r *TrainingMigrationReconciler) tmWaiting(ctx context.Context, tm *fluidcrv1alpha1.TrainingMigration, phase fluidcrv1alpha1.TrainingMigrationPhase, msg string) (ctrl.Result, error) {
	tm.Status.Phase = phase
	tm.Status.Message = msg
	setTrainingMigrationCondition(tm, metav1.ConditionFalse, string(phase), msg)
	if err := r.saveMigrationStatus(ctx, tm); err != nil {
		return ctrl.Result{}, err
	}
	return ctrl.Result{RequeueAfter: migrationRequeue(tm, phase)}, nil
}

func (r *TrainingMigrationReconciler) tmFinalize(ctx context.Context, tm *fluidcrv1alpha1.TrainingMigration, phase fluidcrv1alpha1.TrainingMigrationPhase, reason, msg string) (ctrl.Result, error) {
	tm.Status.Phase = phase
	tm.Status.Message = msg
	if tm.Status.CompletionTime == nil {
		now := metav1.Now()
		tm.Status.CompletionTime = &now
	}
	status := metav1.ConditionFalse
	if phase == fluidcrv1alpha1.TMPhaseCompleted {
		status = metav1.ConditionTrue
	}
	setTrainingMigrationCondition(tm, status, reason, msg)
	if err := r.saveMigrationStatus(ctx, tm); err != nil {
		return ctrl.Result{}, err
	}
	return ctrl.Result{}, nil
}

func (r *TrainingMigrationReconciler) saveMigrationStatus(ctx context.Context, tm *fluidcrv1alpha1.TrainingMigration) error {
	key := client.ObjectKeyFromObject(tm)
	for range statusUpdateAttempts {
		err := r.Status().Update(ctx, tm)
		if err == nil {
			return nil
		}
		if !apierrors.IsConflict(err) {
			return err
		}
		var latest fluidcrv1alpha1.TrainingMigration
		if gerr := r.Get(ctx, key, &latest); gerr != nil {
			return gerr
		}
		latest.Status = tm.Status
		*tm = latest
	}
	return fmt.Errorf("status update failed after %d conflict retries", statusUpdateAttempts)
}

// SetupWithManager sets up the controller with the Manager, watching both child
// kinds so a child's progress wakes the migration immediately.
func (r *TrainingMigrationReconciler) SetupWithManager(mgr ctrl.Manager) error {
	return ctrl.NewControllerManagedBy(mgr).
		For(&fluidcrv1alpha1.TrainingMigration{}).
		Owns(&fluidcrv1alpha1.TrainingCheckpoint{}).
		Owns(&fluidcrv1alpha1.TrainingRestore{}).
		Named("trainingmigration").
		Complete(r)
}

// ---- helpers ----

func setTrainingMigrationCondition(tm *fluidcrv1alpha1.TrainingMigration, status metav1.ConditionStatus, reason, msg string) {
	meta.SetStatusCondition(&tm.Status.Conditions, metav1.Condition{
		Type:               conditionReady,
		Status:             status,
		Reason:             reason,
		Message:            msg,
		ObservedGeneration: tm.Generation,
	})
}

func childLabels(tm *fluidcrv1alpha1.TrainingMigration) map[string]string {
	return map[string]string{"fluidcr.dcnlab.com/migration": tm.Name}
}

func isTrainingMigrationTerminal(p fluidcrv1alpha1.TrainingMigrationPhase) bool {
	return p == fluidcrv1alpha1.TMPhaseCompleted || p == fluidcrv1alpha1.TMPhaseFailed
}

func skipRestore(tm *fluidcrv1alpha1.TrainingMigration) bool {
	return tm.Spec.SkipRestore != nil && *tm.Spec.SkipRestore
}

// holdRemaining is how much of the hold window is left, or 0 when it is over.
func holdRemaining(tm *fluidcrv1alpha1.TrainingMigration, tc *fluidcrv1alpha1.TrainingCheckpoint) time.Duration {
	if tm.Spec.HoldSeconds <= 0 || tc.Status.CompletionTime == nil {
		return 0
	}
	end := tc.Status.CompletionTime.Add(time.Duration(tm.Spec.HoldSeconds) * time.Second)
	if remaining := time.Until(end); remaining > 0 {
		return remaining
	}
	return 0
}

// migrationRequeue wakes up exactly when a hold ends, and otherwise leaves
// progress to the child watches with a slow poll as a backstop.
func migrationRequeue(tm *fluidcrv1alpha1.TrainingMigration, phase fluidcrv1alpha1.TrainingMigrationPhase) time.Duration {
	if phase != fluidcrv1alpha1.TMPhaseHolding || tm.Status.HoldUntil == nil {
		return childPollInterval
	}
	if remaining := time.Until(tm.Status.HoldUntil.Time); remaining > 0 {
		return remaining
	}
	return time.Second
}

func phaseOrPending[T ~string](p T) string {
	if p == "" {
		return "Pending"
	}
	return string(p)
}
