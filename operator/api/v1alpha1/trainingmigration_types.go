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

package v1alpha1

import (
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// TrainingMigrationPhase is the overall phase of a TrainingMigration.
type TrainingMigrationPhase string

const (
	// TMPhasePending means the child TrainingCheckpoint has not been created yet.
	TMPhasePending TrainingMigrationPhase = "Pending"
	// TMPhaseCheckpointing means the child TrainingCheckpoint is running.
	TMPhaseCheckpointing TrainingMigrationPhase = "Checkpointing"
	// TMPhaseHolding means the ranks are checkpointed and their GPUs free, and
	// the migration is deliberately waiting before bringing them back.
	TMPhaseHolding TrainingMigrationPhase = "Holding"
	// TMPhaseRestoring means the child TrainingRestore is running.
	TMPhaseRestoring TrainingMigrationPhase = "Restoring"
	// TMPhaseCompleted is a terminal phase: the ranks came back and training
	// resumed (or, with restore disabled, the GPUs were freed as asked).
	TMPhaseCompleted TrainingMigrationPhase = "Completed"
	// TMPhaseFailed is a terminal phase. Which child failed, and what it left
	// behind, is in that child's own status -- this resource never undoes it.
	TMPhaseFailed TrainingMigrationPhase = "Failed"
)

// MigrationRestoreSpec is the restore half of a migration: every TrainingRestore
// knob except checkpointRef, which the migration fills in with the child
// checkpoint it created.
type MigrationRestoreSpec struct {
	// Mode selects how the ranks come back. Defaults to CRIU.
	// +kubebuilder:validation:Enum=CRIU;Reload
	// +kubebuilder:default=CRIU
	// +optional
	Mode RestoreMode `json:"mode,omitempty"`

	// Ranks restricts the restore to a subset of the checkpointed ranks. Leaving
	// a rank out means its GPU stays free after the migration.
	// +optional
	Ranks []int32 `json:"ranks,omitempty"`

	// Placements redirects individual ranks to different hardware (Reload only).
	// +optional
	Placements []RankPlacement `json:"placements,omitempty"`

	// Resume controls whether the checkpoint locks are released once every rank
	// is back.
	// +kubebuilder:default=true
	// +optional
	Resume *bool `json:"resume,omitempty"`

	// ConsistencyPolicy governs the check that the world about to be resumed is
	// still one world. See TrainingRestore.spec.consistencyPolicy.
	// +kubebuilder:validation:Enum=Enforce;Warn;Skip
	// +kubebuilder:default=Enforce
	// +optional
	ConsistencyPolicy GuardPolicy `json:"consistencyPolicy,omitempty"`

	// ReadyTimeoutSeconds bounds how long the restore waits for the pods.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=900
	// +optional
	ReadyTimeoutSeconds int32 `json:"readyTimeoutSeconds,omitempty"`

	// ResumeTimeoutSeconds bounds the resume call.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=300
	// +optional
	ResumeTimeoutSeconds int32 `json:"resumeTimeoutSeconds,omitempty"`
}

// TrainingMigrationSpec defines the desired state of TrainingMigration.
//
// The two halves are the child specs themselves rather than a re-listing of their
// fields, so a migration can express anything the two controllers can and cannot
// drift from them.
// +kubebuilder:validation:XValidation:rule="!has(self.restore) || !has(self.restore.placements) || size(self.restore.placements) == 0 || (has(self.restore.mode) && self.restore.mode == 'Reload')",message="restore.placements requires restore.mode: Reload, because a CRIU archive only exists on the node that produced it"
type TrainingMigrationSpec struct {
	// Checkpoint is the checkpoint half, passed verbatim to the child
	// TrainingCheckpoint. Its selector and ranks define the migration.
	// +required
	Checkpoint TrainingCheckpointSpec `json:"checkpoint"`

	// Restore is the restore half. When omitted the ranks come back with every
	// default: a CRIU restore of all of them, followed by a resume.
	// +optional
	Restore *MigrationRestoreSpec `json:"restore,omitempty"`

	// SkipRestore stops after the checkpoint. The ranks stay down and the world
	// stays paused, which is what "free these GPUs until I say otherwise" looks
	// like: flip it back to false (or apply a TrainingRestore) to bring them back.
	// +kubebuilder:default=false
	// +optional
	SkipRestore *bool `json:"skipRestore,omitempty"`

	// HoldSeconds keeps the ranks down for this long after the checkpoint
	// completes before restoring them. This is the GPU-lending window: the
	// survivors hold their state in VRAM the whole time, so the cost of the wait
	// is bounded and the job continues exactly where it stopped.
	// +kubebuilder:validation:Minimum=0
	// +kubebuilder:default=0
	// +optional
	HoldSeconds int32 `json:"holdSeconds,omitempty"`
}

// TrainingMigrationStatus defines the observed state of TrainingMigration.
type TrainingMigrationStatus struct {
	// Phase is the overall phase of the migration.
	// +optional
	Phase TrainingMigrationPhase `json:"phase,omitempty"`

	// Message provides human-readable detail about the current state.
	// +optional
	Message string `json:"message,omitempty"`

	// ObservedGeneration is the spec generation last reconciled.
	// +optional
	ObservedGeneration int64 `json:"observedGeneration,omitempty"`

	// CheckpointName is the child TrainingCheckpoint this migration owns.
	// +optional
	CheckpointName string `json:"checkpointName,omitempty"`

	// CheckpointPhase mirrors that child's phase, so one get shows both halves.
	// +optional
	CheckpointPhase TrainingCheckpointPhase `json:"checkpointPhase,omitempty"`

	// RestoreName is the child TrainingRestore this migration owns, once created.
	// +optional
	RestoreName string `json:"restoreName,omitempty"`

	// RestorePhase mirrors that child's phase.
	// +optional
	RestorePhase TrainingRestorePhase `json:"restorePhase,omitempty"`

	// HoldUntil is when the hold window ends and the restore starts.
	// +optional
	HoldUntil *metav1.Time `json:"holdUntil,omitempty"`

	// StartTime is when the migration started.
	// +optional
	StartTime *metav1.Time `json:"startTime,omitempty"`

	// CompletionTime is when the migration reached a terminal phase.
	// +optional
	CompletionTime *metav1.Time `json:"completionTime,omitempty"`

	// Conditions represent the latest available observations of the
	// TrainingMigration's current state.
	// +listType=map
	// +listMapKey=type
	// +optional
	Conditions []metav1.Condition `json:"conditions,omitempty"`
}

// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
// +kubebuilder:printcolumn:name="Phase",type=string,JSONPath=`.status.phase`
// +kubebuilder:printcolumn:name="Ranks",type=string,JSONPath=`.spec.checkpoint.ranks`
// +kubebuilder:printcolumn:name="Mode",type=string,JSONPath=`.spec.restore.mode`
// +kubebuilder:printcolumn:name="Checkpoint",type=string,JSONPath=`.status.checkpointPhase`
// +kubebuilder:printcolumn:name="Restore",type=string,JSONPath=`.status.restorePhase`
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`

// TrainingMigration is the Schema for the trainingmigrations API. It runs one
// round of partial migration end to end -- checkpoint the listed ranks, free
// their GPUs, optionally hold, then bring them back and resume -- by owning a
// TrainingCheckpoint and then a TrainingRestore.
//
// The two controllers stay independently usable; this exists because sequencing
// them by hand means watching one resource reach Completed before creating the
// other, and because the pair is what a migration actually is.
type TrainingMigration struct {
	metav1.TypeMeta `json:",inline"`

	// metadata is a standard object metadata
	// +optional
	metav1.ObjectMeta `json:"metadata,omitzero"`

	// spec defines the desired state of TrainingMigration
	// +required
	Spec TrainingMigrationSpec `json:"spec"`

	// status defines the observed state of TrainingMigration
	// +optional
	Status TrainingMigrationStatus `json:"status,omitzero"`
}

// +kubebuilder:object:root=true

// TrainingMigrationList contains a list of TrainingMigration.
type TrainingMigrationList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitzero"`
	Items           []TrainingMigration `json:"items"`
}

func init() {
	SchemeBuilder.Register(&TrainingMigration{}, &TrainingMigrationList{})
}
