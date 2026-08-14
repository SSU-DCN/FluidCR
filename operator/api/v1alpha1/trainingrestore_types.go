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

// RestoreMode selects how a checkpointed rank comes back.
type RestoreMode string

const (
	// RestoreModeCRIU recreates the rank from its CRIU archive, resuming the
	// exact process image. The archive exists only on the node that produced
	// it, so the rank is pinned back to that node.
	RestoreModeCRIU RestoreMode = "CRIU"
	// RestoreModeReload starts a fresh container that loads the application
	// checkpoint (<base>/rankN/latest.pt) from the shared PVC on its first
	// optimizer creation. Slower to warm up than CRIU, but free to land on
	// another node and another GPU model.
	RestoreModeReload RestoreMode = "Reload"
)

// TrainingRestorePhase is the overall phase of a TrainingRestore workflow.
type TrainingRestorePhase string

const (
	// TRPhasePending means the controller is waiting for the referenced
	// TrainingCheckpoint to be usable.
	TRPhasePending TrainingRestorePhase = "Pending"
	// TRPhasePreparing means the controller is patching each rank's pod
	// template for the restore.
	TRPhasePreparing TrainingRestorePhase = "Preparing"
	// TRPhaseScalingUp means the controller is scaling each rank's StatefulSet
	// back to one replica.
	TRPhaseScalingUp TrainingRestorePhase = "ScalingUp"
	// TRPhaseWaitingForReady means the controller is waiting for every restored
	// pod to become Ready and answer on its control API.
	TRPhaseWaitingForReady TrainingRestorePhase = "WaitingForReady"
	// TRPhaseCleanup means the controller is removing the restore annotation
	// (and the pin it added) so a later pod recreation cannot rewind the rank.
	TRPhaseCleanup TrainingRestorePhase = "Cleanup"
	// TRPhaseVerifying means the controller is checking that the world it is
	// about to resume is consistent: the survivors are the same pods that kept
	// the state, and every rank sits at the same training step.
	TRPhaseVerifying TrainingRestorePhase = "Verifying"
	// TRPhaseResuming means the controller is releasing the checkpoint locks so
	// the whole world continues.
	TRPhaseResuming TrainingRestorePhase = "Resuming"
	// TRPhaseCompleted is a terminal phase indicating training resumed.
	TRPhaseCompleted TrainingRestorePhase = "Completed"
	// TRPhaseFailed is a terminal phase. The world is deliberately left paused:
	// resuming with a rank still missing would block every survivor inside
	// init_process_group until the NCCL timeout kills the job.
	TRPhaseFailed TrainingRestorePhase = "Failed"
)

// RankRestorePhase is the per-rank phase within a TrainingRestore workflow.
type RankRestorePhase string

const (
	// RankRestorePhasePending means no step has completed for this rank yet.
	RankRestorePhasePending RankRestorePhase = "Pending"
	// RankRestorePhasePrepared means the pod template carries everything the
	// restore needs.
	RankRestorePhasePrepared RankRestorePhase = "Prepared"
	// RankRestorePhaseScaledUp means the StatefulSet was scaled back to one.
	RankRestorePhaseScaledUp RankRestorePhase = "ScaledUp"
	// RankRestorePhaseReady means the pod is Running, Ready and answering on
	// its control API.
	RankRestorePhaseReady RankRestorePhase = "Ready"
	// RankRestorePhaseCleaned means the restore annotation and any pin the
	// controller added are gone.
	RankRestorePhaseCleaned RankRestorePhase = "Cleaned"
	// RankRestorePhaseFailed means a step failed for this rank.
	RankRestorePhaseFailed RankRestorePhase = "Failed"
)

// CheckpointReference names the TrainingCheckpoint being restored. It must live
// in the same namespace, which is also the namespace of the training job.
type CheckpointReference struct {
	// Name of the TrainingCheckpoint whose status describes the archives.
	// +kubebuilder:validation:MinLength=1
	// +required
	Name string `json:"name"`
}

// RankPlacement redirects one rank to different hardware. Only meaningful with
// mode Reload: a CRIU archive is readable on exactly one node, so its placement
// is dictated by the checkpoint and not open to choice.
type RankPlacement struct {
	// Rank this placement applies to.
	// +required
	Rank int32 `json:"rank"`

	// NodeSelector is merged into the pod template's nodeSelector. Selecting by
	// GPU label (e.g. nvidia.com/gpu.product) expresses "move this rank onto
	// that kind of accelerator"; kubernetes.io/hostname pins a specific machine.
	// +optional
	NodeSelector map[string]string `json:"nodeSelector,omitempty"`

	// ResourceClaimTemplateName replaces the template backing the pod's "gpu"
	// resource claim. Without it a rank cannot actually move to a different GPU
	// model: the original claim template constrains the device (e.g. a CEL
	// selector requiring V100), so the pod would stay Pending on a node that
	// only has other hardware.
	// +optional
	ResourceClaimTemplateName string `json:"resourceClaimTemplateName,omitempty"`
}

// TrainingRestoreSpec defines the desired state of TrainingRestore.
// +kubebuilder:validation:XValidation:rule="!has(self.placements) || size(self.placements) == 0 || (has(self.mode) && self.mode == 'Reload')",message="placements requires mode: Reload, because a CRIU archive only exists on the node that produced it"
type TrainingRestoreSpec struct {
	// CheckpointRef is the TrainingCheckpoint to restore. Its status carries the
	// per-rank archive path, node, StatefulSet and container, and its spec
	// carries the selector and rank label, so nothing has to be repeated here.
	// +required
	CheckpointRef CheckpointReference `json:"checkpointRef"`

	// Mode selects how the ranks come back. Defaults to CRIU.
	// +kubebuilder:validation:Enum=CRIU;Reload
	// +kubebuilder:default=CRIU
	// +optional
	Mode RestoreMode `json:"mode,omitempty"`

	// Ranks restricts the restore to a subset of the checkpoint's ranks. When
	// empty every rank the checkpoint recorded is restored.
	// +optional
	Ranks []int32 `json:"ranks,omitempty"`

	// Placements redirects individual ranks to different hardware (Reload only).
	// +optional
	Placements []RankPlacement `json:"placements,omitempty"`

	// Resume controls whether the controller releases the checkpoint locks once
	// every rank is Ready, so the whole world continues. Setting it to false
	// leaves the job paused for manual inspection.
	// +kubebuilder:default=true
	// +optional
	Resume *bool `json:"resume,omitempty"`

	// ConsistencyPolicy governs the check that runs after every rank is back and
	// before the locks are released. It verifies two things: that each survivor
	// recorded by the checkpoint is still the same pod (a replaced survivor lost
	// the world's state with its VRAM), and that the ranks agree on the training
	// step they hold. Neither failure is self-announcing -- DDP keeps
	// all-reducing across ranks at different steps -- so the check is the only
	// place a diverged world is caught.
	// +kubebuilder:validation:Enum=Enforce;Warn;Skip
	// +kubebuilder:default=Enforce
	// +optional
	ConsistencyPolicy GuardPolicy `json:"consistencyPolicy,omitempty"`

	// CtrlPort overrides the in-pod FluidCR control-API port. When zero, the
	// controller reuses the checkpoint's setting, then the pod's
	// FLUIDCR_CTRL_PORT, falling back to 8298.
	// +kubebuilder:validation:Minimum=0
	// +kubebuilder:validation:Maximum=65535
	// +optional
	CtrlPort int32 `json:"ctrlPort,omitempty"`

	// ReadyTimeoutSeconds bounds how long the controller waits for the restored
	// pods to become Ready, which includes image pull and the CRIU restore
	// itself.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=900
	// +optional
	ReadyTimeoutSeconds int32 `json:"readyTimeoutSeconds,omitempty"`

	// ResumeTimeoutSeconds bounds the resume call.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=300
	// +optional
	ResumeTimeoutSeconds int32 `json:"resumeTimeoutSeconds,omitempty"`

	// StatusTimeoutSeconds bounds each in-pod /status call, which the controller
	// makes while waiting for readiness and while verifying consistency.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=30
	// +optional
	StatusTimeoutSeconds int32 `json:"statusTimeoutSeconds,omitempty"`
}

// RankRestoreStatus tracks one restored rank.
type RankRestoreStatus struct {
	// Rank is the rank number.
	// +required
	Rank int32 `json:"rank"`

	// StatefulSetName is the per-rank StatefulSet being scaled back up.
	// +optional
	StatefulSetName string `json:"statefulSetName,omitempty"`

	// PodName is the restored pod, once it exists.
	// +optional
	PodName string `json:"podName,omitempty"`

	// NodeName is the node the restored pod actually landed on.
	// +optional
	NodeName string `json:"nodeName,omitempty"`

	// Mode is the effective restore mode for this rank.
	// +optional
	Mode RestoreMode `json:"mode,omitempty"`

	// ArchivePath is the CRIU archive this rank was restored from, if any.
	// +optional
	ArchivePath string `json:"archivePath,omitempty"`

	// GlobalStep is the training step this rank comes back at: the step recorded
	// by the checkpoint for a CRIU restore (the process image carries it), or the
	// step in the .pt the fresh container loads for a Reload.
	// +optional
	GlobalStep *int64 `json:"globalStep,omitempty"`

	// AppliedAnnotation is the annotation key the controller added to the pod
	// template. Recorded so cleanup removes exactly what the restore added and
	// nothing a user put there.
	// +optional
	AppliedAnnotation string `json:"appliedAnnotation,omitempty"`

	// AppliedNodeSelectorKeys are the nodeSelector keys the controller added to
	// pin this rank at its archive. Placement chosen by the user through
	// spec.placements is never recorded here, because it is never cleaned up.
	// +optional
	AppliedNodeSelectorKeys []string `json:"appliedNodeSelectorKeys,omitempty"`

	// Phase is the per-rank phase.
	// +optional
	Phase RankRestorePhase `json:"phase,omitempty"`

	// Message provides per-rank detail, including the error on failure.
	// +optional
	Message string `json:"message,omitempty"`
}

// TrainingRestoreStatus defines the observed state of TrainingRestore.
type TrainingRestoreStatus struct {
	// Phase is the overall phase of the workflow.
	// +optional
	Phase TrainingRestorePhase `json:"phase,omitempty"`

	// Message provides human-readable detail about the current state.
	// +optional
	Message string `json:"message,omitempty"`

	// ObservedGeneration is the spec generation last reconciled.
	// +optional
	ObservedGeneration int64 `json:"observedGeneration,omitempty"`

	// ScaleUpStartedTime is when the first StatefulSet was scaled back up. The
	// readiness timeout is measured from here.
	// +optional
	ScaleUpStartedTime *metav1.Time `json:"scaleUpStartedTime,omitempty"`

	// ResumePod is the pod that received the resume call.
	// +optional
	ResumePod string `json:"resumePod,omitempty"`

	// ResumeResult summarizes the resume response.
	// +optional
	ResumeResult string `json:"resumeResult,omitempty"`

	// ConsistencyResult records what the consistency check concluded, including
	// the divergence it tolerated under a Warn policy.
	// +optional
	ConsistencyResult string `json:"consistencyResult,omitempty"`

	// StartTime is when the workflow started.
	// +optional
	StartTime *metav1.Time `json:"startTime,omitempty"`

	// CompletionTime is when the workflow reached a terminal phase.
	// +optional
	CompletionTime *metav1.Time `json:"completionTime,omitempty"`

	// Ranks tracks the per-rank progress of the workflow.
	// +optional
	Ranks []RankRestoreStatus `json:"ranks,omitempty"`

	// Conditions represent the latest available observations of the
	// TrainingRestore's current state.
	// +listType=map
	// +listMapKey=type
	// +optional
	Conditions []metav1.Condition `json:"conditions,omitempty"`
}

// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
// +kubebuilder:printcolumn:name="Phase",type=string,JSONPath=`.status.phase`
// +kubebuilder:printcolumn:name="Mode",type=string,JSONPath=`.spec.mode`
// +kubebuilder:printcolumn:name="Checkpoint",type=string,JSONPath=`.spec.checkpointRef.name`
// +kubebuilder:printcolumn:name="Message",type=string,JSONPath=`.status.message`,priority=1
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`

// TrainingRestore is the Schema for the trainingrestores API. It brings the
// ranks of a completed TrainingCheckpoint back and releases the checkpoint
// locks, so the paused survivors rebuild their process group and training
// continues.
type TrainingRestore struct {
	metav1.TypeMeta `json:",inline"`

	// metadata is a standard object metadata
	// +optional
	metav1.ObjectMeta `json:"metadata,omitzero"`

	// spec defines the desired state of TrainingRestore
	// +required
	Spec TrainingRestoreSpec `json:"spec"`

	// status defines the observed state of TrainingRestore
	// +optional
	Status TrainingRestoreStatus `json:"status,omitzero"`
}

// +kubebuilder:object:root=true

// TrainingRestoreList contains a list of TrainingRestore.
type TrainingRestoreList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitzero"`
	Items           []TrainingRestore `json:"items"`
}

func init() {
	SchemeBuilder.Register(&TrainingRestore{}, &TrainingRestoreList{})
}
