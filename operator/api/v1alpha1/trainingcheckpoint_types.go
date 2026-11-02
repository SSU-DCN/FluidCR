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

// TrainingCheckpointPhase is the overall phase of a TrainingCheckpoint workflow.
type TrainingCheckpointPhase string

const (
	// TCPhasePending means the controller has not started yet, usually because
	// the target rank pods are not discoverable.
	TCPhasePending TrainingCheckpointPhase = "Pending"
	// TCPhasePreflight means the controller is checking that the shared PVC
	// carries no leftover coordination state from an earlier round.
	TCPhasePreflight TrainingCheckpointPhase = "Preflight"
	// TCPhaseAppCheckpointing means the coordinated application checkpoint has
	// been declared on the coordinator pod.
	TCPhaseAppCheckpointing TrainingCheckpointPhase = "AppCheckpointing"
	// TCPhaseWaitingForPark means the controller is waiting for every target
	// rank to save its state, release its GPU and park at its lock.
	TCPhaseWaitingForPark TrainingCheckpointPhase = "WaitingForPark"
	// TCPhaseContainerCheckpointing means the controller is invoking the
	// kubelet CRIU checkpoint API for the target containers.
	TCPhaseContainerCheckpointing TrainingCheckpointPhase = "ContainerCheckpointing"
	// TCPhaseScalingDown means the controller is scaling each target rank's
	// StatefulSet to zero and waiting for the pods to disappear.
	TCPhaseScalingDown TrainingCheckpointPhase = "ScalingDown"
	// TCPhaseCompleted is a terminal phase: every target rank is checkpointed
	// and its GPU released. The world stays paused, awaiting a restore.
	TCPhaseCompleted TrainingCheckpointPhase = "Completed"
	// TCPhaseFailed is a terminal phase indicating the workflow failed.
	TCPhaseFailed TrainingCheckpointPhase = "Failed"
)

// RankPhase is the per-rank phase within a TrainingCheckpoint workflow.
type RankPhase string

const (
	// RankPhasePending means no step has completed for this rank yet.
	RankPhasePending RankPhase = "Pending"
	// RankPhaseParked means the rank saved its state, freed its GPU and its
	// launcher is waiting at the lock file.
	RankPhaseParked RankPhase = "Parked"
	// RankPhaseContainerCheckpointed means the CRIU archive was produced.
	RankPhaseContainerCheckpointed RankPhase = "ContainerCheckpointed"
	// RankPhaseScaledDown means the rank's StatefulSet was scaled to zero and
	// its pod is gone, so the GPU is actually free.
	RankPhaseScaledDown RankPhase = "ScaledDown"
	// RankPhaseFailed means a step failed for this rank.
	RankPhaseFailed RankPhase = "Failed"
)

// TrainingCheckpointSpec defines the desired state of TrainingCheckpoint.
// +kubebuilder:validation:XValidation:rule="(has(self.ranks) && size(self.ranks) > 0) != (has(self.allRanks) && self.allRanks)",message="set exactly one of spec.ranks (the ranks to free) or spec.allRanks: true (every rank of the world). Neither is not a default: a round that does not say what it targets is the one mistake that cannot be undone"
type TrainingCheckpointSpec struct {
	// Selector selects every pod of the distributed training job, survivors
	// included. The controller reads each pod's rank from RankLabel, so the
	// selector must match the whole world and not only the target ranks.
	// +required
	Selector *metav1.LabelSelector `json:"selector"`

	// Ranks are the ranks to checkpoint and free. The listed ranks save their
	// state, release their GPU and exit; every other rank keeps its VRAM and
	// parks until a restore resumes the world.
	//
	// All listed ranks are handled in ONE coordinated round: a single
	// control-API call carries the whole list, the CRIU dumps run concurrently
	// and each rank's own StatefulSet is scaled down independently.
	//
	// Mutually exclusive with AllRanks, and exactly one of the two is required.
	// +kubebuilder:validation:MinItems=1
	// +optional
	Ranks []int32 `json:"ranks,omitempty"`

	// AllRanks targets every rank the selector finds, which is a full checkpoint:
	// no rank survives, nothing is left holding state in VRAM, and the world is
	// reconstructed entirely from disk.
	//
	// This is not shorthand for typing the numbers out. A literal list means
	// "these ranks", so a world that grows past it turns the next round into a
	// partial migration without saying so; AllRanks means "the world as it is
	// when the round starts". The set is expanded from the pods present at that
	// moment and then frozen for the rest of the round, since a pod that
	// disappears afterwards must not shrink a set that ranks have already acted
	// on.
	//
	// Mutually exclusive with Ranks, and exactly one of the two is required --
	// leaving both unset is rejected rather than treated as "all", because
	// silence must never resolve to the most destructive reading.
	// +optional
	AllRanks *bool `json:"allRanks,omitempty"`

	// RankLabel is the pod label carrying the rank number.
	// +kubebuilder:default="fluidcr-rank"
	// +optional
	RankLabel string `json:"rankLabel,omitempty"`

	// Container overrides which container is checkpointed via the kubelet CRIU
	// API. When empty, the controller resolves it from the
	// "fluidcr.dcnlab.com/container" annotation, or the pod's sole container.
	// +optional
	Container string `json:"container,omitempty"`

	// CtrlPort overrides the in-pod FluidCR control-API port. When zero, the
	// controller reads the target container's FLUIDCR_CTRL_PORT environment
	// variable, falling back to 8298.
	// +kubebuilder:validation:Minimum=0
	// +kubebuilder:validation:Maximum=65535
	// +optional
	CtrlPort int32 `json:"ctrlPort,omitempty"`

	// CoordinatorRank picks the pod that receives the coordinated checkpoint
	// call. Any pod works, since the target manifest lives on the shared PVC.
	// When unset the controller prefers the lowest-numbered survivor, falling
	// back to the lowest-numbered target when every rank is a target.
	// +optional
	CoordinatorRank *int32 `json:"coordinatorRank,omitempty"`

	// ScaleDown controls whether each target rank's StatefulSet is scaled to
	// zero once its CRIU archive exists. Scaling down is what actually frees
	// the GPU and lets a restore reschedule the rank elsewhere.
	// +kubebuilder:default=true
	// +optional
	ScaleDown *bool `json:"scaleDown,omitempty"`

	// ResumeOnFailure controls whether the controller releases the checkpoint
	// locks (calls /resume) by itself when the round fails after the application
	// checkpoint was declared, and when the resource is deleted mid-round.
	//
	// Defaults to false: a failure is reported and the world is left exactly as
	// it was found. Resuming is global -- one call clears every lock on the
	// shared PVC -- so doing it automatically can turn a recoverable failure
	// into a dead job. If the round already scaled a rank down, the survivors
	// would rebuild their process group waiting for a rank that is not coming
	// back and burn the NCCL timeout; and if the leftover locks belong to
	// another round, clearing them sabotages that one instead.
	//
	// A paused world costs nothing but time: the survivors still hold model and
	// optimizer state in VRAM and the archives still exist, so the situation
	// stays fixable. Release it with `fluidcr-ctrl resume --all` once the cause
	// is understood, or set this to true to have the controller do it.
	// +kubebuilder:default=false
	// +optional
	ResumeOnFailure *bool `json:"resumeOnFailure,omitempty"`

	// PreflightPolicy governs the check that runs before the round is declared:
	// the shared PVC must carry no lock, pause-lock or migration manifest left
	// over from an earlier round. Leftovers are dangerous rather than untidy --
	// a pre-existing lock is indistinguishable from this round's park, so the
	// controller could dump a container that is still training. Clear them with
	// "fluidcr-ctrl resume --all" from any pod.
	// +kubebuilder:validation:Enum=Enforce;Warn;Skip
	// +kubebuilder:default=Enforce
	// +optional
	PreflightPolicy GuardPolicy `json:"preflightPolicy,omitempty"`

	// ParkLockSlackSeconds is the tolerance applied when deciding whether a
	// rank's lock belongs to this round: the lock must be no older than the time
	// since the checkpoint was declared, plus this slack. It absorbs filesystem
	// mtime granularity, poll jitter and clock skew between the pods and the
	// storage server holding the shared PVC.
	// +kubebuilder:validation:Minimum=0
	// +kubebuilder:default=60
	// +optional
	ParkLockSlackSeconds int32 `json:"parkLockSlackSeconds,omitempty"`

	// AppCheckpointTimeoutSeconds bounds the coordinated /checkpoint call.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=300
	// +optional
	AppCheckpointTimeoutSeconds int32 `json:"appCheckpointTimeoutSeconds,omitempty"`

	// ParkTimeoutSeconds bounds how long the controller waits for the target
	// ranks to save their state and release their GPUs.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=900
	// +optional
	ParkTimeoutSeconds int32 `json:"parkTimeoutSeconds,omitempty"`

	// KubeletTimeoutSeconds bounds each kubelet CRIU checkpoint call.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=600
	// +optional
	KubeletTimeoutSeconds int32 `json:"kubeletTimeoutSeconds,omitempty"`

	// ScaleDownTimeoutSeconds bounds how long the controller waits for the
	// target pods to disappear after scaling down.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=300
	// +optional
	ScaleDownTimeoutSeconds int32 `json:"scaleDownTimeoutSeconds,omitempty"`

	// StatusTimeoutSeconds bounds each in-pod /status call, which the controller
	// makes while polling for park and during preflight.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=30
	// +optional
	StatusTimeoutSeconds int32 `json:"statusTimeoutSeconds,omitempty"`
}

// RankCheckpointStatus tracks one target rank. Together these fields are the
// complete input a restore needs: which StatefulSet to patch, which node holds
// the archive, which container annotation to set, and which archive to restore.
type RankCheckpointStatus struct {
	// Rank is the target rank number.
	// +required
	Rank int32 `json:"rank"`

	// PodName is the pod that was checkpointed.
	// +optional
	PodName string `json:"podName,omitempty"`

	// NodeName is the node that ran the pod, and therefore the only node
	// holding the CRIU archive.
	// +optional
	NodeName string `json:"nodeName,omitempty"`

	// PodIP is the pod IP used for the in-pod control-API calls.
	// +optional
	PodIP string `json:"podIP,omitempty"`

	// StatefulSetName is the per-rank StatefulSet owning the pod.
	// +optional
	StatefulSetName string `json:"statefulSetName,omitempty"`

	// ContainerName is the checkpointed container, which is also the suffix of
	// the checkpoint-restore.crio.io/<container> annotation a restore sets.
	// +optional
	ContainerName string `json:"containerName,omitempty"`

	// ArchivePath is the absolute path of the CRIU archive on NodeName.
	// +optional
	ArchivePath string `json:"archivePath,omitempty"`

	// CheckpointTime is when the CRIU archive was created.
	// +optional
	CheckpointTime *metav1.Time `json:"checkpointTime,omitempty"`

	// GlobalStep is the training step this rank's saved checkpoint holds, read
	// from the metadata sidecar next to its .pt once the rank parked. Every rank
	// of a data-parallel job must report the same value; a restore compares them
	// before resuming, because DDP itself never notices a diverged world.
	// +optional
	GlobalStep *int64 `json:"globalStep,omitempty"`

	// Phase is the per-rank phase.
	// +optional
	Phase RankPhase `json:"phase,omitempty"`

	// Stage mirrors the one-word checkpoint stage the rank's pod reports through
	// its control API ("Training", "Saving", "ReleasingGPU", "Parked", ...), or
	// one the controller sets itself while the pod cannot answer
	// ("ContainerCheckpointing"). "Unknown" means the last status call failed.
	// +optional
	Stage string `json:"stage,omitempty"`

	// StageDetail is the one sentence of evidence behind Stage.
	// +optional
	StageDetail string `json:"stageDetail,omitempty"`

	// Message provides per-rank detail, including the error on failure.
	// +optional
	Message string `json:"message,omitempty"`
}

// SurvivorStatus identifies one rank that was NOT checkpointed and therefore
// holds the world's live training state in its VRAM while the round is paused.
//
// Recorded by identity, not just by name: if that pod is replaced, its VRAM went
// with it. Whatever comes back starts from whatever is on disk, which for a
// survivor is nothing -- so the world would resume at two different training
// steps. PodUID is what makes "the same pod" checkable.
type SurvivorStatus struct {
	// Rank is the surviving rank number.
	// +required
	Rank int32 `json:"rank"`

	// PodName is the pod holding that rank's state in VRAM.
	// +optional
	PodName string `json:"podName,omitempty"`

	// PodUID identifies that exact pod instance.
	// +optional
	PodUID string `json:"podUID,omitempty"`
}

// TrainingCheckpointStatus defines the observed state of TrainingCheckpoint.
type TrainingCheckpointStatus struct {
	// Phase is the overall phase of the workflow.
	// +optional
	Phase TrainingCheckpointPhase `json:"phase,omitempty"`

	// Message provides human-readable detail about the current state.
	// +optional
	Message string `json:"message,omitempty"`

	// ObservedGeneration is the spec generation last reconciled.
	// +optional
	ObservedGeneration int64 `json:"observedGeneration,omitempty"`

	// CoordinatorPod is the pod that received the coordinated checkpoint call.
	// +optional
	CoordinatorPod string `json:"coordinatorPod,omitempty"`

	// AppCheckpointRequestedTime is when the coordinated checkpoint call was
	// issued. It is persisted before the call so a controller restart can never
	// declare the same round twice: a second call would advance the shared
	// migration generation again and leave survivors on stale rendezvous keys.
	// +optional
	AppCheckpointRequestedTime *metav1.Time `json:"appCheckpointRequestedTime,omitempty"`

	// AppCheckpointResult summarizes the coordinated /checkpoint response.
	// +optional
	AppCheckpointResult string `json:"appCheckpointResult,omitempty"`

	// MigrationGeneration is the shared FluidCR migration generation observed
	// for this round.
	// +optional
	MigrationGeneration int64 `json:"migrationGeneration,omitempty"`

	// ScaleDownStartedTime is when the first StatefulSet was scaled to zero.
	// +optional
	ScaleDownStartedTime *metav1.Time `json:"scaleDownStartedTime,omitempty"`

	// StartTime is when the workflow started.
	// +optional
	StartTime *metav1.Time `json:"startTime,omitempty"`

	// CompletionTime is when the workflow reached a terminal phase.
	// +optional
	CompletionTime *metav1.Time `json:"completionTime,omitempty"`

	// PreflightResult records what the preflight check found, including the
	// leftover state it tolerated under a Warn policy.
	// +optional
	PreflightResult string `json:"preflightResult,omitempty"`

	// Ranks tracks the per-rank progress of the workflow.
	// +optional
	Ranks []RankCheckpointStatus `json:"ranks,omitempty"`

	// Survivors are the ranks that kept their GPU and their state in VRAM. A
	// restore verifies they are still the same pods before resuming the world.
	// +optional
	Survivors []SurvivorStatus `json:"survivors,omitempty"`

	// Conditions represent the latest available observations of the
	// TrainingCheckpoint's current state.
	// +listType=map
	// +listMapKey=type
	// +optional
	Conditions []metav1.Condition `json:"conditions,omitempty"`
}

// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
// +kubebuilder:printcolumn:name="Phase",type=string,JSONPath=`.status.phase`
// +kubebuilder:printcolumn:name="Ranks",type=string,JSONPath=`.spec.ranks`
// +kubebuilder:printcolumn:name="Message",type=string,JSONPath=`.status.message`,priority=1
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`

// TrainingCheckpoint is the Schema for the trainingcheckpoints API. It
// checkpoints a subset of the ranks of a distributed training job and frees
// their GPUs, leaving the remaining ranks paused with their state resident in
// VRAM until a restore resumes the world.
type TrainingCheckpoint struct {
	metav1.TypeMeta `json:",inline"`

	// metadata is a standard object metadata
	// +optional
	metav1.ObjectMeta `json:"metadata,omitzero"`

	// spec defines the desired state of TrainingCheckpoint
	// +required
	Spec TrainingCheckpointSpec `json:"spec"`

	// status defines the observed state of TrainingCheckpoint
	// +optional
	Status TrainingCheckpointStatus `json:"status,omitzero"`
}

// +kubebuilder:object:root=true

// TrainingCheckpointList contains a list of TrainingCheckpoint.
type TrainingCheckpointList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitzero"`
	Items           []TrainingCheckpoint `json:"items"`
}

func init() {
	SchemeBuilder.Register(&TrainingCheckpoint{}, &TrainingCheckpointList{})
}
