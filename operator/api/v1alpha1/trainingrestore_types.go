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

// RankPlacement says where one rank comes back: which workload resource holds it
// and what that resource asks the scheduler for. Without an entry a rank goes back
// into the StatefulSet that checkpointed it, unchanged.
//
// A CRIU restore rebuilds the PROCESS from the archive, so the resource's command,
// args and environment are never read -- the restored process carries its own,
// including RANK and FLUIDCR_CHECKPOINT_PATH. What the resource decides is the
// sandbox that process lands in: labels, volumes, /dev/shm, resource claims,
// limits, runtime class.
//
// THE ARCHIVE DECIDES THE NODE, UNLESS YOU SAY WHERE IT IS. The checkpoint is the
// archive, and a dump writes it to one node's disk, so by default the restored pod
// has to be scheduled onto the node that produced it: a NodeSelector that node
// cannot satisfy is rejected rather than applied, because the alternative is a pod
// that stays Pending until the readiness timeout with nothing saying why.
//
// ArchivePath is the escape hatch, and the only one: naming a path is how a caller
// states that the archive is readable somewhere the dump did not put it -- shared
// storage staged under the same path on every node, for instance. Moving a rank to
// another host therefore takes BOTH a NodeSelector naming that host and an
// ArchivePath valid there, and moving it without a path is refused rather than
// attempted.
type RankPlacement struct {
	// Rank this placement applies to.
	// +required
	Rank int32 `json:"rank"`

	// StatefulSetName redirects this rank into another StatefulSet, which must
	// already exist in this namespace -- the controller patches and scales
	// workloads, it never creates them. Empty keeps the one the checkpoint
	// recorded.
	//
	// Two requirements on whichever resource ends up holding the rank are checked
	// before anything is scaled, because both fail silently otherwise: the pod
	// template must declare a container with the checkpointed name (the restore
	// annotation is keyed by it, and a runtime that finds no such container starts
	// the pod FRESH -- the rank rewinds to step 0 with no error anywhere), and its
	// labels must match the checkpoint's selector and carry this rank's rank label
	// (otherwise the restored pod is invisible to the controller and the round
	// dies at the readiness timeout instead).
	// +optional
	StatefulSetName string `json:"statefulSetName,omitempty"`

	// NodeSelector is merged into the pod template's nodeSelector, which is how a
	// rank is aimed at particular hardware: kubernetes.io/hostname names a
	// machine, a GPU label such as nvidia.com/gpu.product names a kind of
	// accelerator.
	//
	// Every key is checked against the labels of the node holding this rank's
	// archive, and a selector that node cannot satisfy is refused -- naming
	// another host, or a GPU that host does not have, does not move the rank,
	// it only makes the pod unschedulable. Stating the archive's own node
	// explicitly is always valid, and is the normal way to write down where a
	// rank is going.
	//
	// Keys given here belong to the caller and survive the restore: unlike the pin
	// the controller adds by itself, Cleanup does not remove them.
	// +optional
	NodeSelector map[string]string `json:"nodeSelector,omitempty"`

	// ResourceClaimTemplateName repoints the pod's single resource claim at
	// another template, which is how the rank is given a different GPU
	// allocation.
	//
	// This is the one field nothing can validate in advance. A CRIU-restored
	// process resumes a CUDA context that was dumped against a specific device, so
	// a template selecting different hardware makes the restore FAIL rather than
	// move the rank; a template selecting an equivalent device generally works.
	// The controller applies it and records a warning on the rank, rather than
	// pretending to know which of the two it is.
	// +optional
	ResourceClaimTemplateName string `json:"resourceClaimTemplateName,omitempty"`

	// ArchivePath overrides the archive this rank is restored from. Empty -- the
	// normal case -- takes the path the dump recorded in the checkpoint's
	// status.ranks[].archivePath, which is the only place that path is authored, so
	// restating it here buys nothing and can only be wrong.
	//
	// It becomes NEW information in exactly one situation: the archive is readable
	// somewhere the dump did not put it, and this rank is being sent there. Setting
	// it is therefore also the assertion that unlocks a NodeSelector naming another
	// host -- without a path, such a selector is refused, because nothing stages an
	// archive across nodes on its own.
	//
	// Nothing can verify the file: the controller reads Kubernetes objects, not node
	// filesystems, so a path that is not there where the pod lands surfaces as a
	// container-create failure during the CRIU restore. A path taken from here is
	// always reported in status.ranks[].warning for that reason.
	// +kubebuilder:validation:Pattern=`^/`
	// +optional
	ArchivePath string `json:"archivePath,omitempty"`
}

// TrainingRestoreSpec defines the desired state of TrainingRestore.
type TrainingRestoreSpec struct {
	// CheckpointRef is the TrainingCheckpoint to restore. Its status carries the
	// per-rank archive path, node, StatefulSet and container, and its spec
	// carries the selector and rank label, so nothing has to be repeated here.
	// +required
	CheckpointRef CheckpointReference `json:"checkpointRef"`

	// Ranks restricts the restore to a subset of the checkpoint's ranks. When
	// empty every rank the checkpoint recorded is restored.
	// +optional
	Ranks []int32 `json:"ranks,omitempty"`

	// Placements say, per rank, which resource that rank comes back into and what
	// that resource asks for: the StatefulSet, its nodeSelector, the
	// ResourceClaimTemplate behind its GPU, and -- only when the archive is not
	// where the dump left it -- the archive path itself. A rank with no entry goes
	// back into the StatefulSet that checkpointed it, unchanged, restored from the
	// archive the checkpoint recorded.
	//
	// Keyed by rank, so one rank cannot be sent to two places. Two ranks may not
	// name the same StatefulSet either: it runs a single pod, so the second rank
	// would never be created.
	// +listType=map
	// +listMapKey=rank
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

	// StatefulSetName is the StatefulSet this rank is actually being restored
	// into, and therefore the one cleanup and the finalizer undo: the one the
	// checkpoint recorded, or the spec.placements entry that replaced it.
	// +optional
	StatefulSetName string `json:"statefulSetName,omitempty"`

	// PodName is the restored pod, once it exists.
	// +optional
	PodName string `json:"podName,omitempty"`

	// NodeName is the node the restored pod actually landed on.
	// +optional
	NodeName string `json:"nodeName,omitempty"`

	// ArchivePath is the CRIU archive this rank was restored from.
	// +optional
	ArchivePath string `json:"archivePath,omitempty"`

	// GlobalStep is the training step this rank comes back at, as recorded by the
	// checkpoint: the process image in the archive carries that step.
	// +optional
	GlobalStep *int64 `json:"globalStep,omitempty"`

	// AppliedAnnotation is the annotation key the controller added to the pod
	// template. Recorded so cleanup removes exactly what the restore added and
	// nothing a user put there.
	// +optional
	AppliedAnnotation string `json:"appliedAnnotation,omitempty"`

	// AppliedNodeSelectorKeys are the nodeSelector keys the controller added to
	// pin this rank at its archive, and therefore the only ones cleanup deletes.
	// A key the pod template already carried is never listed here; if its value
	// had to be replaced it goes to OverwrittenNodeSelector instead, which cleanup
	// puts back rather than removes.
	// +optional
	AppliedNodeSelectorKeys []string `json:"appliedNodeSelectorKeys,omitempty"`

	// OverwrittenNodeSelector holds the nodeSelector entries that were already
	// on the pod template with a different value when the controller pinned this
	// rank at its archive. Cleanup puts them back, so a CRIU restore borrows the
	// pin for the length of the restore instead of permanently renailing the
	// rank to whichever node happened to hold that round's archive.
	// +optional
	OverwrittenNodeSelector map[string]string `json:"overwrittenNodeSelector,omitempty"`

	// Warning records something about this rank the controller noticed while
	// preparing it, did not refuse, and cannot fix by itself -- most usefully a
	// placement the pod template's own node pin will stop from landing. Unlike
	// Message it is not cleared as the rank advances, because the consequence
	// only shows up later, as a readiness timeout with no stated cause.
	// +optional
	Warning string `json:"warning,omitempty"`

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
