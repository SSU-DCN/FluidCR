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

// FluidCRCheckpointPhase is the overall phase of a FluidCRCheckpoint workflow.
type FluidCRCheckpointPhase string

const (
	// FCPhasePending means the target pods are not checkpointable yet, usually
	// because they are not Running.
	FCPhasePending FluidCRCheckpointPhase = "Pending"
	// FCPhaseAppCheckpointing means the in-pod control API has been asked to take
	// an application-level checkpoint.
	FCPhaseAppCheckpointing FluidCRCheckpointPhase = "AppCheckpointing"
	// FCPhaseContainerCheckpointing means the controller is invoking the kubelet
	// CRIU checkpoint API for the target containers.
	FCPhaseContainerCheckpointing FluidCRCheckpointPhase = "ContainerCheckpointing"
	// FCPhaseTearingDown means the controller has halted whatever would recreate
	// the pods and is waiting for the pod objects to disappear.
	FCPhaseTearingDown FluidCRCheckpointPhase = "TearingDown"
	// FCPhaseCompleted is a terminal phase: every archive exists and every target
	// pod is gone, so the devices it held are allocatable again.
	FCPhaseCompleted FluidCRCheckpointPhase = "Completed"
	// FCPhaseFailed is a terminal phase indicating the workflow failed. No pod is
	// ever deleted on this path.
	FCPhaseFailed FluidCRCheckpointPhase = "Failed"
)

// CheckpointPodPhase is the per-pod phase within a FluidCRCheckpoint workflow.
type CheckpointPodPhase string

const (
	// CheckpointPodPhasePending means no step has completed for this pod yet.
	CheckpointPodPhasePending CheckpointPodPhase = "Pending"
	// CheckpointPodPhaseAppCheckpointed means the application checkpoint
	// succeeded: the pod's state is on the shared volume and its process is
	// parked at its lock with the GPU released.
	CheckpointPodPhaseAppCheckpointed CheckpointPodPhase = "AppCheckpointed"
	// CheckpointPodPhaseContainerCheckpointed means the CRIU archive was produced.
	CheckpointPodPhaseContainerCheckpointed CheckpointPodPhase = "ContainerCheckpointed"
	// CheckpointPodPhaseDeleted means the pod object is gone, which is the only
	// state in which its devices are actually free.
	CheckpointPodPhaseDeleted CheckpointPodPhase = "Deleted"
	// CheckpointPodPhaseFailed means a step failed for this pod.
	CheckpointPodPhaseFailed CheckpointPodPhase = "Failed"
)

// FluidCRCheckpointSpec defines the desired state of FluidCRCheckpoint.
type FluidCRCheckpointSpec struct {
	// WorkloadRef references the workload to checkpoint and then remove. The
	// controller resolves the workload's pod selector and fans out to every
	// Running pod it owns; a Pod reference targets that single pod directly.
	// +required
	WorkloadRef WorkloadReference `json:"workloadRef"`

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

	// AppCheckpointTimeoutSeconds bounds each in-pod /checkpoint call.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=300
	// +optional
	AppCheckpointTimeoutSeconds int32 `json:"appCheckpointTimeoutSeconds,omitempty"`

	// KubeletTimeoutSeconds bounds each kubelet CRIU checkpoint call.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=600
	// +optional
	KubeletTimeoutSeconds int32 `json:"kubeletTimeoutSeconds,omitempty"`

	// TeardownTimeoutSeconds bounds how long the controller waits for the target
	// pods to disappear after it has halted their owner and deleted them.
	//
	// Expiring means the archives are fine but the devices are still held, which
	// is usually a pod wedged in Terminating rather than a slow one -- a case for
	// looking at the node, not for a longer timeout.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=300
	// +optional
	TeardownTimeoutSeconds int32 `json:"teardownTimeoutSeconds,omitempty"`
}

// PodCheckpointStatus tracks one target pod. Together the fields are what a
// restore needs: which node holds the archive, which container annotation to
// set, and which archive to point it at.
type PodCheckpointStatus struct {
	// PodName is the target pod's name.
	// +required
	PodName string `json:"podName"`

	// NodeName is the node that ran the pod, and therefore the only node holding
	// the CRIU archive.
	// +optional
	NodeName string `json:"nodeName,omitempty"`

	// PodIP is the pod IP used for the in-pod control-API calls.
	// +optional
	PodIP string `json:"podIP,omitempty"`

	// ContainerName is the checkpointed container, which is also the suffix of
	// the checkpoint-restore.crio.io/<container> annotation a restore sets.
	// +optional
	ContainerName string `json:"containerName,omitempty"`

	// Phase is the per-pod phase.
	// +optional
	Phase CheckpointPodPhase `json:"phase,omitempty"`

	// AppCheckpointResult summarizes the in-pod /checkpoint response.
	// +optional
	AppCheckpointResult string `json:"appCheckpointResult,omitempty"`

	// CheckpointFiles lists the CRIU archives produced for this pod.
	// +optional
	CheckpointFiles []CheckpointFile `json:"checkpointFiles,omitempty"`

	// Message provides per-pod detail, including the error on failure.
	// +optional
	Message string `json:"message,omitempty"`
}

// FluidCRCheckpointStatus defines the observed state of FluidCRCheckpoint.
type FluidCRCheckpointStatus struct {
	// Phase is the overall phase of the workflow.
	// +optional
	Phase FluidCRCheckpointPhase `json:"phase,omitempty"`

	// Message provides human-readable detail about the current state.
	// +optional
	Message string `json:"message,omitempty"`

	// ObservedGeneration is the spec generation last reconciled.
	// +optional
	ObservedGeneration int64 `json:"observedGeneration,omitempty"`

	// StartTime is when the workflow started.
	// +optional
	StartTime *metav1.Time `json:"startTime,omitempty"`

	// TeardownStartedTime is when the controller began removing the pods. It
	// bounds the wait for them to disappear, and it survives a controller
	// restart so a resumed round does not restart the clock.
	// +optional
	TeardownStartedTime *metav1.Time `json:"teardownStartedTime,omitempty"`

	// CompletionTime is when the workflow reached a terminal phase.
	// +optional
	CompletionTime *metav1.Time `json:"completionTime,omitempty"`

	// Pods tracks the per-pod progress of the workflow. Once the teardown begins
	// this list, not the cluster, is the round's record of which pods it targeted:
	// by then the pods are being deleted on purpose, so looking them up again
	// would report an empty workload.
	// +optional
	Pods []PodCheckpointStatus `json:"pods,omitempty"`

	// Conditions represent the latest available observations of the
	// FluidCRCheckpoint's current state.
	// +listType=map
	// +listMapKey=type
	// +optional
	Conditions []metav1.Condition `json:"conditions,omitempty"`
}

// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
// +kubebuilder:printcolumn:name="Phase",type=string,JSONPath=`.status.phase`
// +kubebuilder:printcolumn:name="Workload",type=string,JSONPath=`.spec.workloadRef.name`
// +kubebuilder:printcolumn:name="Message",type=string,JSONPath=`.status.message`,priority=1
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`

// FluidCRCheckpoint is the Schema for the fluidcrcheckpoints API. It takes an
// application-level checkpoint of a workload, dumps its container with CRIU, and
// then removes the pod so the devices it held -- GPUs above all -- are free for
// something else to claim.
//
// It is the counterpart of FluidCRMigration, which exists to leave the workload
// running in place. There is deliberately no resume knob here: a resource that
// both freed a GPU and offered to put the workload back would have to answer
// "back onto what?", and the answer is a restore, not a field.
//
// Nothing is deleted unless every archive was produced. A failure leaves the
// pods alive and parked at their locks, holding their state in VRAM, because
// that state is recoverable and killing a pod whose dump failed converts a bad
// archive into lost work. Such a workload stays PAUSED until someone runs
// `fluidcr-ctrl resume --all`.
type FluidCRCheckpoint struct {
	metav1.TypeMeta `json:",inline"`

	// metadata is a standard object metadata
	// +optional
	metav1.ObjectMeta `json:"metadata,omitzero"`

	// spec defines the desired state of FluidCRCheckpoint
	// +required
	Spec FluidCRCheckpointSpec `json:"spec"`

	// status defines the observed state of FluidCRCheckpoint
	// +optional
	Status FluidCRCheckpointStatus `json:"status,omitzero"`
}

// +kubebuilder:object:root=true

// FluidCRCheckpointList contains a list of FluidCRCheckpoint.
type FluidCRCheckpointList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitzero"`
	Items           []FluidCRCheckpoint `json:"items"`
}

func init() {
	SchemeBuilder.Register(&FluidCRCheckpoint{}, &FluidCRCheckpointList{})
}
