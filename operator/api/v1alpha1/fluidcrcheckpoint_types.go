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
	// FCPhaseAppCheckpointing means the controller has run
	// "fluidcr-ctrl checkpoint --rank all" in the target container.
	FCPhaseAppCheckpointing FluidCRCheckpointPhase = "AppCheckpointing"
	// FCPhaseWaitingForPark means the trigger was delivered and the controller is
	// polling the pod until it has saved its state and released its GPU. The
	// trigger returns as soon as the signal is sent, so this wait -- not the
	// trigger -- is what makes the CRIU dump safe.
	FCPhaseWaitingForPark FluidCRCheckpointPhase = "WaitingForPark"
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
	// CheckpointPodPhaseAppCheckpointRequested means the checkpoint trigger was
	// delivered to the pod. It is recorded BEFORE the exec so a controller that
	// dies mid-call cannot deliver it twice: the trigger advances the shared
	// migration generation and rewrites the target manifest, so a second delivery
	// would leave the job's other ranks rendezvousing on stale keys.
	CheckpointPodPhaseAppCheckpointRequested CheckpointPodPhase = "AppCheckpointRequested"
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
	// WorkloadRef references the workload to checkpoint and then remove. A Pod
	// reference targets that pod; every other kind is resolved through the
	// workload's own pod selector.
	//
	// The reference must resolve to exactly ONE Running pod -- a Pod, or a
	// StatefulSet/Deployment/Job scaled to a single replica. A workload with more
	// Running pods is rejected rather than partly checkpointed: this resource
	// dumps one container, so a second pod would be left parked with no archive
	// of its own and the job could not be restored as a whole. Use
	// TrainingCheckpoint for a multi-rank job.
	// +required
	WorkloadRef WorkloadReference `json:"workloadRef"`

	// Container overrides which container is checkpointed via the kubelet CRIU
	// API. When empty, the controller resolves it from the
	// "fluidcr.dcnlab.com/container" annotation, or the pod's sole container.
	// +optional
	Container string `json:"container,omitempty"`

	// AppCheckpointTimeoutSeconds bounds the "fluidcr-ctrl checkpoint --rank all"
	// exec. The command signals and returns, so this bounds the call itself, not
	// the checkpoint -- see ParkTimeoutSeconds for that.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=300
	// +optional
	AppCheckpointTimeoutSeconds int32 `json:"appCheckpointTimeoutSeconds,omitempty"`

	// ParkTimeoutSeconds bounds how long the controller waits for the pod to
	// finish its application checkpoint: state written, GPU released, launcher
	// parked at its lock. The wait covers a full save of model and optimizer
	// state to the shared volume, so it is generous by default.
	//
	// Expiring leaves the pod alive and paused with nothing deleted. Release it
	// with "fluidcr-ctrl resume --all", which also clears the target manifest.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:default=900
	// +optional
	ParkTimeoutSeconds int32 `json:"parkTimeoutSeconds,omitempty"`

	// ParkLockSlackSeconds is the tolerance applied when deciding whether the
	// pod's checkpoint lock belongs to THIS round. A lock older than the round
	// plus this slack predates it and is ignored, because treating an abandoned
	// lock as a park would dump a container that never stopped training.
	//
	// The slack absorbs shared-volume mtime granularity and node clock skew, not
	// a slow checkpoint -- that is what ParkTimeoutSeconds is for. An explicit 0
	// means no tolerance at all.
	// +kubebuilder:validation:Minimum=0
	// +kubebuilder:default=60
	// +optional
	ParkLockSlackSeconds int32 `json:"parkLockSlackSeconds,omitempty"`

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

	// Stage mirrors the one-word checkpoint stage the pod reports through its
	// control API ("Training", "Saving", "ReleasingGPU", "Parked", ...), or one
	// the controller sets itself while the pod cannot answer
	// ("ContainerCheckpointing"). "Unknown" means the last status call failed.
	// +optional
	Stage string `json:"stage,omitempty"`

	// StageDetail is the one sentence of evidence behind Stage.
	// +optional
	StageDetail string `json:"stageDetail,omitempty"`

	// AppCheckpointResult summarizes what "fluidcr-ctrl checkpoint --rank all"
	// printed, which is one line per signalled worker PID.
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

	// AppCheckpointRequestedTime is when the checkpoint trigger was delivered. It
	// bounds the wait for the pod to park and dates the round, so a checkpoint
	// lock left over from an earlier one is not mistaken for this round's park.
	// It survives a controller restart, so a resumed round keeps its clock.
	// +optional
	AppCheckpointRequestedTime *metav1.Time `json:"appCheckpointRequestedTime,omitempty"`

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

// FluidCRCheckpoint is the Schema for the fluidcrcheckpoints API. Given one pod,
// it runs "fluidcr-ctrl checkpoint --rank all" inside it, waits for the pod to
// save its state and release its GPU, dumps the container with CRIU, and then
// removes the pod so the devices it held -- GPUs above all -- are free for
// something else to claim.
//
// The trigger is delivered ONCE, by exec into the one target container. That is
// not a shortcut: the in-pod CLI advances the shared migration generation and
// writes the target manifest to the shared volume before signalling, and
// all_reduce propagates "pending" to every rank of the job. Triggering per pod
// would rewrite that manifest once per pod and bump the generation repeatedly,
// leaving survivors rebuilding on the outgoing generation's rendezvous keys.
//
// The corollary is a limit worth knowing: a multi-rank job spread across several
// single-replica workloads has every rank park, while this resource only dumps
// and removes its own pod. The other ranks stay paused with no archive. Use
// TrainingCheckpoint, which owns the whole world, for that topology.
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
