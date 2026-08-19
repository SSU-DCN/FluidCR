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
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// FluidCRRestorePhase is the overall phase of a FluidCRRestore workflow.
type FluidCRRestorePhase string

const (
	// FRPhasePending means the restore is not startable yet, most often because
	// the node holding the archive is not registered.
	FRPhasePending FluidCRRestorePhase = "Pending"
	// FRPhaseCreating means the controller is creating the restore pod.
	FRPhaseCreating FluidCRRestorePhase = "Creating"
	// FRPhaseWaitingForReady means the pod exists and the controller is waiting
	// for the runtime to finish the CRIU restore and the pod to report Ready.
	FRPhaseWaitingForReady FluidCRRestorePhase = "WaitingForReady"
	// FRPhaseResuming means the controller is releasing the checkpoint lock so
	// the restored process leaves the park it was dumped at.
	FRPhaseResuming FluidCRRestorePhase = "Resuming"
	// FRPhaseCompleted is a terminal phase: the pod is Ready and, unless resume
	// was disabled, running again.
	FRPhaseCompleted FluidCRRestorePhase = "Completed"
	// FRPhaseFailed is a terminal phase indicating the workflow failed.
	FRPhaseFailed FluidCRRestorePhase = "Failed"
)

// ArchiveSource locates one CRIU archive.
//
// A CRIU archive is a file on a node's local disk, not an object in the cluster,
// so naming it takes both halves: the path, and the machine that path is valid
// on. FluidCRCheckpoint reports both in its status -- status.pods[].nodeName and
// status.pods[].checkpointFiles[].filePath -- and its terminal message repeats
// the paths for exactly this reason.
type ArchiveSource struct {
	// Path is the absolute path of the CRIU archive on Node, as written by the
	// kubelet checkpoint API. CRI-O produces a .tar; anything else is passed
	// through but recorded as a warning, because a runtime handed an archive it
	// cannot open reports it as a container-create error rather than as a bad
	// path.
	// +kubebuilder:validation:MinLength=1
	// +kubebuilder:validation:Pattern=`^/`
	// +required
	Path string `json:"path"`

	// Node is the node whose disk holds Path, and therefore the only node this
	// restore can run on. The controller pins the pod there with
	// kubernetes.io/hostname; it does not schedule the pod anywhere else, because
	// the archive would not be there to read.
	// +kubebuilder:validation:MinLength=1
	// +required
	Node string `json:"node"`

	// Container is the container the archive was dumped from, which is also the
	// suffix of the checkpoint-restore.crio.io/<container> annotation the
	// controller sets on the restore pod.
	//
	// When empty it is resolved from the template: the
	// "fluidcr.dcnlab.com/container" annotation, or the template's sole
	// container. Getting this wrong is not loud -- a runtime that finds no
	// container by that name starts the pod FRESH from the image command, so the
	// work rewinds with no error anywhere -- which is why the controller refuses
	// a name the template does not declare rather than passing it on.
	// +optional
	Container string `json:"container,omitempty"`
}

// RestorePodTemplate is the pod to create, restricted to exactly the metadata a
// caller can usefully set: labels and annotations.
//
// This does not embed corev1.PodTemplateSpec, for two reasons. First,
// controller-gen cannot expand a metav1.ObjectMeta that is nested below the
// CRD's root into a real schema -- it always emits an empty object, so under
// structural-schema pruning every field inside it, including labels and
// annotations, would be rejected as unknown by strict decoding. Second, some
// of ObjectMeta's fields must never come from the caller: an ownerReference or
// finalizer set here would contradict the reason this resource does not own
// the pod it creates in the first place.
type RestorePodTemplate struct {
	// Metadata carries the labels and annotations to set on the created pod.
	// +optional
	Metadata RestorePodTemplateMeta `json:"metadata,omitzero"`

	// Spec is the pod to create.
	// +required
	Spec corev1.PodSpec `json:"spec"`
}

// RestorePodTemplateMeta is the subset of metav1.ObjectMeta a restore template
// may set. See RestorePodTemplate for why it is not the real ObjectMeta.
type RestorePodTemplateMeta struct {
	// +optional
	Labels map[string]string `json:"labels,omitempty"`
	// +optional
	Annotations map[string]string `json:"annotations,omitempty"`
}

// FluidCRRestoreSpec defines the desired state of FluidCRRestore.
type FluidCRRestoreSpec struct {
	// Archive is the CRIU archive to restore from: its path, the node holding
	// it, and the container it came from.
	// +required
	Archive ArchiveSource `json:"archive"`

	// PodName is the name of the pod to create. Defaults to this resource's own
	// name.
	//
	// Reusing the checkpointed pod's name is allowed and often what is wanted,
	// since FluidCRCheckpoint deleted that pod before this resource ever runs.
	// +optional
	PodName string `json:"podName,omitempty"`

	// Template is the pod to create, written almost exactly as the pod would be
	// written by hand: containers, volumes, resourceClaims, runtimeClassName, and
	// whatever else the sandbox needs.
	//
	// A CRIU restore rebuilds the PROCESS from the archive, so the template's
	// command, args and environment are never executed -- the restored process
	// carries its own. What the template decides is the sandbox that process
	// lands in, which is the point of restoring somewhere other than where the
	// checkpoint was taken: a different resourceClaim, a different PVC, different
	// limits.
	//
	// Two fields are the controller's, not the caller's. The
	// checkpoint-restore.crio.io/<container> annotation is set from Archive, and
	// nodeSelector["kubernetes.io/hostname"] is set to Archive.Node. A template
	// that pins itself somewhere the archive is not is refused rather than
	// applied, because the alternative is a pod that sits Pending until the
	// readiness timeout with nothing saying why.
	//
	// A restored container must not be restarted: a restart re-runs the image's
	// command and starts the work over from scratch, silently. An empty
	// restartPolicy is therefore set to Never.
	// +required
	Template RestorePodTemplate `json:"template"`

	// Resume controls whether the controller releases the checkpoint lock once
	// the pod is Ready. The restored process comes back parked at the lock it was
	// dumped at, so leaving this false is how a restore is inspected before it is
	// allowed to continue.
	// +kubebuilder:default=true
	// +optional
	Resume *bool `json:"resume,omitempty"`

	// CtrlPort overrides the in-pod FluidCR control-API port. When zero, the
	// controller reads FLUIDCR_CTRL_PORT from the target container in the
	// template, falling back to 8298.
	// +kubebuilder:validation:Minimum=0
	// +kubebuilder:validation:Maximum=65535
	// +optional
	CtrlPort int32 `json:"ctrlPort,omitempty"`

	// ReadyTimeoutSeconds bounds the wait for the restored pod to become Ready,
	// which covers scheduling, the image pull and the CRIU restore itself.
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

// FluidCRRestoreStatus defines the observed state of FluidCRRestore.
type FluidCRRestoreStatus struct {
	// Phase is the overall phase of the workflow.
	// +optional
	Phase FluidCRRestorePhase `json:"phase,omitempty"`

	// Message provides human-readable detail about the current state.
	// +optional
	Message string `json:"message,omitempty"`

	// ObservedGeneration is the spec generation last reconciled.
	// +optional
	ObservedGeneration int64 `json:"observedGeneration,omitempty"`

	// PodName is the pod the controller created or adopted.
	// +optional
	PodName string `json:"podName,omitempty"`

	// NodeName is the node the restored pod actually landed on.
	// +optional
	NodeName string `json:"nodeName,omitempty"`

	// PodIP is the address the resume call was made to.
	// +optional
	PodIP string `json:"podIP,omitempty"`

	// ContainerName is the container the archive was restored into.
	// +optional
	ContainerName string `json:"containerName,omitempty"`

	// ArchivePath is the archive this round restored from.
	// +optional
	ArchivePath string `json:"archivePath,omitempty"`

	// AppliedAnnotation is the restore annotation the controller put on the pod.
	// Recorded because it is the one thing that decides whether the pod came back
	// from the archive or started fresh, and a pod that started fresh looks
	// entirely healthy.
	// +optional
	AppliedAnnotation string `json:"appliedAnnotation,omitempty"`

	// Warning records something the controller noticed, did not refuse, and
	// cannot fix by itself. Unlike Message it is not cleared as the round
	// advances, because the consequence usually surfaces later.
	// +optional
	Warning string `json:"warning,omitempty"`

	// ResumeResult summarizes the resume response.
	// +optional
	ResumeResult string `json:"resumeResult,omitempty"`

	// StartTime is when the workflow started.
	// +optional
	StartTime *metav1.Time `json:"startTime,omitempty"`

	// PodCreatedTime is when the pod was created, and is what the readiness
	// timeout is measured from. It survives a controller restart, so a resumed
	// round does not restart the clock.
	// +optional
	PodCreatedTime *metav1.Time `json:"podCreatedTime,omitempty"`

	// CompletionTime is when the workflow reached a terminal phase.
	// +optional
	CompletionTime *metav1.Time `json:"completionTime,omitempty"`

	// Conditions represent the latest available observations of the
	// FluidCRRestore's current state.
	// +listType=map
	// +listMapKey=type
	// +optional
	Conditions []metav1.Condition `json:"conditions,omitempty"`
}

// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
// +kubebuilder:printcolumn:name="Phase",type=string,JSONPath=`.status.phase`
// +kubebuilder:printcolumn:name="Pod",type=string,JSONPath=`.status.podName`
// +kubebuilder:printcolumn:name="Node",type=string,JSONPath=`.spec.archive.node`
// +kubebuilder:printcolumn:name="Message",type=string,JSONPath=`.status.message`,priority=1
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`

// FluidCRRestore is the Schema for the fluidcrrestores API. It brings a workload
// back from a CRIU archive: it creates the pod described by spec.template,
// annotated so the container runtime restores the container from
// spec.archive.path instead of starting it fresh, and releases the checkpoint
// lock once the pod is Ready.
//
// It is the counterpart of FluidCRCheckpoint, which dumps a workload and then
// deletes the pod to free the devices it held. Because that pod is gone, a
// restore has to CREATE one rather than scale something back up, and the pod it
// creates is the caller's to describe -- which is the whole point: the archive
// says what the process is, spec.template says what it comes back into.
//
// The pod is deliberately not owned by this resource. This is a record of an
// action, not a manager of a workload, and deleting the record must not delete a
// job that is running again. The pod is labelled fluidcr.dcnlab.com/restore
// instead, which is enough to recognize it on a later reconcile.
type FluidCRRestore struct {
	metav1.TypeMeta `json:",inline"`

	// metadata is a standard object metadata
	// +optional
	metav1.ObjectMeta `json:"metadata,omitzero"`

	// spec defines the desired state of FluidCRRestore
	// +required
	Spec FluidCRRestoreSpec `json:"spec"`

	// status defines the observed state of FluidCRRestore
	// +optional
	Status FluidCRRestoreStatus `json:"status,omitzero"`
}

// +kubebuilder:object:root=true

// FluidCRRestoreList contains a list of FluidCRRestore.
type FluidCRRestoreList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitzero"`
	Items           []FluidCRRestore `json:"items"`
}

func init() {
	SchemeBuilder.Register(&FluidCRRestore{}, &FluidCRRestoreList{})
}
