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
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	fluidcrv1alpha1 "github.com/lehuannhatrang/fluidcr/operator/api/v1alpha1"
)

var fluidcrRestoreKey = types.NamespacedName{Namespace: "default", Name: "fr"}

// archiveNode is the node that produced the archive in these fixtures, and
// therefore the only node the restore can run on.
const archiveNode = "gpu-1"

const testArchivePath = "/var/lib/kubelet/checkpoints/checkpoint-fluidcr-train-pip_default-trainer-2026-08-20T00:04:46+09:00.tar"

func newArchiveNode() *corev1.Node {
	return &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: archiveNode,
			Labels: map[string]string{
				HostnameLabelKey:        archiveNode,
				"nvidia.com/gpu.family": "volta",
			},
		},
	}
}

// newFluidCRRestore is the shape of a hand-written restore: an archive on a
// node, and the sandbox the process comes back into.
func newFluidCRRestore() *fluidcrv1alpha1.FluidCRRestore {
	return &fluidcrv1alpha1.FluidCRRestore{
		ObjectMeta: metav1.ObjectMeta{Name: "fr", Namespace: "default", Generation: 1},
		Spec: fluidcrv1alpha1.FluidCRRestoreSpec{
			Archive: fluidcrv1alpha1.ArchiveSource{
				Path: testArchivePath,
				Node: archiveNode,
			},
			PodName:  "fluidcr-restore-demo",
			Template: restoreTemplate(),
		},
	}
}

func restoreTemplate() fluidcrv1alpha1.RestorePodTemplate {
	return fluidcrv1alpha1.RestorePodTemplate{
		Metadata: fluidcrv1alpha1.RestorePodTemplateMeta{Labels: map[string]string{"app": "trainer"}},
		Spec: corev1.PodSpec{
			RestartPolicy: "",
			ResourceClaims: []corev1.PodResourceClaim{{
				Name:              "shared-ts-gpu",
				ResourceClaimName: ptrTo("shared-time-slicing-gpu-restore"),
			}},
			Containers: []corev1.Container{{
				Name:  "trainer",
				Image: "deepspeed:v072",
				Env:   []corev1.EnvVar{{Name: EnvCtrlPort, Value: "8298"}},
				Resources: corev1.ResourceRequirements{
					Claims: []corev1.ResourceClaim{{Name: "shared-ts-gpu"}},
				},
			}},
		},
	}
}

func newFluidCRRestoreReconciler(t *testing.T, objs ...client.Object) (*FluidCRRestoreReconciler, client.Client, *fakeCtrl) {
	t.Helper()
	s := newTestScheme(t)
	c := fake.NewClientBuilder().WithScheme(s).
		WithObjects(objs...).
		WithStatusSubresource(&fluidcrv1alpha1.FluidCRRestore{}).
		Build()
	fc := &fakeCtrl{}
	return &FluidCRRestoreReconciler{Client: c, Scheme: s, CtrlClient: fc}, c, fc
}

// driveFluidCRRestore reconciles until a terminal phase, standing in for the
// kubelet: a created pod lands on the node its template pins and comes up Ready.
func driveFluidCRRestore(t *testing.T, r *FluidCRRestoreReconciler, c client.Client, maxIters int) fluidcrv1alpha1.FluidCRRestore {
	t.Helper()
	ctx := context.Background()
	req := reconcile.Request{NamespacedName: fluidcrRestoreKey}
	var got fluidcrv1alpha1.FluidCRRestore
	for i := 0; i < maxIters; i++ {
		if _, err := r.Reconcile(ctx, req); err != nil {
			t.Fatalf("reconcile iteration %d: %v", i, err)
		}
		if err := c.Get(ctx, req.NamespacedName, &got); err != nil {
			t.Fatalf("get fluidcrrestore: %v", err)
		}
		if isRestoreTerminal(got.Status.Phase) {
			return got
		}
		markRestorePodReady(t, c, got.Status.PodName)
	}
	t.Fatalf("restore did not reach a terminal phase, last phase=%q message=%q", got.Status.Phase, got.Status.Message)
	return got
}

func markRestorePodReady(t *testing.T, c client.Client, podName string) {
	t.Helper()
	if podName == "" {
		return
	}
	ctx := context.Background()
	var pod corev1.Pod
	if err := c.Get(ctx, types.NamespacedName{Namespace: "default", Name: podName}, &pod); err != nil {
		if apierrors.IsNotFound(err) {
			return
		}
		t.Fatalf("get restore pod: %v", err)
	}
	if podReady(&pod) {
		return
	}
	pod.Spec.NodeName = pod.Spec.NodeSelector[HostnameLabelKey]
	if err := c.Update(ctx, &pod); err != nil {
		t.Fatalf("schedule restore pod: %v", err)
	}
	pod.Status.Phase = corev1.PodRunning
	pod.Status.PodIP = "10.0.0.42"
	pod.Status.Conditions = []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}}
	if err := c.Status().Update(ctx, &pod); err != nil {
		t.Fatalf("update restore pod status: %v", err)
	}
}

func getRestorePod(t *testing.T, c client.Client, name string) *corev1.Pod {
	t.Helper()
	var pod corev1.Pod
	if err := c.Get(context.Background(), types.NamespacedName{Namespace: "default", Name: name}, &pod); err != nil {
		t.Fatalf("get pod %s: %v", name, err)
	}
	return &pod
}

func TestFluidCRRestore_HappyPath(t *testing.T) {
	r, c, fc := newFluidCRRestoreReconciler(t, newArchiveNode(), newFluidCRRestore())

	got := driveFluidCRRestore(t, r, c, 8)

	if got.Status.Phase != fluidcrv1alpha1.FRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message %q)", got.Status.Phase, got.Status.Message)
	}
	if got.Status.PodName != "fluidcr-restore-demo" {
		t.Errorf("status.podName = %q, want fluidcr-restore-demo", got.Status.PodName)
	}
	if got.Status.NodeName != archiveNode {
		t.Errorf("status.nodeName = %q, want %q", got.Status.NodeName, archiveNode)
	}
	if got.Status.ArchivePath != testArchivePath {
		t.Errorf("status.archivePath = %q, want the spec archive", got.Status.ArchivePath)
	}
	if _, resumes := fc.counts(); resumes != 1 {
		t.Errorf("resume calls = %d, want 1", resumes)
	}
	if got.Status.ResumeResult == "" {
		t.Error("status.resumeResult is empty; the resume response was not recorded")
	}
}

// The annotation is the entire mechanism: without it the pod starts fresh from
// the image command and the work rewinds, reporting nothing wrong.
func TestFluidCRRestore_PodCarriesRestoreAnnotationAndPin(t *testing.T) {
	r, c, _ := newFluidCRRestoreReconciler(t, newArchiveNode(), newFluidCRRestore())

	driveFluidCRRestore(t, r, c, 8)
	pod := getRestorePod(t, c, "fluidcr-restore-demo")

	wantKey := RestoreAnnotationPrefix + "trainer"
	if pod.Annotations[wantKey] != testArchivePath {
		t.Errorf("annotation %s = %q, want %q", wantKey, pod.Annotations[wantKey], testArchivePath)
	}
	if pod.Spec.NodeSelector[HostnameLabelKey] != archiveNode {
		t.Errorf("nodeSelector[%s] = %q, want %q", HostnameLabelKey, pod.Spec.NodeSelector[HostnameLabelKey], archiveNode)
	}
	if pod.Labels[LabelRestore] != "fr" {
		t.Errorf("label %s = %q, want fr", LabelRestore, pod.Labels[LabelRestore])
	}
	// A restart re-runs the image command, i.e. silently starts the work over.
	if pod.Spec.RestartPolicy != corev1.RestartPolicyNever {
		t.Errorf("restartPolicy = %q, want Never", pod.Spec.RestartPolicy)
	}
	// The sandbox the caller asked for has to survive intact; that is the reason
	// spec.template exists.
	if len(pod.Spec.ResourceClaims) != 1 || *pod.Spec.ResourceClaims[0].ResourceClaimName != "shared-time-slicing-gpu-restore" {
		t.Errorf("resourceClaims = %+v, want the template's claim", pod.Spec.ResourceClaims)
	}
}

func TestFluidCRRestore_ExplicitRestartPolicyKept(t *testing.T) {
	fr := newFluidCRRestore()
	fr.Spec.Template.Spec.RestartPolicy = corev1.RestartPolicyOnFailure
	r, c, _ := newFluidCRRestoreReconciler(t, newArchiveNode(), fr)

	driveFluidCRRestore(t, r, c, 8)

	if got := getRestorePod(t, c, "fluidcr-restore-demo").Spec.RestartPolicy; got != corev1.RestartPolicyOnFailure {
		t.Errorf("restartPolicy = %q, want the template's OnFailure", got)
	}
}

func TestFluidCRRestore_DefaultsPodNameToResourceName(t *testing.T) {
	fr := newFluidCRRestore()
	fr.Spec.PodName = ""
	r, c, _ := newFluidCRRestoreReconciler(t, newArchiveNode(), fr)

	got := driveFluidCRRestore(t, r, c, 8)

	if got.Status.PodName != "fr" {
		t.Fatalf("status.podName = %q, want the resource name fr", got.Status.PodName)
	}
	getRestorePod(t, c, "fr")
}

// A container name the template does not declare is the failure that hides
// itself: the runtime ignores the annotation and starts the pod fresh.
func TestFluidCRRestore_UnknownContainerRefused(t *testing.T) {
	fr := newFluidCRRestore()
	fr.Spec.Archive.Container = "not-there"
	r, c, fc := newFluidCRRestoreReconciler(t, newArchiveNode(), fr)

	got := driveFluidCRRestore(t, r, c, 4)

	if got.Status.Phase != fluidcrv1alpha1.FRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, "FRESH") {
		t.Errorf("message %q does not say the pod would have started fresh", got.Status.Message)
	}
	assertNoRestorePod(t, c, "fluidcr-restore-demo")
	if _, resumes := fc.counts(); resumes != 0 {
		t.Errorf("resume calls = %d, want 0", resumes)
	}
}

func TestFluidCRRestore_ResolvesContainerFromAnnotation(t *testing.T) {
	fr := newFluidCRRestore()
	fr.Spec.Template.Spec.Containers = append(fr.Spec.Template.Spec.Containers, corev1.Container{Name: "sidecar"})
	fr.Spec.Template.Metadata.Annotations = map[string]string{AnnotationContainer: "trainer"}
	r, c, _ := newFluidCRRestoreReconciler(t, newArchiveNode(), fr)

	got := driveFluidCRRestore(t, r, c, 8)

	if got.Status.Phase != fluidcrv1alpha1.FRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message %q)", got.Status.Phase, got.Status.Message)
	}
	if got.Status.ContainerName != "trainer" {
		t.Errorf("status.containerName = %q, want trainer", got.Status.ContainerName)
	}
}

// A selector the archive's node cannot satisfy does not move the restore
// anywhere; it only produces a pod that never gets scheduled.
func TestFluidCRRestore_UnsatisfiableNodeSelectorRefused(t *testing.T) {
	fr := newFluidCRRestore()
	fr.Spec.Template.Spec.NodeSelector = map[string]string{"nvidia.com/gpu.family": "ampere"}
	r, c, _ := newFluidCRRestoreReconciler(t, newArchiveNode(), fr)

	got := driveFluidCRRestore(t, r, c, 4)

	if got.Status.Phase != fluidcrv1alpha1.FRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, "Pending") {
		t.Errorf("message %q does not explain that the pod would never be scheduled", got.Status.Message)
	}
	assertNoRestorePod(t, c, "fluidcr-restore-demo")
}

func TestFluidCRRestore_ConflictingHostnamePinRefused(t *testing.T) {
	fr := newFluidCRRestore()
	fr.Spec.Template.Spec.NodeSelector = map[string]string{HostnameLabelKey: "gpu-3"}
	r, c, _ := newFluidCRRestoreReconciler(t, newArchiveNode(), fr)

	got := driveFluidCRRestore(t, r, c, 4)

	if got.Status.Phase != fluidcrv1alpha1.FRPhaseFailed {
		t.Fatalf("phase = %q, want Failed (message %q)", got.Status.Phase, got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, archiveNode) {
		t.Errorf("message %q does not name the node that holds the archive", got.Status.Message)
	}
}

// Restating the archive's own node, or any selector it does satisfy, is the
// normal way to write down where a restore is going.
func TestFluidCRRestore_SatisfiableNodeSelectorAccepted(t *testing.T) {
	fr := newFluidCRRestore()
	fr.Spec.Template.Spec.NodeSelector = map[string]string{
		HostnameLabelKey:        archiveNode,
		"nvidia.com/gpu.family": "volta",
	}
	r, c, _ := newFluidCRRestoreReconciler(t, newArchiveNode(), fr)

	got := driveFluidCRRestore(t, r, c, 8)

	if got.Status.Phase != fluidcrv1alpha1.FRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message %q)", got.Status.Phase, got.Status.Message)
	}
	if sel := getRestorePod(t, c, "fluidcr-restore-demo").Spec.NodeSelector; sel["nvidia.com/gpu.family"] != "volta" {
		t.Errorf("nodeSelector = %v, want the caller's key kept", sel)
	}
}

func TestFluidCRRestore_MissingNodeWaits(t *testing.T) {
	r, c, _ := newFluidCRRestoreReconciler(t, newFluidCRRestore())
	ctx := context.Background()

	res, err := r.Reconcile(ctx, reconcile.Request{NamespacedName: fluidcrRestoreKey})
	if err != nil {
		t.Fatalf("reconcile: %v", err)
	}
	if res.RequeueAfter == 0 {
		t.Error("a missing node should requeue rather than settle")
	}

	var got fluidcrv1alpha1.FluidCRRestore
	if err := c.Get(ctx, fluidcrRestoreKey, &got); err != nil {
		t.Fatalf("get: %v", err)
	}
	if got.Status.Phase != fluidcrv1alpha1.FRPhasePending {
		t.Fatalf("phase = %q, want Pending", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, archiveNode) {
		t.Errorf("message %q does not name the missing node", got.Status.Message)
	}
	assertNoRestorePod(t, c, "fluidcr-restore-demo")
}

// A name already taken by something else is a pod this restore must not touch.
func TestFluidCRRestore_ForeignPodNameRefused(t *testing.T) {
	foreign := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "fluidcr-restore-demo", Namespace: "default"},
		Spec:       corev1.PodSpec{Containers: []corev1.Container{{Name: "unrelated"}}},
	}
	r, c, _ := newFluidCRRestoreReconciler(t, newArchiveNode(), foreign, newFluidCRRestore())

	got := driveFluidCRRestore(t, r, c, 4)

	if got.Status.Phase != fluidcrv1alpha1.FRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, "already exists") {
		t.Errorf("message %q does not explain the name collision", got.Status.Message)
	}
	// The pod that was already there must be exactly as it was found.
	if pod := getRestorePod(t, c, "fluidcr-restore-demo"); pod.Spec.Containers[0].Name != "unrelated" {
		t.Error("the foreign pod was overwritten")
	}
}

// A create whose status write was lost must be picked back up, not reported as
// a collision with itself.
func TestFluidCRRestore_AdoptsItsOwnPod(t *testing.T) {
	fr := newFluidCRRestore()
	mine := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:        "fluidcr-restore-demo",
			Namespace:   "default",
			Labels:      map[string]string{LabelRestore: "fr"},
			Annotations: map[string]string{RestoreAnnotationPrefix + "trainer": testArchivePath},
		},
		Spec: corev1.PodSpec{
			NodeSelector: map[string]string{HostnameLabelKey: archiveNode},
			Containers:   []corev1.Container{{Name: "trainer"}},
		},
	}
	r, c, fc := newFluidCRRestoreReconciler(t, newArchiveNode(), mine, fr)

	got := driveFluidCRRestore(t, r, c, 8)

	if got.Status.Phase != fluidcrv1alpha1.FRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message %q)", got.Status.Phase, got.Status.Message)
	}
	if _, resumes := fc.counts(); resumes != 1 {
		t.Errorf("resume calls = %d, want 1", resumes)
	}
}

// resume: false is how a restore is inspected before it is allowed to continue,
// so the terminal message has to say the workload is still parked.
func TestFluidCRRestore_ResumeDisabledLeavesPodPaused(t *testing.T) {
	fr := newFluidCRRestore()
	fr.Spec.Resume = ptrTo(false)
	r, c, fc := newFluidCRRestoreReconciler(t, newArchiveNode(), fr)

	got := driveFluidCRRestore(t, r, c, 8)

	if got.Status.Phase != fluidcrv1alpha1.FRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed", got.Status.Phase)
	}
	if _, resumes := fc.counts(); resumes != 0 {
		t.Errorf("resume calls = %d, want 0", resumes)
	}
	if !strings.Contains(got.Status.Message, "PAUSED") {
		t.Errorf("message %q does not say the workload is still parked", got.Status.Message)
	}
}

// A CRIU restore that cannot run fails as a container-create error naming what
// the node could not provide. Reporting "not Ready" throws that away.
func TestFluidCRRestore_ReadyTimeoutReportsRuntimeError(t *testing.T) {
	fr := newFluidCRRestore()
	fr.Spec.ReadyTimeoutSeconds = 1
	stale := metav1.NewTime(time.Now().Add(-time.Hour))
	fr.Status = fluidcrv1alpha1.FluidCRRestoreStatus{
		Phase:              fluidcrv1alpha1.FRPhaseWaitingForReady,
		ObservedGeneration: 1,
		PodName:            "fluidcr-restore-demo",
		PodCreatedTime:     &stale,
	}
	stuck := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name: "fluidcr-restore-demo", Namespace: "default",
			Labels: map[string]string{LabelRestore: "fr"},
		},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "trainer"}}},
		Status: corev1.PodStatus{
			Phase: corev1.PodPending,
			ContainerStatuses: []corev1.ContainerStatus{{
				Name: "trainer",
				State: corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{
					Reason:  "CreateContainerError",
					Message: "Missing bind mounts /opt/fluidcr -> type RESTORE errno 0",
				}},
			}},
		},
	}
	r, c, _ := newFluidCRRestoreReconciler(t, newArchiveNode(), stuck, fr)

	if _, err := r.Reconcile(context.Background(), reconcile.Request{NamespacedName: fluidcrRestoreKey}); err != nil {
		t.Fatalf("reconcile: %v", err)
	}

	var got fluidcrv1alpha1.FluidCRRestore
	if err := c.Get(context.Background(), fluidcrRestoreKey, &got); err != nil {
		t.Fatalf("get: %v", err)
	}
	if got.Status.Phase != fluidcrv1alpha1.FRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, "Missing bind mounts") {
		t.Errorf("message %q drops the runtime's own explanation", got.Status.Message)
	}
}

// The restore worked; only the last step did not. The fix is one command, not
// another round from the archive, and the message has to say so.
func TestFluidCRRestore_ResumeFailureKeepsThePod(t *testing.T) {
	r, c, fc := newFluidCRRestoreReconciler(t, newArchiveNode(), newFluidCRRestore())
	fc.resumeErr = context.DeadlineExceeded

	got := driveFluidCRRestore(t, r, c, 8)

	if got.Status.Phase != fluidcrv1alpha1.FRPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, "fluidcr-ctrl resume") {
		t.Errorf("message %q does not say how to finish the restore by hand", got.Status.Message)
	}
	getRestorePod(t, c, "fluidcr-restore-demo")
}

func TestFluidCRRestore_NonTarArchiveWarnsButProceeds(t *testing.T) {
	fr := newFluidCRRestore()
	fr.Spec.Archive.Path = "/var/lib/kubelet/checkpoints/checkpoint-trainer.tar.gz"
	r, c, _ := newFluidCRRestoreReconciler(t, newArchiveNode(), fr)

	got := driveFluidCRRestore(t, r, c, 8)

	if got.Status.Phase != fluidcrv1alpha1.FRPhaseCompleted {
		t.Fatalf("phase = %q, want Completed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Warning, ".tar") {
		t.Errorf("status.warning = %q, want a note about the archive extension", got.Status.Warning)
	}
}

// Single-shot: a completed round must not create a second pod on every requeue.
func TestFluidCRRestore_TerminalRoundIsInert(t *testing.T) {
	r, c, fc := newFluidCRRestoreReconciler(t, newArchiveNode(), newFluidCRRestore())
	ctx := context.Background()

	driveFluidCRRestore(t, r, c, 8)
	for range 3 {
		if _, err := r.Reconcile(ctx, reconcile.Request{NamespacedName: fluidcrRestoreKey}); err != nil {
			t.Fatalf("reconcile after completion: %v", err)
		}
	}

	if _, resumes := fc.counts(); resumes != 1 {
		t.Errorf("resume calls = %d after extra reconciles, want 1", resumes)
	}
	var pods corev1.PodList
	if err := c.List(ctx, &pods, client.InNamespace("default")); err != nil {
		t.Fatalf("list pods: %v", err)
	}
	if len(pods.Items) != 1 {
		t.Errorf("pod count = %d, want 1", len(pods.Items))
	}
}

func TestFluidCRRestore_DeletionDoesNotTouchThePod(t *testing.T) {
	r, c, _ := newFluidCRRestoreReconciler(t, newArchiveNode(), newFluidCRRestore())
	ctx := context.Background()

	driveFluidCRRestore(t, r, c, 8)

	var fr fluidcrv1alpha1.FluidCRRestore
	if err := c.Get(ctx, fluidcrRestoreKey, &fr); err != nil {
		t.Fatalf("get: %v", err)
	}
	// The pod is a running workload; the resource is only the record of an action.
	if len(getRestorePod(t, c, "fluidcr-restore-demo").OwnerReferences) != 0 {
		t.Error("the restored pod carries an ownerReference, so deleting the record would delete the job")
	}
	if err := c.Delete(ctx, &fr); err != nil {
		t.Fatalf("delete: %v", err)
	}
	getRestorePod(t, c, "fluidcr-restore-demo")
}

func assertNoRestorePod(t *testing.T, c client.Client, name string) {
	t.Helper()
	var pod corev1.Pod
	err := c.Get(context.Background(), types.NamespacedName{Namespace: "default", Name: name}, &pod)
	if err == nil {
		t.Fatalf("pod %s was created for a round that should have been refused first", name)
	}
	if !apierrors.IsNotFound(err) {
		t.Fatalf("get pod %s: %v", name, err)
	}
}
