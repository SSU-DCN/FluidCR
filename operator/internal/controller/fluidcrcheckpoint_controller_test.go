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
	"strings"
	"testing"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	fluidcrv1alpha1 "github.com/lehuannhatrang/fluidcr/operator/api/v1alpha1"
)

const fcName = "ckpt"

func newTestCheckpoint(kind, name string) *fluidcrv1alpha1.FluidCRCheckpoint {
	apiVersion := "apps/v1"
	if kind == "Pod" {
		apiVersion = "v1"
	}
	if kind == "Job" {
		apiVersion = "batch/v1"
	}
	return &fluidcrv1alpha1.FluidCRCheckpoint{
		ObjectMeta: metav1.ObjectMeta{Name: fcName, Namespace: "default", Generation: 1},
		Spec: fluidcrv1alpha1.FluidCRCheckpointSpec{
			WorkloadRef: fluidcrv1alpha1.WorkloadReference{
				APIVersion: apiVersion, Kind: kind, Name: name,
			},
		},
	}
}

func newTestStatefulSetOwner(replicas int32) *appsv1.StatefulSet {
	return &appsv1.StatefulSet{
		ObjectMeta: metav1.ObjectMeta{Name: "trainer", Namespace: "default"},
		Spec: appsv1.StatefulSetSpec{
			Replicas: &replicas,
			Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "trainer"}},
		},
	}
}

func newTestJob() *batchv1.Job {
	return &batchv1.Job{
		ObjectMeta: metav1.ObjectMeta{Name: "trainer", Namespace: "default"},
		Spec: batchv1.JobSpec{
			Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "trainer"}},
		},
	}
}

// undeletablePod survives a Delete call the way a real pod stuck in Terminating
// does: the finalizer makes the fake client stamp DeletionTimestamp and keep the
// object, so podGone stays false.
func undeletablePod(name, podIP, hostIP string) *corev1.Pod {
	p := newTestPod(name, podIP, hostIP)
	p.Finalizers = []string{"test/wedged"}
	return p
}

func newCheckpointReconciler(t *testing.T, objs ...client.Object) (*FluidCRCheckpointReconciler, client.Client, *fakeCtrl, *fakeKubelet) {
	t.Helper()
	s := newTestScheme(t)
	c := fake.NewClientBuilder().WithScheme(s).
		WithObjects(objs...).
		WithStatusSubresource(&fluidcrv1alpha1.FluidCRCheckpoint{}).
		Build()
	fc := &fakeCtrl{}
	fk := &fakeKubelet{}
	return &FluidCRCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: fk}, c, fc, fk
}

// reconcileCheckpoint drives Reconcile until the round reaches a terminal phase.
func reconcileCheckpoint(t *testing.T, r *FluidCRCheckpointReconciler, c client.Client) fluidcrv1alpha1.FluidCRCheckpoint {
	t.Helper()
	ctx := context.Background()
	req := reconcile.Request{NamespacedName: types.NamespacedName{Namespace: "default", Name: fcName}}
	var got fluidcrv1alpha1.FluidCRCheckpoint
	for i := range 8 {
		if _, err := r.Reconcile(ctx, req); err != nil {
			t.Fatalf("reconcile iteration %d: %v", i, err)
		}
		if err := c.Get(ctx, req.NamespacedName, &got); err != nil {
			t.Fatalf("get checkpoint: %v", err)
		}
		if isCheckpointTerminal(got.Status.Phase) {
			return got
		}
	}
	t.Fatalf("checkpoint did not reach a terminal phase, last phase=%q message=%q", got.Status.Phase, got.Status.Message)
	return got
}

func podExists(t *testing.T, c client.Client, name string) bool {
	t.Helper()
	var pod corev1.Pod
	err := c.Get(context.Background(), types.NamespacedName{Namespace: "default", Name: name}, &pod)
	if apierrors.IsNotFound(err) {
		return false
	}
	if err != nil {
		t.Fatalf("get pod %s: %v", name, err)
	}
	return true
}

// TestCheckpoint_PodRef_HappyPath is the whole point of the resource: an archive
// exists AND the pod is gone, so the device it held is free.
func TestCheckpoint_PodRef_HappyPath(t *testing.T) {
	r, c, fctrl, fkube := newCheckpointReconciler(t,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestCheckpoint("Pod", "p0"))

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if len(got.Status.Pods) != 1 {
		t.Fatalf("got %d pod statuses, want 1", len(got.Status.Pods))
	}
	ps := got.Status.Pods[0]
	if ps.Phase != fluidcrv1alpha1.CheckpointPodPhaseDeleted {
		t.Errorf("pod phase = %q, want Deleted", ps.Phase)
	}
	if len(ps.CheckpointFiles) != 1 || ps.CheckpointFiles[0].FilePath == "" {
		t.Errorf("checkpoint files = %+v, want one non-empty file", ps.CheckpointFiles)
	}
	if ps.ContainerName != "trainer" {
		t.Errorf("containerName = %q, want trainer", ps.ContainerName)
	}
	if ps.NodeName != "node-p0" {
		t.Errorf("nodeName = %q, want node-p0 (a restore needs it)", ps.NodeName)
	}
	if podExists(t, c, "p0") {
		t.Error("pod p0 still exists, want it removed")
	}
	if cp, rs := fctrl.counts(); cp != 1 || rs != 0 {
		t.Errorf("ctrl calls: checkpoint=%d resume=%d, want 1 and 0 (this resource never resumes)", cp, rs)
	}
	if n := fkube.count(); n != 1 {
		t.Errorf("kubelet checkpoint calls = %d, want 1", n)
	}
	if got.Status.CompletionTime == nil {
		t.Error("completionTime is nil")
	}
}

// TestCheckpoint_DeploymentRef_HaltsOwnerBeforeDeleting covers the ordering that
// makes teardown work at all: a Deployment still at its old replica count would
// recreate the pod onto the very device the round exists to release.
// TestCheckpoint_CompletedMessageNamesArchive keeps the archive path in front of
// whoever runs kubectl describe. It is the only way back to the work, and a round
// that only recorded it under status.pods[].checkpointFiles[] makes the reader dig
// for it.
func TestCheckpoint_CompletedMessageNamesArchive(t *testing.T) {
	r, c, _, _ := newCheckpointReconciler(t,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestCheckpoint("Pod", "p0"))

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	want := got.Status.Pods[0].CheckpointFiles[0].FilePath
	if want == "" {
		t.Fatal("no archive path recorded")
	}
	if !strings.Contains(got.Status.Message, want) {
		t.Errorf("message = %q, want it to name the archive %q", got.Status.Message, want)
	}
}

// TestCheckpoint_CompletedMessageNamesEveryArchive covers the fan-out: one path per
// pod is useless unless you can tell which pod it belongs to.
func TestCheckpoint_CompletedMessageNamesEveryArchive(t *testing.T) {
	deploy := newTestDeployment()
	two := int32(2)
	deploy.Spec.Replicas = &two
	r, c, _, _ := newCheckpointReconciler(t, deploy,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestPod("p1", "10.0.0.2", "192.168.0.2"),
		newTestCheckpoint("Deployment", "trainer"))

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	for i := range got.Status.Pods {
		ps := &got.Status.Pods[i]
		if !strings.Contains(got.Status.Message, ps.PodName+"=") {
			t.Errorf("message = %q, want it to attribute an archive to %s", got.Status.Message, ps.PodName)
		}
		if !strings.Contains(got.Status.Message, ps.CheckpointFiles[0].FilePath) {
			t.Errorf("message = %q, want it to name %s", got.Status.Message, ps.CheckpointFiles[0].FilePath)
		}
	}
}

func TestCheckpoint_DeploymentRef_HaltsOwnerBeforeDeleting(t *testing.T) {
	deploy := newTestDeployment()
	two := int32(2)
	deploy.Spec.Replicas = &two
	r, c, _, fkube := newCheckpointReconciler(t, deploy,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestPod("p1", "10.0.0.2", "192.168.0.2"),
		newTestCheckpoint("Deployment", "trainer"))

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	var after appsv1.Deployment
	if err := c.Get(context.Background(), types.NamespacedName{Namespace: "default", Name: "trainer"}, &after); err != nil {
		t.Fatalf("get deployment: %v", err)
	}
	if after.Spec.Replicas == nil || *after.Spec.Replicas != 0 {
		t.Errorf("deployment replicas = %v, want 0", after.Spec.Replicas)
	}
	for _, name := range []string{"p0", "p1"} {
		if podExists(t, c, name) {
			t.Errorf("pod %s still exists, want it removed", name)
		}
	}
	if n := fkube.count(); n != 2 {
		t.Errorf("kubelet checkpoint calls = %d, want 2", n)
	}
}

func TestCheckpoint_StatefulSetRef_ScalesToZero(t *testing.T) {
	r, c, _, _ := newCheckpointReconciler(t, newTestStatefulSetOwner(1),
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestCheckpoint("StatefulSet", "trainer"))

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	var after appsv1.StatefulSet
	if err := c.Get(context.Background(), types.NamespacedName{Namespace: "default", Name: "trainer"}, &after); err != nil {
		t.Fatalf("get statefulset: %v", err)
	}
	if after.Spec.Replicas == nil || *after.Spec.Replicas != 0 {
		t.Errorf("statefulset replicas = %v, want 0", after.Spec.Replicas)
	}
}

func TestCheckpoint_JobRef_SuspendsJob(t *testing.T) {
	r, c, _, _ := newCheckpointReconciler(t, newTestJob(),
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestCheckpoint("Job", "trainer"))

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	var after batchv1.Job
	if err := c.Get(context.Background(), types.NamespacedName{Namespace: "default", Name: "trainer"}, &after); err != nil {
		t.Fatalf("get job: %v", err)
	}
	if after.Spec.Suspend == nil || !*after.Spec.Suspend {
		t.Errorf("job suspend = %v, want true", after.Spec.Suspend)
	}
}

// TestCheckpoint_CRIUFailure_KeepsEveryPod is the safety property: one failed
// dump must not cost anyone a GPU's worth of live state, not even the pods whose
// own dump succeeded.
func TestCheckpoint_CRIUFailure_KeepsEveryPod(t *testing.T) {
	r, c, fctrl, _ := newCheckpointReconciler(t, newTestDeployment(),
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestPod("p1", "10.0.0.2", "192.168.0.2"),
		newTestCheckpoint("Deployment", "trainer"))
	r.KubeletClient = &fakeKubelet{err: map[string]error{"p0": fmt.Errorf("kubelet boom")}}

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	for _, name := range []string{"p0", "p1"} {
		if !podExists(t, c, name) {
			t.Errorf("pod %s was removed; a failed round must delete nothing", name)
		}
	}
	if _, rs := fctrl.counts(); rs != 0 {
		t.Errorf("resume calls = %d, want 0", rs)
	}
	if !strings.Contains(got.Status.Message, "PAUSED") {
		t.Errorf("message = %q, want it to say the workload is left PAUSED", got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "resume --all") {
		t.Errorf("message = %q, want it to name the way out", got.Status.Message)
	}
}

// TestCheckpoint_AppCheckpointFailure_SkipsCRIU verifies a failed application
// checkpoint stops the round before the dump: an archive of a process that never
// saved its state is not worth taking.
func TestCheckpoint_AppCheckpointFailure_SkipsCRIU(t *testing.T) {
	r, c, _, fkube := newCheckpointReconciler(t,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestCheckpoint("Pod", "p0"))
	r.CtrlClient = &fakeCtrl{checkpointErr: map[string]error{"10.0.0.1": fmt.Errorf("ctrl boom")}}

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if n := fkube.count(); n != 0 {
		t.Errorf("kubelet checkpoint calls = %d, want 0", n)
	}
	if !podExists(t, c, "p0") {
		t.Error("pod p0 was removed; a failed round must delete nothing")
	}
	if strings.Contains(got.Status.Message, "PAUSED") {
		t.Errorf("message = %q, should not claim a PAUSED workload: no pod ever parked", got.Status.Message)
	}
}

// TestCheckpoint_TeardownDrivenFromStatus is the regression test for the trap in
// this workflow: once the pods are deleted the workload resolves to nothing, so a
// round that re-derived its targets from the cluster would fall back to Pending
// and never finish -- stalled by its own success.
func TestCheckpoint_TeardownDrivenFromStatus(t *testing.T) {
	fc := newTestCheckpoint("Pod", "p0")
	fc.Status = fluidcrv1alpha1.FluidCRCheckpointStatus{
		Phase:              fluidcrv1alpha1.FCPhaseTearingDown,
		ObservedGeneration: 1,
		Pods: []fluidcrv1alpha1.PodCheckpointStatus{{
			PodName:       "p0",
			NodeName:      "node-p0",
			ContainerName: "trainer",
			Phase:         fluidcrv1alpha1.CheckpointPodPhaseContainerCheckpointed,
			CheckpointFiles: []fluidcrv1alpha1.CheckpointFile{{
				ContainerName: "trainer", FilePath: "/var/lib/kubelet/checkpoints/x.tar",
			}},
		}},
	}
	// No pod object at all: it is already gone, as it would be after a restart
	// between the delete and the confirming poll.
	r, c, fctrl, fkube := newCheckpointReconciler(t, fc)

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if got.Status.Pods[0].Phase != fluidcrv1alpha1.CheckpointPodPhaseDeleted {
		t.Errorf("pod phase = %q, want Deleted", got.Status.Pods[0].Phase)
	}
	if cp, _ := fctrl.counts(); cp != 0 {
		t.Errorf("ctrl checkpoint calls = %d, want 0: the round was already past that", cp)
	}
	if n := fkube.count(); n != 0 {
		t.Errorf("kubelet checkpoint calls = %d, want 0: the archive already exists", n)
	}
}

// TestCheckpoint_TeardownTimeout covers a pod that will not go away. The archive
// is fine, so the failure has to say so rather than imply the round was wasted.
func TestCheckpoint_TeardownTimeout(t *testing.T) {
	fc := newTestCheckpoint("Pod", "p0")
	fc.Spec.TeardownTimeoutSeconds = 60
	started := metav1.NewTime(time.Now().Add(-10 * time.Minute))
	fc.Status = fluidcrv1alpha1.FluidCRCheckpointStatus{
		Phase:               fluidcrv1alpha1.FCPhaseTearingDown,
		ObservedGeneration:  1,
		TeardownStartedTime: &started,
		Pods: []fluidcrv1alpha1.PodCheckpointStatus{{
			PodName:       "p0",
			ContainerName: "trainer",
			Phase:         fluidcrv1alpha1.CheckpointPodPhaseContainerCheckpointed,
			CheckpointFiles: []fluidcrv1alpha1.CheckpointFile{{
				ContainerName: "trainer", FilePath: "/var/lib/kubelet/checkpoints/x.tar",
			}},
		}},
	}
	r, c, _, _ := newCheckpointReconciler(t, undeletablePod("p0", "10.0.0.1", "192.168.0.1"), fc)

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, "timed out removing pod(s)") {
		t.Errorf("message = %q, want a teardown timeout", got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "can still be restored") {
		t.Errorf("message = %q, want it to say the archives survive", got.Status.Message)
	}
	if got.Status.Pods[0].CheckpointFiles[0].FilePath == "" {
		t.Error("archive path was dropped from status; it is the only way back")
	}
}

// TestCheckpoint_NonInjectedPod_IsTargeted covers the pod that installs the
// FluidCR wheel itself -- from the shared volume rather than from the admission
// webhook. It serves the control API, which is all a checkpoint needs.
func TestCheckpoint_NonInjectedPod_IsTargeted(t *testing.T) {
	pod := newTestPod("p0", "10.0.0.1", "192.168.0.1")
	delete(pod.Annotations, AnnotationInjected)
	r, c, fctrl, fkube := newCheckpointReconciler(t, pod, newTestCheckpoint("Pod", "p0"))

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if cp, _ := fctrl.counts(); cp != 1 {
		t.Errorf("ctrl checkpoint calls = %d, want 1", cp)
	}
	if n := fkube.count(); n != 1 {
		t.Errorf("kubelet checkpoint calls = %d, want 1", n)
	}
	if podExists(t, c, "p0") {
		t.Error("pod p0 still exists, want it removed")
	}
}

func TestCheckpoint_NoEligiblePods_StaysPending(t *testing.T) {
	pod := newTestPod("p0", "10.0.0.1", "192.168.0.1")
	pod.Status.Phase = corev1.PodPending
	r, c, fctrl, fkube := newCheckpointReconciler(t, pod, newTestCheckpoint("Pod", "p0"))

	res, err := r.Reconcile(context.Background(),
		reconcile.Request{NamespacedName: types.NamespacedName{Namespace: "default", Name: fcName}})
	if err != nil {
		t.Fatalf("reconcile: %v", err)
	}
	if res.RequeueAfter == 0 {
		t.Error("RequeueAfter = 0, want a retry for a pod that may yet become eligible")
	}

	var got fluidcrv1alpha1.FluidCRCheckpoint
	if err := c.Get(context.Background(), types.NamespacedName{Namespace: "default", Name: fcName}, &got); err != nil {
		t.Fatalf("get checkpoint: %v", err)
	}
	if got.Status.Phase != fluidcrv1alpha1.FCPhasePending {
		t.Errorf("phase = %q, want Pending", got.Status.Phase)
	}
	if cp, _ := fctrl.counts(); cp != 0 {
		t.Errorf("ctrl checkpoint calls = %d, want 0", cp)
	}
	if n := fkube.count(); n != 0 {
		t.Errorf("kubelet checkpoint calls = %d, want 0", n)
	}
	if !podExists(t, c, "p0") {
		t.Error("pod p0 was removed without ever being checkpointed")
	}
}

func TestCheckpoint_AmbiguousContainer_FailsBeforeSignalling(t *testing.T) {
	pod := newTestPod("p0", "10.0.0.1", "192.168.0.1")
	pod.Spec.Containers = append(pod.Spec.Containers, corev1.Container{Name: "sidecar"})
	r, c, fctrl, _ := newCheckpointReconciler(t, pod, newTestCheckpoint("Pod", "p0"))

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if cp, _ := fctrl.counts(); cp != 0 {
		t.Errorf("ctrl checkpoint calls = %d, want 0: a config error must not touch the workload", cp)
	}
	if !podExists(t, c, "p0") {
		t.Error("pod p0 was removed on a configuration error")
	}
}

// TestCheckpoint_SingleShot: a completed round must not checkpoint again on the
// next watch event, which for this resource would mean deleting a pod twice.
func TestCheckpoint_SingleShot(t *testing.T) {
	r, c, fctrl, fkube := newCheckpointReconciler(t,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestCheckpoint("Pod", "p0"))

	if got := reconcileCheckpoint(t, r, c); got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed", got.Status.Phase)
	}
	cpBefore, _ := fctrl.counts()
	kubeBefore := fkube.count()

	for range 3 {
		if _, err := r.Reconcile(context.Background(),
			reconcile.Request{NamespacedName: types.NamespacedName{Namespace: "default", Name: fcName}}); err != nil {
			t.Fatalf("reconcile after completion: %v", err)
		}
	}

	if cp, _ := fctrl.counts(); cp != cpBefore {
		t.Errorf("ctrl checkpoint calls = %d, want unchanged %d", cp, cpBefore)
	}
	if n := fkube.count(); n != kubeBefore {
		t.Errorf("kubelet checkpoint calls = %d, want unchanged %d", n, kubeBefore)
	}
}

// TestHaltWorkloadOwner_MissingOwnerIsSuccess: the postcondition is "nothing will
// recreate the pod", and an owner that no longer exists satisfies it.
func TestHaltWorkloadOwner_MissingOwnerIsSuccess(t *testing.T) {
	s := newTestScheme(t)
	c := fake.NewClientBuilder().WithScheme(s).Build()
	for _, kind := range []string{"Pod", "Deployment", "StatefulSet", "Job"} {
		ref := fluidcrv1alpha1.WorkloadReference{Kind: kind, Name: "gone"}
		if err := haltWorkloadOwner(context.Background(), c, ref, "default"); err != nil {
			t.Errorf("kind %s: %v, want nil", kind, err)
		}
	}
	ref := fluidcrv1alpha1.WorkloadReference{Kind: "CronJob", Name: "x"}
	if err := haltWorkloadOwner(context.Background(), c, ref, "default"); err == nil {
		t.Error("unsupported kind returned nil, want an error")
	}
}
