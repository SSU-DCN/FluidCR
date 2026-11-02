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
	"sync"
	"testing"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/record"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	fluidcrv1alpha1 "github.com/lehuannhatrang/fluidcr/operator/api/v1alpha1"
)

const fcName = "ckpt"

// ---- exec fake ----

type fcExecCall struct {
	namespace string
	pod       string
	container string
	command   []string
}

// fakeExec stands in for pods/exec. It answers the two commands the controller
// runs -- `fluidcr-ctrl checkpoint --rank all` and `fluidcr-ctrl status` -- and
// records every call, so a test can assert not just the outcome but how many
// times the trigger was delivered.
type fakeExec struct {
	mu    sync.Mutex
	calls []fcExecCall

	// checkpointErr fails the trigger for the named pod.
	checkpointErr map[string]error
	// statusErr fails every status call, standing in for a container that cannot
	// be talked to.
	statusErr error
	// statusOut overrides the status stdout verbatim, for malformed output.
	statusOut string
	// parkAfter is how many status calls report "still working" before the pod
	// reports a park. Zero parks on the first poll.
	parkAfter int
	// lockAgeSeconds is the reported age of the park lock. A large value is a
	// lock left behind by an earlier round.
	lockAgeSeconds float64
	// singlePod makes the pod report itself the way a job with no
	// FLUIDCR_CHECKPOINT_PATH does: no per-rank directory, so own_lock is false
	// however parked it is, and the only evidence is the global lock list.
	singlePod bool
	// staleLock makes every snapshot report a pre-existing lock, which is what
	// the preflight exists to catch.
	staleLock bool
	// onExec runs before each call is answered, so a test can observe the state
	// the controller persisted before it made the call.
	onExec func(command []string)

	statusPolls int
}

func (f *fakeExec) Exec(_ context.Context, namespace, pod, container string, command []string, _ time.Duration) (string, string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, fcExecCall{namespace: namespace, pod: pod, container: container, command: command})
	if f.onExec != nil {
		f.onExec(command)
	}
	if len(command) < 2 {
		return "", "", fmt.Errorf("unexpected command %v", command)
	}
	switch command[1] {
	case "checkpoint":
		if err := f.checkpointErr[pod]; err != nil {
			// The real CLI prints its diagnosis and then exits non-zero.
			return "No GPU-using workers detected.", "", err
		}
		return "PID 1234: checkpoint-signalled\n", "", nil
	case "status":
		if f.statusErr != nil {
			return "", "", f.statusErr
		}
		if f.statusOut != "" {
			return f.statusOut, "", nil
		}
		f.statusPolls++
		return fcStatusJSON(f.singlePod, f.statusPolls > f.parkAfter, f.lockAgeSeconds, f.staleLock), "", nil
	}
	return "", "", fmt.Errorf("unexpected command %v", command)
}

// fcStatusJSON is the payload `fluidcr-ctrl status` prints, reduced to the fields
// the park decision reads.
//
// The two modes differ in what they are able to report, which is the whole reason
// the controller draws the distinction. A rank of a distributed job sets
// FLUIDCR_CHECKPOINT_PATH, so it has a directory of its own and reports own_lock
// with that lock's age. A single-pod job sets none, and ctrl.py computes own_lock
// as `bool(own_dir) and ...` -- so it reports checkpoint_dir "" and own_lock false
// no matter how thoroughly parked it is.
func fcStatusJSON(singlePod, parked bool, lockAge float64, staleLock bool) string {
	locks := "[]"
	if staleLock || (singlePod && parked) {
		locks = `["/checkpoint/1/lock"]`
	}
	gpuWorkers := 1
	stage := `"status": "Training", "detail": "worker 4123 training at step 120"`
	if parked {
		gpuWorkers = 0
		stage = `"status": "Parked", "detail": "lock written 3 s ago, no GPU worker alive"`
	}
	if singlePod {
		return fmt.Sprintf(`{"checkpoint_dir": "", "own_lock": false, `+
			`"own_lock_age_seconds": null, "gpu_workers_alive": %d, "locks": %s, `+
			`"pause_locks": [], "generation": 1, %s}`, gpuWorkers, locks, stage)
	}
	if !parked {
		return fmt.Sprintf(`{"checkpoint_dir": "/checkpoint/rank0", "own_lock": false, `+
			`"own_lock_age_seconds": null, "gpu_workers_alive": 1, "locks": %s, `+
			`"pause_locks": [], "generation": 1, %s}`, locks, stage)
	}
	return fmt.Sprintf(`{"checkpoint_dir": "/checkpoint/rank0", "own_lock": true, `+
		`"own_lock_age_seconds": %f, "gpu_workers_alive": 0, "locks": %s, `+
		`"pause_locks": [], "generation": 1, %s}`, lockAge, locks, stage)
}

// commandCounts returns how many times each subcommand was run.
func (f *fakeExec) commandCounts() (checkpoint, status int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, c := range f.calls {
		if len(c.command) < 2 {
			continue
		}
		switch c.command[1] {
		case "checkpoint":
			checkpoint++
		case "status":
			status++
		}
	}
	return checkpoint, status
}

func (f *fakeExec) checkpointArgs() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, c := range f.calls {
		if len(c.command) >= 2 && c.command[1] == "checkpoint" {
			return c.command
		}
	}
	return nil
}

// ---- fixtures ----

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
			// The fake client does no CRD defaulting, so the slack a real object
			// would carry has to be spelled out.
			ParkLockSlackSeconds: 60,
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

// parkedStatus is the status a round carries once its trigger was delivered:
// mid-round, waiting for the pod to park.
func parkedPendingStatus(requestedAgo time.Duration) fluidcrv1alpha1.FluidCRCheckpointStatus {
	requested := metav1.NewTime(time.Now().Add(-requestedAgo))
	return fluidcrv1alpha1.FluidCRCheckpointStatus{
		Phase:                      fluidcrv1alpha1.FCPhaseWaitingForPark,
		ObservedGeneration:         1,
		AppCheckpointRequestedTime: &requested,
		Pods: []fluidcrv1alpha1.PodCheckpointStatus{{
			PodName:             "p0",
			NodeName:            "node-p0",
			ContainerName:       "trainer",
			Phase:               fluidcrv1alpha1.CheckpointPodPhaseAppCheckpointRequested,
			AppCheckpointResult: "PID 1234: checkpoint-signalled",
		}},
	}
}

func newCheckpointReconciler(t *testing.T, objs ...client.Object) (*FluidCRCheckpointReconciler, client.Client, *fakeExec, *fakeKubelet) {
	t.Helper()
	s := newTestScheme(t)
	c := fake.NewClientBuilder().WithScheme(s).
		WithObjects(objs...).
		WithStatusSubresource(&fluidcrv1alpha1.FluidCRCheckpoint{}).
		Build()
	fe := &fakeExec{}
	fk := &fakeKubelet{}
	return &FluidCRCheckpointReconciler{Client: c, Scheme: s, ExecClient: fe, KubeletClient: fk}, c, fe, fk
}

// reconcileCheckpoint drives Reconcile until the round reaches a terminal phase.
func reconcileCheckpoint(t *testing.T, r *FluidCRCheckpointReconciler, c client.Client) fluidcrv1alpha1.FluidCRCheckpoint {
	t.Helper()
	ctx := context.Background()
	req := reconcile.Request{NamespacedName: types.NamespacedName{Namespace: "default", Name: fcName}}
	var got fluidcrv1alpha1.FluidCRCheckpoint
	for i := range 12 {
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

// ---- tests ----

// TestCheckpoint_PodRef_HappyPath is the whole point of the resource: an archive
// exists AND the pod is gone, so the device it held is free.
func TestCheckpoint_PodRef_HappyPath(t *testing.T) {
	r, c, fexec, fkube := newCheckpointReconciler(t,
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
	if n := fkube.count(); n != 1 {
		t.Errorf("kubelet checkpoint calls = %d, want 1", n)
	}
	if got.Status.CompletionTime == nil {
		t.Error("completionTime is nil")
	}
	if want := []string{ctrlBinary, "checkpoint", "--rank", "all"}; strings.Join(fexec.checkpointArgs(), " ") != strings.Join(want, " ") {
		t.Errorf("trigger command = %v, want %v", fexec.checkpointArgs(), want)
	}
}

// TestCheckpoint_TriggerDeliveredOnce is the reason the trigger moved out of the
// per-pod fan-out. The in-pod CLI advances the shared migration generation and
// rewrites the target manifest on every call, so a round that ran it again on a
// later pass -- once per park poll, say -- would leave the job's other ranks
// rebuilding on the outgoing generation's rendezvous keys.
func TestCheckpoint_TriggerDeliveredOnce(t *testing.T) {
	r, c, fexec, _ := newCheckpointReconciler(t,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestCheckpoint("Pod", "p0"))
	// Three polls report "still saving" before the park, so the round makes
	// several passes through the wait.
	fexec.parkAfter = 3

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	checkpoints, statuses := fexec.commandCounts()
	if checkpoints != 1 {
		t.Errorf("checkpoint triggers = %d, want exactly 1", checkpoints)
	}
	if statuses < 4 {
		t.Errorf("status polls = %d, want at least 4 (the round waited)", statuses)
	}
}

// TestCheckpoint_TriggerRecordedBeforeExec covers the crash window. The trigger
// cannot be delivered twice, so the pod must already be marked as triggered by
// the time the exec runs -- a controller that died with the mark unwritten would
// deliver it again on its next pass.
func TestCheckpoint_TriggerRecordedBeforeExec(t *testing.T) {
	r, c, fexec, _ := newCheckpointReconciler(t,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestCheckpoint("Pod", "p0"))

	var phaseAtExec fluidcrv1alpha1.CheckpointPodPhase
	var timeAtExec *metav1.Time
	fexec.onExec = func(command []string) {
		if len(command) < 2 || command[1] != "checkpoint" {
			return
		}
		var live fluidcrv1alpha1.FluidCRCheckpoint
		if err := c.Get(context.Background(),
			types.NamespacedName{Namespace: "default", Name: fcName}, &live); err != nil {
			t.Errorf("get checkpoint during exec: %v", err)
			return
		}
		if len(live.Status.Pods) > 0 {
			phaseAtExec = live.Status.Pods[0].Phase
		}
		timeAtExec = live.Status.AppCheckpointRequestedTime
	}

	if got := reconcileCheckpoint(t, r, c); got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if phaseAtExec != fluidcrv1alpha1.CheckpointPodPhaseAppCheckpointRequested {
		t.Errorf("pod phase during the trigger exec = %q, want AppCheckpointRequested "+
			"(persisted before the call, or a crash mid-call re-triggers)", phaseAtExec)
	}
	if timeAtExec == nil {
		t.Error("appCheckpointRequestedTime was not persisted before the trigger exec; the park wait has no clock")
	}
}

// TestCheckpoint_MultiplePods_Rejected: this resource dumps one container. A
// second Running pod would be parked with no archive of its own, and the job
// could not be restored as a whole -- so the round refuses before signalling
// anything rather than half-checkpointing the workload.
func TestCheckpoint_MultiplePods_Rejected(t *testing.T) {
	deploy := newTestDeployment()
	two := int32(2)
	deploy.Spec.Replicas = &two
	r, c, fexec, fkube := newCheckpointReconciler(t, deploy,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestPod("p1", "10.0.0.2", "192.168.0.2"),
		newTestCheckpoint("Deployment", "trainer"))

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseFailed {
		t.Fatalf("phase = %q, want Failed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "single pod") {
		t.Errorf("message = %q, want it to say the resource targets a single pod", got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "TrainingCheckpoint") {
		t.Errorf("message = %q, want it to name the resource that handles a multi-rank job", got.Status.Message)
	}
	if cp, st := fexec.commandCounts(); cp != 0 || st != 0 {
		t.Errorf("exec calls: checkpoint=%d status=%d, want 0 and 0: nothing may be signalled", cp, st)
	}
	if n := fkube.count(); n != 0 {
		t.Errorf("kubelet checkpoint calls = %d, want 0", n)
	}
	for _, name := range []string{"p0", "p1"} {
		if !podExists(t, c, name) {
			t.Errorf("pod %s was removed on a rejected round", name)
		}
	}
}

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

// TestCheckpoint_DeploymentRef_HaltsOwnerBeforeDeleting covers the ordering that
// makes teardown work at all: a Deployment still at its old replica count would
// recreate the pod onto the very device the round exists to release.
func TestCheckpoint_DeploymentRef_HaltsOwnerBeforeDeleting(t *testing.T) {
	deploy := newTestDeployment()
	one := int32(1)
	deploy.Spec.Replicas = &one
	r, c, _, fkube := newCheckpointReconciler(t, deploy,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestCheckpoint("Deployment", "trainer"))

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
	if podExists(t, c, "p0") {
		t.Error("pod p0 still exists, want it removed")
	}
	if n := fkube.count(); n != 1 {
		t.Errorf("kubelet checkpoint calls = %d, want 1", n)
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

// TestCheckpoint_CRIUFailure_KeepsPod is the safety property: a failed dump must
// not cost a GPU's worth of live state. The pod is parked with its state on disk
// either way, so killing it would turn a bad archive into lost work.
func TestCheckpoint_CRIUFailure_KeepsPod(t *testing.T) {
	r, c, _, _ := newCheckpointReconciler(t,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestCheckpoint("Pod", "p0"))
	r.KubeletClient = &fakeKubelet{err: map[string]error{"p0": fmt.Errorf("kubelet boom")}}

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if !podExists(t, c, "p0") {
		t.Error("pod p0 was removed; a failed round must delete nothing")
	}
	if !strings.Contains(got.Status.Message, "PAUSED") {
		t.Errorf("message = %q, want it to say the workload is left PAUSED", got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "resume --all") {
		t.Errorf("message = %q, want it to name the way out", got.Status.Message)
	}
}

// TestCheckpoint_TriggerFailure_SkipsCRIU verifies a failed trigger stops the
// round before the dump: an archive of a process that never saved its state is
// not worth taking. The message must still point at `resume --all`, because the
// CLI writes the target manifest before it looks for a worker to signal -- so
// even a failed trigger can leave a target set on the shared volume.
func TestCheckpoint_TriggerFailure_SkipsCRIU(t *testing.T) {
	r, c, fexec, fkube := newCheckpointReconciler(t,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestCheckpoint("Pod", "p0"))
	fexec.checkpointErr = map[string]error{"p0": fmt.Errorf("command terminated with exit code 1")}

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
	if !strings.Contains(got.Status.Message, "resume --all") {
		t.Errorf("message = %q, want it to say how to clear a manifest the failed trigger may have left", got.Status.Message)
	}
}

// TestCheckpoint_ParkTimeout_KeepsPod: a pod that never releases its GPU is not
// safe to dump, so the round fails with the pod alive and paused.
func TestCheckpoint_ParkTimeout_KeepsPod(t *testing.T) {
	fc := newTestCheckpoint("Pod", "p0")
	fc.Spec.ParkTimeoutSeconds = 60
	fc.Status = parkedPendingStatus(10 * time.Minute)
	r, c, fexec, fkube := newCheckpointReconciler(t, newTestPod("p0", "10.0.0.1", "192.168.0.1"), fc)
	// Never parks.
	fexec.parkAfter = 1000

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseFailed {
		t.Fatalf("phase = %q, want Failed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "timed out waiting for p0 to park") {
		t.Errorf("message = %q, want a park timeout", got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "gpu_workers_alive=1") {
		t.Errorf("message = %q, want it to report what the pod said", got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "PAUSED") {
		t.Errorf("message = %q, want it to say the workload is left PAUSED", got.Status.Message)
	}
	if n := fkube.count(); n != 0 {
		t.Errorf("kubelet checkpoint calls = %d, want 0: an unparked container must not be dumped", n)
	}
	if !podExists(t, c, "p0") {
		t.Error("pod p0 was removed without a park")
	}
	if cp, _ := fexec.commandCounts(); cp != 0 {
		t.Errorf("checkpoint triggers = %d, want 0: the round had already delivered it", cp)
	}
}

// TestCheckpoint_StaleLockIsNotAPark: a lock left behind by an abandoned round
// satisfies "own_lock && no GPU workers" while the process is training happily.
// Dumping on it would archive a container that never stopped.
func TestCheckpoint_StaleLockIsNotAPark(t *testing.T) {
	fc := newTestCheckpoint("Pod", "p0")
	fc.Spec.ParkTimeoutSeconds = 60
	fc.Status = parkedPendingStatus(10 * time.Minute)
	r, c, fexec, fkube := newCheckpointReconciler(t, newTestPod("p0", "10.0.0.1", "192.168.0.1"), fc)
	// Parks on the first poll, but the lock is hours old: it predates this round.
	fexec.lockAgeSeconds = 7200

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseFailed {
		t.Fatalf("phase = %q, want Failed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "predates this round") {
		t.Errorf("message = %q, want it to explain the lock was rejected on age, "+
			"which is otherwise indistinguishable from no lock at all", got.Status.Message)
	}
	if n := fkube.count(); n != 0 {
		t.Errorf("kubelet checkpoint calls = %d, want 0", n)
	}
}

// TestCheckpoint_MalformedStatus_IsNotAPark: unreadable output is not consent to
// dump. It reads as "not parked yet" until the round runs out of time.
func TestCheckpoint_MalformedStatus_IsNotAPark(t *testing.T) {
	fc := newTestCheckpoint("Pod", "p0")
	fc.Spec.ParkTimeoutSeconds = 60
	fc.Status = parkedPendingStatus(10 * time.Minute)
	r, c, fexec, fkube := newCheckpointReconciler(t, newTestPod("p0", "10.0.0.1", "192.168.0.1"), fc)
	fexec.statusOut = "Traceback (most recent call last): ImportError: no module named fluidcr"

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseFailed {
		t.Fatalf("phase = %q, want Failed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "status` output") {
		t.Errorf("message = %q, want it to say the status output could not be parsed", got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "ImportError") {
		t.Errorf("message = %q, want it to quote what the pod actually printed", got.Status.Message)
	}
	if n := fkube.count(); n != 0 {
		t.Errorf("kubelet checkpoint calls = %d, want 0", n)
	}
}

// TestCheckpoint_StatusExecFailure_RetriesUntilTimeout: a status call can fail
// transiently while the worker tears its CUDA context down, so one failure must
// requeue rather than fail the round.
func TestCheckpoint_StatusExecFailure_Requeues(t *testing.T) {
	fc := newTestCheckpoint("Pod", "p0")
	fc.Spec.ParkTimeoutSeconds = 600
	fc.Status = parkedPendingStatus(5 * time.Second)
	r, c, fexec, _ := newCheckpointReconciler(t, newTestPod("p0", "10.0.0.1", "192.168.0.1"), fc)
	fexec.statusErr = fmt.Errorf("error dialing backend: EOF")

	res, err := r.Reconcile(context.Background(),
		reconcile.Request{NamespacedName: types.NamespacedName{Namespace: "default", Name: fcName}})
	if err != nil {
		t.Fatalf("reconcile: %v", err)
	}
	if res.RequeueAfter == 0 {
		t.Error("RequeueAfter = 0, want a retry: one failed status call is not a failed round")
	}

	var got fluidcrv1alpha1.FluidCRCheckpoint
	if err := c.Get(context.Background(),
		types.NamespacedName{Namespace: "default", Name: fcName}, &got); err != nil {
		t.Fatalf("get checkpoint: %v", err)
	}
	if got.Status.Phase != fluidcrv1alpha1.FCPhaseWaitingForPark {
		t.Errorf("phase = %q, want WaitingForPark", got.Status.Phase)
	}
	if !strings.Contains(got.Status.Message, "dialing backend") {
		t.Errorf("message = %q, want it to carry the reason", got.Status.Message)
	}
}

// TestCheckpoint_TeardownDrivenFromStatus is the regression test for the trap in
// this workflow: once the pod is deleted the workload resolves to nothing, so a
// round that re-derived its target from the cluster would fall back to Pending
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
	r, c, fexec, fkube := newCheckpointReconciler(t, fc)

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if got.Status.Pods[0].Phase != fluidcrv1alpha1.CheckpointPodPhaseDeleted {
		t.Errorf("pod phase = %q, want Deleted", got.Status.Pods[0].Phase)
	}
	if cp, st := fexec.commandCounts(); cp != 0 || st != 0 {
		t.Errorf("exec calls: checkpoint=%d status=%d, want 0 and 0: the round was already past that", cp, st)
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
// webhook. It has the CLI on its PATH, which is all a checkpoint needs.
func TestCheckpoint_NonInjectedPod_IsTargeted(t *testing.T) {
	pod := newTestPod("p0", "10.0.0.1", "192.168.0.1")
	delete(pod.Annotations, AnnotationInjected)
	r, c, fexec, fkube := newCheckpointReconciler(t, pod, newTestCheckpoint("Pod", "p0"))

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if cp, _ := fexec.commandCounts(); cp != 1 {
		t.Errorf("checkpoint triggers = %d, want 1", cp)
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
	r, c, fexec, fkube := newCheckpointReconciler(t, pod, newTestCheckpoint("Pod", "p0"))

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
	if cp, st := fexec.commandCounts(); cp != 0 || st != 0 {
		t.Errorf("exec calls: checkpoint=%d status=%d, want 0 and 0", cp, st)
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
	r, c, fexec, _ := newCheckpointReconciler(t, pod, newTestCheckpoint("Pod", "p0"))

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if cp, _ := fexec.commandCounts(); cp != 0 {
		t.Errorf("checkpoint triggers = %d, want 0: a config error must not touch the workload", cp)
	}
	if !podExists(t, c, "p0") {
		t.Error("pod p0 was removed on a configuration error")
	}
}

// TestCheckpoint_SingleShot: a completed round must not checkpoint again on the
// next watch event, which for this resource would mean deleting a pod twice.
func TestCheckpoint_SingleShot(t *testing.T) {
	r, c, fexec, fkube := newCheckpointReconciler(t,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestCheckpoint("Pod", "p0"))

	if got := reconcileCheckpoint(t, r, c); got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed", got.Status.Phase)
	}
	cpBefore, stBefore := fexec.commandCounts()
	kubeBefore := fkube.count()

	for range 3 {
		if _, err := r.Reconcile(context.Background(),
			reconcile.Request{NamespacedName: types.NamespacedName{Namespace: "default", Name: fcName}}); err != nil {
			t.Fatalf("reconcile after completion: %v", err)
		}
	}

	cpAfter, stAfter := fexec.commandCounts()
	if cpAfter != cpBefore || stAfter != stBefore {
		t.Errorf("exec calls: checkpoint=%d status=%d, want unchanged %d and %d", cpAfter, stAfter, cpBefore, stBefore)
	}
	if n := fkube.count(); n != kubeBefore {
		t.Errorf("kubelet checkpoint calls = %d, want unchanged %d", n, kubeBefore)
	}
}

// TestCheckpoint_SinglePodMode_ParksWithoutOwnLock is the regression test for the
// bug this resource is most exposed to. ctrl.py computes own_lock as
// `bool(own_dir) and exists(own_dir + "/lock")`, and own_dir is "" whenever
// FLUIDCR_CHECKPOINT_PATH is unset -- which is every single-pod job, the exact
// shape FluidCRCheckpoint targets. A park check that reads own_lock waits for a
// field that can never become true and times out on a pod that parked correctly.
func TestCheckpoint_SinglePodMode_ParksWithoutOwnLock(t *testing.T) {
	r, c, fexec, fkube := newCheckpointReconciler(t,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestCheckpoint("Pod", "p0"))
	fexec.singlePod = true
	// One poll before the park, so the preflight sees a clean volume and the wait
	// sees the lock appear afterwards.
	fexec.parkAfter = 1

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if len(got.Status.Pods[0].CheckpointFiles) != 1 {
		t.Errorf("checkpoint files = %+v, want one: a parked single-pod job must still be dumped",
			got.Status.Pods[0].CheckpointFiles)
	}
	if n := fkube.count(); n != 1 {
		t.Errorf("kubelet checkpoint calls = %d, want 1", n)
	}
	if podExists(t, c, "p0") {
		t.Error("pod p0 still exists, want it removed")
	}
}

// TestCheckpoint_SinglePodMode_UnparkedTimesOut: the fallback must still be able
// to say no. Without a lock there is no park, however quiet the pod looks.
func TestCheckpoint_SinglePodMode_UnparkedTimesOut(t *testing.T) {
	fc := newTestCheckpoint("Pod", "p0")
	fc.Spec.ParkTimeoutSeconds = 60
	fc.Status = parkedPendingStatus(10 * time.Minute)
	r, c, fexec, fkube := newCheckpointReconciler(t, newTestPod("p0", "10.0.0.1", "192.168.0.1"), fc)
	fexec.singlePod = true
	fexec.parkAfter = 1000

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseFailed {
		t.Fatalf("phase = %q, want Failed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "single-pod mode") {
		t.Errorf("message = %q, want it to name which check was used: a reader who sees "+
			"own_lock=false will otherwise chase the wrong field", got.Status.Message)
	}
	if n := fkube.count(); n != 0 {
		t.Errorf("kubelet checkpoint calls = %d, want 0", n)
	}
}

// TestCheckpoint_PreflightRefusesStaleState is what makes the single-pod park
// check sound. That check is "a lock exists and no worker holds a GPU", which a
// lock left by an abandoned round also satisfies -- and single-pod mode has no
// lock age to tell them apart. So the round refuses to start on a dirty volume
// rather than reading someone else's leftovers as its own success.
func TestCheckpoint_PreflightRefusesStaleState(t *testing.T) {
	r, c, fexec, fkube := newCheckpointReconciler(t,
		newTestPod("p0", "10.0.0.1", "192.168.0.1"), newTestCheckpoint("Pod", "p0"))
	fexec.singlePod = true
	fexec.staleLock = true

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseFailed {
		t.Fatalf("phase = %q, want Failed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "leftover coordination state") {
		t.Errorf("message = %q, want it to say the volume was already dirty", got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "resume --all") {
		t.Errorf("message = %q, want it to name the way to clean up", got.Status.Message)
	}
	if !strings.Contains(got.Status.Message, "Nothing was signalled") {
		t.Errorf("message = %q, want it to say the workload was left alone", got.Status.Message)
	}
	if cp, _ := fexec.commandCounts(); cp != 0 {
		t.Errorf("checkpoint triggers = %d, want 0: the preflight runs before the trigger", cp)
	}
	if n := fkube.count(); n != 0 {
		t.Errorf("kubelet checkpoint calls = %d, want 0", n)
	}
	if !podExists(t, c, "p0") {
		t.Error("pod p0 was removed on a refused round")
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

// drainEvents returns every event a fake recorder has queued.
func drainEvents(rec *record.FakeRecorder) []string {
	var out []string
	for {
		select {
		case e := <-rec.Events:
			out = append(out, e)
		default:
			return out
		}
	}
}

// TestCheckpoint_StageMirroredIntoStatusAndEvents: the one-word stage the pod
// reports is copied into the per-pod status on every poll, and one event marks
// each change -- Training at the preflight, Parked when the park lands, then the
// controller's own ContainerCheckpointing while the kubelet dumps.
func TestCheckpoint_StageMirroredIntoStatusAndEvents(t *testing.T) {
	fc := newTestCheckpoint("Pod", "p0")
	r, c, fexec, _ := newCheckpointReconciler(t, newTestPod("p0", "10.0.0.1", "192.168.0.1"), fc)
	rec := record.NewFakeRecorder(32)
	r.Recorder = rec
	// Two polls say Training before the park lands, so the stage holds steady
	// across polls without emitting a second Training event.
	fexec.parkAfter = 3

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if len(got.Status.Pods) != 1 {
		t.Fatalf("got %d pod statuses, want 1", len(got.Status.Pods))
	}
	ps := got.Status.Pods[0]
	if ps.Stage != StageContainerCheckpointed {
		t.Errorf("stage = %q, want %s: the archive is the last thing that happened to the pod", ps.Stage, StageContainerCheckpointed)
	}
	if !strings.Contains(ps.StageDetail, "archive ") {
		t.Errorf("stage detail = %q, want the archive path", ps.StageDetail)
	}

	events := drainEvents(rec)
	var stages []string
	for _, e := range events {
		if !strings.Contains(e, stageEventReason) {
			continue
		}
		stages = append(stages, e)
	}
	want := []string{"Training", "Parked", StageContainerCheckpointing, StageContainerCheckpointed}
	if len(stages) != len(want) {
		t.Fatalf("got %d stage events, want %d: %v", len(stages), len(want), stages)
	}
	for i, w := range want {
		if !strings.Contains(stages[i], "p0: "+w) {
			t.Errorf("stage event %d = %q, want it to announce %s for p0", i, stages[i], w)
		}
	}
	if !strings.Contains(stages[0], "step 120") {
		t.Errorf("stage event %q, want it to carry the decoder's detail", stages[0])
	}
}

// TestCheckpoint_StageUnknownWhenPodDoesNotAnswer: a failed status call is not
// a stage the pod reported, so the mirror says Unknown with the error as its
// evidence, which is what a launcher frozen under CRIU looks like from outside.
func TestCheckpoint_StageUnknownWhenPodDoesNotAnswer(t *testing.T) {
	fc := newTestCheckpoint("Pod", "p0")
	fc.Spec.ParkTimeoutSeconds = 60
	fc.Status = parkedPendingStatus(10 * time.Minute)
	r, c, fexec, _ := newCheckpointReconciler(t, newTestPod("p0", "10.0.0.1", "192.168.0.1"), fc)
	rec := record.NewFakeRecorder(32)
	r.Recorder = rec
	fexec.statusErr = fmt.Errorf("connection refused")

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseFailed {
		t.Fatalf("phase = %q, want Failed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	ps := got.Status.Pods[0]
	if ps.Stage != "Unknown" {
		t.Errorf("stage = %q, want Unknown", ps.Stage)
	}
	if !strings.Contains(ps.StageDetail, "connection refused") {
		t.Errorf("stage detail = %q, want the error", ps.StageDetail)
	}
	events := drainEvents(rec)
	n := 0
	for _, e := range events {
		if strings.Contains(e, stageEventReason) {
			n++
		}
	}
	if n != 1 {
		t.Errorf("got %d stage events, want 1: the word did not change across the failed polls: %v", n, events)
	}
}

// TestCheckpoint_StageEmptyOnOldWheel: a pod whose wheel predates the stage
// monitor answers without the field. That is not an error, and the mirror says
// Unknown rather than inventing a stage.
func TestCheckpoint_StageEmptyOnOldWheel(t *testing.T) {
	fc := newTestCheckpoint("Pod", "p0")
	r, c, fexec, _ := newCheckpointReconciler(t, newTestPod("p0", "10.0.0.1", "192.168.0.1"), fc)
	fexec.statusOut = `{"checkpoint_dir": "/checkpoint/rank0", "own_lock": true, ` +
		`"own_lock_age_seconds": 1.0, "gpu_workers_alive": 0, "locks": [], "pause_locks": [], "generation": 1}`

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	// The dump stages overwrite the mirrored one on the way to Completed.
	if got.Status.Pods[0].Stage != StageContainerCheckpointed {
		t.Errorf("stage = %q, want %s", got.Status.Pods[0].Stage, StageContainerCheckpointed)
	}
}

// TestCheckpoint_StatusAfterNoticeLines: the payload prints a notice on stdout
// before the CLI's JSON (seen on the first operator run, 2026-11-01: the
// range-patch notice from sitecustomize). The document still parses.
func TestCheckpoint_StatusAfterNoticeLines(t *testing.T) {
	fc := newTestCheckpoint("Pod", "p0")
	r, c, fexec, _ := newCheckpointReconciler(t, newTestPod("p0", "10.0.0.1", "192.168.0.1"), fc)
	fexec.statusOut = "[FluidCR] FLUIDCR_DISABLE_EPOCH_RANGE_PATCH set; leaving range() unmodified.\n" +
		fcStatusJSON(false, true, 1.0, false)

	got := reconcileCheckpoint(t, r, c)

	if got.Status.Phase != fluidcrv1alpha1.FCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
}
