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
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/record"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	fluidcrv1alpha1 "github.com/lehuannhatrang/fluidcr/operator/api/v1alpha1"
	"github.com/lehuannhatrang/fluidcr/operator/internal/ctrlapi"
)

// fakeTrainingCtrl is an in-memory TrainingCtrlAPI recording every call.
type fakeTrainingCtrl struct {
	mu               sync.Mutex
	checkpointRanks  [][]int32
	checkpointPodIPs []string
	resumeCalls      []string
	statusCalls      []string

	checkpointErr error
	statusErr     error
	// notParked lists pod IPs that report a worker still holding its GPU.
	notParked  map[string]bool
	generation int64

	// lockAgeSeconds is reported as the age of a parked rank's lock. Nil means
	// "not reported", which is what an older in-pod wheel does.
	lockAgeSeconds *float64
	// staleLocks and staleManifest are the leftover coordination state every
	// /status reports, which is what the preflight check looks at.
	staleLocks    []string
	staleManifest bool
	// ownStep maps pod IP -> the step that pod's saved checkpoint holds, and
	// worldSteps is the whole-PVC view every pod reports.
	ownStep    map[string]int64
	worldSteps map[string]int64
}

func (f *fakeTrainingCtrl) CheckpointRanks(_ context.Context, podIP string, _ int, ranks []int32, _ time.Duration) (map[string]string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.checkpointPodIPs = append(f.checkpointPodIPs, podIP)
	f.checkpointRanks = append(f.checkpointRanks, append([]int32(nil), ranks...))
	if f.checkpointErr != nil {
		return nil, f.checkpointErr
	}
	return map[string]string{"42": "checkpoint-signalled"}, nil
}

func (f *fakeTrainingCtrl) Resume(_ context.Context, podIP string, _ int, _ time.Duration) (map[string]string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.resumeCalls = append(f.resumeCalls, podIP)
	return map[string]string{"/checkpoint/rank0/pause-lock": "removed"}, nil
}

func (f *fakeTrainingCtrl) Status(_ context.Context, podIP string, _ int, _ time.Duration) (*ctrlapi.Status, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.statusCalls = append(f.statusCalls, podIP)
	if f.statusErr != nil {
		return nil, f.statusErr
	}
	gen := f.generation
	if gen == 0 {
		gen = 7
	}
	st := &ctrlapi.Status{
		Generation:      gen,
		Locks:           f.staleLocks,
		CheckpointSteps: f.worldSteps,
	}
	if f.staleManifest {
		st.Manifest = json.RawMessage(`{"targets":[1]}`)
	}
	if step, ok := f.ownStep[podIP]; ok {
		st.OwnGlobalStep = &step
	}
	if f.notParked[podIP] {
		st.GPUWorkersAlive = 1
		st.Stage, st.Detail = "Saving", "worker 4123 writing latest.pt at step 1200 for 41 s"
		return st, nil
	}
	st.OwnLock = true
	st.OwnLockAgeSeconds = f.lockAgeSeconds
	st.Stage, st.Detail = "Parked", "lock written 2 s ago, no GPU worker alive"
	return st, nil
}

func (f *fakeTrainingCtrl) snapshot() (checkpoints [][]int32, resumes []string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([][]int32(nil), f.checkpointRanks...), append([]string(nil), f.resumeCalls...)
}

// newRankPod builds a per-rank StatefulSet pod of the DDP example layout.
func newRankPod(rank int32, podIP, hostIP string) *corev1.Pod {
	sts := fmt.Sprintf("fluidcr-ddp-rank%d", rank)
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      sts + "-0",
			Namespace: "default",
			Labels: map[string]string{
				"app":            "fluidcr-ddp-sts",
				DefaultRankLabel: strconv.FormatInt(int64(rank), 10),
			},
			OwnerReferences: []metav1.OwnerReference{{
				APIVersion: "apps/v1",
				Kind:       "StatefulSet",
				Name:       sts,
				UID:        types.UID(sts),
			}},
		},
		Spec: corev1.PodSpec{
			NodeName: fmt.Sprintf("gpu-%d", rank),
			Containers: []corev1.Container{{
				Name: "trainer",
				Env:  []corev1.EnvVar{{Name: EnvCtrlPort, Value: "8298"}},
			}},
		},
		Status: corev1.PodStatus{Phase: corev1.PodRunning, PodIP: podIP, HostIP: hostIP},
	}
}

func newRankStatefulSet(rank int32) *appsv1.StatefulSet {
	one := int32(1)
	name := fmt.Sprintf("fluidcr-ddp-rank%d", rank)
	rankLabels := map[string]string{
		"app":            "fluidcr-ddp-sts",
		DefaultRankLabel: strconv.FormatInt(int64(rank), 10),
	}
	return &appsv1.StatefulSet{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "default"},
		Spec: appsv1.StatefulSetSpec{
			Replicas: &one,
			Selector: &metav1.LabelSelector{MatchLabels: maps.Clone(rankLabels)},
			// The pod template carries what a restore actually inspects before it
			// stages an archive into this resource: the labels the controller
			// discovers pods by, and the container the annotation is keyed to.
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: maps.Clone(rankLabels)},
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{Name: "trainer"}},
				},
			},
		},
	}
}

func newTrainingCheckpoint(ranks ...int32) *fluidcrv1alpha1.TrainingCheckpoint {
	return &fluidcrv1alpha1.TrainingCheckpoint{
		ObjectMeta: metav1.ObjectMeta{Name: "tc", Namespace: "default", Generation: 1},
		Spec: fluidcrv1alpha1.TrainingCheckpointSpec{
			Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "fluidcr-ddp-sts"}},
			Ranks:    ranks,
		},
	}
}

var trainingCheckpointKey = types.NamespacedName{Namespace: "default", Name: "tc"}

// rank0PodName is the survivor pod of the DDP fixture: preferred coordinator for
// a checkpoint and preferred resume target for a restore.
const rank0PodName = "fluidcr-ddp-rank0-0"

// driveTrainingCheckpoint reconciles until a terminal phase. Nothing runs the
// StatefulSet controller in a fake client, so it stands in for it: once a
// StatefulSet is scaled to zero its pod is deleted.
func driveTrainingCheckpoint(t *testing.T, r *TrainingCheckpointReconciler, c client.Client, maxIters int) fluidcrv1alpha1.TrainingCheckpoint {
	t.Helper()
	ctx := context.Background()
	req := reconcile.Request{NamespacedName: trainingCheckpointKey}
	var got fluidcrv1alpha1.TrainingCheckpoint
	for i := 0; i < maxIters; i++ {
		if _, err := r.Reconcile(ctx, req); err != nil {
			t.Fatalf("reconcile iteration %d: %v", i, err)
		}
		if err := c.Get(ctx, req.NamespacedName, &got); err != nil {
			t.Fatalf("get trainingcheckpoint: %v", err)
		}
		if isTrainingCheckpointTerminal(got.Status.Phase) {
			return got
		}
		deleteScaledDownPods(t, c)
	}
	t.Fatalf("workflow did not reach a terminal phase, last phase=%q message=%q", got.Status.Phase, got.Status.Message)
	return got
}

func deleteScaledDownPods(t *testing.T, c client.Client) {
	t.Helper()
	ctx := context.Background()
	var sets appsv1.StatefulSetList
	if err := c.List(ctx, &sets, client.InNamespace("default")); err != nil {
		t.Fatalf("list statefulsets: %v", err)
	}
	for i := range sets.Items {
		sts := &sets.Items[i]
		if sts.Spec.Replicas == nil || *sts.Spec.Replicas != 0 {
			continue
		}
		pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: sts.Name + "-0", Namespace: "default"}}
		if err := c.Delete(ctx, pod); err != nil && !apierrorsIsNotFound(err) {
			t.Fatalf("delete pod %s: %v", pod.Name, err)
		}
	}
}

func apierrorsIsNotFound(err error) bool {
	return err != nil && client.IgnoreNotFound(err) == nil
}

func replicasOf(t *testing.T, c client.Client, name string) int32 {
	t.Helper()
	var sts appsv1.StatefulSet
	if err := c.Get(context.Background(), types.NamespacedName{Namespace: "default", Name: name}, &sts); err != nil {
		t.Fatalf("get statefulset %s: %v", name, err)
	}
	if sts.Spec.Replicas == nil {
		return 1
	}
	return *sts.Spec.Replicas
}

func newTrainingClient(t *testing.T, objs ...client.Object) client.Client {
	t.Helper()
	return fake.NewClientBuilder().WithScheme(newTestScheme(t)).
		WithObjects(objs...).
		WithStatusSubresource(&fluidcrv1alpha1.TrainingCheckpoint{}).
		Build()
}

func TestTrainingCheckpoint_HappyPathTwoRanks(t *testing.T) {
	s := newTestScheme(t)
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1), newRankStatefulSet(2),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		newRankPod(2, "10.0.0.12", "192.168.0.12"),
		newTrainingCheckpoint(1, 2),
	)
	fc := &fakeTrainingCtrl{}
	fk := &fakeKubelet{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: fk}

	got := driveTrainingCheckpoint(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	checkpoints, resumes := fc.snapshot()
	if len(checkpoints) != 1 {
		t.Fatalf("got %d coordinated checkpoint calls, want exactly 1: %v", len(checkpoints), checkpoints)
	}
	if len(checkpoints[0]) != 2 || checkpoints[0][0] != 1 || checkpoints[0][1] != 2 {
		t.Errorf("checkpoint ranks = %v, want [1 2] in one call", checkpoints[0])
	}
	if len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none: a completed round leaves the world paused", resumes)
	}
	// The survivor is the preferred coordinator, and it is never scaled down.
	if got.Status.CoordinatorPod != rank0PodName {
		t.Errorf("coordinator = %q, want the rank-0 survivor", got.Status.CoordinatorPod)
	}
	if n := fk.count(); n != 2 {
		t.Errorf("CRIU checkpoint calls = %d, want 2", n)
	}
	if got.Status.MigrationGeneration != 7 {
		t.Errorf("migration generation = %d, want 7", got.Status.MigrationGeneration)
	}
	if len(got.Status.Ranks) != 2 {
		t.Fatalf("got %d rank statuses, want 2", len(got.Status.Ranks))
	}
	for _, rs := range got.Status.Ranks {
		if rs.Phase != fluidcrv1alpha1.RankPhaseScaledDown {
			t.Errorf("rank %d phase = %q, want ScaledDown", rs.Rank, rs.Phase)
		}
		if rs.ArchivePath == "" || rs.CheckpointTime == nil {
			t.Errorf("rank %d archive = %q time = %v, want both set", rs.Rank, rs.ArchivePath, rs.CheckpointTime)
		}
		// A restore needs all four to reschedule the rank onto its archive.
		if rs.NodeName == "" || rs.StatefulSetName == "" || rs.ContainerName == "" || rs.PodName == "" {
			t.Errorf("rank %d identity incomplete: %+v", rs.Rank, rs)
		}
	}
	if r0 := replicasOf(t, c, "fluidcr-ddp-rank0"); r0 != 1 {
		t.Errorf("survivor replicas = %d, want 1", r0)
	}
	for _, name := range []string{"fluidcr-ddp-rank1", "fluidcr-ddp-rank2"} {
		if n := replicasOf(t, c, name); n != 0 {
			t.Errorf("%s replicas = %d, want 0", name, n)
		}
	}
}

// The coordinated call advances the shared migration generation, so it must be
// declared exactly once no matter how often the controller reconciles.
func TestTrainingCheckpoint_CheckpointDeclaredOnlyOnce(t *testing.T) {
	s := newTestScheme(t)
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		newTrainingCheckpoint(1),
	)
	fc := &fakeTrainingCtrl{notParked: map[string]bool{"10.0.0.11": true}}
	fk := &fakeKubelet{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: fk}

	ctx := context.Background()
	req := reconcile.Request{NamespacedName: trainingCheckpointKey}
	for i := 0; i < 5; i++ {
		if _, err := r.Reconcile(ctx, req); err != nil {
			t.Fatalf("reconcile iteration %d: %v", i, err)
		}
	}

	checkpoints, _ := fc.snapshot()
	if len(checkpoints) != 1 {
		t.Fatalf("got %d coordinated checkpoint calls across 5 reconciles, want 1", len(checkpoints))
	}
	var got fluidcrv1alpha1.TrainingCheckpoint
	if err := c.Get(ctx, trainingCheckpointKey, &got); err != nil {
		t.Fatalf("get trainingcheckpoint: %v", err)
	}
	if got.Status.Phase != fluidcrv1alpha1.TCPhaseWaitingForPark {
		t.Errorf("phase = %q, want WaitingForPark", got.Status.Phase)
	}
	if n := fk.count(); n != 0 {
		t.Errorf("CRIU checkpoint calls = %d, want 0 while the rank still holds its GPU", n)
	}
}

// parkTimeoutCheckpoint builds a round that has been waiting for a park that is
// never going to happen.
func parkTimeoutCheckpoint() *fluidcrv1alpha1.TrainingCheckpoint {
	tc := newTrainingCheckpoint(1)
	tc.Spec.ParkTimeoutSeconds = 1
	tc.Status = fluidcrv1alpha1.TrainingCheckpointStatus{
		Phase:                      fluidcrv1alpha1.TCPhaseWaitingForPark,
		ObservedGeneration:         1,
		CoordinatorPod:             rank0PodName,
		AppCheckpointRequestedTime: &metav1.Time{Time: time.Now().Add(-time.Minute)},
	}
	return tc
}

// The default: a failure is reported and nothing is touched. Resuming is global
// and irreversible, so the controller does not do it on a guess -- the survivors
// keep their VRAM and the operator decides.
func TestTrainingCheckpoint_ParkTimeoutLeavesTheWorldPaused(t *testing.T) {
	s := newTestScheme(t)
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		parkTimeoutCheckpoint(),
	)
	fc := &fakeTrainingCtrl{notParked: map[string]bool{"10.0.0.11": true}}
	fk := &fakeKubelet{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: fk}

	got := driveTrainingCheckpoint(t, r, c, 4)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none: the world is left paused by default", resumes)
	}
	// A failure that leaves the world paused has to say how to release it.
	if !strings.Contains(got.Status.Message, "resume --all") {
		t.Errorf("message = %q, want the resume command in it", got.Status.Message)
	}
	if n := fk.count(); n != 0 {
		t.Errorf("CRIU checkpoint calls = %d, want 0", n)
	}
	if n := replicasOf(t, c, "fluidcr-ddp-rank1"); n != 1 {
		t.Errorf("rank1 replicas = %d, want 1: nothing may be scaled down on failure", n)
	}
}

// resumeOnFailure: true opts back into the rollback, through a survivor.
func TestTrainingCheckpoint_ParkTimeoutRollsBackWhenAsked(t *testing.T) {
	s := newTestScheme(t)
	tc := parkTimeoutCheckpoint()
	resume := true
	tc.Spec.ResumeOnFailure = &resume
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		tc,
	)
	fc := &fakeTrainingCtrl{notParked: map[string]bool{"10.0.0.11": true}}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: &fakeKubelet{}}

	got := driveTrainingCheckpoint(t, r, c, 4)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	_, resumes := fc.snapshot()
	if len(resumes) != 1 || resumes[0] != "10.0.0.10" {
		t.Errorf("resume calls = %v, want one rollback via the survivor", resumes)
	}
}

// One failed CRIU dump invalidates the whole round: a half-migrated rank set is
// not recoverable, so no rank is scaled down. The world stays paused -- the
// archives and the survivors' VRAM are both intact, so the round can be retried
// once the cause (an expired token, a node without CRIU) is fixed.
func TestTrainingCheckpoint_CRIUFailureIsAllOrNothing(t *testing.T) {
	s := newTestScheme(t)
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1), newRankStatefulSet(2),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		newRankPod(2, "10.0.0.12", "192.168.0.12"),
		newTrainingCheckpoint(1, 2),
	)
	fc := &fakeTrainingCtrl{}
	fk := &fakeKubelet{err: map[string]error{"fluidcr-ddp-rank2-0": fmt.Errorf("criu dump failed")}}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: fk}

	got := driveTrainingCheckpoint(t, r, c, 6)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseFailed {
		t.Fatalf("phase = %q, want Failed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none: the world is left paused by default", resumes)
	}
	for _, name := range []string{"fluidcr-ddp-rank1", "fluidcr-ddp-rank2"} {
		if n := replicasOf(t, c, name); n != 1 {
			t.Errorf("%s replicas = %d, want 1: no rank may be freed when one dump fails", name, n)
		}
	}
}

// With every rank targeted there is no survivor, so the lowest target has to
// serve as coordinator.
func TestTrainingCheckpoint_CoordinatorFallsBackToTarget(t *testing.T) {
	s := newTestScheme(t)
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		newTrainingCheckpoint(0, 1),
	)
	fc := &fakeTrainingCtrl{}
	fk := &fakeKubelet{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: fk}

	got := driveTrainingCheckpoint(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if got.Status.CoordinatorPod != rank0PodName {
		t.Errorf("coordinator = %q, want the lowest-numbered target", got.Status.CoordinatorPod)
	}
}

func TestTrainingCheckpoint_CoordinatorRankOverride(t *testing.T) {
	s := newTestScheme(t)
	tc := newTrainingCheckpoint(1)
	rank2 := int32(2)
	tc.Spec.CoordinatorRank = &rank2
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1), newRankStatefulSet(2),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		newRankPod(2, "10.0.0.12", "192.168.0.12"),
		tc,
	)
	fc := &fakeTrainingCtrl{}
	fk := &fakeKubelet{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: fk}

	got := driveTrainingCheckpoint(t, r, c, 10)

	if got.Status.CoordinatorPod != "fluidcr-ddp-rank2-0" {
		t.Errorf("coordinator = %q, want the pod named by spec.coordinatorRank", got.Status.CoordinatorPod)
	}
	if got.Status.Phase != fluidcrv1alpha1.TCPhaseCompleted {
		t.Errorf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
}

func TestTrainingCheckpoint_ScaleDownDisabled(t *testing.T) {
	s := newTestScheme(t)
	tc := newTrainingCheckpoint(1)
	noScale := false
	tc.Spec.ScaleDown = &noScale
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		tc,
	)
	fc := &fakeTrainingCtrl{}
	fk := &fakeKubelet{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: fk}

	got := driveTrainingCheckpoint(t, r, c, 6)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if n := replicasOf(t, c, "fluidcr-ddp-rank1"); n != 1 {
		t.Errorf("rank1 replicas = %d, want 1 when scaleDown is disabled", n)
	}
	if len(got.Status.Ranks) != 1 || got.Status.Ranks[0].Phase != fluidcrv1alpha1.RankPhaseContainerCheckpointed {
		t.Errorf("rank phase = %+v, want ContainerCheckpointed", got.Status.Ranks)
	}
}

func TestTrainingCheckpoint_WaitsForMissingRank(t *testing.T) {
	s := newTestScheme(t)
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		newTrainingCheckpoint(1, 2),
	)
	fc := &fakeTrainingCtrl{}
	fk := &fakeKubelet{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: fk}

	ctx := context.Background()
	req := reconcile.Request{NamespacedName: trainingCheckpointKey}
	for i := 0; i < 3; i++ {
		if _, err := r.Reconcile(ctx, req); err != nil {
			t.Fatalf("reconcile iteration %d: %v", i, err)
		}
	}

	var got fluidcrv1alpha1.TrainingCheckpoint
	if err := c.Get(ctx, trainingCheckpointKey, &got); err != nil {
		t.Fatalf("get trainingcheckpoint: %v", err)
	}
	if got.Status.Phase != fluidcrv1alpha1.TCPhasePending {
		t.Errorf("phase = %q, want Pending while rank 2 has no pod", got.Status.Phase)
	}
	if checkpoints, _ := fc.snapshot(); len(checkpoints) != 0 {
		t.Errorf("checkpoint calls = %v, want none until every target rank is present", checkpoints)
	}
}

// A round that never got past waiting has committed nothing, so a new spec has
// to start from a clean status. Carrying the old one over leaves status.ranks
// holding a rank the new spec never asked for, and once the round IS declared
// effectiveRanks reads its target set from status -- so the phantom rank keeps
// the round waiting for a pod that is never going to appear, for ever.
func TestTrainingCheckpoint_SpecChangeBeforeDeclarationDropsStaleRanks(t *testing.T) {
	s := newTestScheme(t)
	tc := newTrainingCheckpoint(1, 2)
	tc.Generation = 2
	tc.Status = fluidcrv1alpha1.TrainingCheckpointStatus{
		Phase:              fluidcrv1alpha1.TCPhasePending,
		ObservedGeneration: 1,
		Message:            "waiting for Running pod(s) labelled fluidcr-rank: rank 99",
		Ranks: []fluidcrv1alpha1.RankCheckpointStatus{
			{Rank: 99, Phase: fluidcrv1alpha1.RankPhasePending},
		},
	}
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1), newRankStatefulSet(2),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		newRankPod(2, "10.0.0.12", "192.168.0.12"),
		tc,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: &fakeKubelet{}}

	got := driveTrainingCheckpoint(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseCompleted {
		t.Fatalf("phase = %q message = %q, want Completed", got.Status.Phase, got.Status.Message)
	}
	for _, rs := range got.Status.Ranks {
		if rs.Rank == 99 {
			t.Errorf("status.ranks = %+v, want rank 99 gone with the spec that asked for it", got.Status.Ranks)
		}
	}
}

// deletedMidRoundCheckpoint is a round that is removed while the world is parked.
func deletedMidRoundCheckpoint() *fluidcrv1alpha1.TrainingCheckpoint {
	tc := newTrainingCheckpoint(1)
	tc.Finalizers = []string{TrainingCheckpointFinalizer}
	tc.DeletionTimestamp = &metav1.Time{Time: time.Now()}
	tc.Status = fluidcrv1alpha1.TrainingCheckpointStatus{
		Phase:                      fluidcrv1alpha1.TCPhaseWaitingForPark,
		AppCheckpointRequestedTime: &metav1.Time{Time: time.Now()},
	}
	return tc
}

// Deleting the object is not the same statement as "put the job back to work",
// so by default the locks outlive it and the finalizer only gets out of the way.
func TestTrainingCheckpoint_DeleteMidRoundDoesNotResumeByDefault(t *testing.T) {
	s := newTestScheme(t)
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		deletedMidRoundCheckpoint(),
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: &fakeKubelet{}}

	if _, err := r.Reconcile(context.Background(), reconcile.Request{NamespacedName: trainingCheckpointKey}); err != nil {
		t.Fatalf("reconcile: %v", err)
	}

	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none on delete by default", resumes)
	}
	// The finalizer must still come off, or the object is undeletable.
	var got fluidcrv1alpha1.TrainingCheckpoint
	err := c.Get(context.Background(), trainingCheckpointKey, &got)
	if err == nil && len(got.Finalizers) != 0 {
		t.Errorf("finalizers = %v, want the finalizer removed", got.Finalizers)
	}
}

func TestTrainingCheckpoint_DeleteMidRoundResumesWhenAsked(t *testing.T) {
	s := newTestScheme(t)
	tc := deletedMidRoundCheckpoint()
	resume := true
	tc.Spec.ResumeOnFailure = &resume
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		tc,
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: &fakeKubelet{}}

	if _, err := r.Reconcile(context.Background(), reconcile.Request{NamespacedName: trainingCheckpointKey}); err != nil {
		t.Fatalf("reconcile: %v", err)
	}

	if _, resumes := fc.snapshot(); len(resumes) != 1 {
		t.Errorf("resume calls = %v, want one best-effort resume on delete", resumes)
	}
}

// A completed round intentionally leaves the world paused for a restore to pick
// up, so deleting the resource must not resume anything.
func TestTrainingCheckpoint_DeleteAfterCompletionDoesNotResume(t *testing.T) {
	s := newTestScheme(t)
	tc := newTrainingCheckpoint(1)
	tc.Finalizers = []string{TrainingCheckpointFinalizer}
	tc.DeletionTimestamp = &metav1.Time{Time: time.Now()}
	tc.Status = fluidcrv1alpha1.TrainingCheckpointStatus{
		Phase:                      fluidcrv1alpha1.TCPhaseCompleted,
		AppCheckpointRequestedTime: &metav1.Time{Time: time.Now()},
	}
	c := newTrainingClient(t, newRankPod(0, "10.0.0.10", "192.168.0.10"), tc)
	fc := &fakeTrainingCtrl{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: &fakeKubelet{}}

	if _, err := r.Reconcile(context.Background(), reconcile.Request{NamespacedName: trainingCheckpointKey}); err != nil {
		t.Fatalf("reconcile: %v", err)
	}

	if _, resumes := fc.snapshot(); len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none after a completed round", resumes)
	}
}

// ---- preflight: leftover state on the shared PVC ----

// The dangerous case, not merely the untidy one: a lock from an abandoned round
// looks exactly like a rank parking for this one, so the park barrier would pass
// immediately and the CRIU dump would capture a container that never stopped.
func TestTrainingCheckpoint_PreflightRejectsLeftoverState(t *testing.T) {
	s := newTestScheme(t)
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		newTrainingCheckpoint(1),
	)
	fc := &fakeTrainingCtrl{staleLocks: []string{"/checkpoint/rank1/lock"}, staleManifest: true}
	fk := &fakeKubelet{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: fk}

	got := driveTrainingCheckpoint(t, r, c, 4)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	checkpoints, resumes := fc.snapshot()
	if len(checkpoints) != 0 {
		t.Errorf("checkpoint calls = %v, want none: the round was never declared", checkpoints)
	}
	// Critical: those locks may belong to a round someone else is running. Clearing
	// them would sabotage it, so a preflight failure must never resume.
	if len(resumes) != 0 {
		t.Errorf("resume calls = %v, want none: the controller must not clear locks it did not create", resumes)
	}
	if n := fk.count(); n != 0 {
		t.Errorf("CRIU checkpoint calls = %d, want 0", n)
	}
	if !strings.Contains(got.Status.PreflightResult, "rank1/lock") ||
		!strings.Contains(got.Status.PreflightResult, "resume --all") {
		t.Errorf("preflightResult = %q, want the leftover paths and how to clear them", got.Status.PreflightResult)
	}
}

func TestTrainingCheckpoint_PreflightWarnProceeds(t *testing.T) {
	s := newTestScheme(t)
	tc := newTrainingCheckpoint(1)
	tc.Spec.PreflightPolicy = fluidcrv1alpha1.GuardPolicyWarn
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		tc,
	)
	fc := &fakeTrainingCtrl{staleLocks: []string{"/checkpoint/rank1/lock"}}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: &fakeKubelet{}}

	got := driveTrainingCheckpoint(t, r, c, 8)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if !strings.HasPrefix(got.Status.PreflightResult, "warned:") {
		t.Errorf("preflightResult = %q, want it to record what was tolerated", got.Status.PreflightResult)
	}
}

func TestTrainingCheckpoint_PreflightSkipped(t *testing.T) {
	s := newTestScheme(t)
	tc := newTrainingCheckpoint(1)
	tc.Spec.PreflightPolicy = fluidcrv1alpha1.GuardPolicySkip
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		tc,
	)
	fc := &fakeTrainingCtrl{staleLocks: []string{"/checkpoint/rank1/lock"}}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: &fakeKubelet{}}

	got := driveTrainingCheckpoint(t, r, c, 8)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if !strings.Contains(got.Status.PreflightResult, "skipped") {
		t.Errorf("preflightResult = %q, want it to say the check was skipped", got.Status.PreflightResult)
	}
}

func TestTrainingCheckpoint_PreflightPassesOnACleanPVC(t *testing.T) {
	s := newTestScheme(t)
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		newTrainingCheckpoint(1),
	)
	fc := &fakeTrainingCtrl{generation: 42}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: &fakeKubelet{}}

	got := driveTrainingCheckpoint(t, r, c, 8)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if !strings.Contains(got.Status.PreflightResult, "clean") {
		t.Errorf("preflightResult = %q, want it to record a clean PVC", got.Status.PreflightResult)
	}
	if got.Status.MigrationGeneration != 42 {
		t.Errorf("migrationGeneration = %d, want the generation observed at preflight", got.Status.MigrationGeneration)
	}
}

// ---- park freshness ----

// Even with preflight skipped, a lock older than the round is not this round's
// park. Accepting it is the false positive that dumps a training container.
func TestTrainingCheckpoint_StaleLockIsNotAPark(t *testing.T) {
	s := newTestScheme(t)
	tc := newTrainingCheckpoint(1)
	tc.Spec.PreflightPolicy = fluidcrv1alpha1.GuardPolicySkip
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		tc,
	)
	// A lock written an hour ago, and no worker holding a GPU: byte-for-byte what
	// a parked rank reports.
	fc := &fakeTrainingCtrl{
		lockAgeSeconds: ptrTo(3600.0),
		staleLocks:     []string{"/checkpoint/rank1/lock"},
	}
	fk := &fakeKubelet{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: fk}

	ctx := context.Background()
	req := reconcile.Request{NamespacedName: trainingCheckpointKey}
	for i := 0; i < 4; i++ {
		if _, err := r.Reconcile(ctx, req); err != nil {
			t.Fatalf("reconcile iteration %d: %v", i, err)
		}
	}

	var got fluidcrv1alpha1.TrainingCheckpoint
	if err := c.Get(ctx, trainingCheckpointKey, &got); err != nil {
		t.Fatalf("get trainingcheckpoint: %v", err)
	}
	if got.Status.Phase != fluidcrv1alpha1.TCPhaseWaitingForPark {
		t.Errorf("phase = %q, want WaitingForPark: the stale lock must not count", got.Status.Phase)
	}
	if n := fk.count(); n != 0 {
		t.Errorf("CRIU checkpoint calls = %d, want 0 while only a stale lock exists", n)
	}
	if !strings.Contains(got.Status.Message, "predates this round") {
		t.Errorf("message = %q, want it to explain the ignored lock", got.Status.Message)
	}
}

func TestTrainingCheckpoint_FreshLockCountsAsPark(t *testing.T) {
	s := newTestScheme(t)
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		newTrainingCheckpoint(1),
	)
	fc := &fakeTrainingCtrl{lockAgeSeconds: ptrTo(3.0)}
	fk := &fakeKubelet{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: fk}

	got := driveTrainingCheckpoint(t, r, c, 8)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	if n := fk.count(); n != 1 {
		t.Errorf("CRIU checkpoint calls = %d, want 1", n)
	}
}

// ---- consistency inputs recorded for the restore ----

func TestTrainingCheckpoint_RecordsStepAndSurvivors(t *testing.T) {
	s := newTestScheme(t)
	survivor := newRankPod(0, "10.0.0.10", "192.168.0.10")
	survivor.UID = types.UID("survivor-uid")
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1), newRankStatefulSet(2),
		survivor,
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		newRankPod(2, "10.0.0.12", "192.168.0.12"),
		newTrainingCheckpoint(1, 2),
	)
	fc := &fakeTrainingCtrl{ownStep: map[string]int64{"10.0.0.11": 14270, "10.0.0.12": 14270}}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: &fakeKubelet{}}

	got := driveTrainingCheckpoint(t, r, c, 10)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	for _, rs := range got.Status.Ranks {
		if rs.GlobalStep == nil || *rs.GlobalStep != 14270 {
			t.Errorf("rank %d globalStep = %v, want 14270", rs.Rank, rs.GlobalStep)
		}
	}
	if len(got.Status.Survivors) != 1 {
		t.Fatalf("survivors = %+v, want exactly rank 0", got.Status.Survivors)
	}
	sv := got.Status.Survivors[0]
	if sv.Rank != 0 || sv.PodName != rank0PodName || sv.PodUID != "survivor-uid" {
		t.Errorf("survivor = %+v, want rank 0 recorded by pod identity", sv)
	}
}

func TestGuardPolicyDefaultsToEnforce(t *testing.T) {
	if got := guardPolicy(""); got != fluidcrv1alpha1.GuardPolicyEnforce {
		t.Errorf("guardPolicy(\"\") = %q, want Enforce: a safety check must not disable itself", got)
	}
	for _, p := range []fluidcrv1alpha1.GuardPolicy{
		fluidcrv1alpha1.GuardPolicyWarn, fluidcrv1alpha1.GuardPolicySkip,
	} {
		if got := guardPolicy(p); got != p {
			t.Errorf("guardPolicy(%q) = %q, want it preserved", p, got)
		}
	}
	if got := guardPolicy("nonsense"); got != fluidcrv1alpha1.GuardPolicyEnforce {
		t.Errorf("guardPolicy(nonsense) = %q, want Enforce", got)
	}
}

func TestStatusTimeoutFromSpec(t *testing.T) {
	tc := newTrainingCheckpoint(1)
	if got := statusTimeout(tc); got != defaultStatusTimeoutSecs*time.Second {
		t.Errorf("statusTimeout default = %s, want %ds", got, defaultStatusTimeoutSecs)
	}
	tc.Spec.StatusTimeoutSeconds = 5
	if got := statusTimeout(tc); got != 5*time.Second {
		t.Errorf("statusTimeout override = %s, want 5s", got)
	}
}

func TestTrainingCheckpoint_MissingStatefulSetOwnerFails(t *testing.T) {
	s := newTestScheme(t)
	pod := newRankPod(1, "10.0.0.11", "192.168.0.11")
	pod.OwnerReferences = nil
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankPod(0, "10.0.0.10", "192.168.0.10"),
		pod, newTrainingCheckpoint(1),
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: &fakeKubelet{}}

	got := driveTrainingCheckpoint(t, r, c, 4)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseFailed {
		t.Fatalf("phase = %q, want Failed", got.Status.Phase)
	}
	if checkpoints, _ := fc.snapshot(); len(checkpoints) != 0 {
		t.Errorf("checkpoint calls = %v, want none: the configuration error is caught first", checkpoints)
	}
}

// ---------------------------------------------------------------------------
// spec.allRanks -- "every rank of the world", resolved at round time
// ---------------------------------------------------------------------------

func newAllRanksCheckpoint() *fluidcrv1alpha1.TrainingCheckpoint {
	tc := newTrainingCheckpoint()
	all := true
	tc.Spec.AllRanks = &all
	return tc
}

// A full checkpoint: every rank saves and exits, nothing survives holding VRAM.
func TestTrainingCheckpoint_AllRanksExpandsToTheWholeWorld(t *testing.T) {
	s := newTestScheme(t)
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1), newRankStatefulSet(2),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		newRankPod(2, "10.0.0.12", "192.168.0.12"),
		newAllRanksCheckpoint(),
	)
	fc := &fakeTrainingCtrl{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: &fakeKubelet{}}

	got := driveTrainingCheckpoint(t, r, c, 12)

	if got.Status.Phase != fluidcrv1alpha1.TCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	// The expanded list is what the in-pod handler is sent, and an exhaustive
	// list is what makes it treat the round as a full checkpoint.
	checkpoints, _ := fc.snapshot()
	if len(checkpoints) != 1 {
		t.Fatalf("checkpoint calls = %d, want exactly one", len(checkpoints))
	}
	if want := []int32{0, 1, 2}; !slices.Equal(checkpoints[0], want) {
		t.Errorf("declared ranks = %v, want %v", checkpoints[0], want)
	}
	if n := len(got.Status.Survivors); n != 0 {
		t.Errorf("survivors = %d, want 0: a full checkpoint leaves nothing holding VRAM", n)
	}
	if !strings.Contains(got.Status.Message, "full checkpoint") {
		t.Errorf("message = %q, want it to name the round a full checkpoint", got.Status.Message)
	}
	for _, name := range []string{"fluidcr-ddp-rank0", "fluidcr-ddp-rank1", "fluidcr-ddp-rank2"} {
		if n := replicasOf(t, c, name); n != 0 {
			t.Errorf("%s replicas = %d, want 0", name, n)
		}
	}
}

// Expanding an empty world would declare a round that targets nothing, so the
// resource waits instead.
func TestTrainingCheckpoint_AllRanksWaitsForPods(t *testing.T) {
	s := newTestScheme(t)
	c := newTrainingClient(t, newRankStatefulSet(0), newAllRanksCheckpoint())
	fc := &fakeTrainingCtrl{}
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: &fakeKubelet{}}

	ctx := context.Background()
	req := reconcile.Request{NamespacedName: trainingCheckpointKey}
	for range 2 {
		if _, err := r.Reconcile(ctx, req); err != nil {
			t.Fatalf("reconcile: %v", err)
		}
	}
	var got fluidcrv1alpha1.TrainingCheckpoint
	if err := c.Get(ctx, trainingCheckpointKey, &got); err != nil {
		t.Fatalf("get trainingcheckpoint: %v", err)
	}

	if got.Status.Phase != fluidcrv1alpha1.TCPhasePending {
		t.Errorf("phase = %q, want Pending with no pods to expand", got.Status.Phase)
	}
	if checkpoints, _ := fc.snapshot(); len(checkpoints) != 0 {
		t.Errorf("checkpoint calls = %v, want none", checkpoints)
	}
}

func TestEffectiveRanks(t *testing.T) {
	world := map[int32]*corev1.Pod{
		2: newRankPod(2, "10.0.0.12", "192.168.0.12"),
		0: newRankPod(0, "10.0.0.10", "192.168.0.10"),
		1: newRankPod(1, "10.0.0.11", "192.168.0.11"),
	}
	declared := func(tc *fluidcrv1alpha1.TrainingCheckpoint, ranks ...int32) *fluidcrv1alpha1.TrainingCheckpoint {
		now := metav1.Now()
		tc.Status.AppCheckpointRequestedTime = &now
		for _, rank := range ranks {
			tc.Status.Ranks = append(tc.Status.Ranks, fluidcrv1alpha1.RankCheckpointStatus{Rank: rank})
		}
		return tc
	}

	tests := []struct {
		name  string
		tc    *fluidcrv1alpha1.TrainingCheckpoint
		world map[int32]*corev1.Pod
		want  []int32
	}{
		{"explicit ranks are taken literally", newTrainingCheckpoint(1, 2), world, []int32{1, 2}},
		{"allRanks expands from discovery, sorted", newAllRanksCheckpoint(), world, []int32{0, 1, 2}},
		{"allRanks with no pods yet", newAllRanksCheckpoint(), map[int32]*corev1.Pod{}, nil},
		{"neither is never read as all", newTrainingCheckpoint(), world, nil},
		// The set the round was declared with outranks anything derived later: a
		// rank that has already saved and exited still needs its dump and its
		// scale-down, even though its pod is gone from discovery.
		{
			name:  "a declared set survives a pod disappearing",
			tc:    declared(newAllRanksCheckpoint(), 0, 1, 2),
			world: map[int32]*corev1.Pod{0: world[0]},
			want:  []int32{0, 1, 2},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := effectiveRanks(tt.tc, tt.world); !slices.Equal(got, tt.want) {
				t.Errorf("effectiveRanks = %v, want %v", got, tt.want)
			}
		})
	}
}

// TestTrainingCheckpoint_StageMirroredPerRank: each target rank's stage is
// copied into its rank status on every park poll and announced once per
// change, and the controller marks the CRIU dump itself.
func TestTrainingCheckpoint_StageMirroredPerRank(t *testing.T) {
	s := newTestScheme(t)
	c := newTrainingClient(t,
		newRankStatefulSet(0), newRankStatefulSet(1), newRankStatefulSet(2),
		newRankPod(0, "10.0.0.10", "192.168.0.10"),
		newRankPod(1, "10.0.0.11", "192.168.0.11"),
		newRankPod(2, "10.0.0.12", "192.168.0.12"),
		newTrainingCheckpoint(1, 2),
	)
	fc := &fakeTrainingCtrl{notParked: map[string]bool{"10.0.0.11": true}}
	fk := &fakeKubelet{}
	rec := record.NewFakeRecorder(64)
	r := &TrainingCheckpointReconciler{Client: c, Scheme: s, CtrlClient: fc, KubeletClient: fk, Recorder: rec}

	// Rank 1 is still saving: the round waits, and its status says so.
	ctx := context.Background()
	req := reconcile.Request{NamespacedName: trainingCheckpointKey}
	var got fluidcrv1alpha1.TrainingCheckpoint
	for i := 0; i < 4; i++ {
		if _, err := r.Reconcile(ctx, req); err != nil {
			t.Fatalf("reconcile iteration %d: %v", i, err)
		}
		if err := c.Get(ctx, req.NamespacedName, &got); err != nil {
			t.Fatalf("get trainingcheckpoint: %v", err)
		}
	}
	if got.Status.Phase != fluidcrv1alpha1.TCPhaseWaitingForPark {
		t.Fatalf("phase = %q, want WaitingForPark while rank 1 saves (message: %s)", got.Status.Phase, got.Status.Message)
	}
	stageOf := func(tc fluidcrv1alpha1.TrainingCheckpoint, rank int32) (string, string) {
		for _, rs := range tc.Status.Ranks {
			if rs.Rank == rank {
				return rs.Stage, rs.StageDetail
			}
		}
		t.Fatalf("rank %d has no status", rank)
		return "", ""
	}
	if st, _ := stageOf(got, 1); st != "Saving" {
		t.Errorf("rank 1 stage = %q, want Saving", st)
	}
	if st, _ := stageOf(got, 2); st != "Parked" {
		t.Errorf("rank 2 stage = %q, want Parked", st)
	}

	// Rank 1 parks; the round runs to the end.
	fc.mu.Lock()
	fc.notParked = nil
	fc.mu.Unlock()
	got = driveTrainingCheckpoint(t, r, c, 10)
	if got.Status.Phase != fluidcrv1alpha1.TCPhaseCompleted {
		t.Fatalf("phase = %q, want Completed (message: %s)", got.Status.Phase, got.Status.Message)
	}
	for _, rank := range []int32{1, 2} {
		if st, _ := stageOf(got, rank); st != StageContainerCheckpointed {
			t.Errorf("rank %d stage = %q, want %s after the dump", rank, st, StageContainerCheckpointed)
		}
	}

	var rank1 []string
	for _, e := range drainEvents(rec) {
		if strings.Contains(e, stageEventReason) && strings.Contains(e, "rank 1 (") {
			rank1 = append(rank1, e)
		}
	}
	want := []string{"Saving", "Parked", StageContainerCheckpointing, StageContainerCheckpointed}
	if len(rank1) != len(want) {
		t.Fatalf("rank 1 stage events = %v, want one per change %v", rank1, want)
	}
	for i, w := range want {
		if !strings.Contains(rank1[i], ": "+w) {
			t.Errorf("rank 1 event %d = %q, want %s", i, rank1[i], w)
		}
	}
}
