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

package ctrlapi

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"
)

// listenerHostPort returns the host and port of an httptest server URL.
func listenerHostPort(t *testing.T, rawURL string) (string, int) {
	t.Helper()
	host, portStr, err := net.SplitHostPort(strings.TrimPrefix(rawURL, "http://"))
	if err != nil {
		t.Fatalf("split host port: %v", err)
	}
	port, err := strconv.Atoi(portStr)
	if err != nil {
		t.Fatalf("parse port: %v", err)
	}
	return host, port
}

func TestCheckpointAndResume(t *testing.T) {
	var gotPaths []string
	var gotBodies []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(body, &parsed)
		gotPaths = append(gotPaths, r.URL.Path)
		gotBodies = append(gotBodies, parsed)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"results":{"1234":"checkpoint-ready"}}`))
	}))
	defer srv.Close()

	host, port := listenerHostPort(t, srv.URL)
	c := NewClient()
	ctx := context.Background()

	results, err := c.Checkpoint(ctx, host, port, 2*time.Second)
	if err != nil {
		t.Fatalf("checkpoint: %v", err)
	}
	if results["1234"] != "checkpoint-ready" {
		t.Errorf("results = %v, want 1234=checkpoint-ready", results)
	}
	if _, err := c.Resume(ctx, host, port, 2*time.Second); err != nil {
		t.Fatalf("resume: %v", err)
	}

	if len(gotPaths) != 2 || gotPaths[0] != "/checkpoint" || gotPaths[1] != "/resume" {
		t.Fatalf("paths = %v, want [/checkpoint /resume]", gotPaths)
	}
	for _, b := range gotBodies {
		if all, ok := b["all"].(bool); !ok || !all {
			t.Errorf("request body = %v, want {\"all\":true}", b)
		}
	}
}

func TestCheckpointRanksSendsRankList(t *testing.T) {
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &gotBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"results":{"42":"checkpoint-signalled"}}`))
	}))
	defer srv.Close()

	host, port := listenerHostPort(t, srv.URL)
	results, err := NewClient().CheckpointRanks(context.Background(), host, port, []int32{1, 2}, 2*time.Second)
	if err != nil {
		t.Fatalf("checkpoint ranks: %v", err)
	}
	if results["42"] != "checkpoint-signalled" {
		t.Errorf("results = %v, want 42=checkpoint-signalled", results)
	}
	ranks, ok := gotBody["ranks"].([]any)
	if !ok || len(ranks) != 2 || ranks[0].(float64) != 1 || ranks[1].(float64) != 2 {
		t.Errorf("request body = %v, want {\"ranks\":[1,2]}", gotBody)
	}
	if _, present := gotBody["all"]; present {
		t.Errorf("request body = %v, must not carry 'all' alongside 'ranks'", gotBody)
	}
}

func TestCheckpointRanksRejectsEmptyList(t *testing.T) {
	if _, err := NewClient().CheckpointRanks(context.Background(), "10.0.0.1", 8298, nil, time.Second); err == nil {
		t.Fatal("expected an error for an empty rank list")
	}
}

func TestStatus(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != "/status" {
			t.Errorf("got %s %s, want GET /status", r.Method, r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"checkpoint_dir":"/checkpoint/rank1","own_lock":true,` +
			`"own_pause_lock":false,"gpu_workers_alive":0,"locks":["/checkpoint/rank1/lock"],` +
			`"pause_locks":[],"generation":1786}`))
	}))
	defer srv.Close()

	host, port := listenerHostPort(t, srv.URL)
	st, err := NewClient().Status(context.Background(), host, port, 2*time.Second)
	if err != nil {
		t.Fatalf("status: %v", err)
	}
	if !st.Parked() {
		t.Errorf("Parked() = false for %+v, want true", st)
	}
	if st.CheckpointDir != "/checkpoint/rank1" || st.Generation != 1786 || len(st.Locks) != 1 {
		t.Errorf("status = %+v, want the payload fields parsed", st)
	}
}

func TestStatusNotParkedWhileWorkerHoldsGPU(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"own_lock":true,"gpu_workers_alive":1}`))
	}))
	defer srv.Close()

	host, port := listenerHostPort(t, srv.URL)
	st, err := NewClient().Status(context.Background(), host, port, 2*time.Second)
	if err != nil {
		t.Fatalf("status: %v", err)
	}
	if st.Parked() {
		t.Error("Parked() = true while a worker still holds a GPU, want false")
	}
}

// A pod running a wheel without the endpoint answers 501, which must produce an
// actionable error rather than a generic HTTP failure.
func TestStatusParsesLockAgeStepsAndManifest(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"own_lock":true,"own_lock_age_seconds":12.5,` +
			`"gpu_workers_alive":0,"manifest":{"targets":[1,2]},"own_global_step":14270,` +
			`"checkpoint_steps":{"rank1":14270,"rank2":14270}}`))
	}))
	defer srv.Close()

	host, port := listenerHostPort(t, srv.URL)
	st, err := NewClient().Status(context.Background(), host, port, 2*time.Second)
	if err != nil {
		t.Fatalf("status: %v", err)
	}
	if st.OwnLockAgeSeconds == nil || *st.OwnLockAgeSeconds != 12.5 {
		t.Errorf("OwnLockAgeSeconds = %v, want 12.5", st.OwnLockAgeSeconds)
	}
	if st.OwnGlobalStep == nil || *st.OwnGlobalStep != 14270 {
		t.Errorf("OwnGlobalStep = %v, want 14270", st.OwnGlobalStep)
	}
	if !st.ManifestPresent() {
		t.Error("ManifestPresent() = false, want true")
	}
	if st.CheckpointSteps["rank2"] != 14270 {
		t.Errorf("CheckpointSteps = %v, want rank2 at 14270", st.CheckpointSteps)
	}
}

func TestStatusManifestNullIsAbsent(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"own_lock":false,"manifest":null,"generation":3}`))
	}))
	defer srv.Close()

	host, port := listenerHostPort(t, srv.URL)
	st, err := NewClient().Status(context.Background(), host, port, 2*time.Second)
	if err != nil {
		t.Fatalf("status: %v", err)
	}
	if st.ManifestPresent() {
		t.Error("ManifestPresent() = true for a null manifest, want false")
	}
}

func TestParkedSince(t *testing.T) {
	age := func(secs float64) *float64 { return &secs }
	cases := []struct {
		name    string
		status  Status
		elapsed time.Duration
		want    bool
	}{
		{
			name:    "fresh lock inside the round",
			status:  Status{OwnLock: true, OwnLockAgeSeconds: age(10)},
			elapsed: 60 * time.Second,
			want:    true,
		},
		{
			// The false positive that matters: an abandoned round's lock plus the
			// gap between two workers looks exactly like a park.
			name:    "lock older than the round",
			status:  Status{OwnLock: true, OwnLockAgeSeconds: age(3600)},
			elapsed: 30 * time.Second,
			want:    false,
		},
		{
			name:    "just outside the round but inside the slack",
			status:  Status{OwnLock: true, OwnLockAgeSeconds: age(35)},
			elapsed: 10 * time.Second,
			want:    true,
		},
		{
			name:    "no lock at all",
			status:  Status{OwnLock: false, OwnLockAgeSeconds: nil},
			elapsed: time.Minute,
			want:    false,
		},
		{
			name:    "worker still holds a GPU",
			status:  Status{OwnLock: true, OwnLockAgeSeconds: age(1), GPUWorkersAlive: 1},
			elapsed: time.Minute,
			want:    false,
		},
		{
			// Older wheel with no age field: fall back rather than deadlock.
			name:    "age not reported",
			status:  Status{OwnLock: true},
			elapsed: time.Minute,
			want:    true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.status.ParkedSince(tc.elapsed, 30*time.Second); got != tc.want {
				t.Errorf("ParkedSince = %t, want %t", got, tc.want)
			}
		})
	}
}

func TestStaleState(t *testing.T) {
	clean := &Status{}
	if got := clean.StaleState(); got != "" {
		t.Errorf("StaleState on a clean PVC = %q, want empty", got)
	}
	dirty := &Status{
		Locks:      []string{"/checkpoint/rank1/lock"},
		PauseLocks: []string{"/checkpoint/rank0/pause-lock"},
		Manifest:   json.RawMessage(`{"targets":[1]}`),
	}
	got := dirty.StaleState()
	for _, want := range []string{"rank1/lock", "rank0/pause-lock", "manifest"} {
		if !strings.Contains(got, want) {
			t.Errorf("StaleState = %q, want it to mention %q", got, want)
		}
	}
}

func TestDivergentSteps(t *testing.T) {
	agreed := &Status{CheckpointSteps: map[string]int64{"rank1": 100, "rank2": 100}}
	if got := agreed.DivergentSteps([]string{"rank1", "rank2"}); got != nil {
		t.Errorf("DivergentSteps on agreeing ranks = %v, want nil", got)
	}
	diverged := &Status{CheckpointSteps: map[string]int64{"rank1": 14270, "rank2": 720}}
	if got := diverged.DivergentSteps([]string{"rank1", "rank2"}); len(got) != 2 {
		t.Errorf("DivergentSteps = %v, want both ranks reported", got)
	}
	// A rank that never saved is not a disagreement.
	partial := &Status{CheckpointSteps: map[string]int64{"rank1": 14270}}
	if got := partial.DivergentSteps([]string{"rank1", "rank0"}); got != nil {
		t.Errorf("DivergentSteps with one unknown rank = %v, want nil", got)
	}
}

func TestStatusMissingEndpoint(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNotImplemented)
	}))
	defer srv.Close()

	host, port := listenerHostPort(t, srv.URL)
	_, err := NewClient().Status(context.Background(), host, port, time.Second)
	if err == nil {
		t.Fatal("expected an error on 501")
	}
	if !strings.Contains(err.Error(), "/status endpoint") {
		t.Errorf("error = %q, want it to name the missing endpoint", err)
	}
}

func TestCheckpointServerError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":"boom"}`))
	}))
	defer srv.Close()

	host, port := listenerHostPort(t, srv.URL)
	if _, err := NewClient().Checkpoint(context.Background(), host, port, time.Second); err == nil {
		t.Fatal("expected error on 500 response")
	}
}

func TestSummarizeResults(t *testing.T) {
	if got := SummarizeResults(nil); got != "no workers" {
		t.Errorf("empty: got %q, want 'no workers'", got)
	}
	// Statuses are summarized in alphabetical order.
	got := SummarizeResults(map[string]string{"1": "checkpoint-ready", "2": "checkpoint-ready", "3": "no-such-process"})
	want := "2 checkpoint-ready, 1 no-such-process"
	if got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

// TestStatusParsesStage: the decoded verdict and the fields behind it come
// through, and a wheel without them reads as Unknown rather than "".
func TestStatusParsesStage(t *testing.T) {
	var st Status
	body := `{"checkpoint_dir": "/checkpoint/rank0", "own_lock": false, "gpu_workers_alive": 1,
		"locks": [], "pause_locks": [], "generation": 1,
		"status": "Saving", "detail": "worker 4123 writing latest.pt at step 1200 for 41 s",
		"launcher_stage": "signalled", "worker_stage": "saving", "worker_step": 1200,
		"worker_stage_age_seconds": 41.0}`
	if err := json.Unmarshal([]byte(body), &st); err != nil {
		t.Fatal(err)
	}
	if st.StageWord() != "Saving" || st.LauncherStage != "signalled" || st.WorkerStage != "saving" {
		t.Errorf("parsed %+v", st)
	}
	if st.WorkerStep == nil || *st.WorkerStep != 1200 || st.WorkerStageAgeSeconds == nil || *st.WorkerStageAgeSeconds != 41 {
		t.Errorf("worker step/age not parsed: %+v", st)
	}
	if !strings.Contains(st.StageDetail(), "step 1200") {
		t.Errorf("detail = %q", st.StageDetail())
	}

	var old Status
	if err := json.Unmarshal([]byte(`{"own_lock": true, "gpu_workers_alive": 0}`), &old); err != nil {
		t.Fatal(err)
	}
	if old.StageWord() != StageUnknown {
		t.Errorf("old wheel stage = %q, want %s", old.StageWord(), StageUnknown)
	}
	var none *Status
	if none.StageWord() != StageUnknown || none.StageDetail() != "" {
		t.Errorf("nil status stage = %q detail = %q", none.StageWord(), none.StageDetail())
	}
}
