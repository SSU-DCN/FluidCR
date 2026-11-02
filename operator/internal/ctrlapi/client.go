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

// Package ctrlapi provides a client for the in-pod FluidCR control API exposed
// by the launcher (see fluidcr/ctrl.py). It triggers application-level
// checkpoints and releases checkpoint locks (resume).
package ctrlapi

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"
)

// DefaultCtrlPort is the default in-pod control-API port (FLUIDCR_CTRL_PORT).
const DefaultCtrlPort = 8298

// Client talks to the in-pod FluidCR control API over the pod IP.
type Client struct {
	httpClient *http.Client
}

// NewClient returns a control-API client.
func NewClient() *Client {
	return &Client{httpClient: &http.Client{}}
}

// allRequest is the request body that targets every GPU-using worker in the pod.
type allRequest struct {
	All bool `json:"all"`
}

// ranksRequest is the request body that declares a partial-migration target set:
// the listed ranks free their GPU, the rest keep their VRAM and continue.
type ranksRequest struct {
	Ranks []int32 `json:"ranks"`
}

// response models the control-API JSON response.
type response struct {
	Results map[string]string `json:"results"`
	Error   string            `json:"error"`
}

// Status is the snapshot returned by GET /status (see fluidcr/ctrl.py
// status_snapshot). OwnLock together with GPUWorkersAlive == 0 is the signal
// that this rank saved its state, freed its VRAM and its launcher is parked at
// the lock, which is the only safe moment to take a CRIU checkpoint.
type Status struct {
	// CheckpointDir is the directory holding this rank's lock files, or empty
	// when the pod runs in single-pod mode.
	CheckpointDir string `json:"checkpoint_dir"`
	// OwnLock reports whether this rank's own lock file exists.
	OwnLock bool `json:"own_lock"`
	// OwnLockAgeSeconds is how long ago that lock was written, or nil when there
	// is no lock. Reported as an age so no clock has to agree with any other.
	OwnLockAgeSeconds *float64 `json:"own_lock_age_seconds"`
	// OwnPauseLock reports whether this rank is parked as a survivor.
	OwnPauseLock bool `json:"own_pause_lock"`
	// GPUWorkersAlive counts live worker processes still holding a GPU fd.
	GPUWorkersAlive int `json:"gpu_workers_alive"`
	// Locks and PauseLocks are every such file visible from this pod, which on
	// a shared PVC covers the whole world.
	Locks      []string `json:"locks"`
	PauseLocks []string `json:"pause_locks"`
	// Manifest is the shared migration manifest, null when no round is declared.
	Manifest json.RawMessage `json:"manifest"`
	// Generation is the shared migration generation counter.
	Generation int64 `json:"generation"`
	// OwnGlobalStep is the training step this rank's saved checkpoint holds,
	// read from the metadata sidecar; nil when it has never saved one.
	OwnGlobalStep *int64 `json:"own_global_step"`
	// CheckpointSteps maps each per-rank directory visible on the shared PVC
	// ("rank1") to the step its saved checkpoint holds. Data-parallel ranks move
	// in lockstep, so disagreement here means the world diverged.
	CheckpointSteps map[string]int64 `json:"checkpoint_steps"`

	// Stage is the one-word verdict the launcher's decoder derives from the
	// fields below ("Training", "Saving", "Parked", ...; see fluidcr/status.py).
	// Empty on a wheel older than the stage monitor.
	Stage string `json:"status"`
	// Detail is the decoder's one sentence of evidence for Stage.
	Detail string `json:"detail"`
	// LauncherStage is the launcher's own stage ("running", "signalled",
	// "parked", "resuming", "finished").
	LauncherStage string `json:"launcher_stage"`
	// WorkerStage is the stage the worker last wrote to its note ("training",
	// "snapshot", "persist", "requested", "saving", "releasing", "restoring").
	WorkerStage string `json:"worker_stage"`
	// WorkerStep is the training step the note was written at.
	WorkerStep *int64 `json:"worker_step"`
	// WorkerStageAgeSeconds is how long ago the worker entered WorkerStage.
	WorkerStageAgeSeconds *float64 `json:"worker_stage_age_seconds"`
}

// StageUnknown is the stage reported when the pod cannot be asked: the status
// call failed, timed out (the launcher is frozen under CRIU) or the wheel
// predates the stage monitor.
const StageUnknown = "Unknown"

// StageWord returns Stage, or StageUnknown when the snapshot is nil or carries
// no verdict.
func (s *Status) StageWord() string {
	if s == nil || s.Stage == "" {
		return StageUnknown
	}
	return s.Stage
}

// StageDetail returns the decoder's sentence, or "" when there is none.
func (s *Status) StageDetail() string {
	if s == nil {
		return ""
	}
	return s.Detail
}

// Parked reports whether this rank finished its application checkpoint: state
// written, GPU released, launcher waiting at the lock.
//
// Necessary but NOT sufficient on its own: a lock abandoned by an earlier round
// also satisfies it, and GPUWorkersAlive reads 0 in the gap between one worker
// exiting and the next opening its GPU. Use ParkedSince for a real decision.
func (s *Status) Parked() bool {
	return s != nil && s.OwnLock && s.GPUWorkersAlive == 0
}

// ParkedSince reports whether this rank parked for a round declared `elapsed`
// ago. A lock older than that predates the round and belongs to an abandoned
// one, so slack only covers filesystem mtime granularity and poll jitter.
func (s *Status) ParkedSince(elapsed, slack time.Duration) bool {
	if !s.Parked() {
		return false
	}
	if s.OwnLockAgeSeconds == nil {
		// No age reported: an older wheel. Fall back to the weaker signal rather
		// than deadlocking a job whose pods have not been redeployed yet.
		return true
	}
	age := time.Duration(*s.OwnLockAgeSeconds * float64(time.Second))
	return age <= elapsed+slack
}

// ManifestPresent reports whether a migration manifest exists on the shared PVC.
// One outside a round the controller declared means another round is either in
// flight or was abandoned without a resume.
func (s *Status) ManifestPresent() bool {
	if s == nil {
		return false
	}
	trimmed := strings.TrimSpace(string(s.Manifest))
	return trimmed != "" && trimmed != "null"
}

// StaleState describes leftover coordination state on the shared PVC, or "" when
// the PVC is clean. Anything listed here would make a fresh round unsafe: a
// pre-existing lock can be mistaken for this round's park.
func (s *Status) StaleState() string {
	if s == nil {
		return ""
	}
	var parts []string
	if len(s.Locks) > 0 {
		parts = append(parts, fmt.Sprintf("checkpoint lock(s) %s", strings.Join(s.Locks, ", ")))
	}
	if len(s.PauseLocks) > 0 {
		parts = append(parts, fmt.Sprintf("pause-lock(s) %s", strings.Join(s.PauseLocks, ", ")))
	}
	if s.ManifestPresent() {
		parts = append(parts, "a migration manifest")
	}
	return strings.Join(parts, "; ")
}

// DivergentSteps returns the per-rank saved steps when the ranks in `dirs` do not
// all report the same one, and nil when they agree or are unknown. Ranks with no
// sidecar are skipped: never having saved is not disagreement.
func (s *Status) DivergentSteps(dirs []string) map[string]int64 {
	if s == nil || len(s.CheckpointSteps) == 0 {
		return nil
	}
	found := map[string]int64{}
	for _, dir := range dirs {
		if step, ok := s.CheckpointSteps[dir]; ok {
			found[dir] = step
		}
	}
	if len(found) < 2 {
		return nil
	}
	var first int64
	firstSet := false
	for _, step := range found {
		if !firstSet {
			first, firstSet = step, true
			continue
		}
		if step != first {
			return found
		}
	}
	return nil
}

// Checkpoint triggers an application checkpoint of all GPU-using workers in the
// pod and blocks (server-side) until the checkpoint locks are ready or the
// in-pod timeout elapses. It returns the per-worker result map.
func (c *Client) Checkpoint(ctx context.Context, podIP string, port int, timeout time.Duration) (map[string]string, error) {
	return c.post(ctx, podIP, port, "/checkpoint", timeout)
}

// CheckpointRanks declares a coordinated partial migration: the given ranks
// save their state and free their GPU, every other rank keeps its VRAM and
// parks until resumed.
//
// One call to ONE pod covers the whole world. The in-pod handler advances the
// shared migration generation and writes the target manifest to the shared PVC
// before signalling its local worker, and all_reduce propagates "pending" to
// every rank. Calling it once per rank would therefore overwrite the manifest
// and bump the generation repeatedly, leaving survivors on stale rendezvous
// keys.
func (c *Client) CheckpointRanks(ctx context.Context, podIP string, port int, ranks []int32, timeout time.Duration) (map[string]string, error) {
	if len(ranks) == 0 {
		return nil, fmt.Errorf("no ranks given")
	}
	return c.postJSON(ctx, podIP, port, "/checkpoint", ranksRequest{Ranks: ranks}, timeout)
}

// Resume releases all pending checkpoint locks in the pod so the workers
// continue. It is idempotent: pods without a pending lock report no-op.
func (c *Client) Resume(ctx context.Context, podIP string, port int, timeout time.Duration) (map[string]string, error) {
	return c.post(ctx, podIP, port, "/resume", timeout)
}

// Status fetches the in-pod status snapshot.
func (c *Client) Status(ctx context.Context, podIP string, port int, timeout time.Duration) (*Status, error) {
	if podIP == "" {
		return nil, fmt.Errorf("pod IP is empty")
	}
	if port <= 0 {
		port = DefaultCtrlPort
	}
	if timeout <= 0 {
		timeout = 30 * time.Second
	}
	url := fmt.Sprintf("http://%s:%d/status", podIP, port)

	reqCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, url, nil)
	if err != nil {
		return nil, fmt.Errorf("build status request: %w", err)
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("call control API /status: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("read /status response: %w", err)
	}
	// A pod running a FluidCR wheel without the /status endpoint answers 501
	// (unsupported method) or 404 rather than failing to connect.
	if resp.StatusCode == http.StatusNotImplemented || resp.StatusCode == http.StatusNotFound {
		return nil, fmt.Errorf("control API has no /status endpoint (status %d); "+
			"the pod runs a FluidCR wheel older than the park-detection support", resp.StatusCode)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("control API /status status %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var parsed Status
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, fmt.Errorf("parse /status response %q: %w", strings.TrimSpace(string(body)), err)
	}
	return &parsed, nil
}

func (c *Client) post(ctx context.Context, podIP string, port int, path string, timeout time.Duration) (map[string]string, error) {
	return c.postJSON(ctx, podIP, port, path, allRequest{All: true}, timeout)
}

func (c *Client) postJSON(ctx context.Context, podIP string, port int, path string, request any, timeout time.Duration) (map[string]string, error) {
	if podIP == "" {
		return nil, fmt.Errorf("pod IP is empty")
	}
	if port <= 0 {
		port = DefaultCtrlPort
	}
	if timeout <= 0 {
		timeout = 300 * time.Second
	}
	url := fmt.Sprintf("http://%s:%d%s", podIP, port, path)

	payload, err := json.Marshal(request)
	if err != nil {
		return nil, fmt.Errorf("marshal control-API request: %w", err)
	}

	reqCtx, cancel := context.WithTimeout(ctx, timeout+10*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, bytes.NewReader(payload))
	if err != nil {
		return nil, fmt.Errorf("build control-API request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("call control API %s: %w", path, err)
	}
	defer func() { _ = resp.Body.Close() }()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("read control-API response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("control API %s status %d: %s", path, resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var parsed response
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, fmt.Errorf("parse control-API response %q: %w", strings.TrimSpace(string(body)), err)
	}
	if parsed.Error != "" {
		return nil, fmt.Errorf("control API %s error: %s", path, parsed.Error)
	}
	return parsed.Results, nil
}

// SummarizeResults renders a compact, deterministic summary of a per-worker
// result map, e.g. "2 checkpoint-ready, 1 no-such-process".
func SummarizeResults(results map[string]string) string {
	if len(results) == 0 {
		return "no workers"
	}
	counts := map[string]int{}
	for _, status := range results {
		counts[status]++
	}
	statuses := make([]string, 0, len(counts))
	for status := range counts {
		statuses = append(statuses, status)
	}
	sort.Strings(statuses)
	parts := make([]string, 0, len(statuses))
	for _, status := range statuses {
		parts = append(parts, fmt.Sprintf("%d %s", counts[status], status))
	}
	return strings.Join(parts, ", ")
}
