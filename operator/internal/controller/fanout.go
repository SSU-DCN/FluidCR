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
	"sync"
	"time"

	"github.com/lehuannhatrang/fluidcr/operator/internal/ctrlapi"
)

// Concurrent fan-out over a set of target pods, shared by every controller that
// checkpoints more than one pod at a time.
//
// The concurrency is a correctness requirement, not a speed optimization. The
// in-pod /checkpoint handler of a distributed job runs a collective, so a
// sequential loop blocks in the first pod's call waiting for ranks that have not
// been asked yet, and the job deadlocks until the timeout expires.

type appOutcome struct {
	summary string
	err     error
}

type ckptOutcome struct {
	container string
	path      string
	err       error
}

// fanOutAppCheckpoint signals the in-pod control API on every target
// concurrently, keyed by pod name.
func fanOutAppCheckpoint(ctx context.Context, api CtrlAPI, targets []target, timeout time.Duration) map[string]appOutcome {
	out := make(map[string]appOutcome, len(targets))
	var mu sync.Mutex
	var wg sync.WaitGroup
	for i := range targets {
		t := targets[i]
		wg.Add(1)
		go func() {
			defer wg.Done()
			results, err := api.Checkpoint(ctx, t.podIP, t.port, timeout)
			mu.Lock()
			out[t.podName] = appOutcome{summary: ctrlapi.SummarizeResults(results), err: err}
			mu.Unlock()
		}()
	}
	wg.Wait()
	return out
}

// fanOutContainerCheckpoint invokes the kubelet CRIU checkpoint API on every
// target concurrently, keyed by pod name.
func fanOutContainerCheckpoint(ctx context.Context, api KubeletAPI, targets []target, timeout time.Duration) map[string]ckptOutcome {
	out := make(map[string]ckptOutcome, len(targets))
	var mu sync.Mutex
	var wg sync.WaitGroup
	for i := range targets {
		t := targets[i]
		wg.Add(1)
		go func() {
			defer wg.Done()
			path, err := api.Checkpoint(ctx, t.hostIP, t.namespace, t.podName, t.container, timeout)
			mu.Lock()
			out[t.podName] = ckptOutcome{container: t.container, path: path, err: err}
			mu.Unlock()
		}()
	}
	wg.Wait()
	return out
}
