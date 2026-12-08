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

// Package podexec runs a command inside a running container through the
// API server's pods/exec subresource -- the same path `kubectl exec` takes.
//
// It exists so a controller can drive the in-pod `fluidcr-ctrl` CLI without
// having to reach the pod's own network. The control API in fluidcr/ctrl.py is
// equivalent in effect, but it is only reachable when the controller can route
// to the pod IP and the in-pod HTTP server is up; exec needs neither.
package podexec

import (
	"bytes"
	"context"
	"fmt"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/remotecommand"
)

// maxCapturedStream bounds how much of each stream is kept. The output of
// `fluidcr-ctrl` is a handful of lines; anything larger is a runaway process,
// and the excess would only end up truncated inside a status message anyway.
const maxCapturedStream = 8 << 10

// Client executes commands in pod containers.
type Client struct {
	cfg  *rest.Config
	rest rest.Interface
}

// NewClient returns an exec client built from the manager's REST config.
func NewClient(cfg *rest.Config) (*Client, error) {
	if cfg == nil {
		return nil, fmt.Errorf("nil rest config")
	}
	cs, err := kubernetes.NewForConfig(cfg)
	if err != nil {
		return nil, fmt.Errorf("building clientset: %w", err)
	}
	return &Client{cfg: cfg, rest: cs.CoreV1().RESTClient()}, nil
}

// Exec runs command in the named container and returns its stdout and stderr.
//
// A non-zero exit status is an error, and both streams are returned alongside
// it: `fluidcr-ctrl checkpoint` prints its diagnosis on stdout and exits 1, so
// discarding the output on failure would throw away the reason.
func (c *Client) Exec(ctx context.Context, namespace, pod, container string, command []string, timeout time.Duration) (string, string, error) {
	req := c.rest.Post().
		Resource("pods").
		Namespace(namespace).
		Name(pod).
		SubResource("exec").
		VersionedParams(&corev1.PodExecOptions{
			Container: container,
			Command:   command,
			Stdout:    true,
			Stderr:    true,
		}, scheme.ParameterCodec)

	executor, err := remotecommand.NewSPDYExecutor(c.cfg, "POST", req.URL())
	if err != nil {
		return "", "", fmt.Errorf("exec setup for %s/%s: %w", namespace, pod, err)
	}

	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	var stdout, stderr bytes.Buffer
	streamErr := executor.StreamWithContext(ctx, remotecommand.StreamOptions{
		Stdout: &stdout,
		Stderr: &stderr,
	})
	out, errOut := clamp(stdout.String()), clamp(stderr.String())
	if streamErr != nil {
		return out, errOut, fmt.Errorf("exec %q in %s/%s: %w%s",
			strings.Join(command, " "), namespace, pod, streamErr, detail(out, errOut))
	}
	return out, errOut, nil
}

// detail appends whichever stream carries the explanation, preferring stderr.
func detail(stdout, stderr string) string {
	for _, s := range []string{stderr, stdout} {
		if t := strings.TrimSpace(s); t != "" {
			return ": " + t
		}
	}
	return ""
}

func clamp(s string) string {
	if len(s) <= maxCapturedStream {
		return s
	}
	return s[:maxCapturedStream] + "... (truncated)"
}
