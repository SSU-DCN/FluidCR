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

// Package kubelet provides a thin client over the kubelet checkpoint API used
// to take CRIU container checkpoints. The kubelet writes the resulting archive
// to CheckpointBasePath on the pod's host node.
package kubelet

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

const (
	// CheckpointBasePath is where the kubelet writes CRIU checkpoint archives
	// on the host node.
	CheckpointBasePath = "/var/lib/kubelet/checkpoints"

	// DefaultKubeletPort is the kubelet read/write HTTPS server port.
	DefaultKubeletPort = 10250

	// ServiceAccountTokenPath is the in-cluster service-account token used to
	// authenticate to the kubelet.
	ServiceAccountTokenPath = "/var/run/secrets/kubernetes.io/serviceaccount/token"
)

// Client calls the kubelet checkpoint API.
type Client struct {
	httpClient *http.Client
	token      string
	port       int
}

// checkpointResponse models the kubelet checkpoint API response, which carries
// the absolute paths of the produced archives.
type checkpointResponse struct {
	Items []string `json:"items"`
}

// NewClient builds a kubelet client authenticated with the in-cluster
// service-account token. The kubelet serving certificate is not part of the
// cluster trust chain, so TLS verification is skipped (mirrors the reference
// CheckpointBackup controller).
func NewClient() (*Client, error) {
	token, err := os.ReadFile(ServiceAccountTokenPath)
	if err != nil {
		return nil, fmt.Errorf("read service account token: %w", err)
	}
	return &Client{
		httpClient: &http.Client{
			Transport: &http.Transport{
				TLSClientConfig: &tls.Config{InsecureSkipVerify: true}, //nolint:gosec // kubelet cert is not in the cluster trust chain
			},
		},
		token: strings.TrimSpace(string(token)),
		port:  DefaultKubeletPort,
	}, nil
}

// Checkpoint invokes POST /checkpoint/{namespace}/{pod}/{container} on the
// kubelet of the node identified by hostIP and returns the absolute path of the
// checkpoint archive on that node.
func (c *Client) Checkpoint(ctx context.Context, hostIP, namespace, pod, container string, timeout time.Duration) (string, error) {
	if hostIP == "" {
		return "", fmt.Errorf("host IP is empty for pod %s/%s", namespace, pod)
	}
	secs := int(timeout.Seconds())
	if secs <= 0 {
		secs = 300
	}
	url := fmt.Sprintf("https://%s:%d/checkpoint/%s/%s/%s?timeout=%d", hostIP, c.port, namespace, pod, container, secs)

	reqCtx, cancel := context.WithTimeout(ctx, timeout+10*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, nil)
	if err != nil {
		return "", fmt.Errorf("build kubelet request: %w", err)
	}
	req.Header.Set("Authorization", "Bearer "+c.token)
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("call kubelet checkpoint API: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", fmt.Errorf("read kubelet response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("kubelet checkpoint API status %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	return parseCheckpointPath(body)
}

// parseCheckpointPath extracts the first checkpoint archive path from the
// kubelet response body.
func parseCheckpointPath(body []byte) (string, error) {
	var parsed checkpointResponse
	if err := json.Unmarshal(body, &parsed); err != nil {
		return "", fmt.Errorf("parse kubelet response %q: %w", strings.TrimSpace(string(body)), err)
	}
	if len(parsed.Items) == 0 {
		return "", fmt.Errorf("kubelet response contained no checkpoint path: %s", strings.TrimSpace(string(body)))
	}
	return parsed.Items[0], nil
}
