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

package kubelet

import (
	"context"
	"crypto/tls"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

func TestParseCheckpointPath(t *testing.T) {
	tests := []struct {
		name    string
		body    string
		want    string
		wantErr bool
	}{
		{
			name: "items present",
			body: `{"items":["/var/lib/kubelet/checkpoints/checkpoint-default_pod-c-2026.tar"]}`,
			want: "/var/lib/kubelet/checkpoints/checkpoint-default_pod-c-2026.tar",
		},
		{
			name:    "empty items",
			body:    `{"items":[]}`,
			wantErr: true,
		},
		{
			name:    "not json",
			body:    `boom`,
			wantErr: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parseCheckpointPath([]byte(tt.body))
			if tt.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %q", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tt.want {
				t.Errorf("got %q, want %q", got, tt.want)
			}
		})
	}
}

// testClient points a Client at an httptest server, with its token on disk.
func testClient(t *testing.T, srvURL, token string) *Client {
	t.Helper()

	path := filepath.Join(t.TempDir(), "token")
	if err := os.WriteFile(path, []byte(token), 0o600); err != nil {
		t.Fatalf("write token: %v", err)
	}
	parsed, err := url.Parse(srvURL)
	if err != nil {
		t.Fatalf("parse server url: %v", err)
	}
	port, err := strconv.Atoi(parsed.Port())
	if err != nil {
		t.Fatalf("parse server port: %v", err)
	}
	return &Client{
		httpClient: &http.Client{
			Transport: &http.Transport{
				TLSClientConfig: &tls.Config{InsecureSkipVerify: true}, //nolint:gosec // test server
			},
		},
		tokenPath: path,
		port:      port,
	}
}

func TestBearerTokenIsNotCached(t *testing.T) {
	c := testClient(t, "https://127.0.0.1:10250", "first\n")

	got, err := c.bearerToken()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != "first" {
		t.Fatalf("got %q, want %q (trailing newline must be trimmed)", got, "first")
	}

	// A projected token is rotated in place. Reading it once at startup is what
	// produces a 401 an hour into the manager's life.
	if err := os.WriteFile(c.tokenPath, []byte("second"), 0o600); err != nil {
		t.Fatalf("rotate token: %v", err)
	}
	got, err = c.bearerToken()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != "second" {
		t.Errorf("got %q, want the rotated value %q", got, "second")
	}
}

func TestBearerTokenRejectsEmptyAndMissing(t *testing.T) {
	c := testClient(t, "https://127.0.0.1:10250", "   \n")
	if _, err := c.bearerToken(); err == nil {
		t.Error("expected an error for a whitespace-only token")
	}

	if err := os.Remove(c.tokenPath); err != nil {
		t.Fatalf("remove token: %v", err)
	}
	if _, err := c.bearerToken(); err == nil {
		t.Error("expected an error for a missing token file")
	}
}

// The behaviour that matters end to end: the request carries whatever the file
// holds NOW, so refreshing it is enough and the manager never has to restart.
func TestCheckpointSendsTheCurrentToken(t *testing.T) {
	var seen []string
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen = append(seen, r.Header.Get("Authorization"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"items":["/var/lib/kubelet/checkpoints/checkpoint-a.tar"]}`))
	}))
	defer srv.Close()

	c := testClient(t, srv.URL, "old-token")

	if _, err := c.Checkpoint(context.Background(), "127.0.0.1", "ns", "pod", "trainer", 5*time.Second); err != nil {
		t.Fatalf("first checkpoint: %v", err)
	}
	if err := os.WriteFile(c.tokenPath, []byte("new-token"), 0o600); err != nil {
		t.Fatalf("rotate token: %v", err)
	}
	if _, err := c.Checkpoint(context.Background(), "127.0.0.1", "ns", "pod", "trainer", 5*time.Second); err != nil {
		t.Fatalf("second checkpoint: %v", err)
	}

	want := []string{"Bearer old-token", "Bearer new-token"}
	if len(seen) != len(want) {
		t.Fatalf("got %d requests, want %d", len(seen), len(want))
	}
	for i := range want {
		if seen[i] != want[i] {
			t.Errorf("request %d carried %q, want %q", i, seen[i], want[i])
		}
	}
}

// A checkpoint must not be attempted with no credential: the ranks have already
// parked and freed their GPUs by this point, so a 401 costs a whole round.
func TestCheckpointFailsBeforeCallingWhenTheTokenIsGone(t *testing.T) {
	var called bool
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		called = true
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	c := testClient(t, srv.URL, "token")
	if err := os.Remove(c.tokenPath); err != nil {
		t.Fatalf("remove token: %v", err)
	}

	if _, err := c.Checkpoint(context.Background(), "127.0.0.1", "ns", "pod", "trainer", 5*time.Second); err == nil {
		t.Fatal("expected an error when the token file is gone")
	}
	if called {
		t.Error("the kubelet was called without a token")
	}
}
