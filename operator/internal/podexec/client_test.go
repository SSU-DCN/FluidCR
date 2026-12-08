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

package podexec

import (
	"strings"
	"testing"
)

// TestDetailPrefersStderrButFallsBackToStdout: `fluidcr-ctrl checkpoint` prints
// its diagnosis on STDOUT and then exits 1, so an error message built from
// stderr alone would carry the exit code and nothing else.
func TestDetailPrefersStderrButFallsBackToStdout(t *testing.T) {
	cases := []struct {
		name           string
		stdout, stderr string
		want           string
	}{
		{"stderr wins", "some output", "the real error", ": the real error"},
		{"stdout when stderr is empty", "No GPU-using workers detected.", "", ": No GPU-using workers detected."},
		{"stdout when stderr is blank", "diagnosis", "   \n", ": diagnosis"},
		{"nothing to add", "", "", ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := detail(tc.stdout, tc.stderr); got != tc.want {
				t.Errorf("detail(%q, %q) = %q, want %q", tc.stdout, tc.stderr, got, tc.want)
			}
		})
	}
}

// TestClampBoundsRunawayOutput: the streams end up inside a status message, so a
// process that writes without stopping must not be able to grow one without
// bound.
func TestClampBoundsRunawayOutput(t *testing.T) {
	if got := clamp("short"); got != "short" {
		t.Errorf("clamp(short) = %q, want it unchanged", got)
	}
	big := strings.Repeat("x", maxCapturedStream*2)
	got := clamp(big)
	if len(got) >= len(big) {
		t.Errorf("clamp did not shorten %d bytes", len(big))
	}
	if !strings.HasSuffix(got, "(truncated)") {
		t.Error("truncated output does not say so, which reads as complete output")
	}
}

func TestNewClientRejectsNilConfig(t *testing.T) {
	if _, err := NewClient(nil); err == nil {
		t.Error("NewClient(nil) returned no error")
	}
}
