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

package v1alpha1

// GuardPolicy selects what a safety check does when it finds a problem. The
// checks it governs protect against silent corruption -- a CRIU dump taken while
// a rank is still training, or a resume of ranks whose state has diverged -- so
// Enforce is the default everywhere and the other two exist for the cases where
// an operator knows better than the check.
type GuardPolicy string

const (
	// GuardPolicyEnforce fails the workflow when the check fails. Nothing
	// destructive has happened at that point, so the round stays retryable.
	GuardPolicyEnforce GuardPolicy = "Enforce"
	// GuardPolicyWarn records the finding in status and continues anyway.
	GuardPolicyWarn GuardPolicy = "Warn"
	// GuardPolicySkip does not run the check at all.
	GuardPolicySkip GuardPolicy = "Skip"
)
