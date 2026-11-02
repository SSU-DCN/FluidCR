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
	"fmt"

	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/tools/record"

	"github.com/lehuannhatrang/fluidcr/operator/internal/ctrlapi"
)

// StageContainerCheckpointing is the stage the controller reports itself while
// the kubelet runs the CRIU dump: the launcher is frozen for the duration, so
// the pod cannot say anything, and a status call would only time out.
const StageContainerCheckpointing = "ContainerCheckpointing"

// StageContainerCheckpointed is the stage once the kubelet returned the
// archive: the pod's last stage before it is removed, so a resource read after
// the teardown does not say "in progress" for ever.
const StageContainerCheckpointed = "ContainerCheckpointed"

// stageEventReason is the reason of the Kubernetes event emitted on each stage
// change, so `kubectl get events --field-selector reason=PodStage` lists one
// migration's timeline.
const stageEventReason = "PodStage"

// stageFields are the two per-pod status fields a stage change updates.
type stageFields struct {
	stage  *string
	detail *string
}

// setStage mirrors a stage into the per-pod status and emits one event when the
// word changes. The detail is refreshed on every call (it carries the step and
// the age), but a detail-only change is not an event: the step advancing every
// second during Training would otherwise flood the event log.
//
// recorder may be nil (tests, or a reconciler built without one), in which case
// the status still updates and no event is sent.
func setStage(recorder record.EventRecorder, obj runtime.Object, who string, f stageFields, stage, detail string) {
	changed := *f.stage != stage
	*f.stage = stage
	*f.detail = detail
	if !changed || recorder == nil {
		return
	}
	msg := fmt.Sprintf("%s: %s", who, stage)
	if detail != "" {
		msg = fmt.Sprintf("%s (%s)", msg, detail)
	}
	recorder.Event(obj, "Normal", stageEventReason, msg)
}

// stageFromStatus returns the stage word and detail for a status call result.
// A failed call is StageUnknown with the error as its evidence.
func stageFromStatus(st *ctrlapi.Status, err error) (string, string) {
	if err != nil {
		return ctrlapi.StageUnknown, err.Error()
	}
	return st.StageWord(), st.StageDetail()
}
