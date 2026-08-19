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
	"fmt"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"

	fluidcrv1alpha1 "github.com/lehuannhatrang/fluidcr/operator/api/v1alpha1"
)

// teardownPollInterval is how often a controller re-checks whether the pods it
// asked to remove have actually gone away.
const teardownPollInterval = 3 * time.Second

// haltWorkloadOwner stops whatever would recreate the referenced workload's
// pods, and must run BEFORE the pods are deleted. Deleting first is not merely
// slower: the owner recreates the pod immediately, most likely onto the very GPU
// the round exists to release, and the round then waits for a pod that keeps
// coming back.
//
// A missing owner is success, not an error. Deleting the workload out from under
// a round in flight is unusual, but the postcondition this function promises --
// nothing will recreate the pod -- already holds.
func haltWorkloadOwner(ctx context.Context, c client.Client, ref fluidcrv1alpha1.WorkloadReference, ns string) error {
	var err error
	switch ref.Kind {
	case kindPod:
		// A bare pod has nothing to halt. If some other controller owns it, then
		// that controller owns the recreation policy too, and a resource pointed at
		// one pod has no business guessing at it.
		return nil
	case kindDeployment:
		err = scaleDeploymentToZero(ctx, c, ns, ref.Name)
	case kindStatefulSet:
		err = scaleStatefulSetToZero(ctx, c, ns, ref.Name)
	case kindJob:
		err = suspendJob(ctx, c, ns, ref.Name)
	default:
		return fmt.Errorf("unsupported workload kind %q", ref.Kind)
	}
	if apierrors.IsNotFound(err) {
		return nil
	}
	return err
}

// scaleDeploymentToZero is idempotent: an already-zeroed Deployment is left
// untouched so requeues do not generate pointless writes.
func scaleDeploymentToZero(ctx context.Context, c client.Client, namespace, name string) error {
	if name == "" {
		return fmt.Errorf("no Deployment recorded")
	}
	var deploy appsv1.Deployment
	if err := c.Get(ctx, types.NamespacedName{Namespace: namespace, Name: name}, &deploy); err != nil {
		return err
	}
	if deploy.Spec.Replicas != nil && *deploy.Spec.Replicas == 0 {
		return nil
	}
	patch := client.MergeFrom(deploy.DeepCopy())
	zero := int32(0)
	deploy.Spec.Replicas = &zero
	return c.Patch(ctx, &deploy, patch)
}

// scaleStatefulSetToZero is idempotent: an already-zeroed StatefulSet is left
// untouched so requeues do not generate pointless writes.
func scaleStatefulSetToZero(ctx context.Context, c client.Client, namespace, name string) error {
	if name == "" {
		return fmt.Errorf("no StatefulSet recorded")
	}
	var sts appsv1.StatefulSet
	if err := c.Get(ctx, types.NamespacedName{Namespace: namespace, Name: name}, &sts); err != nil {
		return err
	}
	if sts.Spec.Replicas != nil && *sts.Spec.Replicas == 0 {
		return nil
	}
	patch := client.MergeFrom(sts.DeepCopy())
	zero := int32(0)
	sts.Spec.Replicas = &zero
	return c.Patch(ctx, &sts, patch)
}

// suspendJob sets spec.suspend, which makes the Job controller stop creating
// pods and delete the active ones. Idempotent.
//
// Suspending rather than deleting the Job keeps the object -- and therefore the
// record of what ran -- while still freeing the devices its pods held.
func suspendJob(ctx context.Context, c client.Client, namespace, name string) error {
	if name == "" {
		return fmt.Errorf("no Job recorded")
	}
	var job batchv1.Job
	if err := c.Get(ctx, types.NamespacedName{Namespace: namespace, Name: name}, &job); err != nil {
		return err
	}
	if job.Spec.Suspend != nil && *job.Spec.Suspend {
		return nil
	}
	patch := client.MergeFrom(job.DeepCopy())
	suspend := true
	job.Spec.Suspend = &suspend
	return c.Patch(ctx, &job, patch)
}

// forceDeletePod deletes a pod with gracePeriodSeconds: 0.
//
// Grace period zero is deliberate. The checkpoint is already on disk and the
// process is parked at its lock with nothing left to flush, so a graceful drain
// buys nothing; meanwhile a SIGTERM handler running inside a parked launcher is
// a source of surprises rather than of safety, and every second of draining is a
// second the GPU stays allocated.
//
// A pod that is already gone counts as success, so callers can call this on
// every poll while they wait for the object to disappear.
func forceDeletePod(ctx context.Context, c client.Client, namespace, name string) error {
	if name == "" {
		return fmt.Errorf("no pod recorded")
	}
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: namespace, Name: name}}
	if err := c.Delete(ctx, pod, client.GracePeriodSeconds(0)); err != nil && !apierrors.IsNotFound(err) {
		return err
	}
	return nil
}

// podGone reports whether the pod object has actually disappeared.
//
// Requesting a deletion is not the same thing as the device being free: a pod
// stuck in Terminating still holds its DRA claim, so only the object's absence
// tells a caller the GPU can be claimed by something else.
func podGone(ctx context.Context, c client.Client, namespace, name string) (bool, error) {
	if name == "" {
		return true, nil
	}
	var pod corev1.Pod
	err := c.Get(ctx, types.NamespacedName{Namespace: namespace, Name: name}, &pod)
	if apierrors.IsNotFound(err) {
		return true, nil
	}
	if err != nil {
		return false, err
	}
	return false, nil
}
