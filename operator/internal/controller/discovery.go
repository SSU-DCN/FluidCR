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
	"strconv"

	appsv1 "k8s.io/api/apps/v1"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"

	fluidcrv1alpha1 "github.com/lehuannhatrang/fluidcr/operator/api/v1alpha1"
	"github.com/lehuannhatrang/fluidcr/operator/internal/ctrlapi"
)

// FluidCR pod conventions written by the admission webhook. These mirror the
// constants in the webhook's internal/inject package, which cannot be imported
// across modules.
const (
	// AnnotationInjected marks a pod the FluidCR admission webhook has wired.
	AnnotationInjected = "fluidcr.dcnlab.com/injected"
	// AnnotationContainer names the FluidCR-wrapped target container.
	AnnotationContainer = "fluidcr.dcnlab.com/container"
	// EnvCtrlPort is the in-pod control-API port environment variable.
	EnvCtrlPort = "FLUIDCR_CTRL_PORT"
	// EnvCheckpointPath is the per-rank checkpoint file, whose parent directory
	// name is how a rank's saved state is addressed on the shared PVC.
	EnvCheckpointPath = "FLUIDCR_CHECKPOINT_PATH"
)

// Workload kinds a WorkloadReference may name, matching the CRD's own enum.
const (
	kindPod         = "Pod"
	kindDeployment  = "Deployment"
	kindStatefulSet = "StatefulSet"
	kindJob         = "Job"
)

// isInjected reports whether the pod was wired by the FluidCR webhook.
func isInjected(pod *corev1.Pod) bool {
	return pod.Annotations[AnnotationInjected] == "true"
}

// listRankPods maps rank -> pod for every pod in the namespace that matches the
// selector and carries a parseable rank label, skipping pods being deleted.
//
// Deliberately does not filter on pod phase: a checkpoint only cares about
// Running pods, while a restore has to watch pods that are still starting.
func listRankPods(ctx context.Context, c client.Client, namespace string, selector *metav1.LabelSelector, rankLabelKey string) (map[int32]*corev1.Pod, error) {
	sel, err := metav1.LabelSelectorAsSelector(selector)
	if err != nil {
		return nil, fmt.Errorf("invalid selector: %w", err)
	}

	var pods corev1.PodList
	if err := c.List(ctx, &pods,
		client.InNamespace(namespace),
		client.MatchingLabelsSelector{Selector: sel},
	); err != nil {
		return nil, err
	}

	out := make(map[int32]*corev1.Pod)
	for i := range pods.Items {
		pod := &pods.Items[i]
		if pod.DeletionTimestamp != nil {
			continue
		}
		raw, ok := pod.Labels[rankLabelKey]
		if !ok {
			continue
		}
		rank, err := strconv.ParseInt(raw, 10, 32)
		if err != nil {
			continue
		}
		out[int32(rank)] = pod
	}
	return out, nil
}

// podReady reports whether a pod is Running with a true Ready condition.
func podReady(pod *corev1.Pod) bool {
	if pod == nil || pod.Status.Phase != corev1.PodRunning {
		return false
	}
	for i := range pod.Status.Conditions {
		c := &pod.Status.Conditions[i]
		if c.Type == corev1.PodReady {
			return c.Status == corev1.ConditionTrue
		}
	}
	return false
}

// resolveContainerName picks the container to CRIU-checkpoint. Precedence:
// explicit spec override, the fluidcr.dcnlab.com/container annotation, then the
// pod's sole container.
func resolveContainerName(pod *corev1.Pod, override string) (string, error) {
	if override != "" {
		if hasContainer(pod, override) {
			return override, nil
		}
		return "", fmt.Errorf("spec.container %q not found in pod %s", override, pod.Name)
	}
	if name := pod.Annotations[AnnotationContainer]; name != "" {
		if hasContainer(pod, name) {
			return name, nil
		}
		return "", fmt.Errorf("annotated container %q not found in pod %s", name, pod.Name)
	}
	if len(pod.Spec.Containers) == 1 {
		return pod.Spec.Containers[0].Name, nil
	}
	return "", fmt.Errorf("pod %s has %d containers and no %s annotation or spec.container override",
		pod.Name, len(pod.Spec.Containers), AnnotationContainer)
}

func hasContainer(pod *corev1.Pod, name string) bool {
	for i := range pod.Spec.Containers {
		if pod.Spec.Containers[i].Name == name {
			return true
		}
	}
	return false
}

// resolveCtrlPort picks the in-pod control-API port. Precedence: explicit spec
// override, the target container's FLUIDCR_CTRL_PORT env, then the default.
func resolveCtrlPort(pod *corev1.Pod, containerName string, override int32) int {
	if override > 0 {
		return int(override)
	}
	for i := range pod.Spec.Containers {
		c := &pod.Spec.Containers[i]
		if c.Name != containerName {
			continue
		}
		for _, e := range c.Env {
			if e.Name == EnvCtrlPort {
				if p, err := strconv.Atoi(e.Value); err == nil && p > 0 {
					return p
				}
			}
		}
	}
	return ctrlapi.DefaultCtrlPort
}

// ---- workloadRef resolution ----
//
// Shared by every controller whose spec carries a WorkloadReference, so the four
// supported kinds mean the same thing everywhere. A resource that resolved
// "StatefulSet" differently from its neighbour would be a silent difference in
// which pods get checkpointed, which is not a difference anyone would look for.

// resolveWorkloadPods lists the pods owned by the referenced workload that
// satisfy eligible. A Pod reference resolves to that single pod directly; every
// other kind fans out through the workload's own pod selector.
//
// eligible is the caller's own answer to "which pods can I act on", because the
// two callers do not agree: see isRunningPod and isInjectedPod.
//
// defaultNamespace applies when the reference names none, so a resource that
// omits it targets its own namespace.
func resolveWorkloadPods(ctx context.Context, c client.Client, ref fluidcrv1alpha1.WorkloadReference, defaultNamespace string, eligible func(*corev1.Pod) bool) ([]corev1.Pod, error) {
	ns := refNamespace(ref, defaultNamespace)

	if ref.Kind == kindPod {
		var pod corev1.Pod
		if err := c.Get(ctx, types.NamespacedName{Namespace: ns, Name: ref.Name}, &pod); err != nil {
			return nil, err
		}
		if !eligible(&pod) {
			return nil, nil
		}
		return []corev1.Pod{pod}, nil
	}

	selector, err := workloadPodSelector(ctx, c, ref, ns)
	if err != nil {
		return nil, err
	}
	sel, err := metav1.LabelSelectorAsSelector(selector)
	if err != nil {
		return nil, fmt.Errorf("invalid workload selector: %w", err)
	}

	var podList corev1.PodList
	if err := c.List(ctx, &podList,
		client.InNamespace(ns),
		client.MatchingLabelsSelector{Selector: sel},
	); err != nil {
		return nil, err
	}

	var pods []corev1.Pod
	for i := range podList.Items {
		p := podList.Items[i]
		if !eligible(&p) {
			continue
		}
		pods = append(pods, p)
	}
	return pods, nil
}

// refNamespace returns the namespace the referenced workload lives in,
// defaulting to the referring resource's own namespace.
func refNamespace(ref fluidcrv1alpha1.WorkloadReference, defaultNamespace string) string {
	if ref.Namespace != "" {
		return ref.Namespace
	}
	return defaultNamespace
}

// isRunningPod reports whether a pod is up and not on its way out. This is all
// FluidCRCheckpoint asks of a target: what a checkpoint needs is the launcher's
// control API, and the launcher can equally be installed by the pod itself --
// from a wheel on the shared volume, say -- with no webhook in the picture. A
// pod that has no control API fails the application-checkpoint call with a
// connection error, which says more than never being a target silently does.
func isRunningPod(p *corev1.Pod) bool {
	return p.DeletionTimestamp == nil && p.Status.Phase == corev1.PodRunning
}

// isInjectedPod additionally requires the webhook's marker, which is what
// FluidCRMigration targets on.
func isInjectedPod(p *corev1.Pod) bool {
	return isRunningPod(p) && isInjected(p)
}

// workloadPodSelector resolves the pod selector of the referenced workload.
func workloadPodSelector(ctx context.Context, c client.Client, ref fluidcrv1alpha1.WorkloadReference, ns string) (*metav1.LabelSelector, error) {
	key := types.NamespacedName{Namespace: ns, Name: ref.Name}
	switch ref.Kind {
	case kindDeployment:
		var d appsv1.Deployment
		if err := c.Get(ctx, key, &d); err != nil {
			return nil, err
		}
		return d.Spec.Selector, nil
	case kindStatefulSet:
		var s appsv1.StatefulSet
		if err := c.Get(ctx, key, &s); err != nil {
			return nil, err
		}
		return s.Spec.Selector, nil
	case kindJob:
		var j batchv1.Job
		if err := c.Get(ctx, key, &j); err != nil {
			return nil, err
		}
		return j.Spec.Selector, nil
	default:
		return nil, fmt.Errorf("unsupported workload kind %q", ref.Kind)
	}
}
