package inject

import (
	"context"
	"encoding/json"
	"net/http"

	corev1 "k8s.io/api/core/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"
	logf "sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/webhook/admission"
)

// PodMutator is the controller-runtime admission handler that injects FluidCR.
type PodMutator struct {
	Reader       client.Reader // reads Namespace labels (non-cached API reader)
	Decoder      admission.Decoder
	PayloadImage string
}

// Handle implements admission.Handler.
func (m *PodMutator) Handle(ctx context.Context, req admission.Request) admission.Response {
	log := logf.FromContext(ctx).WithName("fluidcr-inject")

	pod := &corev1.Pod{}
	if err := m.Decoder.Decode(req, pod); err != nil {
		log.Error(err, "failed to decode pod")
		return admission.Errored(http.StatusBadRequest, err)
	}

	nsEnabled := m.namespaceEnabled(ctx, req.Namespace)

	injected, reason := Mutate(pod, nsEnabled, m.PayloadImage)
	if !injected {
		log.Info("skipping pod", "pod", podName(pod, req), "namespace", req.Namespace, "reason", reason)
		return admission.Allowed(reason)
	}

	marshaled, err := json.Marshal(pod)
	if err != nil {
		return admission.Errored(http.StatusInternalServerError, err)
	}
	log.Info("injected FluidCR", "pod", podName(pod, req), "namespace", req.Namespace)
	return admission.PatchResponseFromRaw(req.Object.Raw, marshaled)
}

// namespaceEnabled reports whether the namespace carries the FluidCR opt-in label.
func (m *PodMutator) namespaceEnabled(ctx context.Context, namespace string) bool {
	if namespace == "" {
		return false
	}
	ns := &corev1.Namespace{}
	if err := m.Reader.Get(ctx, client.ObjectKey{Name: namespace}, ns); err != nil {
		logf.FromContext(ctx).V(1).Info("could not read namespace", "namespace", namespace, "err", err.Error())
		return false
	}
	return ns.Labels[NamespaceLabel] == NamespaceLabelValue
}

func podName(pod *corev1.Pod, req admission.Request) string {
	switch {
	case pod.Name != "":
		return pod.Name
	case pod.GenerateName != "":
		return pod.GenerateName + "<generated>"
	default:
		return req.Name
	}
}
