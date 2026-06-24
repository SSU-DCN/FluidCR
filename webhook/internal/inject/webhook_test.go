package inject

import (
	"context"
	"encoding/json"
	"testing"

	admissionv1 "k8s.io/api/admission/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/webhook/admission"
)

func newMutator(t *testing.T, objs ...runtime.Object) *PodMutator {
	t.Helper()
	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	cl := fake.NewClientBuilder().WithScheme(scheme).WithRuntimeObjects(objs...).Build()
	return &PodMutator{
		Reader:       cl,
		Decoder:      admission.NewDecoder(scheme),
		PayloadImage: "fluidcr-payload:test",
	}
}

func admissionRequestFor(t *testing.T, pod *corev1.Pod, namespace string) admission.Request {
	t.Helper()
	raw, err := json.Marshal(pod)
	if err != nil {
		t.Fatal(err)
	}
	return admission.Request{AdmissionRequest: admissionv1.AdmissionRequest{
		Namespace: namespace,
		Object:    runtime.RawExtension{Raw: raw},
	}}
}

func TestHandleInjectsWhenNamespaceEnabled(t *testing.T) {
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{
		Name:   "team-a",
		Labels: map[string]string{NamespaceLabel: NamespaceLabelValue},
	}}
	m := newMutator(t, ns)
	pod := podWith(nil, ctr("trainer", []string{"python", "train.py"}, nil))
	resp := m.Handle(context.Background(), admissionRequestFor(t, pod, "team-a"))
	if !resp.Allowed {
		t.Fatal("response should be allowed")
	}
	if len(resp.Patches) == 0 {
		t.Fatal("expected JSON patches for an enabled namespace")
	}
}

func TestHandleSkipsWhenNamespaceNotEnabled(t *testing.T) {
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "team-b"}}
	m := newMutator(t, ns)
	pod := podWith(nil, ctr("trainer", []string{"python", "train.py"}, nil))
	resp := m.Handle(context.Background(), admissionRequestFor(t, pod, "team-b"))
	if !resp.Allowed {
		t.Fatal("response should be allowed")
	}
	if len(resp.Patches) != 0 {
		t.Fatalf("expected no patches, got %v", resp.Patches)
	}
}

func TestHandleAnnotationOptInWithoutNamespace(t *testing.T) {
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "team-c"}}
	m := newMutator(t, ns)
	pod := podWith(map[string]string{AnnInject: "true"}, ctr("trainer", []string{"python", "train.py"}, nil))
	resp := m.Handle(context.Background(), admissionRequestFor(t, pod, "team-c"))
	if len(resp.Patches) == 0 {
		t.Fatal("annotation opt-in should inject even without namespace label")
	}
}
