"""fluidcr.kubeflow: the TrainJob side of checkpoint and restore, without a cluster.

``kubectl`` is replaced by fakes; what is checked is what would be sent.

    pytest tests/test_kubeflow_trainjob.py
"""

import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidcr.kubeflow import cr, kube  # noqa: E402
from fluidcr.kubeflow.trainjob import GATE, HOSTNAME_LABEL, PATCH_MANAGER, NodePod, TrainJob, TrainJobError  # noqa: E402


def _patch_entry(manager, pod_spec):
    return {"manager": manager, "trainingRuntimeSpec": {"template": {"spec": {"replicatedJobs": [
        {"name": "node", "template": {"spec": {"template": {"spec": pod_spec}}}}]}}}}


def _trainjob(patches=None, kind="TrainingRuntime"):
    return {"metadata": {"name": "tj", "annotations": {}},
            "spec": {"runtimeRef": {"name": "rt", "kind": kind}, "runtimePatches": patches or []}}


RUNTIME = {"spec": {"template": {"spec": {"replicatedJobs": [
    {"name": "node", "template": {"spec": {"template": {"spec": {"containers": []}}}}}]}}}}


@pytest.fixture
def cluster(monkeypatch):
    """Fake kubectl: objects by kind, and every patch sent."""
    state = {"trainjobs.trainer.kubeflow.org": _trainjob(), "trainingruntimes.trainer.kubeflow.org": RUNTIME}
    sent = []
    monkeypatch.setattr(kube, "get", lambda kind, name, ns: copy.deepcopy(state.get(kind)))
    monkeypatch.setattr(kube, "patch", lambda kind, name, ns, ptype, body: sent.append((kind, name, ptype, body)))
    return state, sent


# ---------------------------------------------------------------------------
# Runtime patch with the gate
# ---------------------------------------------------------------------------


def test_restore_patch_is_added_after_the_users_patches(cluster):
    state, sent = cluster
    state["trainjobs.trainer.kubeflow.org"] = _trainjob([_patch_entry("user", {"nodeSelector": {"a": "b"}})])
    TrainJob("tj", "ns").set_restore_patch(None)
    (_, _, ptype, ops), = sent
    assert ptype == "json"
    assert ops[0]["op"] == "add" and ops[0]["path"] == "/spec/runtimePatches/-"
    entry = ops[0]["value"]
    assert entry["manager"] == PATCH_MANAGER
    pod = entry["trainingRuntimeSpec"]["template"]["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]
    assert pod == {"schedulingGates": [{"name": GATE}]}


def test_restore_patch_replaces_its_earlier_self(cluster):
    state, sent = cluster
    state["trainjobs.trainer.kubeflow.org"] = _trainjob([
        _patch_entry("user", {}), _patch_entry(PATCH_MANAGER, {"nodeSelector": {HOSTNAME_LABEL: "gpu-1"}})])
    TrainJob("tj", "ns").set_restore_patch({HOSTNAME_LABEL: "gpu-3"})
    (_, _, _, ops), = sent
    assert ops[0]["op"] == "replace" and ops[0]["path"] == "/spec/runtimePatches/1"
    pod = ops[0]["value"]["trainingRuntimeSpec"]["template"]["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]
    assert pod["nodeSelector"] == {HOSTNAME_LABEL: "gpu-3"}


def test_restore_patch_creates_the_list(cluster):
    _, sent = cluster
    TrainJob("tj", "ns").set_restore_patch(None)
    (_, _, _, ops), = sent
    assert ops[0]["path"] == "/spec/runtimePatches" and len(ops[0]["value"]) == 1


# ---------------------------------------------------------------------------
# Node pinned by the TrainJob itself
# ---------------------------------------------------------------------------


def test_pinned_node_merges_runtime_and_user_patches_but_not_fluidcrs(cluster):
    state, _ = cluster
    state["trainjobs.trainer.kubeflow.org"] = _trainjob([
        _patch_entry("user", {"nodeSelector": {HOSTNAME_LABEL: "gpu-1"}}),
        _patch_entry(PATCH_MANAGER, {"nodeSelector": {HOSTNAME_LABEL: "gpu-3"}}),
    ])
    assert TrainJob("tj", "ns").pinned_node() == "gpu-1"


def test_affinity_is_not_a_pin(cluster):
    state, _ = cluster
    state["trainjobs.trainer.kubeflow.org"] = _trainjob([_patch_entry("user", {"affinity": {"nodeAffinity": {}}})])
    assert TrainJob("tj", "ns").pinned_node() is None


# ---------------------------------------------------------------------------
# Releasing a gated pod
# ---------------------------------------------------------------------------


def _pod(gates):
    raw = {"metadata": {"name": "p"}, "spec": {"schedulingGates": gates}}
    return NodePod(name="p", hostname="tj-node-0-0", index=0, node="", phase="Pending",
                   gated=True, terminating=False, raw=raw)


def test_release_sets_the_archive_and_node_then_drops_only_fluidcrs_gate(cluster):
    _, sent = cluster
    pod = _pod([{"name": GATE}, {"name": "kueue.x-k8s.io/admission"}])
    TrainJob("tj", "ns").release_for_restore(pod, "/a.tar", "gpu-3")
    (_, _, t1, body), (_, _, t2, ops) = sent
    assert t1 == "strategic"
    assert body["metadata"]["annotations"] == {"checkpoint-restore.crio.io/node": "/a.tar"}
    assert body["spec"]["nodeSelector"] == {HOSTNAME_LABEL: "gpu-3"}
    assert t2 == "json" and ops == [{"op": "replace", "path": "/spec/schedulingGates",
                                     "value": [{"name": "kueue.x-k8s.io/admission"}]}]


def test_release_without_a_node_keeps_the_templates(cluster):
    _, sent = cluster
    TrainJob("tj", "ns").release_for_restore(_pod([{"name": GATE}]), "/a.tar", None)
    (_, _, _, body), (_, _, _, ops) = sent
    assert "spec" not in body
    assert ops == [{"op": "remove", "path": "/spec/schedulingGates"}]


# ---------------------------------------------------------------------------
# Placement and saved steps
# ---------------------------------------------------------------------------

PLAN = {"pods": [
    {"hostname": "tj-node-0-0", "index": 0, "node": "gpu-1", "archive": "/a0", "steps": {"rank0": 7}},
    {"hostname": "tj-node-0-1", "index": 1, "node": "gpu-1", "archive": "/a1", "steps": {"rank1": 7}},
]}


def test_placement_defaults_to_the_archives_node():
    assert cr.placement(PLAN, None, {}) == {"tj-node-0-0": "gpu-1", "tj-node-0-1": "gpu-1"}


def test_placement_by_index_hostname_and_default_target():
    assert cr.placement(PLAN, "gpu-2", {"1": "gpu-3"}) == {"tj-node-0-0": "gpu-2", "tj-node-0-1": "gpu-3"}
    assert cr.placement(PLAN, None, {"tj-node-0-0": "gpu-3"}) == {"tj-node-0-0": "gpu-3", "tj-node-0-1": "gpu-1"}


def test_saved_steps_prefers_per_rank_reports():
    assert cr.saved_steps({"torchrun_rank_steps": {"rank0": 5, "rank1": 5}}) == {"rank0": 5, "rank1": 5}
    assert cr.saved_steps({"deepspeed_rank_steps": {"rank0": 3}}) == {"rank0": 3}
    assert cr.saved_steps({"own_global_step": 9}) == {"rank0": 9}
    assert cr.saved_steps({}) == {}


# ---------------------------------------------------------------------------
# Restore refuses what the Job controller would not allow
# ---------------------------------------------------------------------------


class _FakeTrainJob(TrainJob):
    def __init__(self, pinned):
        super().__init__("tj", "ns")
        self.pinned = pinned
        self.calls = []

    def load_plan(self):
        return copy.deepcopy(PLAN)

    def suspended(self):
        return True

    def wait_inactive(self, timeout=300):
        self.calls.append("wait_inactive")

    def pinned_node(self):
        return self.pinned

    def set_restore_patch(self, node_selector):
        self.calls.append(("patch", node_selector))

    def wait_template(self, node, timeout=120):
        self.calls.append(("template", node))

    def recreate_jobs_pinned_to_a_node(self, timeout=120):
        self.calls.append("recreate")
        return []

    def set_suspend(self, suspend):
        self.calls.append(("suspend", suspend))


class _FakeNodes:
    def copy(self, archive, src, dst):
        return f"/copied/{os.path.basename(archive)}"


def test_restore_will_not_spread_a_pinned_trainjob():
    tj = _FakeTrainJob(pinned="gpu-1")
    with pytest.raises(TrainJobError, match="cannot be spread"):
        cr.restore(tj, nodes=_FakeNodes(), place={"1": "gpu-3"}, log=lambda m: None)
    assert ("suspend", False) not in tj.calls


def test_restore_moves_a_pinned_trainjob_by_its_template(monkeypatch):
    tj = _FakeTrainJob(pinned="gpu-1")
    monkeypatch.setattr(_FakeTrainJob, "wait_gated_pods", lambda self, n, t: (_ for _ in ()).throw(RuntimeError("stop")))
    with pytest.raises(RuntimeError, match="stop"):
        cr.restore(tj, nodes=_FakeNodes(), to="gpu-3", log=lambda m: None)
    assert ("patch", {HOSTNAME_LABEL: "gpu-3"}) in tj.calls
    assert ("template", "gpu-3") in tj.calls
    assert "recreate" not in tj.calls


def test_restore_of_an_unpinned_trainjob_places_each_pod(monkeypatch):
    tj = _FakeTrainJob(pinned=None)
    released = []
    monkeypatch.setattr(_FakeTrainJob, "wait_gated_pods", lambda self, n, t: [
        NodePod("p0", "tj-node-0-0", 0, "", "Pending", True, False, {"spec": {}}),
        NodePod("p1", "tj-node-0-1", 1, "", "Pending", True, False, {"spec": {}})])
    monkeypatch.setattr(_FakeTrainJob, "release_for_restore",
                        lambda self, pod, archive, node: released.append((pod.hostname, archive, node)))
    monkeypatch.setattr(cr, "_wait_restored", lambda *a: (_ for _ in ()).throw(RuntimeError("stop")))
    with pytest.raises(RuntimeError, match="stop"):
        cr.restore(tj, nodes=_FakeNodes(), place={"1": "gpu-3"}, log=lambda m: None)
    assert ("patch", None) in tj.calls and "recreate" in tj.calls
    assert released == [("tj-node-0-0", "/a0", "gpu-1"), ("tj-node-0-1", "/copied/a1", "gpu-3")]
