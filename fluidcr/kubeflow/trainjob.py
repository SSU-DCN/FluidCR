"""TrainJob, JobSet and node-pod operations for checkpoint and restore."""

import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from fluidcr.kubeflow import kube

TRAINJOB = "trainjobs.trainer.kubeflow.org"
JOBSET = "jobsets.jobset.x-k8s.io"

# Scheduling gate held by node pods created for a restore, and the owner of
# the runtime patch that adds it.
GATE = "fluidcr.dcnlab.com/restore"
PATCH_MANAGER = "fluidcr.dcnlab.com/restore"
# Annotation of the TrainJob holding the last checkpoint (JSON, see cr.Plan).
PLAN_ANNOTATION = "fluidcr.dcnlab.com/checkpoint"
# CRI-O restores a container from the archive this annotation names.
RESTORE_ANNOTATION = "checkpoint-restore.crio.io/{container}"
HOSTNAME_LABEL = "kubernetes.io/hostname"

_JOBSET_NAME = "jobset.sigs.k8s.io/jobset-name"
_REPLICATED_JOB = "jobset.sigs.k8s.io/replicatedjob-name"
_COMPLETION_INDEX = "batch.kubernetes.io/job-completion-index"


class TrainJobError(RuntimeError):
    pass


@dataclass
class NodePod:
    """One pod of the TrainJob's node Jobs."""

    name: str
    # spec.hostname, set by JobSet: <trainjob>-<replicated job>-<job index>-<pod index>.
    # Stable across pod re-creation, so it is what an archive is matched by.
    hostname: str
    index: int  # Job completion index: the node rank torchrun gets (PET_NODE_RANK)
    node: str
    phase: str
    gated: bool
    terminating: bool
    raw: Dict[str, Any]

    def container_state(self, container: str) -> Dict[str, Any]:
        for status in self.raw.get("status", {}).get("containerStatuses") or []:
            if status.get("name") == container:
                return status.get("state") or {}
        return {}


class TrainJob:
    def __init__(self, name: str, namespace: str, *, replicated_job: str = "node",
                 container: str = "node") -> None:
        self.name = name
        self.namespace = namespace
        self.replicated_job = replicated_job
        self.container = container

    # -- reading ----------------------------------------------------------

    def obj(self) -> Dict[str, Any]:
        obj = kube.get(TRAINJOB, self.name, self.namespace)
        if obj is None:
            raise TrainJobError(f"TrainJob {self.namespace}/{self.name} not found")
        return obj

    def jobset(self) -> Optional[Dict[str, Any]]:
        return kube.get(JOBSET, self.name, self.namespace)

    def suspended(self) -> bool:
        return bool(self.obj().get("spec", {}).get("suspend"))

    def node_pods(self, *, include_terminating: bool = False) -> List[NodePod]:
        selector = f"{_JOBSET_NAME}={self.name},{_REPLICATED_JOB}={self.replicated_job}"
        pods = []
        for raw in kube.list_objects("pods", self.namespace, selector):
            meta, spec = raw["metadata"], raw.get("spec", {})
            terminating = bool(meta.get("deletionTimestamp"))
            if terminating and not include_terminating:
                continue
            phase = raw.get("status", {}).get("phase", "")
            if phase in ("Succeeded", "Failed") and not include_terminating:
                continue
            pods.append(NodePod(
                name=meta["name"],
                hostname=spec.get("hostname") or meta["name"],
                index=int((meta.get("annotations") or {}).get(_COMPLETION_INDEX, "0")),
                node=spec.get("nodeName", ""),
                phase=phase,
                gated=any(g.get("name") == GATE for g in spec.get("schedulingGates") or []),
                terminating=terminating,
                raw=raw,
            ))
        return sorted(pods, key=lambda p: p.hostname)

    def expected_pods(self) -> int:
        """Node pods the JobSet runs: replicas x parallelism of the node ReplicatedJob."""
        jobset = self.jobset()
        if jobset is None:
            raise TrainJobError(f"JobSet {self.namespace}/{self.name} not found")
        for rjob in jobset["spec"]["replicatedJobs"]:
            if rjob["name"] == self.replicated_job:
                parallelism = rjob["template"]["spec"].get("parallelism", 1)
                return int(rjob.get("replicas", 1)) * int(parallelism)
        raise TrainJobError(f"JobSet {self.name} has no ReplicatedJob {self.replicated_job!r}")

    def jobs(self) -> List[Dict[str, Any]]:
        """The batch Jobs of the node ReplicatedJob."""
        selector = f"{_JOBSET_NAME}={self.name},{_REPLICATED_JOB}={self.replicated_job}"
        return kube.list_objects("jobs", self.namespace, selector)

    def pinned_node(self) -> Optional[str]:
        """The node the TrainJob's own pod template names, if any.

        From the runtime's node pod template and the runtime patches of other
        managers, merged in order the way the Trainer does (nodeSelector keys).
        """
        obj = self.obj()
        ref = obj["spec"]["runtimeRef"]
        if ref.get("kind", "ClusterTrainingRuntime") == "TrainingRuntime":
            runtime = kube.get("trainingruntimes.trainer.kubeflow.org", ref["name"], self.namespace)
        else:
            runtime = json.loads(kube.run(
                ["get", "clustertrainingruntimes.trainer.kubeflow.org", ref["name"], "-o", "json"]))
        selector: Dict[str, str] = {}
        specs = [(runtime or {}).get("spec", {}).get("template", {}).get("spec", {})]
        specs += [p.get("trainingRuntimeSpec", {}).get("template", {}).get("spec", {})
                  for p in obj["spec"].get("runtimePatches") or []
                  if p.get("manager") != PATCH_MANAGER]
        for spec in specs:
            for rjob in (spec or {}).get("replicatedJobs") or []:
                if rjob.get("name") == self.replicated_job:
                    pod = (((rjob.get("template") or {}).get("spec") or {}).get("template") or {}).get("spec") or {}
                    selector.update(pod.get("nodeSelector") or {})
        return selector.get(HOSTNAME_LABEL)

    def wait_template(self, node: Optional[str], timeout: float = 120) -> None:
        """Until the JobSet's node pod template carries the gate and names *node* (None: no node).

        The Trainer rebuilds the JobSet from the TrainJob asynchronously.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for rjob in (self.jobset() or {}).get("spec", {}).get("replicatedJobs", []):
                if rjob["name"] != self.replicated_job:
                    continue
                spec = rjob["template"]["spec"]["template"]["spec"]
                selector = spec.get("nodeSelector") or {}
                gated = any(g.get("name") == GATE for g in spec.get("schedulingGates") or [])
                if gated and selector.get(HOSTNAME_LABEL) == node:
                    return
            time.sleep(1)
        raise TrainJobError(f"JobSet {self.name} did not take the restore patch in {timeout:.0f}s")

    def recreate_jobs_pinned_to_a_node(self, timeout: float = 120) -> List[str]:
        """Have JobSet recreate suspended Jobs whose pod template names a node.

        On resume JobSet merges its template's nodeSelector into the Jobs and
        never removes a key, and a Job that ran once keeps its pod template
        immutable. A node chosen by an earlier restore would stay and forbid
        placing pods on other nodes; a deleted Job comes back from the
        JobSet's current template.
        """
        stale = [job["metadata"]["name"] for job in self.jobs()
                 if HOSTNAME_LABEL in (job["spec"]["template"]["spec"].get("nodeSelector") or {})]
        if not stale:
            return []
        old_uids = {job["metadata"]["uid"] for job in self.jobs()}
        for name in stale:
            kube.run(["delete", "job", name, "-n", self.namespace, "--wait=true"], timeout=timeout)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            jobs = self.jobs()
            names = {job["metadata"]["name"] for job in jobs if job["metadata"]["uid"] not in old_uids}
            if set(stale) <= names:
                return stale
            time.sleep(1)
        raise TrainJobError(f"JobSet {self.name} did not recreate Jobs {stale} in {timeout:.0f}s")

    def active_jobs(self) -> int:
        jobset = self.jobset() or {}
        return sum(int(s.get("active") or 0)
                   for s in jobset.get("status", {}).get("replicatedJobsStatus") or [])

    # -- checkpoint record --------------------------------------------------

    def save_plan(self, plan: Dict[str, Any]) -> None:
        kube.patch(TRAINJOB, self.name, self.namespace, "merge",
                   {"metadata": {"annotations": {PLAN_ANNOTATION: json.dumps(plan)}}})

    def load_plan(self) -> Optional[Dict[str, Any]]:
        raw = (self.obj()["metadata"].get("annotations") or {}).get(PLAN_ANNOTATION)
        return json.loads(raw) if raw else None

    # -- suspend / resume ---------------------------------------------------

    def set_suspend(self, suspend: bool) -> None:
        kube.patch(TRAINJOB, self.name, self.namespace, "merge", {"spec": {"suspend": suspend}})

    def wait_inactive(self, timeout: float = 300) -> None:
        """Until no node pod exists and the JobSet reports no active Job."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.node_pods(include_terminating=True) and self.active_jobs() == 0:
                return
            time.sleep(1)
        raise TrainJobError(f"node pods of {self.name} still exist {timeout:.0f}s after the suspend")

    def set_restore_patch(self, node_selector: Optional[Dict[str, str]]) -> None:
        """Add or replace FluidCR's runtime patch: the gate, and a node for every pod.

        The Trainer accepts runtime patch changes only while the TrainJob is
        suspended and its Jobs are inactive.
        """
        pod_spec: Dict[str, Any] = {"schedulingGates": [{"name": GATE}]}
        if node_selector:
            pod_spec["nodeSelector"] = node_selector
        entry = {
            "manager": PATCH_MANAGER,
            "trainingRuntimeSpec": {"template": {"spec": {"replicatedJobs": [{
                "name": self.replicated_job,
                "template": {"spec": {"template": {"spec": pod_spec}}},
            }]}}},
        }
        patches = self.obj()["spec"].get("runtimePatches") or []
        for i, existing in enumerate(patches):
            if existing.get("manager") == PATCH_MANAGER:
                op = [{"op": "replace", "path": f"/spec/runtimePatches/{i}", "value": entry}]
                break
        else:
            if patches:
                op = [{"op": "add", "path": "/spec/runtimePatches/-", "value": entry}]
            else:
                op = [{"op": "add", "path": "/spec/runtimePatches", "value": [entry]}]
        kube.patch(TRAINJOB, self.name, self.namespace, "json", op)

    def wait_gated_pods(self, count: int, timeout: float = 300) -> List[NodePod]:
        deadline = time.monotonic() + timeout
        pods: List[NodePod] = []
        while time.monotonic() < deadline:
            pods = [p for p in self.node_pods() if p.gated]
            if len(pods) >= count:
                return pods
            started = [p.name for p in self.node_pods() if not p.gated]
            if started:
                raise TrainJobError(
                    f"node pods started without the restore gate: {started} "
                    "(the JobSet did not take the runtime patch)")
            time.sleep(1)
        raise TrainJobError(f"{len(pods)} of {count} gated node pods after {timeout:.0f}s")

    # -- per pod --------------------------------------------------------------

    def release_for_restore(self, pod: NodePod, archive: str, node: Optional[str]) -> None:
        """Point a gated pod at its archive (and a node), then let it be scheduled.

        The annotation is read when the kubelet creates the container, after
        scheduling; a gated pod accepts a new nodeSelector entry.
        """
        body: Dict[str, Any] = {"metadata": {"annotations": {
            RESTORE_ANNOTATION.format(container=self.container): archive}}}
        if node:
            body["spec"] = {"nodeSelector": {HOSTNAME_LABEL: node}}
        kube.patch("pod", pod.name, self.namespace, "strategic", body)
        self.ungate(pod)

    def ungate(self, pod: NodePod) -> None:
        """Remove FluidCR's gate from a pod, leaving any other gate (e.g. Kueue's)."""
        gates = pod.raw.get("spec", {}).get("schedulingGates") or []
        rest = [g for g in gates if g.get("name") != GATE]
        if rest:
            op = [{"op": "replace", "path": "/spec/schedulingGates", "value": rest}]
        else:
            op = [{"op": "remove", "path": "/spec/schedulingGates"}]
        kube.patch("pod", pod.name, self.namespace, "json", op)
