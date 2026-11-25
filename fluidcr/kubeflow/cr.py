"""Checkpoint and restore of a TrainJob (see fluidcr.kubeflow)."""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from fluidcr.kubeflow import kube
from fluidcr.kubeflow.archives import Nodes
from fluidcr.kubeflow.trainjob import HOSTNAME_LABEL, NodePod, TrainJob, TrainJobError

Log = Callable[[str], None]

PLAN_VERSION = 1

# Printed by FluidCR in every rank that loads a checkpoint.
_RESUMED = re.compile(r"resuming from global step (\d+)")


def _default_log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def _parallel(fn: Callable[[Any], Any], items: List[Any]) -> List[Any]:
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=len(items)) as pool:
        return list(pool.map(fn, items))


def pod_status(tj: TrainJob, pod: str) -> Dict[str, Any]:
    """``fluidcr-ctrl status`` of a node pod."""
    return json.loads(kube.exec_in(pod, tj.namespace, ["fluidcr-ctrl", "status"],
                                   container=tj.container, timeout=60))


def saved_steps(status: Dict[str, Any]) -> Dict[str, int]:
    """Saved global step per rank of one node pod, from its status."""
    for key in ("torchrun_rank_steps", "deepspeed_rank_steps"):
        if status.get(key):
            return {k: int(v) for k, v in status[key].items()}
    if status.get("own_global_step") is not None:
        return {"rank0": int(status["own_global_step"])}
    return {}


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------


def park(tj: TrainJob, pods: List[NodePod], log: Log, timeout: float = 600) -> Dict[str, Dict[str, int]]:
    """Ask every node pod to checkpoint; return the saved steps per pod hostname.

    Every pod is asked, so every torchrun forwards the request and waits for
    its ranks: one process alone stops at once, several ranks agree on the
    next optimizer-step boundary.
    """
    started = time.monotonic()

    def ask(pod: NodePod) -> str:
        return kube.exec_in(pod.name, tj.namespace,
                            ["fluidcr-ctrl", "checkpoint", "--rank", "all", "--wait"],
                            container=tj.container, timeout=timeout)

    try:
        _parallel(ask, pods)
    except kube.KubeError as exc:
        raise TrainJobError(f"checkpoint request failed: {exc}") from exc

    steps: Dict[str, Dict[str, int]] = {}
    for pod in pods:
        deadline = time.monotonic() + timeout
        while True:
            status = pod_status(tj, pod.name)
            age = status.get("own_lock_age_seconds")
            fresh = age is not None and age <= time.monotonic() - started + 5
            if status.get("own_lock") and fresh and not status.get("gpu_holders"):
                break
            if time.monotonic() > deadline:
                raise TrainJobError(f"{pod.name} did not park: {json.dumps(status)[:400]}")
            time.sleep(1)
        steps[pod.hostname] = saved_steps(status)
    log(f"parked {len(pods)} node pod(s) in {time.monotonic() - started:.1f}s; "
        f"saved steps {_steps_text(steps)}")
    values = {v for s in steps.values() for v in s.values()}
    if len(values) > 1:
        log(f"WARNING: ranks saved different steps: {_steps_text(steps)}")
    return steps


def _steps_text(steps: Dict[str, Dict[str, int]]) -> str:
    return " ".join(f"{h}:{','.join(f'{r}={v}' for r, v in sorted(s.items()))}"
                    for h, s in sorted(steps.items()))


def checkpoint(tj: TrainJob, *, log: Log = _default_log, timeout: float = 600) -> Dict[str, Any]:
    """Park the TrainJob, dump every node container, record the archives.

    The pods stay parked: ``restore`` moves them, ``resume`` lets them go on
    where they are.
    """
    pods = tj.node_pods()
    expected = tj.expected_pods()
    not_running = [p.name for p in pods if p.phase != "Running"]
    if len(pods) != expected or not_running:
        raise TrainJobError(
            f"{tj.name}: {len(pods)} of {expected} node pods, not running: {not_running}")
    steps = park(tj, pods, log, timeout)

    def dump(pod: NodePod) -> Dict[str, Any]:
        t0 = time.monotonic()
        archive = kube.checkpoint_container(pod.node, tj.namespace, pod.name, tj.container)
        log(f"dumped {pod.name} on {pod.node} in {time.monotonic() - t0:.1f}s: {archive}")
        return {"hostname": pod.hostname, "index": pod.index, "pod": pod.name,
                "node": pod.node, "archive": archive, "steps": steps[pod.hostname]}

    plan = {
        "version": PLAN_VERSION,
        "trainjob": tj.name,
        "namespace": tj.namespace,
        "container": tj.container,
        "takenAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pods": _parallel(dump, pods),
    }
    tj.save_plan(plan)
    log(f"checkpoint of {tj.name} recorded in its annotation")
    return plan


def resume_in_place(tj: TrainJob, log: Log = _default_log) -> None:
    """Release the parked launchers of the running pods (no restore)."""
    for pod in tj.node_pods():
        kube.exec_in(pod.name, tj.namespace, ["fluidcr-ctrl", "resume", "--all"],
                     container=tj.container, timeout=60)
    log(f"released the launchers of {tj.name}")


# ---------------------------------------------------------------------------
# Restore
# ---------------------------------------------------------------------------


def placement(plan: Dict[str, Any], to: Optional[str], place: Dict[str, str]) -> Dict[str, str]:
    """Destination node per pod hostname: *place* (by hostname or node index),
    else *to*, else the node the archive was taken on."""
    out = {}
    for entry in plan["pods"]:
        node = place.get(entry["hostname"]) or place.get(str(entry["index"])) or to or entry["node"]
        out[entry["hostname"]] = node
    return out


def restore(tj: TrainJob, *, nodes: Nodes, to: Optional[str] = None,
            place: Optional[Dict[str, str]] = None, resume: bool = True,
            log: Log = _default_log, timeout: float = 600) -> Dict[str, Any]:
    """Recreate the TrainJob's node pods from the last checkpoint's archives."""
    plan = tj.load_plan()
    if not plan:
        raise TrainJobError(f"{tj.name} has no checkpoint (annotation missing)")
    dest = placement(plan, to, place or {})
    entries = {e["hostname"]: e for e in plan["pods"]}

    # Replace the pods: the suspend deletes them through the Job controller.
    if not tj.suspended():
        tj.set_suspend(True)
        log(f"suspended {tj.name}")
    tj.wait_inactive(timeout)
    log("node pods gone")

    # An archive exists only on the node that wrote it.
    archives = {}
    for host, entry in entries.items():
        archive = entry["archive"]
        if dest[host] != entry["node"]:
            t0 = time.monotonic()
            archive = nodes.copy(archive, entry["node"], dest[host])
            log(f"copied the archive of {host} {entry['node']} -> {dest[host]} "
                f"in {time.monotonic() - t0:.1f}s")
        archives[host] = archive

    # Each gated pod gets its node, unless the TrainJob pins the node pod
    # template to a node itself: then the template's node is replaced, and
    # every pod goes to the same node.
    pinned = tj.pinned_node()
    per_pod = pinned is None
    if pinned:
        targets = set(dest.values())
        if len(targets) > 1:
            raise TrainJobError(
                f"the TrainJob pins its node pods to {HOSTNAME_LABEL}={pinned}; they cannot be "
                "spread over several nodes (pin them with a preferred node affinity instead)")
        target = targets.pop()
        tj.set_restore_patch({HOSTNAME_LABEL: target} if target != pinned else None)
        tj.wait_template(target)
    else:
        tj.set_restore_patch(None)
        tj.wait_template(None)
        recreated = tj.recreate_jobs_pinned_to_a_node(timeout)
        if recreated:
            log(f"recreated Jobs {recreated}: their pod template still named a node")
    tj.set_suspend(False)
    log(f"resumed {tj.name} with the restore gate; placement {dest}")

    gated = tj.wait_gated_pods(len(entries), timeout)
    for pod in gated:
        if pod.hostname not in entries:
            raise TrainJobError(f"no archive for node pod {pod.hostname}")
        tj.release_for_restore(pod, archives[pod.hostname], dest[pod.hostname] if per_pod else None)
    log(f"released {len(gated)} gated pod(s) for restore")

    restored = _wait_restored(tj, len(entries), timeout, log)
    if not resume:
        log("launchers left parked (--no-resume)")
        return {"plan": plan, "placement": dest, "pods": [p.name for p in restored]}

    offsets = {p.name: len(kube.logs(p.name, tj.namespace, tj.container).splitlines())
               for p in restored}
    for pod in restored:
        kube.exec_in(pod.name, tj.namespace, ["fluidcr-ctrl", "resume", "--all"],
                     container=tj.container, timeout=60)
    log("launchers released")
    resumed = _wait_resumed(tj, restored, offsets, plan, timeout, log)
    return {"plan": plan, "placement": dest, "pods": [p.name for p in restored], "resumed": resumed}


def _wait_restored(tj: TrainJob, count: int, timeout: float, log: Log) -> List[NodePod]:
    """Until every node pod runs its restored container, parked at its lock."""
    deadline = time.monotonic() + timeout
    while True:
        pods = tj.node_pods()
        running = [p for p in pods if "running" in p.container_state(tj.container)]
        for pod in pods:
            waiting = pod.container_state(tj.container).get("waiting") or {}
            if waiting.get("reason") in ("CreateContainerError", "CrashLoopBackOff",
                                         "ErrImagePull", "ImagePullBackOff",
                                         "CreateContainerConfigError", "RunContainerError"):
                raise TrainJobError(f"restore of {pod.name} failing: {waiting}")
            terminated = pod.container_state(tj.container).get("terminated")
            if terminated:
                raise TrainJobError(f"restored container of {pod.name} exited: {terminated}")
        if len(running) == count:
            break
        if time.monotonic() > deadline:
            raise TrainJobError(f"{len(running)} of {count} restored pods running after {timeout:.0f}s")
        time.sleep(1)
    # A restored launcher comes back parked at its lock. A container started
    # from the image instead would have cleared its node directory: no lock.
    for pod in running:
        status = pod_status(tj, pod.name)
        if not status.get("own_lock"):
            raise TrainJobError(f"{pod.name} runs but is not parked: it was not restored "
                                "from the archive")
    log("restored: " + ", ".join(f"{p.name} on {p.node}" for p in running))
    return running


def _wait_resumed(tj: TrainJob, pods: List[NodePod], offsets: Dict[str, int],
                  plan: Dict[str, Any], timeout: float, log: Log) -> Dict[str, List[int]]:
    """Until every rank reports the step it resumed from; check it against the plan."""
    expected = sorted(v for e in plan["pods"] for v in e["steps"].values())
    deadline = time.monotonic() + timeout
    found: Dict[str, List[int]] = {}
    while time.monotonic() < deadline:
        found = {}
        for pod in pods:
            lines = kube.logs(pod.name, tj.namespace, tj.container).splitlines()[offsets[pod.name]:]
            found[pod.name] = [int(m.group(1)) for line in lines for m in [_RESUMED.search(line)] if m]
        if sum(len(v) for v in found.values()) >= len(expected):
            break
        time.sleep(2)
    got = sorted(v for vs in found.values() for v in vs)
    log(f"ranks resumed from global steps {got} (saved {expected})")
    if got != expected:
        raise TrainJobError(f"resumed steps {got} differ from the saved {expected}")
    return found
