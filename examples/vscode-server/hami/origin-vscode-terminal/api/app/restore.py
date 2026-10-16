"""The restore flow: build the manifest, apply it, wait for the container.

The archive is a file on the node that wrote it, and CRI-O reads it while it
creates the container. So a restore is an ordinary pod create with two fields
changed -- the `checkpoint-restore.crio.io/<container>` annotation and the
nodeSelector -- against the manifest the pod was applied with. Everything else
stays as it was: the restored process still fits the container the archive was
taken from, down to its GPU slice.

Nothing here deletes anything. A pod of that name still being there ends the
call before a single field is changed, and the caller is told which `kubectl
delete` to run. Removing a running pod is not a side effect an HTTP call should
have.

The caller gets seven fields back. The manifest that was applied, and every
step that led to it, go to this process's stdout:
`kubectl logs deploy/fluidcr-api -n anhvt-cr`.
"""

import time
from typing import Any, Dict, Optional, Tuple

from . import kube, manifest, workers
from .workers import Log, StepFailed

# A pod create is watched, not waited on: the interesting failures (a stale
# restartCount the kubelet refuses, an archive CRI-O cannot read, a binary the
# node's CPU has no instruction for) all show up as a container status within
# seconds.
READY_POLL_INTERVAL = 2.0

# Reasons that will not clear on their own. The kubelet keeps retrying some of
# them, but a caller waiting on an answer is better served by the reason than
# by a ten-minute wait that ends in the same one.
TERMINAL_WAITING = {
    "CreateContainerError",
    "CreateContainerConfigError",
    "RunContainerError",
    "CrashLoopBackOff",
    "ImagePullBackOff",
    "ErrImagePull",
    "InvalidImageName",
}


class PodAlreadyExists(RuntimeError):
    """The name is taken. Raised before anything is changed, so a retry is free."""


def run_restore(
    namespace: str,
    pod: str,
    container: str,
    pod_yaml: str,
    node: str,
    checkpoint_path: str,
    resume_after_restore: bool = False,
    restore_timeout: int = 600,
    log: Log = print,
) -> Dict[str, Any]:
    """Run one restore. Returns the seven fields.

    Raises PodAlreadyExists, and nothing else: every other failure is an answer
    with `status: failed`, because by then a pod has been created and the
    caller needs to be told what it is doing.
    """
    applied = False
    try:
        _require_free_name(log, namespace, pod)
        document = _build(log, pod_yaml, namespace, pod, container, node, checkpoint_path)
        _apply(log, document)
        applied = True
        _wait_started(log, namespace, pod, container, restore_timeout)
        status = "succeeded"
        message = f"{container} restored on node {node}"
    except PodAlreadyExists:
        # The one failure that is not an answer: nothing was changed, so the
        # caller can delete the pod and send the same request again.
        raise
    except StepFailed as failure:
        status, message = "failed", str(failure)
    except Exception as err:  # noqa: BLE001 - a restore never takes the API down with it
        status, message = "failed", f"unexpected error: {err!r}"

    if applied and status == "failed":
        message += f" -- pod {namespace}/{pod} was created and is still there"
    elif status == "succeeded" and resume_after_restore:
        if not workers.resume_workers(log, namespace, pod, container):
            message += " -- resume failed, the job is still paused"

    log(f"{status}: {message}")
    return {
        "status": status,
        "message": message,
        "node": node,
        "pod": pod,
        "container": container,
        "checkpoint_path": checkpoint_path,
        "resume_after_restore": "true" if resume_after_restore else "false",
    }


def _require_free_name(log: Log, namespace: str, pod: str) -> None:
    """A restore recreates the pod, so its name has to be free first."""
    try:
        existing = kube.find_pod(namespace, pod)
    except kube.CommandError as err:
        raise StepFailed(str(err)) from err

    if existing is not None:
        phase = (existing.get("status") or {}).get("phase") or "unknown"
        raise PodAlreadyExists(
            f"pod {namespace}/{pod} already exists ({phase}); "
            f"delete it first: kubectl delete pod {pod} -n {namespace}"
        )
    log(f"the name {namespace}/{pod} is free")


def _build(
    log: Log,
    pod_yaml: str,
    namespace: str,
    pod: str,
    container: str,
    node: str,
    checkpoint_path: str,
) -> str:
    try:
        document = manifest.build(pod_yaml, namespace, pod, container, node, checkpoint_path)
    except manifest.ManifestError as err:
        raise StepFailed(str(err)) from err

    log(
        f"{manifest.RESTORE_ANNOTATION_PREFIX}{container} -> {checkpoint_path}, "
        f"pinned to {node}"
    )
    log("--- manifest ---")
    for line in document.splitlines():
        log(line)
    log("--- end manifest ---")
    return document


def _apply(log: Log, document: str) -> None:
    log("$ kubectl apply -f -")
    result = kube.apply_manifest(document)
    workers.echo(log, result)
    if not result.ok:
        raise StepFailed(f"the pod could not be created (exit {result.exit_code})")


def _wait_started(
    log: Log, namespace: str, pod: str, container: str, restore_timeout: int
) -> None:
    """Wait until the restored container is running.

    Created is not restored: CRI-O reads the archive while it creates the
    container, so everything that can go wrong with the checkpoint goes wrong
    after the pod object exists and before the container runs.
    """
    log(f"waiting for {container} to start")
    deadline = time.monotonic() + restore_timeout
    next_report = time.monotonic() + workers.WAIT_REPORT_INTERVAL
    last = "not created yet"

    while True:
        try:
            pod_object = kube.find_pod(namespace, pod)
        except kube.CommandError as err:
            raise StepFailed(str(err)) from err

        if pod_object is None:
            # Applied a moment ago, so this is the API server not having caught
            # up rather than the pod being gone.
            last = "not created yet"
        else:
            phase = (pod_object.get("status") or {}).get("phase") or "Pending"
            if phase == "Failed":
                raise StepFailed(f"the pod ended up Failed: {_pod_reason(pod_object)}")

            state, last = _container_state(pod_object, container)
            if state == "running":
                log(f"{container} is running")
                return
            if state == "terminal":
                raise StepFailed(f"{container} did not start: {last}")

        if time.monotonic() >= deadline:
            raise StepFailed(f"{container} had not started {restore_timeout}s after the apply: {last}")

        now = time.monotonic()
        if now >= next_report:
            log(f"still waiting: {last}")
            next_report = now + workers.WAIT_REPORT_INTERVAL
        time.sleep(READY_POLL_INTERVAL)


def _container_state(pod_object: Dict[str, Any], container: str) -> Tuple[str, str]:
    """(verdict, one line for a human). The verdict is running/terminal/waiting."""
    statuses = (pod_object.get("status") or {}).get("containerStatuses") or []
    for status in statuses:
        if status.get("name") != container:
            continue

        state = status.get("state") or {}
        if "running" in state:
            return "running", "running"

        terminated = state.get("terminated")
        if terminated:
            return "terminal", (
                f"terminated with exit code {terminated.get('exitCode')} "
                f"({terminated.get('reason') or 'no reason given'})"
            )

        waiting = state.get("waiting") or {}
        reason = str(waiting.get("reason") or "Waiting")
        detail = str(waiting.get("message") or "").strip()
        line = f"{reason}: {detail}" if detail else reason
        return ("terminal" if reason in TERMINAL_WAITING else "waiting"), line

    return "waiting", "the container has no status yet"


def _pod_reason(pod_object: Dict[str, Any]) -> str:
    status = pod_object.get("status") or {}
    reason: Optional[str] = status.get("reason")
    message: Optional[str] = status.get("message")
    return " ".join(part for part in (reason, message) if part) or "no reason given"
