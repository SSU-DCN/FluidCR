"""The checkpoint flow: read the pod, park the job, dump the container.

This is the two-step manual flow of the origin-vscode-terminal variant as one
HTTP call -- `fluidcr-ctrl checkpoint --rank all` in a terminal, then
`checkpoint-pod-vscode-server.sh` on the node -- and it keeps that flow's two
hard-won rules:

* the signal is not the pause. `fluidcr-ctrl checkpoint --rank all` bumps the
  generation, writes the manifest and sends SIGUSR1, then returns. Only the
  `--pid` branch waits. So this waits on `fluidcr-ctrl status` instead, until no
  worker holds a GPU and a lock is on disk -- fluidcr's own description of the
  only safe moment to dump.
* a failed round leaves the job paused. Releasing it would move the job past
  the state the archive holds, and a retry needs that state. Only an explicit
  `resume_after_checkpoint` lets it go.

The pod is read once, first, before anything is disturbed: that one read
carries the kubelet to post to, the node the archive will land on, and the
manifest a later restore has to be built from. A pod that cannot be read costs
nothing at that point, whereas the same failure after the signal leaves a job
parked for no archive.

The caller gets six fields back. Everything else a round has to say -- the
commands, their exit codes, what they printed -- goes to this process's stdout,
which is `kubectl logs deploy/fluidcr-api -n anhvt-cr`.
"""

from typing import Any, Dict, List, Tuple

from . import kube, manifest, workers
from .workers import Log, StepFailed


def run_checkpoint(
    namespace: str,
    pod: str,
    container: str,
    resume_after_checkpoint: bool = False,
    pause_timeout: int = 330,
    checkpoint_timeout: int = 600,
    log: Log = print,
) -> Dict[str, Any]:
    """Run one round. Returns the six fields; raises nothing.

    Every value is a string, empty where there is nothing to say: a null or a
    boolean reads back as a different type in every language that consumes it.
    """
    node = ""
    checkpoint_path = ""
    pod_yaml = ""
    paused = False

    try:
        address, node, pod_yaml = _read_pod(log, namespace, pod)
        workers.signal_workers(log, namespace, pod, container, pause_timeout)
        paused = True
        workers.wait_gpu_released(log, namespace, pod, container, pause_timeout)
        checkpoint_path = _dump_container(
            log, namespace, pod, container, address, checkpoint_timeout
        )
        status = "succeeded"
        message = f"checkpoint written on node {node}"
    except StepFailed as failure:
        status, message = "failed", str(failure)
    except Exception as err:  # noqa: BLE001 - a round never takes the API down with it
        status, message = "failed", f"unexpected error: {err!r}"

    if paused and resume_after_checkpoint:
        if not workers.resume_workers(log, namespace, pod, container):
            message += " -- resume failed, the job is still paused"
    elif paused and status == "failed":
        message += " -- the job is still paused"

    log(f"{status}: {message}")
    return {
        "status": status,
        "message": message,
        "node": node,
        "checkpoint_path": checkpoint_path,
        "resume_after_checkpoint": "true" if resume_after_checkpoint else "false",
        "pod_yaml": pod_yaml,
    }


def _read_pod(log: Log, namespace: str, pod: str) -> Tuple[str, str, str]:
    """One read, three answers: kubelet address, node, and the manifest.

    checkpoint-pod-vscode-server.sh posts to localhost because it runs on the
    node; from inside the cluster the node has to be looked up, and
    status.hostIP is the pod's own record of where it landed. A pod cannot move
    node while it runs, so this address still holds after the pause.
    """
    try:
        pod_object = kube.get_pod(namespace, pod)
    except kube.CommandError as err:
        raise StepFailed(str(err)) from err

    address = (pod_object.get("status") or {}).get("hostIP")
    node = (pod_object.get("spec") or {}).get("nodeName") or "unknown"
    if not address:
        raise StepFailed(f"pod {namespace}/{pod} has no status.hostIP yet")

    log(f"kubelet at {address}:{kube.KUBELET_PORT}, node {node}")
    return address, node, _capture_manifest(log, namespace, pod, pod_object)


def _capture_manifest(log: Log, namespace: str, pod: str, pod_object: Dict[str, Any]) -> str:
    """The manifest a restore will be built from. Never ends the round.

    An archive without the manifest that produced it is still an archive, and
    the dump is what this call is for. A pod with no manifest to capture is
    reported here and refused later, by the restore that needs it.
    """
    try:
        captured = manifest.capture(pod_object)
    except manifest.ManifestError as err:
        log(f"no manifest captured: {err}")
        return ""

    if not captured:
        log(
            f"no manifest captured: pod {namespace}/{pod} carries no "
            f"{manifest.LAST_APPLIED} (it was not created with `kubectl apply`), "
            "so this archive cannot be restored through the API"
        )
        return ""

    log(f"manifest captured ({len(captured.splitlines())} lines)")
    return captured


def _dump_container(
    log: Log, namespace: str, pod: str, container: str, address: str, checkpoint_timeout: int
) -> str:
    """Ask the kubelet for the archive. Returns the path it named."""
    log(
        f"$ POST https://{address}:{kube.KUBELET_PORT}/checkpoint/"
        f"{namespace}/{pod}/{container}?timeout={checkpoint_timeout}"
    )
    try:
        status, body = kube.post_checkpoint(
            address, namespace, pod, container, checkpoint_timeout
        )
    except RuntimeError as err:
        raise StepFailed(str(err)) from err

    log(f"kubelet answered {status}")
    if status != 200:
        # 401/403 here is the service account missing `create` on
        # nodes/checkpoint, which deploy/rbac.yaml grants.
        raise StepFailed(f"kubelet answered {status}: {body.strip() or '(no body)'}")

    archives: List[str] = kube.checkpoint_archives(body)
    if not archives:
        raise StepFailed(
            f"kubelet answered 200 but named no archive: {body.strip() or '(no body)'}"
        )
    # The kubelet names one archive per call; the rest, if any, are in the log.
    log(f"archive: {', '.join(archives)}")
    return archives[0]
