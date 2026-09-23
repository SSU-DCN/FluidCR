"""The checkpoint flow: signal the workers, dump the container, optionally resume.

This is the panel extension's `Checkpoint training` button as an HTTP call, and
it keeps that button's two hard-won rules:

* the signal is not the pause. `fluidcr-ctrl checkpoint --rank all` bumps the
  generation, writes the manifest and sends SIGUSR1, then returns. Only the
  `--pid` branch waits. So this waits on `fluidcr-ctrl status` instead, until no
  worker holds a GPU and a lock is on disk -- fluidcr's own description of the
  only safe moment to dump.
* a failed round leaves the job paused. Releasing it would move the job past
  the state the archive holds, and a retry needs that state. Only an explicit
  `resume_after_checkpoint` lets it go.

The caller gets five fields back. Everything else a round has to say -- the
commands, their exit codes, what they printed -- goes to this process's stdout,
which is `kubectl logs deploy/fluidcr-api -n anhvt-cr`.
"""

import json
import re
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple

from . import kube

PAUSE_COMMAND = ["fluidcr-ctrl", "checkpoint", "--rank", "all"]
RESUME_COMMAND = ["fluidcr-ctrl", "resume", "--all"]
STATUS_COMMAND = ["fluidcr-ctrl", "status"]

# The rank branch prints only these three: `checkpoint-signalled`,
# `skipped-no-gpu` for a worker holding no GPU, and `gone` for one that exited
# between being registered and being signalled. Only the first is a rank that
# will park.
RANK_SIGNALLED = re.compile(r"^PID\s+\d+:\s+checkpoint-signalled$")

# `fluidcr-ctrl status` is about two seconds of Python interpreter startup, so
# the poll is deliberately unhurried.
PARK_POLL_INTERVAL = 2.0

# How often the wait says in the log that it is still waiting.
WAIT_REPORT_INTERVAL = 30.0

# Margin on top of the timeout the tool itself honours, so that a report from
# fluidcr-ctrl beats a `kubectl exec` this API killed.
EXEC_GRACE = 30

Log = Callable[[str], None]


class CheckpointFailed(RuntimeError):
    """A step that ends the round. Its message becomes the `message` field."""


def run_checkpoint(
    namespace: str,
    pod: str,
    container: str,
    resume_after_checkpoint: bool = False,
    pause_timeout: int = 330,
    checkpoint_timeout: int = 600,
    log: Log = print,
) -> Dict[str, Any]:
    """Run one round. Returns the five fields; raises nothing.

    Every value is a string, empty where there is nothing to say: a null or a
    boolean reads back as a different type in every language that consumes it.
    """
    node = ""
    checkpoint_path = ""
    paused = False

    try:
        _signal_workers(log, namespace, pod, container, pause_timeout)
        paused = True
        _wait_gpu_released(log, namespace, pod, container, pause_timeout)
        address, node = _locate_kubelet(log, namespace, pod)
        checkpoint_path = _dump_container(
            log, namespace, pod, container, address, checkpoint_timeout
        )
        status = "succeeded"
        message = f"checkpoint written on node {node}"
    except CheckpointFailed as failure:
        status, message = "failed", str(failure)
    except Exception as err:  # noqa: BLE001 - a round never takes the API down with it
        status, message = "failed", f"unexpected error: {err!r}"

    if paused and resume_after_checkpoint:
        if not _resume_workers(log, namespace, pod, container):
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
    }


def _signal_workers(
    log: Log, namespace: str, pod: str, container: str, pause_timeout: int
) -> None:
    log(_exec_line(namespace, pod, container, PAUSE_COMMAND))
    result = kube.exec_in_container(
        namespace,
        pod,
        container,
        PAUSE_COMMAND,
        timeout=pause_timeout + EXEC_GRACE,
    )
    _echo(log, result)

    if not result.ok:
        raise CheckpointFailed(f"the workers could not be signalled (exit {result.exit_code})")

    statuses = [line.strip() for line in result.output.splitlines() if line.strip().startswith("PID ")]
    if not statuses:
        # No GPU worker was registered, so nothing was signalled. The CLI has
        # already printed why, and that output is in the log.
        raise CheckpointFailed("no worker answered the checkpoint signal")

    missed = [line for line in statuses if not RANK_SIGNALLED.match(line)]
    if missed:
        raise CheckpointFailed("not every worker was signalled: " + "; ".join(missed))


def _wait_gpu_released(
    log: Log, namespace: str, pod: str, container: str, pause_timeout: int
) -> None:
    """Wait until the job has come to rest on its lock.

    `gpu_workers_alive` at zero with a lock present means the worker saved its
    state into the launcher's memfd, released its VRAM and exited. Dumping
    earlier catches a process still holding GPU memory.
    """
    log("waiting for the workers to release the GPU")
    deadline = time.monotonic() + pause_timeout
    next_report = time.monotonic() + WAIT_REPORT_INTERVAL

    while True:
        result = kube.exec_in_container(
            namespace,
            pod,
            container,
            STATUS_COMMAND,
            timeout=kube.QUERY_TIMEOUT,
        )
        if not result.ok:
            raise CheckpointFailed(f"cannot read the job status: {result.output}")
        try:
            snapshot = json.loads(result.stdout)
        except json.JSONDecodeError:
            raise CheckpointFailed(f"cannot read the job status: {result.output.strip()}")

        alive = snapshot.get("gpu_workers_alive")
        locks = snapshot.get("locks") or []
        if alive == 0 and locks:
            log(f"job paused, GPU released ({len(locks)} lock(s) on disk)")
            return

        if time.monotonic() >= deadline:
            raise CheckpointFailed(
                f"the workers had not released the GPU {pause_timeout}s after the signal "
                f"({alive} on the GPU, {len(locks)} lock(s))"
            )

        now = time.monotonic()
        if now >= next_report:
            log(f"still waiting: {alive} worker(s) on the GPU, {len(locks)} lock(s)")
            next_report = now + WAIT_REPORT_INTERVAL
        time.sleep(PARK_POLL_INTERVAL)


def _locate_kubelet(log: Log, namespace: str, pod: str) -> Tuple[str, str]:
    """The kubelet to post to, and the node the archive will land on.

    One read for both. checkpoint-pod-vscode-server.sh posts to localhost
    because it runs on the node; from inside the cluster the node has to be
    looked up, and status.hostIP is the pod's own record of where it landed.
    """
    try:
        pod_object = kube.get_pod(namespace, pod)
    except kube.CommandError as err:
        raise CheckpointFailed(str(err)) from err

    address = (pod_object.get("status") or {}).get("hostIP")
    node = (pod_object.get("spec") or {}).get("nodeName") or "unknown"
    if not address:
        raise CheckpointFailed(f"pod {namespace}/{pod} has no status.hostIP yet")

    log(f"kubelet at {address}:{kube.KUBELET_PORT}, node {node}")
    return address, node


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
        raise CheckpointFailed(str(err)) from err

    log(f"kubelet answered {status}")
    if status != 200:
        # 401/403 here is the service account missing `create` on
        # nodes/checkpoint, which deploy/rbac.yaml grants.
        raise CheckpointFailed(f"kubelet answered {status}: {body.strip() or '(no body)'}")

    archives: List[str] = kube.checkpoint_archives(body)
    if not archives:
        raise CheckpointFailed(
            f"kubelet answered 200 but named no archive: {body.strip() or '(no body)'}"
        )
    # The kubelet names one archive per call; the rest, if any, are in the log.
    log(f"archive: {', '.join(archives)}")
    return archives[0]


def _resume_workers(log: Log, namespace: str, pod: str, container: str) -> bool:
    """Let the paused job carry on. Never turns a failed round into a good one."""
    log(_exec_line(namespace, pod, container, RESUME_COMMAND))
    result = kube.exec_in_container(
        namespace,
        pod,
        container,
        RESUME_COMMAND,
        timeout=kube.QUERY_TIMEOUT,
    )
    _echo(log, result)
    return result.ok


def _exec_line(namespace: str, pod: str, container: str, argv: Sequence[str]) -> str:
    """The command as it would be typed, so a failed step can be pasted back."""
    return f"$ kubectl exec -n {namespace} {pod} -c {container} -- {' '.join(argv)}"


def _echo(log: Log, result: kube.CommandResult) -> None:
    for line in result.output.splitlines():
        if line.strip():
            log(line)
