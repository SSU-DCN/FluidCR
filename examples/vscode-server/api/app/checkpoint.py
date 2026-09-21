"""The checkpoint flow: pause the ranks, dump the container, optionally resume.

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
"""

import json
import re
import time
from typing import Any, Dict, List, Tuple

from . import kube
from .jobs import Job, JobFailure
from .models import CheckpointRequest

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

# Margin on top of the timeout the tool itself honours, so that a report from
# fluidcr-ctrl beats a `kubectl exec` this API killed.
EXEC_GRACE = 30


def run_checkpoint(job: Job, request: CheckpointRequest) -> Dict[str, Any]:
    """Run the flow. Returns the job result, or raises JobFailure."""
    paused = False
    try:
        _pause(job, request)
        paused = True
        _wait_for_park(job, request)
        address, node = _locate(job, request)
        archives = _dump(job, request, address)
        return {
            "checkpoint_path": archives[0] if archives else None,
            "archives": archives,
            "node": node,
            "host_ip": address,
        }
    finally:
        # Also on the way out of a failure: the caller asked for the job to be
        # let go either way, and after a failed dump that is the only thing
        # standing between the ranks and their locks.
        if paused and request.resume_after_checkpoint:
            _resume(job, request)


def _pause(job: Job, request: CheckpointRequest) -> None:
    step = job.begin("pause", f"kubectl exec ... -- {' '.join(PAUSE_COMMAND)}")
    result = kube.exec_in_container(
        request.namespace,
        request.pod,
        request.container,
        PAUSE_COMMAND,
        timeout=request.pause_timeout + EXEC_GRACE,
    )
    job.finish_step(step, result.exit_code, result.stdout, result.stderr)

    if not result.ok:
        raise JobFailure(f"pausing the ranks failed: {result.output}")

    statuses = [line.strip() for line in result.output.splitlines() if line.strip().startswith("PID ")]
    if not statuses:
        # No GPU worker was registered, so nothing was signalled. The CLI has
        # already printed why, and that output is on the step.
        raise JobFailure("no worker answered the checkpoint signal")

    missed = [line for line in statuses if not RANK_SIGNALLED.match(line)]
    if missed:
        raise JobFailure("not every worker was signalled: " + "; ".join(missed))


def _wait_for_park(job: Job, request: CheckpointRequest) -> None:
    """Wait until the job has come to rest on its lock.

    `gpu_workers_alive` at zero with a lock present means the worker saved its
    state into the launcher's memfd, released its VRAM and exited. Dumping
    earlier catches a process still holding GPU memory.
    """
    step = job.begin("wait-for-park", f"kubectl exec ... -- {' '.join(STATUS_COMMAND)}")
    deadline = time.monotonic() + request.pause_timeout
    snapshot: Dict[str, Any] = {}
    attempts = 0

    while True:
        attempts += 1
        result = kube.exec_in_container(
            request.namespace,
            request.pod,
            request.container,
            STATUS_COMMAND,
            timeout=kube.QUERY_TIMEOUT,
        )
        if not result.ok:
            job.finish_step(step, result.exit_code, result.stdout, result.stderr)
            raise JobFailure(f"cannot read the job status: {result.output}")

        try:
            snapshot = json.loads(result.stdout)
        except json.JSONDecodeError:
            job.finish_step(step, result.exit_code, result.stdout, result.stderr)
            raise JobFailure(f"cannot read the job status: {result.output.strip()}")

        alive = snapshot.get("gpu_workers_alive")
        locks = snapshot.get("locks") or []
        if alive == 0 and locks:
            job.finish_step(
                step,
                result.exit_code,
                result.stdout,
                result.stderr,
                note=f"parked after {attempts} poll(s): {len(locks)} lock(s), no worker on the GPU",
            )
            return

        if time.monotonic() >= deadline:
            job.finish_step(step, result.exit_code, result.stdout, result.stderr)
            raise JobFailure(
                f"the job had not stopped {request.pause_timeout}s after the signal "
                f"(gpu_workers_alive {alive}, {len(locks)} lock(s))"
            )

        job.note(step, f"waiting: gpu_workers_alive {alive}, {len(locks)} lock(s)")
        time.sleep(PARK_POLL_INTERVAL)


def _locate(job: Job, request: CheckpointRequest) -> Tuple[str, str]:
    """The kubelet to post to, and the node the archive will land on.

    One read for both. checkpoint-pod-vscode-server.sh posts to localhost
    because it runs on the node; from inside the cluster the node has to be
    looked up, and status.hostIP is the pod's own record of where it landed.
    """
    step = job.begin("locate-kubelet", f"kubectl get pod -n {request.namespace} {request.pod} -o json")
    try:
        pod_object = kube.get_pod(request.namespace, request.pod)
    except kube.CommandError as err:
        job.finish_step(step, err.result.exit_code, err.result.stdout, err.result.stderr)
        raise JobFailure(str(err)) from err

    address = (pod_object.get("status") or {}).get("hostIP")
    node = (pod_object.get("spec") or {}).get("nodeName") or ""
    if not address:
        job.finish_step(step, 1, "", "")
        raise JobFailure(f"pod {request.namespace}/{request.pod} has no status.hostIP yet")

    job.finish_step(
        step,
        0,
        address,
        "",
        note=f"kubelet at {address}:{kube.KUBELET_PORT}, node {node or 'unknown'}",
    )
    return address, node


def _dump(job: Job, request: CheckpointRequest, address: str) -> List[str]:
    command = (
        f"POST https://{address}:{kube.KUBELET_PORT}/checkpoint/"
        f"{request.namespace}/{request.pod}/{request.container}?timeout={request.checkpoint_timeout}"
    )
    step = job.begin("dump", command)

    try:
        status, body = kube.post_checkpoint(
            address,
            request.namespace,
            request.pod,
            request.container,
            request.checkpoint_timeout,
        )
    except RuntimeError as err:
        job.finish_step(step, None, "", str(err))
        raise JobFailure(str(err)) from err

    job.finish_step(step, 0 if status == 200 else status, body, "", note=f"HTTP {status}")

    if status != 200:
        # 401/403 here is the service account missing `create` on
        # nodes/checkpoint, which deploy/rbac.yaml grants.
        raise JobFailure(f"kubelet answered {status}: {body.strip() or '(no body)'}")

    archives = kube.checkpoint_archives(body)
    if not archives:
        raise JobFailure(f"kubelet answered 200 but named no archive: {body.strip() or '(no body)'}")
    return archives


def _resume(job: Job, request: CheckpointRequest) -> None:
    """Let the paused job carry on. Recorded, but never turns a good job bad."""
    step = job.begin("resume", f"kubectl exec ... -- {' '.join(RESUME_COMMAND)}")
    result = kube.exec_in_container(
        request.namespace,
        request.pod,
        request.container,
        RESUME_COMMAND,
        timeout=kube.QUERY_TIMEOUT,
    )
    note = None if result.ok else "resume failed; the job is still paused"
    job.finish_step(step, result.exit_code, result.stdout, result.stderr, note=note)
