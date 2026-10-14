"""The fluidcr-ctrl side of a round: everything said inside the container.

Both flows talk to the same three commands through `kubectl exec`, and both
report the same way: one line per step to the log, and a `StepFailed` when a
step ends the round. Nothing here knows about HTTP, archives or manifests.
"""

import json
import os
import re
import time
from typing import Callable, Sequence

from . import kube

# `kubectl exec` resolves a bare name on the container's own PATH, which only
# holds fluidcr-ctrl when the image or a webhook put it there. A pod that stages
# FluidCR elsewhere names the full path instead.
CTRL = os.environ.get("FLUIDCR_API_CTRL_COMMAND", "fluidcr-ctrl")

PAUSE_COMMAND = [CTRL, "checkpoint", "--rank", "all"]
RESUME_COMMAND = [CTRL, "resume", "--all"]
STATUS_COMMAND = [CTRL, "status"]

# The rank branch prints only these three: `checkpoint-signalled`,
# `skipped-no-gpu` for a worker holding no GPU, and `gone` for one that exited
# between being registered and being signalled. Only the first is a rank that
# will park.
RANK_SIGNALLED = re.compile(r"^PID\s+\d+:\s+checkpoint-signalled$")

# `fluidcr-ctrl status` is about two seconds of Python interpreter startup, so
# the poll is deliberately unhurried.
PARK_POLL_INTERVAL = 2.0

# How often a wait says in the log that it is still waiting.
WAIT_REPORT_INTERVAL = 30.0

# Margin on top of the timeout the tool itself honours, so that a report from
# fluidcr-ctrl beats a `kubectl exec` this API killed.
EXEC_GRACE = 30

Log = Callable[[str], None]


class StepFailed(RuntimeError):
    """A step that ends the round. Its message becomes the `message` field."""


def signal_workers(log: Log, namespace: str, pod: str, container: str, pause_timeout: int) -> None:
    """Ask every rank to park. Returns as soon as the signal has been sent."""
    log(exec_line(namespace, pod, container, PAUSE_COMMAND))
    result = kube.exec_in_container(
        namespace,
        pod,
        container,
        PAUSE_COMMAND,
        timeout=pause_timeout + EXEC_GRACE,
    )
    echo(log, result)

    if not result.ok:
        raise StepFailed(f"the workers could not be signalled (exit {result.exit_code})")

    statuses = [line.strip() for line in result.output.splitlines() if line.strip().startswith("PID ")]
    if not statuses:
        # No GPU worker was registered, so nothing was signalled. The CLI has
        # already printed why, and that output is in the log.
        raise StepFailed("no worker answered the checkpoint signal")

    missed = [line for line in statuses if not RANK_SIGNALLED.match(line)]
    if missed:
        raise StepFailed("not every worker was signalled: " + "; ".join(missed))


def wait_gpu_released(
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
            raise StepFailed(f"cannot read the job status: {result.output}")
        try:
            snapshot = json.loads(result.stdout)
        except json.JSONDecodeError:
            raise StepFailed(f"cannot read the job status: {result.output.strip()}")

        alive = snapshot.get("gpu_workers_alive")
        locks = snapshot.get("locks") or []
        if alive == 0 and locks:
            log(f"job paused, GPU released ({len(locks)} lock(s) on disk)")
            return

        if time.monotonic() >= deadline:
            raise StepFailed(
                f"the workers had not released the GPU {pause_timeout}s after the signal "
                f"({alive} on the GPU, {len(locks)} lock(s))"
            )

        now = time.monotonic()
        if now >= next_report:
            log(f"still waiting: {alive} worker(s) on the GPU, {len(locks)} lock(s)")
            next_report = now + WAIT_REPORT_INTERVAL
        time.sleep(PARK_POLL_INTERVAL)


def resume_workers(log: Log, namespace: str, pod: str, container: str) -> bool:
    """Let the paused job carry on. Never turns a failed round into a good one."""
    log(exec_line(namespace, pod, container, RESUME_COMMAND))
    result = kube.exec_in_container(
        namespace,
        pod,
        container,
        RESUME_COMMAND,
        timeout=kube.QUERY_TIMEOUT,
    )
    echo(log, result)
    return result.ok


def exec_line(namespace: str, pod: str, container: str, argv: Sequence[str]) -> str:
    """The command as it would be typed, so a failed step can be pasted back."""
    return f"$ kubectl exec -n {namespace} {pod} -c {container} -- {' '.join(argv)}"


def echo(log: Log, result: kube.CommandResult) -> None:
    for line in result.output.splitlines():
        if line.strip():
            log(line)
