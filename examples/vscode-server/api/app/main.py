"""HTTP surface: one call, one answer.

    POST /api/v1/vscode/checkpoint/{namespace}/{pod}/{container}
    GET  /healthz

The checkpoint blocks for as long as the round takes -- a minute to a quarter of
an hour -- and then answers five fields:

    {
      "status": "succeeded",
      "message": "checkpoint written on node gpu-1",
      "node": "gpu-1",
      "checkpoint_path": "/var/lib/kubelet/checkpoints/checkpoint-....tar",
      "resume_after_checkpoint": "false"
    }

Every value is a string. A field with nothing to say is an empty string rather
than a null, and the flag is `"true"`/`"false"` rather than a boolean, so that
the answer reads the same in every language that parses it.

Every step the round ran -- the commands, their exit codes, what they printed --
goes to this process's stdout instead, one line per step, prefixed with the
container it belongs to:

    kubectl logs deploy/fluidcr-api -n anhvt-cr
"""

import sys
import threading
from typing import Annotated, Any, Dict, Set

from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import kube
from .checkpoint import run_checkpoint

app = FastAPI(
    title="FluidCR vscode-server checkpoint API",
    description=__doc__,
    version="0.3.0",
)

# One round at a time per container: a second dump of a container already being
# dumped is refused by the kubelet anyway, after having disturbed a job that is
# already paused.
_LOCK = threading.Lock()
_RUNNING: Set[str] = set()


class CheckpointResult(BaseModel):
    """What a finished round says. Five strings, always all five."""

    status: str = Field(description="`succeeded` or `failed`.")
    message: str = Field(description="One line: what was written, or why it stopped.")
    node: str = Field(
        description="The node the archive was written on; empty if the round never got that far."
    )
    checkpoint_path: str = Field(
        description="The archive on that node; empty unless the round succeeded."
    )
    resume_after_checkpoint: str = Field(
        description="`true` or `false`: the flag this round was asked for."
    )


@app.post(
    "/api/v1/vscode/checkpoint/{namespace}/{pod}/{container}",
    response_model=CheckpointResult,
    responses={500: {"model": CheckpointResult, "description": "The round failed."}},
)
def checkpoint_container(
    namespace: Annotated[str, Path(min_length=1)],
    pod: Annotated[str, Path(min_length=1)],
    container: Annotated[str, Path(min_length=1)],
    resume_after_checkpoint: Annotated[
        bool,
        Query(description="Run `fluidcr-ctrl resume --all` afterwards, dump or no dump."),
    ] = False,
    pause_timeout: Annotated[
        int,
        Query(ge=1, le=3600, description="Seconds to wait for the workers to release the GPU."),
    ] = 330,
    checkpoint_timeout: Annotated[
        int,
        Query(ge=1, le=3600, description="Seconds handed to the kubelet for the dump itself."),
    ] = 600,
) -> JSONResponse:
    target = f"{namespace}/{pod}/{container}"
    if not _claim(target):
        raise HTTPException(status_code=409, detail=f"a checkpoint of {target} is already running")

    try:
        result = run_checkpoint(
            namespace,
            pod,
            container,
            resume_after_checkpoint=resume_after_checkpoint,
            pause_timeout=pause_timeout,
            checkpoint_timeout=checkpoint_timeout,
            log=_logger(target),
        )
    finally:
        _release(target)

    # A failed round is a 500 with the same five fields, so `curl -f` and a
    # `jq .message` read the same answer.
    payload = CheckpointResult(**result)
    return JSONResponse(
        status_code=200 if payload.status == "succeeded" else 500,
        content=payload.model_dump(),
    )


@app.get("/healthz")
def healthz() -> Dict[str, Any]:
    return {
        "status": "ok",
        "kubectl": kube.KUBECTL,
        "kubelet_port": kube.KUBELET_PORT,
        "running": sorted(_RUNNING),
    }


def _logger(target: str):
    """One line per step on stdout, tagged so parallel rounds stay readable."""

    def log(line: str) -> None:
        print(f"[{target}] {line}", file=sys.stdout, flush=True)

    return log


def _claim(target: str) -> bool:
    with _LOCK:
        if target in _RUNNING:
            return False
        _RUNNING.add(target)
        return True


def _release(target: str) -> None:
    with _LOCK:
        _RUNNING.discard(target)
