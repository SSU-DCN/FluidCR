"""HTTP surface: two calls, two answers.

    POST /api/v1/vscode/checkpoint/{namespace}/{pod}/{container}
    POST /api/v1/vscode/restore/{namespace}/{pod}/{container}
    GET  /healthz

Both block for as long as the round takes -- a minute to a quarter of an hour --
and then answer a flat object of strings:

    {
      "status": "succeeded",
      "message": "checkpoint written on node gpu-1",
      "node": "gpu-1",
      "checkpoint_path": "/var/lib/kubelet/checkpoints/checkpoint-....tar",
      "resume_after_checkpoint": "false",
      "pod_yaml": "apiVersion: v1\\nkind: Pod\\n..."
    }

Every value is a string. A field with nothing to say is an empty string rather
than a null, and a flag is `"true"`/`"false"` rather than a boolean, so that the
answer reads the same in every language that parses it.

`/restore` answers its seven fields whatever happens: a restore that ran and
failed, a name that is already taken, a body that could not be read. Only
`status` and `message` differ, and the code says which kind of answer it is --
200 restored, 500 the restore ran and did not come back, 409 the name is taken
or a round is already running, 422 the request could not be read. So one parser
reads every answer, and `jq -r .message` always has a line to print.

The checkpoint answer is also the restore request: it carries the node, the
archive and the manifest the pod was applied with, which is everything a
restore needs and nothing this API keeps a record of.

    curl -s -X POST .../checkpoint/anhvt-cr/vscode-origin/trainer > ck.json
    kubectl delete pod vscode-origin -n anhvt-cr
    curl -s -X POST .../restore/anhvt-cr/vscode-origin/trainer --data-binary @ck.json

Every step a round ran -- the commands, their exit codes, what they printed --
goes to this process's stdout instead, one line per step, prefixed with the
container it belongs to:

    kubectl logs deploy/fluidcr-api -n anhvt-cr
"""

import hmac
import os
import sys
import threading
from typing import Annotated, Any, Dict, Optional, Sequence, Set

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Path, Query, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from . import kube
from .checkpoint import run_checkpoint
from .restore import PodAlreadyExists, run_restore

app = FastAPI(
    title="FluidCR vscode-server checkpoint API",
    description=__doc__,
    version="0.1.0",
)

# The restore route, in one place. The validation handler at the bottom has to
# recognise it by path: a body FastAPI cannot read is refused before the route
# function it was addressed to is ever called.
RESTORE_PATH = "/api/v1/vscode/restore"

# What FastAPI reads as `true` in a query, so that a refusal echoes the flag the
# same way a finished round does.
TRUTHY = {"1", "true", "t", "yes", "y", "on"}

# One round at a time per container, shared by both flows: a second dump of a
# container already being dumped is refused by the kubelet anyway, after having
# disturbed a job that is already paused, and a restore of a container being
# checkpointed is a race over the same pod.
_LOCK = threading.Lock()
_RUNNING: Set[str] = set()

# A shared secret the caller sends as `Authorization: Bearer <token>`. Left
# unset, both routes stay open, as the manual curl round trip expects; set it
# whenever the API is reachable by anything other than its operator.
AUTH_TOKEN = os.environ.get("FLUIDCR_API_AUTH_TOKEN", "")


def _authorized(authorization: Annotated[str, Header()] = "") -> None:
    if not AUTH_TOKEN:
        return
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(token.strip(), AUTH_TOKEN):
        raise HTTPException(status_code=401, detail="missing or wrong bearer token")


class CheckpointResult(BaseModel):
    """What a finished checkpoint says. Six strings, always all six."""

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
    pod_yaml: str = Field(
        description=(
            "The manifest the pod was applied with, as YAML; hand it back to "
            "/restore. Empty if the pod carries no last-applied-configuration."
        )
    )


class RestoreRequest(BaseModel):
    """The checkpoint answer, handed back.

    POST the whole thing: the fields a restore does not need are ignored, so
    `--data-binary @ck.json` works without picking it apart first.
    """

    pod_yaml: str = Field(
        min_length=1, description="The manifest to restore from, as /checkpoint returned it."
    )
    node: str = Field(default="", description="The node holding the archive.")
    checkpoint_path: str = Field(default="", description="The archive on that node.")


class RestoreResult(BaseModel):
    """What a finished restore says. Seven strings, always all seven."""

    status: str = Field(description="`succeeded` or `failed`.")
    message: str = Field(description="One line: what came back, or why it stopped.")
    node: str = Field(description="The node the pod was pinned to.")
    pod: str = Field(description="The pod that was created.")
    container: str = Field(description="The container restored from the archive.")
    checkpoint_path: str = Field(description="The archive it was restored from.")
    resume_after_restore: str = Field(
        description="`true` or `false`: the flag this restore was asked for."
    )


@app.post(
    "/api/v1/vscode/checkpoint/{namespace}/{pod}/{container}",
    response_model=CheckpointResult,
    dependencies=[Depends(_authorized)],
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
    with _claimed(target, "a checkpoint"):
        result = run_checkpoint(
            namespace,
            pod,
            container,
            resume_after_checkpoint=resume_after_checkpoint,
            pause_timeout=pause_timeout,
            checkpoint_timeout=checkpoint_timeout,
            log=_logger(target),
        )

    return _answer(CheckpointResult(**result))


@app.post(
    RESTORE_PATH + "/{namespace}/{pod}/{container}",
    response_model=RestoreResult,
    dependencies=[Depends(_authorized)],
    responses={
        409: {
            "model": RestoreResult,
            "description": "The name is taken, or a round of that container is running.",
        },
        422: {"model": RestoreResult, "description": "The request could not be read."},
        500: {"model": RestoreResult, "description": "The restore failed."},
    },
)
def restore_container(
    namespace: Annotated[str, Path(min_length=1)],
    pod: Annotated[str, Path(min_length=1)],
    container: Annotated[str, Path(min_length=1)],
    request: Annotated[RestoreRequest, Body(description="The answer /checkpoint gave.")],
    node: Annotated[
        Optional[str],
        Query(description="Overrides the node in the body: where the archive is."),
    ] = None,
    checkpoint_path: Annotated[
        Optional[str],
        Query(description="Overrides the archive in the body, to restore an older one."),
    ] = None,
    resume_after_restore: Annotated[
        bool,
        Query(description="Run `fluidcr-ctrl resume --all` once the container is up."),
    ] = False,
    restore_timeout: Annotated[
        int,
        Query(ge=1, le=3600, description="Seconds to wait for the container to start."),
    ] = 600,
) -> JSONResponse:
    target = f"{namespace}/{pod}/{container}"

    # Every way out of this route answers the same seven fields. What is already
    # known when a refusal comes is filled in -- the two that come from the path
    # always are -- and only what was never read stays empty.
    where = archive = ""

    def refused(message: str, code: int) -> JSONResponse:
        return _answer(
            RestoreResult(
                status="failed",
                message=message,
                node=where,
                pod=pod,
                container=container,
                checkpoint_path=archive,
                resume_after_restore="true" if resume_after_restore else "false",
            ),
            status_code=code,
        )

    try:
        # The query wins over the body, so an older archive or another node can
        # be tried without editing the file the checkpoint was saved to.
        where = _required("node", node, request.node)
        archive = _required("checkpoint_path", checkpoint_path, request.checkpoint_path)

        with _claimed(target, "a round"):
            result = run_restore(
                namespace,
                pod,
                container,
                pod_yaml=request.pod_yaml,
                node=where,
                checkpoint_path=archive,
                resume_after_restore=resume_after_restore,
                restore_timeout=restore_timeout,
                log=_logger(target),
            )
    except PodAlreadyExists as taken:
        # Nothing was changed, so the delete it names is all a retry needs.
        return refused(str(taken), 409)
    except HTTPException as stopped:
        # _required and _claimed, in the shape of the route they stopped.
        return refused(str(stopped.detail), stopped.status_code)

    return _answer(RestoreResult(**result))


@app.get("/healthz")
def healthz() -> Dict[str, Any]:
    return {
        "status": "ok",
        "kubectl": kube.KUBECTL,
        "kubelet_port": kube.KUBELET_PORT,
        "running": sorted(_RUNNING),
    }


def _answer(payload: BaseModel, status_code: int = 0) -> JSONResponse:
    """The same fields under whichever code fits.

    So `curl -f` tells success from failure by status code and `jq .message`
    reads the reason out of either one. Without a code, a failure is a 500: the
    round ran and the cluster did not come back. A refusal passes its own code
    instead -- 409 for a name that is taken, 422 for a request that could not
    be read -- because in those nothing ran at all.
    """
    if not status_code:
        status_code = 200 if payload.status == "succeeded" else 500  # type: ignore[attr-defined]
    return JSONResponse(status_code=status_code, content=payload.model_dump())


@app.exception_handler(RequestValidationError)
async def _unreadable_request(request: Request, invalid: RequestValidationError) -> Response:
    """A request FastAPI could not read, answered in /restore's own shape.

    Validation runs before the route function does, so /restore cannot catch
    this one itself and this is the only hook there is. It is registered on the
    app, which means every route reaches it, so everything that is not a restore
    is handed straight back to FastAPI and keeps its `{"detail": [...]}`.
    """
    if not request.url.path.startswith(RESTORE_PATH):
        return await request_validation_exception_handler(request, invalid)

    # Nothing is parsed at this point, so the query is read as it was sent and
    # the body -- the thing that could not be read -- is not read at all.
    query = request.query_params
    return _answer(
        RestoreResult(
            status="failed",
            message=_one_line(invalid.errors()),
            node=query.get("node", ""),
            pod=request.path_params.get("pod", ""),
            container=request.path_params.get("container", ""),
            checkpoint_path=query.get("checkpoint_path", ""),
            resume_after_restore=(
                "true" if query.get("resume_after_restore", "").lower() in TRUTHY else "false"
            ),
        ),
        status_code=422,
    )


def _one_line(errors: Sequence[Dict[str, Any]]) -> str:
    """Pydantic's list of errors as the one line `message` has room for."""
    said = []
    for error in errors:
        # loc[0] is `body` or `query`; an int further along is an offset into a
        # body that could not be parsed, which says nothing to a caller.
        where = ".".join(part for part in error.get("loc", ())[1:] if isinstance(part, str))
        # A body that is not JSON at all has `msg` of only "JSON decode error";
        # what was wrong with it is in ctx.
        reason = (error.get("ctx") or {}).get("error")
        message = f"{error.get('msg')}: {reason}" if reason else str(error.get("msg"))
        said.append(f"{where}: {message}" if where else message)
    return "; ".join(said) or "the request could not be read"


def _required(name: str, *candidates: str) -> str:
    """The first of the query and the body that says something."""
    for candidate in candidates:
        if candidate and candidate.strip():
            return candidate.strip()
    raise HTTPException(
        status_code=422,
        detail=f"{name} is required: give it in the body or as a query parameter",
    )


def _logger(target: str):
    """One line per step on stdout, tagged so parallel rounds stay readable."""

    def log(line: str) -> None:
        print(f"[{target}] {line}", file=sys.stdout, flush=True)

    return log


class _claimed:
    """Holds a container for the length of a round, or refuses with a 409."""

    def __init__(self, target: str, what: str) -> None:
        self.target = target
        self.what = what

    def __enter__(self) -> None:
        if not _claim(self.target):
            raise HTTPException(
                status_code=409, detail=f"{self.what} of {self.target} is already running"
            )

    def __exit__(self, *_exception: Any) -> None:
        _release(self.target)


def _claim(target: str) -> bool:
    with _LOCK:
        if target in _RUNNING:
            return False
        _RUNNING.add(target)
        return True


def _release(target: str) -> None:
    with _LOCK:
        _RUNNING.discard(target)
