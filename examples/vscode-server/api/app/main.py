"""HTTP surface.

Two things happen here and nothing else: a request is turned into a job, and a
job is read back. The flows themselves live in checkpoint.py and restore.py,
and the cluster is only ever touched through kube.py.

    POST /api/v1/checkpoint      202 -> job_id
    POST /api/v1/restore         202 -> job_id
    GET  /api/v1/jobs            recent jobs, newest first
    GET  /api/v1/jobs/{id}       one job, with every step it has run
    GET  /api/v1/jobs/{id}/manifest   the YAML a restore applied
    GET  /healthz
"""

import asyncio
from typing import Any, Callable, Dict, List, Set

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse

from . import checkpoint as checkpoint_flow
from . import kube
from . import restore as restore_flow
from .jobs import STORE, Job, JobBusy, JobFailure
from .models import CheckpointRequest, JobCreated, JobView, RestoreRequest

app = FastAPI(
    title="FluidCR vscode-server checkpoint/restore API",
    description=__doc__,
    version="0.1.0",
)

# asyncio holds only a weak reference to a task, so a running flow would be
# free to be collected mid-job without this.
_TASKS: Set[asyncio.Task] = set()


def _target(namespace: str, pod: str, container: str) -> str:
    return f"{namespace}/{pod}/{container}"


def _run(job: Job, runner: Callable[[Job, Any], Dict[str, Any]]) -> None:
    """Run a flow to its end in a worker thread, and close the job.

    Every exception ends up as a failed job with a message, because there is no
    caller left to raise at: the HTTP request returned when the job was created.
    """
    job.start()
    try:
        job.complete("succeeded", result=runner(job, job.request))
    except JobFailure as err:
        job.complete("failed", error=str(err))
    except kube.CommandError as err:
        job.complete("failed", error=str(err))
    except Exception as err:  # noqa: BLE001 - nothing above us can report this
        job.complete("failed", error=f"unexpected error: {err!r}")
    finally:
        STORE.release(job)


def _start(kind: str, request: Any, runner: Callable[[Job, Any], Dict[str, Any]]) -> JobCreated:
    try:
        job = STORE.create(
            kind,
            _target(request.namespace, request.pod, request.container),
            request,
        )
    except JobBusy as busy:
        # One round at a time per container. A second dump while the first is
        # still running is refused by the kubelet anyway, having first disturbed
        # a job that is already paused.
        raise HTTPException(status_code=409, detail=str(busy)) from busy

    task = asyncio.get_running_loop().create_task(asyncio.to_thread(_run, job, runner))
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)

    return JobCreated(job_id=job.id, kind=job.kind, phase=job.phase, href=f"/api/v1/jobs/{job.id}")


@app.post("/api/v1/checkpoint", response_model=JobCreated, status_code=202)
async def create_checkpoint(request: CheckpointRequest) -> JobCreated:
    """Pause the ranks, dump the container, and report where the archive landed."""
    return _start("checkpoint", request, checkpoint_flow.run_checkpoint)


@app.post("/api/v1/restore", response_model=JobCreated, status_code=202)
async def create_restore(request: RestoreRequest) -> JobCreated:
    """Apply a pod built from the restore template and the caller's archive."""
    return _start("restore", request, restore_flow.run_restore)


@app.get("/api/v1/jobs", response_model=List[JobView])
async def list_jobs() -> List[JobView]:
    return [JobView(**job.snapshot()) for job in STORE.list()]


@app.get("/api/v1/jobs/{job_id}", response_model=JobView)
async def read_job(job_id: str) -> JobView:
    job = STORE.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    return JobView(**job.snapshot())


@app.get("/api/v1/jobs/{job_id}/manifest", response_class=PlainTextResponse)
async def read_manifest(job_id: str) -> str:
    """The exact YAML a restore applied, as it was written to disk."""
    job = STORE.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    if not job.manifest_path:
        raise HTTPException(status_code=404, detail=f"job {job_id} rendered no manifest")
    try:
        with open(job.manifest_path, "r", encoding="utf-8") as handle:
            return handle.read()
    except OSError as err:
        raise HTTPException(status_code=410, detail=f"{job.manifest_path}: {err}") from err


@app.get("/healthz")
async def healthz() -> Dict[str, Any]:
    """Liveness, plus the two settings most likely to be wrong in a new deploy."""
    return {
        "status": "ok",
        "kubectl": kube.KUBECTL,
        "kubelet_port": kube.KUBELET_PORT,
        "template": str(restore_flow.TEMPLATE_PATH),
        "template_present": restore_flow.TEMPLATE_PATH.exists(),
    }
