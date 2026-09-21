"""The restore flow: render a manifest, apply it, optionally resume.

The manifest is not built from strings. templates/restore-pod.yaml is loaded
with PyYAML and the handful of fields that a restore changes are patched in the
resulting object, which means the rendering step cannot produce YAML that does
not parse, and the template stays a file an operator can apply by hand.

Nothing here looks for the archive. Its path and its node are the caller's to
supply: /var/lib/kubelet/checkpoints is local to the node that wrote it, and
this API keeps no record of earlier checkpoints.
"""

import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from . import kube
from .jobs import Job, JobFailure
from .models import RestoreRequest

RESTORE_ANNOTATION_PREFIX = "checkpoint-restore.crio.io/"
RESUME_COMMAND = ["fluidcr-ctrl", "resume", "--all"]

TEMPLATE_PATH = Path(
    os.environ.get(
        "FLUIDCR_API_TEMPLATE",
        str(Path(__file__).resolve().parent.parent / "templates" / "restore-pod.yaml"),
    )
)

# Rendered manifests are kept, not deleted: GET /jobs/{id}/manifest serves the
# exact bytes that were applied, which is the first thing to look at when a
# restored pod misbehaves.
MANIFEST_DIR = Path(os.environ.get("FLUIDCR_API_MANIFEST_DIR", tempfile.gettempdir())) / "fluidcr-api"

READY_POLL_INTERVAL = 3.0


def load_template(path: Optional[Path] = None) -> Dict[str, Any]:
    source = Path(path or TEMPLATE_PATH)
    try:
        with source.open("r", encoding="utf-8") as handle:
            document = yaml.safe_load(handle)
    except OSError as err:
        raise JobFailure(f"cannot read the restore template {source}: {err}") from err
    except yaml.YAMLError as err:
        raise JobFailure(f"the restore template {source} is not valid YAML: {err}") from err

    if not isinstance(document, dict) or document.get("kind") != "Pod":
        raise JobFailure(f"the restore template {source} is not a Pod manifest")
    return document


def build_manifest(request: RestoreRequest, template: Optional[Path] = None) -> Dict[str, Any]:
    """The pod to apply, patched from the template."""
    pod = load_template(template)

    metadata = pod.setdefault("metadata", {})
    metadata["name"] = request.pod
    metadata["namespace"] = request.namespace

    annotations = dict(metadata.get("annotations") or {})
    # The template carries the annotation of whatever was restored last. Every
    # key of the prefix goes, so a stale one cannot ask CRI-O to restore a
    # second container from an archive this request said nothing about.
    for key in [k for k in annotations if k.startswith(RESTORE_ANNOTATION_PREFIX)]:
        del annotations[key]
    annotations[RESTORE_ANNOTATION_PREFIX + request.container] = request.checkpoint_path
    metadata["annotations"] = annotations

    spec = pod.setdefault("spec", {})
    # The archive only exists on the node that wrote it, so the pod is pinned
    # rather than scheduled.
    node_selector = dict(spec.get("nodeSelector") or {})
    node_selector["kubernetes.io/hostname"] = request.node
    spec["nodeSelector"] = node_selector

    containers = spec.get("containers") or []
    names = [c.get("name") for c in containers]
    if request.container not in names:
        raise JobFailure(
            f"the restore template has no container named {request.container!r} "
            f"(it has: {', '.join(str(n) for n in names) or 'none'})"
        )

    if request.image:
        for container in containers:
            if container.get("name") == request.container:
                container["image"] = request.image

    if request.resource_claim_template:
        claims = spec.get("resourceClaims") or []
        if not claims:
            raise JobFailure(
                "resource_claim_template was given but the restore template declares no resourceClaims"
            )
        claims[0]["resourceClaimTemplateName"] = request.resource_claim_template

    return pod


def write_manifest(job: Job, pod: Dict[str, Any]) -> Path:
    directory = MANIFEST_DIR / job.id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "pod.yaml"
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(pod, handle, sort_keys=False, default_flow_style=False)
    return path


def run_restore(job: Job, request: RestoreRequest) -> Dict[str, Any]:
    """Run the flow. Returns the job result, or raises JobFailure."""
    path = _render(job, request)
    _apply(job, path)

    resumed = False
    if request.resume_after_restore:
        _wait_until_ready(job, request)
        _resume(job, request)
        resumed = True

    return {
        "pod": request.pod,
        "namespace": request.namespace,
        "container": request.container,
        "node": request.node,
        "checkpoint_path": request.checkpoint_path,
        "manifest_path": str(path),
        "resumed": resumed,
    }


def _render(job: Job, request: RestoreRequest) -> Path:
    step = job.begin("render-manifest", f"render {TEMPLATE_PATH}")
    try:
        pod = build_manifest(request)
        path = write_manifest(job, pod)
    except JobFailure as err:
        job.finish_step(step, None, "", str(err))
        raise
    except OSError as err:
        job.finish_step(step, None, "", str(err))
        raise JobFailure(f"cannot write the rendered manifest: {err}") from err

    job.manifest_path = str(path)
    job.finish_step(
        step,
        0,
        str(path),
        "",
        note=(
            f"{request.namespace}/{request.pod} on {request.node}, "
            f"{RESTORE_ANNOTATION_PREFIX}{request.container} -> {request.checkpoint_path}"
        ),
    )
    return path


def _apply(job: Job, path: Path) -> None:
    step = job.begin("apply", f"kubectl apply -f {path}")
    result = kube.apply_manifest(str(path))
    job.finish_step(step, result.exit_code, result.stdout, result.stderr)
    if not result.ok:
        # A pod of that name already existing is one of these, and it is
        # reported as it came back: the name is the caller's, so the conflict is
        # theirs to resolve.
        raise JobFailure(f"kubectl apply failed: {result.output}")


def _wait_until_ready(job: Job, request: RestoreRequest) -> None:
    """Wait for the restored container before speaking to it.

    A restore is not instant: CRI-O unpacks the archive and CRIU rebuilds every
    task in it, and an exec that arrives first fails with the container not
    being running yet.
    """
    step = job.begin("wait-for-ready", f"kubectl get pod -n {request.namespace} {request.pod} -o json")
    deadline = time.monotonic() + request.restore_timeout
    phase = "unknown"
    attempts = 0

    while True:
        attempts += 1
        try:
            pod_object = kube.get_pod(request.namespace, request.pod)
        except kube.CommandError as err:
            # The pod may not be visible in the instant after apply.
            pod_object = {}
            job.note(step, f"waiting: {err}")

        phase = str((pod_object.get("status") or {}).get("phase") or "unknown")
        ready = kube.container_ready(pod_object, request.container)

        if phase == "Running" and ready:
            job.finish_step(
                step, 0, "", "", note=f"Running and ready after {attempts} poll(s)"
            )
            return

        if phase in ("Failed", "Succeeded"):
            job.finish_step(step, 1, "", "", note=f"pod phase {phase}")
            raise JobFailure(
                f"the restored pod reached phase {phase}: "
                f"{_container_reason(pod_object, request.container)}"
            )

        if time.monotonic() >= deadline:
            job.finish_step(step, 1, "", "", note=f"phase {phase}, ready {ready}")
            raise JobFailure(
                f"the restored container was not ready {request.restore_timeout}s after apply "
                f"(phase {phase}): {_container_reason(pod_object, request.container)}"
            )

        job.note(step, f"waiting: phase {phase}, ready {ready}")
        time.sleep(READY_POLL_INTERVAL)


def _container_reason(pod_object: Dict[str, Any], container: str) -> str:
    """Whatever the kubelet says about that container, for an error message."""
    for status in (pod_object.get("status") or {}).get("containerStatuses") or []:
        if status.get("name") != container:
            continue
        state = status.get("state") or {}
        for name, detail in state.items():
            if isinstance(detail, dict) and (detail.get("reason") or detail.get("message")):
                return f"{name}: {detail.get('reason', '')} {detail.get('message', '')}".strip()
        return str(state)
    return "no status for that container"


def _resume(job: Job, request: RestoreRequest) -> None:
    step = job.begin("resume", f"kubectl exec ... -- {' '.join(RESUME_COMMAND)}")
    result = kube.exec_in_container(
        request.namespace,
        request.pod,
        request.container,
        RESUME_COMMAND,
        timeout=kube.QUERY_TIMEOUT,
    )
    job.finish_step(step, result.exit_code, result.stdout, result.stderr)
    if not result.ok:
        # The pod is up, so this is not a failed restore in the CRIU sense, but
        # the caller asked for a running job and has not got one.
        raise JobFailure(
            f"the pod was restored but `fluidcr-ctrl resume --all` failed: {result.output}"
        )
