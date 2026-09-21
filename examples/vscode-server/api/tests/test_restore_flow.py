"""The restore flow: render, apply, and only then speak to the container."""

import yaml
from conftest import ARCHIVE, result, running_pod

from app.models import RestoreRequest
from app.restore import RESTORE_ANNOTATION_PREFIX, run_restore


def request(**overrides) -> RestoreRequest:
    payload = {
        "namespace": "anhvt",
        "pod": "vscode-split-restored",
        "container": "trainer",
        "checkpoint_path": ARCHIVE,
        "node": "gpu-1",
    }
    payload.update(overrides)
    return RestoreRequest(**payload)


def test_applies_the_rendered_manifest(cluster, run_flow):
    job = run_flow("restore", request(), run_restore)

    assert job.phase == "succeeded", job.error
    assert job.result["manifest_path"] == cluster.applied_path

    applied = yaml.safe_load(open(cluster.applied_path, encoding="utf-8"))
    assert applied["metadata"]["name"] == "vscode-split-restored"
    assert applied["metadata"]["annotations"][RESTORE_ANNOTATION_PREFIX + "trainer"] == ARCHIVE
    assert applied["spec"]["nodeSelector"]["kubernetes.io/hostname"] == "gpu-1"


def test_does_not_touch_the_container_by_default(cluster, run_flow):
    job = run_flow("restore", request(), run_restore)

    assert job.result["resumed"] is False
    assert cluster.execs == []
    # Not even a read: a caller that did not ask for a resume is not made to
    # wait for the pod to come up.
    assert [step["name"] for step in job.snapshot()["steps"]] == ["render-manifest", "apply"]


def test_resumes_once_the_container_is_ready(cluster, run_flow):
    cluster.pods = [
        running_pod(phase="Pending", ready=False),
        running_pod(ready=False),
        running_pod(ready=True),
    ]

    job = run_flow("restore", request(resume_after_restore=True), run_restore)

    assert job.phase == "succeeded", job.error
    assert job.result["resumed"] is True
    assert cluster.execs == [("fluidcr-ctrl", "resume", "--all")]
    assert job.snapshot()["steps"][2]["note"] == "Running and ready after 3 poll(s)"


def test_a_rejected_apply_is_reported_verbatim(cluster, run_flow):
    cluster.apply_result = result(
        1, "", 'Error from server (AlreadyExists): pods "vscode-split-restored" already exists'
    )

    job = run_flow("restore", request(), run_restore)

    assert job.phase == "failed"
    assert "AlreadyExists" in job.error
    assert "already exists" in job.error


def test_a_pod_that_never_becomes_ready_is_a_failure(cluster, run_flow):
    cluster.pods = [running_pod(phase="Pending", ready=False)]

    job = run_flow("restore", request(resume_after_restore=True, restore_timeout=1), run_restore)

    assert job.phase == "failed"
    assert "was not ready" in job.error
    assert cluster.execs == []


def test_a_failed_pod_is_reported_with_its_reason(cluster, run_flow):
    failed = running_pod(phase="Failed", ready=False)
    failed["status"]["containerStatuses"][0]["state"] = {
        "terminated": {"reason": "Error", "message": "Missing bind mounts /opt/fluidcr"}
    }
    cluster.pods = [failed]

    job = run_flow("restore", request(resume_after_restore=True), run_restore)

    assert job.phase == "failed"
    assert "reached phase Failed" in job.error
    assert "Missing bind mounts /opt/fluidcr" in job.error


def test_a_restored_pod_whose_resume_fails_is_a_failure(cluster, run_flow):
    cluster.resume = result(1, "", "fluidcr-ctrl: command not found")

    job = run_flow("restore", request(resume_after_restore=True), run_restore)

    assert job.phase == "failed"
    assert "the pod was restored but" in job.error
    assert "command not found" in job.error


def test_the_manifest_survives_the_job(cluster, run_flow):
    job = run_flow("restore", request(), run_restore)

    # GET /jobs/{id}/manifest reads this file, so a finished job must not have
    # cleaned it up.
    assert job.manifest_path == cluster.applied_path
    assert open(job.manifest_path, encoding="utf-8").read().startswith("apiVersion:")
