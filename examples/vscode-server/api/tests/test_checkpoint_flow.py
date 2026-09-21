"""The checkpoint flow, from the pause to what the kubelet answered."""

import json

import pytest
from conftest import ARCHIVE, BUSY_STATUS, PARKED_STATUS, result

from app.checkpoint import run_checkpoint
from app.models import CheckpointRequest


def request(**overrides) -> CheckpointRequest:
    payload = {"namespace": "anhvt", "pod": "vscode-split", "container": "trainer"}
    payload.update(overrides)
    return CheckpointRequest(**payload)


def test_dumps_after_the_ranks_have_parked(cluster, run_flow):
    job = run_flow("checkpoint", request(), run_checkpoint)

    assert job.phase == "succeeded", job.error
    assert job.result["checkpoint_path"] == ARCHIVE
    assert job.result["node"] == "gpu-1"

    # The order is the point: signal, then wait for the park, then dump.
    assert [name for name, *_ in [(s["name"],) for s in job.snapshot()["steps"]]] == [
        "pause",
        "wait-for-park",
        "locate-kubelet",
        "dump",
    ]
    assert ("fluidcr-ctrl", "checkpoint", "--rank", "all") in cluster.execs


def test_leaves_the_job_paused_by_default(cluster, run_flow):
    run_flow("checkpoint", request(), run_checkpoint)

    assert ("fluidcr-ctrl", "resume", "--all") not in cluster.execs


def test_resumes_when_asked(cluster, run_flow):
    job = run_flow("checkpoint", request(resume_after_checkpoint=True), run_checkpoint)

    assert job.phase == "succeeded", job.error
    assert cluster.execs[-1] == ("fluidcr-ctrl", "resume", "--all")


def test_waits_for_the_park_before_dumping(cluster, run_flow):
    # Still on the GPU for two polls, parked on the third.
    cluster.statuses = [
        result(0, BUSY_STATUS),
        result(0, BUSY_STATUS),
        result(0, PARKED_STATUS),
    ]

    job = run_flow("checkpoint", request(), run_checkpoint)

    assert job.phase == "succeeded", job.error
    park = job.snapshot()["steps"][1]
    assert park["note"] == "parked after 3 poll(s): 1 lock(s), no worker on the GPU"


def test_a_job_that_never_parks_is_a_failure(cluster, run_flow):
    cluster.statuses = [result(0, BUSY_STATUS)]

    job = run_flow("checkpoint", request(pause_timeout=1), run_checkpoint)

    assert job.phase == "failed"
    assert "had not stopped" in job.error
    # Nothing was dumped: a container still holding VRAM is not worth an archive.
    assert not any(step["name"] == "dump" for step in job.snapshot()["steps"])


def test_a_failed_pause_stops_the_round(cluster, run_flow):
    cluster.pause = result(1, "", "error: unable to upgrade connection")

    job = run_flow("checkpoint", request(), run_checkpoint)

    assert job.phase == "failed"
    assert "pausing the ranks failed" in job.error
    assert ("fluidcr-ctrl", "status") not in cluster.execs
    # Not resumed either: the pause never took, so there is nothing to release.
    assert ("fluidcr-ctrl", "resume", "--all") not in cluster.execs


def test_no_registered_worker_is_a_failure(cluster, run_flow):
    cluster.pause = result(0, "no workers registered")

    job = run_flow("checkpoint", request(), run_checkpoint)

    assert job.phase == "failed"
    assert job.error == "no worker answered the checkpoint signal"


def test_a_worker_that_missed_the_signal_is_a_failure(cluster, run_flow):
    cluster.pause = result(
        0, "PID 123: checkpoint-signalled\nPID 124: skipped-no-gpu"
    )

    job = run_flow("checkpoint", request(), run_checkpoint)

    assert job.phase == "failed"
    assert "PID 124: skipped-no-gpu" in job.error


def test_a_refused_dump_is_reported_with_the_kubelet_body(cluster, run_flow):
    cluster.post_response = (401, "Unauthorized")

    job = run_flow("checkpoint", request(), run_checkpoint)

    assert job.phase == "failed"
    assert "kubelet answered 401: Unauthorized" in job.error


def test_a_failed_dump_still_resumes_when_asked(cluster, run_flow):
    cluster.post_response = (500, "checkpointing of trainer failed")

    job = run_flow("checkpoint", request(resume_after_checkpoint=True), run_checkpoint)

    assert job.phase == "failed"
    # The caller asked for the job to be let go either way.
    assert cluster.execs[-1] == ("fluidcr-ctrl", "resume", "--all")


def test_an_answer_naming_no_archive_is_a_failure(cluster, run_flow):
    cluster.post_response = (200, json.dumps({"items": []}))

    job = run_flow("checkpoint", request(), run_checkpoint)

    assert job.phase == "failed"
    assert "named no archive" in job.error


def test_an_unreachable_kubelet_is_a_failure(cluster, run_flow):
    cluster.post_response = RuntimeError("cannot reach the kubelet at 10.0.0.1:10250: timed out")

    job = run_flow("checkpoint", request(), run_checkpoint)

    assert job.phase == "failed"
    assert "cannot reach the kubelet" in job.error


def test_a_status_that_is_not_json_is_a_failure(cluster, run_flow):
    cluster.statuses = [result(0, "Traceback (most recent call last):")]

    job = run_flow("checkpoint", request(), run_checkpoint)

    assert job.phase == "failed"
    assert "cannot read the job status" in job.error


def test_a_pod_without_a_host_ip_is_a_failure(cluster, run_flow):
    """status.hostIP is how the kubelet to post to is found."""
    from conftest import running_pod

    unscheduled = running_pod()
    del unscheduled["status"]["hostIP"]
    cluster.pods = [unscheduled]

    job = run_flow("checkpoint", request(), run_checkpoint)

    assert job.phase == "failed"
    assert "has no status.hostIP yet" in job.error


def test_the_kubelet_is_located_with_a_single_read(cluster, run_flow):
    """One `kubectl get pod`, not one per field it answers."""
    job = run_flow("checkpoint", request(), run_checkpoint)

    assert job.phase == "succeeded", job.error
    assert cluster.commands.count("get pod anhvt/vscode-split") == 1
    assert job.snapshot()["steps"][2]["note"] == "kubelet at 10.0.0.1:10250, node gpu-1"
