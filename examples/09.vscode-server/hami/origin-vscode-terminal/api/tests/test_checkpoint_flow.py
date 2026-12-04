"""The checkpoint flow: the six fields it answers, and the log it leaves."""

import json

from conftest import ARCHIVE, BUSY_STATUS, PARKED_STATUS, POD_YAML, result, running_pod


def test_dumps_after_the_workers_have_released_the_gpu(cluster, run_round):
    round_ = run_round()

    assert round_.result == {
        "status": "succeeded",
        "message": "checkpoint written on node gpu-1",
        "node": "gpu-1",
        "checkpoint_path": ARCHIVE,
        "resume_after_checkpoint": "false",
        "pod_yaml": POD_YAML,
    }
    # The order is the point: read the pod, then signal, then wait for the GPU,
    # then dump. Nothing is disturbed before the pod has been read.
    assert round_.lines[:5] == [
        "kubelet at 10.0.0.1:10250, node gpu-1",
        f"manifest captured ({len(POD_YAML.splitlines())} lines)",
        "$ kubectl exec -n anhvt-cr vscode-origin -c trainer -- fluidcr-ctrl checkpoint --rank all",
        "PID 123: checkpoint-signalled",
        "waiting for the workers to release the GPU",
    ]
    assert ("fluidcr-ctrl", "checkpoint", "--rank", "all") in cluster.execs


def test_every_field_is_a_string(cluster, run_round):
    """A null or a boolean reads back as a different type in every language."""
    succeeded = run_round(resume_after_checkpoint=True)

    cluster.statuses = [result(0, BUSY_STATUS)]
    failed = run_round(pause_timeout=1)

    assert failed["status"] == "failed"
    for round_ in (succeeded, failed):
        assert all(isinstance(value, str) for value in round_.result.values()), round_.result


def test_leaves_the_job_paused_by_default(cluster, run_round):
    round_ = run_round()

    assert ("fluidcr-ctrl", "resume", "--all") not in cluster.execs
    assert round_["resume_after_checkpoint"] == "false"


def test_resumes_when_asked(cluster, run_round):
    round_ = run_round(resume_after_checkpoint=True)

    assert cluster.execs[-1] == ("fluidcr-ctrl", "resume", "--all")
    assert round_["status"] == "succeeded"
    assert round_["resume_after_checkpoint"] == "true"
    assert round_["message"] == "checkpoint written on node gpu-1"


def test_a_resume_that_did_not_take_is_said_in_the_message(cluster, run_round):
    """The flag says what was asked for, the message says what happened."""
    cluster.resume = result(1, "", "error: unable to upgrade connection")

    round_ = run_round(resume_after_checkpoint=True)

    assert round_["status"] == "succeeded"
    assert round_["resume_after_checkpoint"] == "true"
    assert round_["message"] == (
        "checkpoint written on node gpu-1 -- resume failed, the job is still paused"
    )


def test_waits_for_the_gpu_before_dumping(cluster, run_round):
    # Still on the GPU for two polls, released on the third.
    cluster.statuses = [
        result(0, BUSY_STATUS),
        result(0, BUSY_STATUS),
        result(0, PARKED_STATUS),
    ]

    round_ = run_round()

    assert round_["status"] == "succeeded"
    assert cluster.execs.count(("fluidcr-ctrl", "status")) == 3


def test_a_job_that_never_releases_the_gpu_is_a_failure(cluster, run_round):
    cluster.statuses = [result(0, BUSY_STATUS)]

    round_ = run_round(pause_timeout=1)

    assert round_["status"] == "failed"
    assert round_["message"] == (
        "the workers had not released the GPU 1s after the signal (1 on the GPU, 0 lock(s))"
        " -- the job is still paused"
    )
    # Nothing was dumped: a container still holding VRAM is not worth an archive.
    assert round_["checkpoint_path"] == ""
    # The node was read before the pause, so a retry already knows where to look.
    assert round_["node"] == "gpu-1"


def test_the_wait_reports_while_it_waits(cluster, run_round, monkeypatch):
    monkeypatch.setattr("app.workers.WAIT_REPORT_INTERVAL", 0)
    cluster.statuses = [result(0, BUSY_STATUS), result(0, PARKED_STATUS)]

    round_ = run_round()

    assert "still waiting: 1 worker(s) on the GPU, 0 lock(s)" in round_.lines


def test_a_failed_signal_stops_the_round(cluster, run_round):
    cluster.pause = result(1, "", "error: unable to upgrade connection")

    round_ = run_round()

    assert round_["message"] == "the workers could not be signalled (exit 1)"
    assert "error: unable to upgrade connection" in round_.lines
    assert ("fluidcr-ctrl", "status") not in cluster.execs
    # Not resumed either: the signal never took, so there is nothing to release.
    assert ("fluidcr-ctrl", "resume", "--all") not in cluster.execs


def test_no_registered_worker_is_a_failure(cluster, run_round):
    cluster.pause = result(0, "no workers registered")

    assert run_round()["message"] == "no worker answered the checkpoint signal"


def test_a_worker_that_missed_the_signal_is_a_failure(cluster, run_round):
    cluster.pause = result(0, "PID 123: checkpoint-signalled\nPID 124: skipped-no-gpu")

    assert run_round()["message"] == "not every worker was signalled: PID 124: skipped-no-gpu"


def test_a_refused_dump_is_reported_with_the_kubelet_body(cluster, run_round):
    cluster.post_response = (401, "Unauthorized")

    round_ = run_round()

    assert round_["status"] == "failed"
    assert round_["message"] == "kubelet answered 401: Unauthorized -- the job is still paused"
    # The node was already known by then, and a retry needs it.
    assert round_["node"] == "gpu-1"
    assert round_["checkpoint_path"] == ""


def test_a_failed_dump_still_resumes_when_asked(cluster, run_round):
    cluster.post_response = (500, "checkpointing of trainer failed")

    round_ = run_round(resume_after_checkpoint=True)

    # The caller asked for the job to be let go either way.
    assert cluster.execs[-1] == ("fluidcr-ctrl", "resume", "--all")
    assert round_["message"] == "kubelet answered 500: checkpointing of trainer failed"


def test_an_answer_naming_no_archive_is_a_failure(cluster, run_round):
    cluster.post_response = (200, json.dumps({"items": []}))

    assert "named no archive" in run_round()["message"]


def test_an_unreachable_kubelet_is_a_failure(cluster, run_round):
    cluster.post_response = RuntimeError("cannot reach the kubelet at 10.0.0.1:10250: timed out")

    round_ = run_round()

    assert round_["message"].startswith("cannot reach the kubelet at 10.0.0.1:10250")


def test_a_status_that_is_not_json_is_a_failure(cluster, run_round):
    cluster.statuses = [result(0, "Traceback (most recent call last):")]

    assert run_round()["message"].startswith("cannot read the job status")


def test_a_pod_without_a_host_ip_is_a_failure(cluster, run_round):
    """status.hostIP is how the kubelet to post to is found."""
    unscheduled = running_pod()
    del unscheduled["status"]["hostIP"]
    cluster.pods = [unscheduled]

    round_ = run_round()

    assert round_["message"] == "pod anhvt-cr/vscode-origin has no status.hostIP yet"
    assert round_["node"] == ""
    # Read first, signal second: a job is not parked for a round that cannot dump.
    assert cluster.execs == []


def test_the_kubelet_and_the_manifest_come_from_a_single_read(cluster, run_round):
    """One `kubectl get pod`, not one per field it answers."""
    round_ = run_round()

    assert cluster.commands.count("get pod anhvt-cr/vscode-origin") == 1
    assert round_["node"] == "gpu-1"
    assert round_["pod_yaml"] == POD_YAML


def test_the_applied_manifest_is_carried_back_for_a_later_restore(cluster, run_round):
    """Not the pod as the API server holds it: an admission webhook rewrote that."""
    round_ = run_round()

    assert "kind: Pod" in round_["pod_yaml"]
    # The hami device-plugin keys the webhook replaces with a ResourceClaim.
    assert "nvidia.com/gpumem" in round_["pod_yaml"]


def test_a_pod_that_was_never_applied_still_gets_its_archive(cluster, run_round):
    """`kubectl create` leaves no last-applied annotation to capture."""
    cluster.pods = [running_pod(applied=None)]

    round_ = run_round()

    assert round_["status"] == "succeeded"
    assert round_["checkpoint_path"] == ARCHIVE
    assert round_["pod_yaml"] == ""
    assert any(line.startswith("no manifest captured") for line in round_.lines)


def test_an_unreadable_manifest_is_logged_and_not_fatal(cluster, run_round):
    broken = running_pod()
    broken["metadata"]["annotations"] = {
        "kubectl.kubernetes.io/last-applied-configuration": "{not json"
    }
    cluster.pods = [broken]

    round_ = run_round()

    assert round_["status"] == "succeeded"
    assert round_["pod_yaml"] == ""
    assert any("not valid JSON" in line for line in round_.lines)


def test_an_unexpected_error_is_still_an_answer(cluster, run_round):
    """A round never takes the API down with it."""
    cluster.pods = [ValueError("kubectl went missing")]

    round_ = run_round()

    assert round_["status"] == "failed"
    # Nothing was paused, so nothing is left paused: the read comes first.
    assert round_["message"] == "unexpected error: ValueError('kubectl went missing')"


def test_the_timeout_reaches_the_kubelet(cluster, run_round):
    run_round(checkpoint_timeout=42)

    assert "?timeout=42" in cluster.commands[-1]
