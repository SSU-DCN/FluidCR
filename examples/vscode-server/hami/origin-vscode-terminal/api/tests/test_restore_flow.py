"""The restore flow: the seven fields it answers, and the log it leaves."""

import pytest
import yaml
from conftest import ARCHIVE, running_pod, waiting_pod

from app import kube, restore

RESTORE_KEY = "checkpoint-restore.crio.io/trainer"


def test_applies_the_patched_manifest_and_waits_for_the_container(cluster, run_restore_round):
    round_ = run_restore_round()

    assert round_.result == {
        "status": "succeeded",
        "message": "trainer restored on node gpu-1",
        "node": "gpu-1",
        "pod": "vscode-origin",
        "container": "trainer",
        "checkpoint_path": ARCHIVE,
        "resume_after_restore": "false",
    }
    applied = yaml.safe_load(cluster.applied[0])
    assert applied["metadata"]["annotations"][RESTORE_KEY] == ARCHIVE
    assert applied["spec"]["nodeSelector"]["kubernetes.io/hostname"] == "gpu-1"
    # The order is the point: check the name, apply, then wait.
    assert round_.lines[0] == "the name anhvt-cr/vscode-origin is free"
    assert "$ kubectl apply -f -" in round_.lines
    assert "trainer is running" in round_.lines


def test_the_manifest_that_was_applied_is_in_the_log(cluster, run_restore_round):
    """The first thing to look at when a restored pod misbehaves."""
    round_ = run_restore_round()

    between = round_.lines[round_.lines.index("--- manifest ---") + 1 :]
    manifest_lines = between[: between.index("--- end manifest ---")]

    assert yaml.safe_load("\n".join(manifest_lines))["kind"] == "Pod"


def test_a_pod_of_that_name_still_there_stops_the_call(cluster, run_restore_round):
    """Deleting a running pod is not a side effect an HTTP call should have."""
    cluster.found = [running_pod()]

    with pytest.raises(restore.PodAlreadyExists, match="kubectl delete pod vscode-origin"):
        run_restore_round()

    assert cluster.applied == []


def test_a_manifest_that_cannot_be_restored_from_applies_nothing(cluster, run_restore_round):
    round_ = run_restore_round(pod_yaml="kind: Pod\nspec: {containers: [{name: vscode}]}\n")

    assert round_["status"] == "failed"
    assert "no container named 'trainer'" in round_["message"]
    # Nothing was created, so nothing says the pod is still there.
    assert "still there" not in round_["message"]
    assert cluster.applied == []


def test_a_refused_apply_is_a_failure(cluster, run_restore_round):
    cluster.apply = kube.CommandResult("kubectl apply -f -", 1, "", 'Error from server: quota exceeded')

    round_ = run_restore_round()

    assert round_["status"] == "failed"
    assert round_["message"] == "the pod could not be created (exit 1)"
    assert "Error from server: quota exceeded" in round_.lines


def test_a_container_that_will_not_start_is_reported_with_the_kubelet_reason(
    cluster, run_restore_round
):
    """The stale restartCount case: the kubelet refuses the name, forever."""
    cluster.found = [
        None,
        waiting_pod("CreateContainerError", 'the container name "k8s_trainer_..." is reserved'),
    ]

    round_ = run_restore_round()

    assert round_["status"] == "failed"
    assert round_["message"] == (
        "trainer did not start: CreateContainerError: "
        'the container name "k8s_trainer_..." is reserved'
        " -- pod anhvt-cr/vscode-origin was created and is still there"
    )


def test_a_container_that_is_merely_being_created_is_waited_for(cluster, run_restore_round):
    """ContainerCreating is what a restore looks like while CRI-O reads the archive."""
    cluster.found = [None, waiting_pod("ContainerCreating"), running_pod()]

    round_ = run_restore_round()

    assert round_["status"] == "succeeded"
    assert cluster.commands.count("find pod anhvt-cr/vscode-origin") == 3


def test_a_container_that_died_on_restore_is_reported_with_its_exit_code(
    cluster, run_restore_round
):
    """gpu-1 to gpu-3 is a SIGILL in libc: the pod runs, the payload does not."""
    dead = running_pod()
    dead["status"]["containerStatuses"] = [
        {"name": "trainer", "state": {"terminated": {"exitCode": 132, "reason": "Error"}}}
    ]
    cluster.found = [None, dead]

    round_ = run_restore_round()

    assert "terminated with exit code 132 (Error)" in round_["message"]


def test_a_pod_that_ended_up_failed_is_reported(cluster, run_restore_round):
    failed = running_pod(phase="Failed")
    failed["status"]["reason"] = "NodeAffinity"
    failed["status"]["message"] = "Pod was rejected: node(s) did not match"
    cluster.found = [None, failed]

    round_ = run_restore_round()

    assert round_["message"].startswith(
        "the pod ended up Failed: NodeAffinity Pod was rejected: node(s) did not match"
    )


def test_a_container_that_never_starts_times_out(cluster, run_restore_round):
    cluster.found = [None, waiting_pod("ContainerCreating")]

    round_ = run_restore_round(restore_timeout=1)

    assert round_["status"] == "failed"
    assert round_["message"].startswith(
        "trainer had not started 1s after the apply: ContainerCreating"
    )


def test_the_wait_reports_while_it_waits(cluster, run_restore_round, monkeypatch):
    monkeypatch.setattr("app.workers.WAIT_REPORT_INTERVAL", 0)
    cluster.found = [None, waiting_pod("ContainerCreating"), running_pod()]

    round_ = run_restore_round()

    assert "still waiting: ContainerCreating" in round_.lines


def test_the_job_stays_paused_by_default(cluster, run_restore_round):
    """A restored job is parked on its lock, exactly as the archive holds it."""
    round_ = run_restore_round()

    assert ("fluidcr-ctrl", "resume", "--all") not in cluster.execs
    assert round_["resume_after_restore"] == "false"


def test_resumes_when_asked(cluster, run_restore_round):
    round_ = run_restore_round(resume_after_restore=True)

    assert cluster.execs[-1] == ("fluidcr-ctrl", "resume", "--all")
    assert round_["status"] == "succeeded"
    assert round_["resume_after_restore"] == "true"


def test_a_resume_that_did_not_take_is_said_in_the_message(cluster, run_restore_round):
    cluster.resume = kube.CommandResult("resume", 1, "", "error: unable to upgrade connection")

    round_ = run_restore_round(resume_after_restore=True)

    assert round_["message"] == (
        "trainer restored on node gpu-1 -- resume failed, the job is still paused"
    )


def test_a_failed_restore_is_never_resumed(cluster, run_restore_round):
    """Nothing came back, so there is nothing to let go."""
    cluster.found = [None, waiting_pod("CrashLoopBackOff")]

    round_ = run_restore_round(resume_after_restore=True, restore_timeout=1)

    assert round_["status"] == "failed"
    assert ("fluidcr-ctrl", "resume", "--all") not in cluster.execs
    assert round_["resume_after_restore"] == "true"


def test_an_api_server_that_cannot_be_asked_is_not_a_free_name(cluster, run_restore_round):
    """"No such pod" and "no answer" are different answers."""
    cluster.found = [kube.CommandError(kube.CommandResult("get pod", 1, "", "connection refused"))]

    round_ = run_restore_round()

    assert round_["status"] == "failed"
    assert "connection refused" in round_["message"]
    assert cluster.applied == []


def test_every_field_is_a_string(cluster, run_restore_round):
    """A null or a boolean reads back as a different type in every language."""
    succeeded = run_restore_round(resume_after_restore=True)

    cluster.found = [None, waiting_pod("ContainerCreating")]
    failed = run_restore_round(restore_timeout=1)

    assert failed["status"] == "failed"
    for round_ in (succeeded, failed):
        assert all(isinstance(value, str) for value in round_.result.values()), round_.result


def test_an_unexpected_error_is_still_an_answer(cluster, run_restore_round):
    """A restore never takes the API down with it."""
    cluster.found = [None, ValueError("kubectl went missing")]

    round_ = run_restore_round()

    assert round_["status"] == "failed"
    assert round_["message"].startswith("unexpected error: ValueError('kubectl went missing')")
