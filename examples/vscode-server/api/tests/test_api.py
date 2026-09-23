"""The HTTP surface: one POST, one answer."""

import pytest
from conftest import ARCHIVE
from fastapi.testclient import TestClient

from app import main
from app.main import app

TARGET = "anhvt-cr/vscode-split/trainer"
URL = f"/api/v1/vscode/checkpoint/{TARGET}"


@pytest.fixture(autouse=True)
def no_round_left_behind():
    """The set of busy containers outlives a test; a leak would fail the next one."""
    main._RUNNING.clear()
    yield
    main._RUNNING.clear()


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_a_finished_round_is_answered_as_json(client, cluster):
    response = client.post(URL)

    assert response.status_code == 200
    assert response.json() == {
        "status": "succeeded",
        "message": "checkpoint written on node gpu-1",
        "node": "gpu-1",
        "checkpoint_path": ARCHIVE,
        "resume_after_checkpoint": "false",
    }


def test_a_failed_round_is_a_500_with_the_same_five_fields(client, cluster):
    cluster.post_response = (500, "checkpointing of trainer failed")

    response = client.post(URL)

    assert response.status_code == 500
    assert response.json() == {
        "status": "failed",
        "message": "kubelet answered 500: checkpointing of trainer failed -- the job is still paused",
        "node": "gpu-1",
        "checkpoint_path": "",
        "resume_after_checkpoint": "false",
    }


def test_the_steps_are_logged_rather_than_answered(client, cluster, capfd):
    """The answer has five fields; the round itself is read in the pod log."""
    client.post(URL)

    logged = capfd.readouterr().out.splitlines()
    assert f"[{TARGET}] waiting for the workers to release the GPU" in logged
    assert f"[{TARGET}] succeeded: checkpoint written on node gpu-1" in logged


def test_the_queries_reach_the_flow(client, cluster):
    body = client.post(URL, params={"resume_after_checkpoint": "true", "checkpoint_timeout": 42}).json()

    assert cluster.execs[-1] == ("fluidcr-ctrl", "resume", "--all")
    assert body["resume_after_checkpoint"] == "true"
    assert "?timeout=42" in [command for command in cluster.commands if command.startswith("POST")][0]


@pytest.mark.parametrize("params", [{"pause_timeout": 0}, {"checkpoint_timeout": 4000}, {"pause_timeout": "soon"}])
def test_a_timeout_out_of_range_is_refused_before_anything_runs(client, cluster, params):
    response = client.post(URL, params=params)

    assert response.status_code == 422
    assert cluster.execs == []


def test_one_round_at_a_time_per_container(client, cluster):
    """A second dump of a container already being dumped is refused."""
    assert main._claim(TARGET)
    try:
        second = client.post(URL)
        assert second.status_code == 409
        assert second.json()["detail"] == f"a checkpoint of {TARGET} is already running"

        # A different container is not blocked by it.
        other = client.post("/api/v1/vscode/checkpoint/anhvt-cr/vscode-split/vscode")
        assert other.status_code == 200
    finally:
        main._release(TARGET)

    # And once it is done, the container is free again.
    assert client.post(URL).status_code == 200


def test_the_container_is_held_for_the_round_and_freed_after(client, cluster, monkeypatch):
    held = []

    def watching(namespace, pod, container, **options):
        held.append(sorted(main._RUNNING))
        return {
            "status": "succeeded",
            "message": "checkpoint written on node gpu-1",
            "node": "gpu-1",
            "checkpoint_path": "/var/lib/kubelet/checkpoints/x.tar",
            "resume_after_checkpoint": "false",
        }

    monkeypatch.setattr(main, "run_checkpoint", watching)

    client.post(URL)

    assert held == [[TARGET]]
    assert main._RUNNING == set()


def test_healthz_reports_what_a_deploy_gets_wrong(client):
    body = client.get("/healthz").json()

    assert body["status"] == "ok"
    assert body["kubelet_port"] == 10250
    assert body["running"] == []


def test_the_token_file_can_be_moved(monkeypatch, tmp_path):
    """Running outside the cluster means a token minted by hand, not a mount."""
    from app import kube

    path = tmp_path / "token"
    path.write_text("  minted-token\n")
    monkeypatch.setattr(kube, "TOKEN_FILE", str(path))

    assert kube.service_account_token() == "minted-token"


def test_a_missing_token_file_says_where_it_looked(monkeypatch, tmp_path):
    from app import kube

    monkeypatch.setattr(kube, "TOKEN_FILE", str(tmp_path / "absent"))

    with pytest.raises(RuntimeError, match="cannot read the service account token"):
        kube.service_account_token()
