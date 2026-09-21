"""The HTTP surface: a job is started, then polled."""

import threading
import time

import pytest
import yaml
from conftest import ARCHIVE, result
from fastapi.testclient import TestClient

from app import checkpoint as checkpoint_flow
from app.main import app

CHECKPOINT_BODY = {"namespace": "anhvt", "pod": "vscode-split", "container": "trainer"}
RESTORE_BODY = {
    "namespace": "anhvt",
    "pod": "vscode-split-restored",
    "container": "trainer",
    "checkpoint_path": ARCHIVE,
    "node": "gpu-1",
}


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def wait_for(client: TestClient, job_id: str, seconds: float = 10.0) -> dict:
    """Poll a job until it is done, the way a caller of this API would."""
    deadline = time.monotonic() + seconds
    while True:
        body = client.get(f"/api/v1/jobs/{job_id}").json()
        if body["phase"] in ("succeeded", "failed"):
            return body
        if time.monotonic() >= deadline:
            raise AssertionError(f"job {job_id} still {body['phase']} after {seconds}s")
        time.sleep(0.02)


def test_checkpoint_answers_202_and_finishes_in_the_background(client, cluster):
    response = client.post("/api/v1/checkpoint", json=CHECKPOINT_BODY)

    assert response.status_code == 202
    created = response.json()
    assert created["phase"] in ("pending", "running")
    assert created["href"] == f"/api/v1/jobs/{created['job_id']}"

    job = wait_for(client, created["job_id"])
    assert job["phase"] == "succeeded", job["error"]
    assert job["result"]["checkpoint_path"] == ARCHIVE
    assert job["target"] == "anhvt/vscode-split/trainer"


def test_a_failed_job_carries_its_error_and_its_steps(client, cluster):
    cluster.post_response = (500, "checkpointing of trainer failed")

    created = client.post("/api/v1/checkpoint", json=CHECKPOINT_BODY).json()
    job = wait_for(client, created["job_id"])

    assert job["phase"] == "failed"
    assert "kubelet answered 500" in job["error"]
    assert [step["name"] for step in job["steps"]] == ["pause", "wait-for-park", "locate-kubelet", "dump"]
    assert job["steps"][0]["stdout"] == "PID 123: checkpoint-signalled"


def test_restore_serves_the_manifest_it_applied(client, cluster):
    created = client.post("/api/v1/restore", json=RESTORE_BODY).json()
    job = wait_for(client, created["job_id"])
    assert job["phase"] == "succeeded", job["error"]

    manifest = client.get(f"/api/v1/jobs/{created['job_id']}/manifest")
    assert manifest.status_code == 200
    applied = yaml.safe_load(manifest.text)
    assert applied["metadata"]["name"] == "vscode-split-restored"


def test_a_checkpoint_job_has_no_manifest(client, cluster):
    created = client.post("/api/v1/checkpoint", json=CHECKPOINT_BODY).json()
    wait_for(client, created["job_id"])

    response = client.get(f"/api/v1/jobs/{created['job_id']}/manifest")

    assert response.status_code == 404
    assert "rendered no manifest" in response.json()["detail"]


def test_one_round_at_a_time_per_container(client, cluster, monkeypatch):
    """A second dump of a container already being dumped is refused."""
    release = threading.Event()

    def blocking(job, request):
        assert release.wait(timeout=10), "the first job was never released"
        return {"checkpoint_path": ARCHIVE}

    monkeypatch.setattr(checkpoint_flow, "run_checkpoint", blocking)

    first = client.post("/api/v1/checkpoint", json=CHECKPOINT_BODY)
    assert first.status_code == 202

    try:
        second = client.post("/api/v1/checkpoint", json=CHECKPOINT_BODY)
        assert second.status_code == 409
        assert first.json()["job_id"] in second.json()["detail"]

        # A different container is not blocked by it.
        other = client.post("/api/v1/checkpoint", json={**CHECKPOINT_BODY, "container": "vscode"})
        assert other.status_code == 202
    finally:
        release.set()

    wait_for(client, first.json()["job_id"])
    # And once it is done, the container is free again.
    assert client.post("/api/v1/checkpoint", json=CHECKPOINT_BODY).status_code == 202


def test_jobs_are_listed_newest_first(client, cluster):
    first = client.post("/api/v1/checkpoint", json=CHECKPOINT_BODY).json()
    wait_for(client, first["job_id"])
    second = client.post("/api/v1/restore", json=RESTORE_BODY).json()
    wait_for(client, second["job_id"])

    listed = client.get("/api/v1/jobs").json()

    assert [job["job_id"] for job in listed] == [second["job_id"], first["job_id"]]


def test_an_unknown_job_is_404(client):
    assert client.get("/api/v1/jobs/checkpoint-9999").status_code == 404


@pytest.mark.parametrize(
    "field, value",
    [
        ("checkpoint_path", "checkpoint-vscode-split.tar"),
        ("checkpoint_path", "/var/lib/kubelet/checkpoints/archive.tar.gz"),
        ("node", ""),
        ("namespace", ""),
    ],
)
def test_a_restore_that_cannot_work_is_refused_before_any_job(client, field, value):
    """Caught here rather than by CRI-O minutes later, on a pod that is already up."""
    response = client.post("/api/v1/restore", json={**RESTORE_BODY, field: value})

    assert response.status_code == 422
    assert client.get("/api/v1/jobs").json() == []


def test_healthz_reports_what_a_deploy_gets_wrong(client):
    body = client.get("/healthz").json()

    assert body["status"] == "ok"
    assert body["template_present"] is True
    assert body["kubelet_port"] == 10250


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
