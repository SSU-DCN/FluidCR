"""The HTTP surface: one POST per flow, one answer each."""

import pytest
import yaml
from conftest import ARCHIVE, POD_YAML, running_pod, waiting_pod
from fastapi.testclient import TestClient

from app import main
from app.main import app

TARGET = "anhvt-cr/vscode-origin/trainer"
URL = f"/api/v1/vscode/checkpoint/{TARGET}"
RESTORE_URL = f"/api/v1/vscode/restore/{TARGET}"

# What a caller hands back: the answer /checkpoint gave, unpicked.
CHECKPOINT_ANSWER = {
    "status": "succeeded",
    "message": "checkpoint written on node gpu-1",
    "node": "gpu-1",
    "checkpoint_path": ARCHIVE,
    "resume_after_checkpoint": "false",
    "pod_yaml": POD_YAML,
}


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
    assert response.json() == CHECKPOINT_ANSWER


def test_a_failed_round_is_a_500_with_the_same_six_fields(client, cluster):
    cluster.post_response = (500, "checkpointing of trainer failed")

    response = client.post(URL)

    assert response.status_code == 500
    assert response.json() == {
        "status": "failed",
        "message": "kubelet answered 500: checkpointing of trainer failed -- the job is still paused",
        "node": "gpu-1",
        "checkpoint_path": "",
        "resume_after_checkpoint": "false",
        "pod_yaml": POD_YAML,
    }


def test_the_steps_are_logged_rather_than_answered(client, cluster, capfd):
    """The answer has six fields; the round itself is read in the pod log."""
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
    # /checkpoint keeps FastAPI's own answer: only /restore was given one shape.
    assert isinstance(response.json()["detail"], list)


def test_one_round_at_a_time_per_container(client, cluster):
    """A second dump of a container already being dumped is refused."""
    assert main._claim(TARGET)
    try:
        second = client.post(URL)
        assert second.status_code == 409
        assert second.json()["detail"] == f"a checkpoint of {TARGET} is already running"

        # A different container is not blocked by it.
        other = client.post("/api/v1/vscode/checkpoint/anhvt-cr/vscode-origin/vscode")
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
            "pod_yaml": POD_YAML,
        }

    monkeypatch.setattr(main, "run_checkpoint", watching)

    client.post(URL)

    assert held == [[TARGET]]
    assert main._RUNNING == set()


def test_the_checkpoint_answer_is_the_restore_request(client, cluster):
    """`curl ... > ck.json` then `curl --data-binary @ck.json`, nothing in between."""
    answer = client.post(URL).json()
    cluster.found = [None, running_pod()]

    response = client.post(RESTORE_URL, json=answer)

    assert response.status_code == 200
    assert response.json() == {
        "status": "succeeded",
        "message": "trainer restored on node gpu-1",
        "node": "gpu-1",
        "pod": "vscode-origin",
        "container": "trainer",
        "checkpoint_path": ARCHIVE,
        "resume_after_restore": "false",
    }
    applied = yaml.safe_load(cluster.applied[0])
    assert applied["metadata"]["annotations"]["checkpoint-restore.crio.io/trainer"] == ARCHIVE


def test_a_failed_restore_is_a_500_with_the_same_seven_fields(client, cluster):
    cluster.found = [None, waiting_pod("CreateContainerError", "name is reserved")]

    response = client.post(RESTORE_URL, json=CHECKPOINT_ANSWER, params={"restore_timeout": 1})

    assert response.status_code == 500
    assert response.json()["status"] == "failed"
    assert response.json()["checkpoint_path"] == ARCHIVE
    assert "name is reserved" in response.json()["message"]


def test_a_pod_of_that_name_still_there_is_a_409(client, cluster):
    cluster.found = [running_pod()]

    response = client.post(RESTORE_URL, json=CHECKPOINT_ANSWER)

    assert response.status_code == 409
    assert response.json() == {
        "status": "failed",
        "message": (
            "pod anhvt-cr/vscode-origin already exists (Running); "
            "delete it first: kubectl delete pod vscode-origin -n anhvt-cr"
        ),
        "node": "gpu-1",
        "pod": "vscode-origin",
        "container": "trainer",
        "checkpoint_path": ARCHIVE,
        "resume_after_restore": "false",
    }
    assert cluster.applied == []


def test_the_query_overrides_the_body(client, cluster):
    """Restoring an older archive without editing the file it was saved to."""
    older = "/var/lib/kubelet/checkpoints/checkpoint-older.tar"

    body = client.post(
        RESTORE_URL, json=CHECKPOINT_ANSWER, params={"node": "gpu-3", "checkpoint_path": older}
    ).json()

    assert body["node"] == "gpu-3"
    assert body["checkpoint_path"] == older
    applied = yaml.safe_load(cluster.applied[0])
    assert applied["spec"]["nodeSelector"]["kubernetes.io/hostname"] == "gpu-3"
    assert applied["metadata"]["annotations"]["checkpoint-restore.crio.io/trainer"] == older


@pytest.mark.parametrize(
    "body",
    [
        {"node": "gpu-1", "checkpoint_path": ARCHIVE},
        {"pod_yaml": "", "node": "gpu-1", "checkpoint_path": ARCHIVE},
    ],
)
def test_a_body_without_a_manifest_is_refused(client, cluster, body):
    """Refused by pydantic, before the route runs -- and still the seven fields."""
    response = client.post(RESTORE_URL, json=body)

    assert response.status_code == 422
    assert response.json()["status"] == "failed"
    assert response.json()["message"].startswith("pod_yaml: ")
    # The path is parsed whatever the body says, so these two are never empty.
    assert response.json()["pod"] == "vscode-origin"
    assert response.json()["container"] == "trainer"
    assert cluster.applied == []


def test_a_body_that_is_not_json_says_so_in_the_message(client, cluster):
    """An unresolved `{{ck}}` in Postman: pydantic's list said nothing to read."""
    response = client.post(
        RESTORE_URL,
        content="{{ck}}",
        headers={"Content-Type": "application/json"},
        params={"node": "gpu-3"},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["status"] == "failed"
    assert body["message"].startswith("JSON decode error: ")
    assert "double quotes" in body["message"]
    # The query was readable even though the body was not.
    assert body["node"] == "gpu-3"
    assert body["pod"] == "vscode-origin"
    assert body["checkpoint_path"] == ""
    assert cluster.applied == []


def test_every_answer_from_restore_has_the_same_seven_fields(client, cluster):
    """One parser reads all of them: succeeded, failed, refused, unreadable."""
    answers = []

    answers.append(client.post(RESTORE_URL, json=CHECKPOINT_ANSWER))          # 200
    cluster.found = [None, waiting_pod("CrashLoopBackOff")]
    answers.append(client.post(RESTORE_URL, json=CHECKPOINT_ANSWER, params={"restore_timeout": 1}))
    cluster.found = [running_pod()]
    answers.append(client.post(RESTORE_URL, json=CHECKPOINT_ANSWER))          # 409
    answers.append(client.post(RESTORE_URL, json={"pod_yaml": POD_YAML}))     # 422
    answers.append(client.post(RESTORE_URL, content="nonsense"))              # 422

    assert [answer.status_code for answer in answers] == [200, 500, 409, 422, 422]
    for answer in answers:
        fields = answer.json()
        assert set(fields) == {
            "status",
            "message",
            "node",
            "pod",
            "container",
            "checkpoint_path",
            "resume_after_restore",
        }, fields
        assert all(isinstance(value, str) for value in fields.values()), fields
        assert fields["message"]


@pytest.mark.parametrize(
    "missing, node",
    [("node", ""), ("checkpoint_path", "gpu-1")],
)
def test_a_request_that_names_neither_node_nor_archive_is_refused(client, cluster, missing, node):
    """A checkpoint that failed answers an empty one of these; the query fills it in."""
    body = dict(CHECKPOINT_ANSWER, **{missing: ""})

    response = client.post(RESTORE_URL, json=body)

    assert response.status_code == 422
    assert response.json()["message"] == (
        f"{missing} is required: give it in the body or as a query parameter"
    )
    # node is read first, so it is already known when checkpoint_path is missing.
    assert response.json()["node"] == node
    assert response.json()["checkpoint_path"] == ""
    assert cluster.applied == []


def test_a_restore_is_refused_while_the_container_is_being_checkpointed(client, cluster):
    """Both flows drive the same pod, so they share one claim."""
    assert main._claim(TARGET)
    try:
        response = client.post(RESTORE_URL, json=CHECKPOINT_ANSWER)
        assert response.status_code == 409
        assert response.json() == {
            "status": "failed",
            "message": f"a round of {TARGET} is already running",
            "node": "gpu-1",
            "pod": "vscode-origin",
            "container": "trainer",
            "checkpoint_path": ARCHIVE,
            "resume_after_restore": "false",
        }
    finally:
        main._release(TARGET)


def test_the_restore_steps_are_logged(client, cluster, capfd):
    client.post(RESTORE_URL, json=CHECKPOINT_ANSWER)

    logged = capfd.readouterr().out.splitlines()
    assert f"[{TARGET}] the name anhvt-cr/vscode-origin is free" in logged
    assert f"[{TARGET}] succeeded: trainer restored on node gpu-1" in logged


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


def test_no_token_configured_leaves_the_routes_open(client, cluster, monkeypatch):
    monkeypatch.setattr(main, "AUTH_TOKEN", "")

    assert client.post(URL).status_code == 200


@pytest.mark.parametrize("header", [None, "Bearer wrong", "Basic s3cret", "s3cret"])
def test_a_configured_token_refuses_every_other_caller(client, cluster, monkeypatch, header):
    monkeypatch.setattr(main, "AUTH_TOKEN", "s3cret")
    headers = {"Authorization": header} if header else {}

    for url in (URL, RESTORE_URL):
        response = client.post(url, headers=headers, json=CHECKPOINT_ANSWER)
        assert response.status_code == 401
    assert cluster.commands == []


def test_a_configured_token_admits_its_bearer(client, cluster, monkeypatch):
    monkeypatch.setattr(main, "AUTH_TOKEN", "s3cret")

    response = client.post(URL, headers={"Authorization": "Bearer s3cret"})

    assert response.status_code == 200


def test_healthz_needs_no_token(client, monkeypatch):
    monkeypatch.setattr(main, "AUTH_TOKEN", "s3cret")

    assert client.get("/healthz").status_code == 200
