"""Fixtures. Nothing here reaches a cluster: kube.py is replaced wholesale.

The flows are exercised exactly as main.py runs them -- through `_run`, so that
the mapping from an exception to a failed job is under test too, not just the
happy path.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

API_ROOT = Path(__file__).resolve().parent.parent
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app import kube  # noqa: E402
from app.jobs import Job, JobStore  # noqa: E402
from app.main import _run  # noqa: E402

PARKED_STATUS = json.dumps({"gpu_workers_alive": 0, "locks": ["/home/jovyan/checkpoints/1/lock"]})
BUSY_STATUS = json.dumps({"gpu_workers_alive": 1, "locks": []})
ARCHIVE = "/var/lib/kubelet/checkpoints/checkpoint-vscode-split_anhvt-trainer-2026-09-19T17:41:04+09:00.tar"


def result(exit_code: int = 0, stdout: str = "", stderr: str = "", command: str = "fake") -> kube.CommandResult:
    return kube.CommandResult(command=command, exit_code=exit_code, stdout=stdout, stderr=stderr)


def running_pod(container: str = "trainer", ready: bool = True, phase: str = "Running") -> Dict[str, Any]:
    return {
        "spec": {"nodeName": "gpu-1"},
        "status": {
            "phase": phase,
            "hostIP": "10.0.0.1",
            "containerStatuses": [{"name": container, "ready": ready, "state": {"running": {}}}],
        },
    }


def _next(sequence: List[Any]) -> Any:
    """Pop until one is left, then keep answering with it."""
    return sequence.pop(0) if len(sequence) > 1 else sequence[0]


class FakeCluster:
    """Stands in for kube.py, and records what was asked of it."""

    def __init__(self) -> None:
        self.commands: List[str] = []
        self.execs: List[Sequence[str]] = []

        self.pause = result(0, "PID 123: checkpoint-signalled")
        self.statuses: List[kube.CommandResult] = [result(0, PARKED_STATUS)]
        self.resume = result(0, "")

        self.post_response: Any = (200, json.dumps({"items": [ARCHIVE]}))

        self.apply_result = result(0, "pod/vscode-split created")
        self.pods: List[Any] = [running_pod()]

    # -- kube.py replacements --------------------------------------------
    def exec_in_container(self, namespace, pod, container, argv, timeout):
        self.execs.append(tuple(argv))
        self.commands.append(f"exec {namespace}/{pod}/{container}: {' '.join(argv)}")
        verb = argv[1] if len(argv) > 1 else ""
        if verb == "checkpoint":
            return self.pause
        if verb == "status":
            return _next(self.statuses)
        if verb == "resume":
            return self.resume
        raise AssertionError(f"unexpected exec: {argv}")

    def post_checkpoint(self, address, namespace, pod, container, seconds, token=None, port=None):
        self.commands.append(f"POST {address}/checkpoint/{namespace}/{pod}/{container}?timeout={seconds}")
        return self._answer(self.post_response)

    def apply_manifest(self, path):
        self.commands.append(f"kubectl apply -f {path}")
        self.applied_path = path
        return self.apply_result

    def get_pod(self, namespace, pod):
        self.commands.append(f"get pod {namespace}/{pod}")
        return self._answer(_next(self.pods))

    @staticmethod
    def _answer(value: Any) -> Any:
        if isinstance(value, Exception):
            raise value
        return value

    def install(self, monkeypatch: pytest.MonkeyPatch) -> "FakeCluster":
        for name in (
            "exec_in_container",
            "post_checkpoint",
            "apply_manifest",
            "get_pod",
        ):
            monkeypatch.setattr(kube, name, getattr(self, name))
        return self


@pytest.fixture
def cluster(monkeypatch: pytest.MonkeyPatch) -> FakeCluster:
    return FakeCluster().install(monkeypatch)


@pytest.fixture(autouse=True)
def fast_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real intervals are two and three seconds, for a job that lasts minutes."""
    monkeypatch.setattr("app.checkpoint.PARK_POLL_INTERVAL", 0)
    monkeypatch.setattr("app.restore.READY_POLL_INTERVAL", 0)


@pytest.fixture(autouse=True)
def manifest_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    directory = tmp_path / "manifests"
    monkeypatch.setattr("app.restore.MANIFEST_DIR", directory)
    return directory


@pytest.fixture(autouse=True)
def store(monkeypatch: pytest.MonkeyPatch) -> JobStore:
    """A store per test: the module singleton would carry jobs between them."""
    fresh = JobStore()
    monkeypatch.setattr("app.jobs.STORE", fresh)
    monkeypatch.setattr("app.main.STORE", fresh)
    return fresh


@pytest.fixture
def run_flow():
    """Run a flow the way main.py does, and hand back the finished job."""

    def _run_flow(kind: str, request: Any, runner) -> Job:
        target = f"{request.namespace}/{request.pod}/{request.container}"
        job = Job(f"{kind}-test", kind, target, request)
        _run(job, runner)
        return job

    return _run_flow
