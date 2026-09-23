"""Fixtures. Nothing here reaches a cluster: kube.py is replaced wholesale."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest

API_ROOT = Path(__file__).resolve().parent.parent
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app import kube  # noqa: E402

PARKED_STATUS = json.dumps({"gpu_workers_alive": 0, "locks": ["/home/jovyan/checkpoints/1/lock"]})
BUSY_STATUS = json.dumps({"gpu_workers_alive": 1, "locks": []})
ARCHIVE = (
    "/var/lib/kubelet/checkpoints/"
    "checkpoint-vscode-split_anhvt-cr-trainer-2026-09-19T17:41:04+09:00.tar"
)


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

    def get_pod(self, namespace, pod):
        self.commands.append(f"get pod {namespace}/{pod}")
        return self._answer(_next(self.pods))

    @staticmethod
    def _answer(value: Any) -> Any:
        if isinstance(value, Exception):
            raise value
        return value

    def install(self, monkeypatch: pytest.MonkeyPatch) -> "FakeCluster":
        for name in ("exec_in_container", "post_checkpoint", "get_pod"):
            monkeypatch.setattr(kube, name, getattr(self, name))
        return self


@pytest.fixture
def cluster(monkeypatch: pytest.MonkeyPatch) -> FakeCluster:
    return FakeCluster().install(monkeypatch)


@pytest.fixture(autouse=True)
def fast_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real interval is two seconds, for a wait that lasts minutes."""
    monkeypatch.setattr("app.checkpoint.PARK_POLL_INTERVAL", 0)


class Round:
    """One finished round: the five fields it answered, and what it logged."""

    def __init__(self, result: Dict[str, str], lines: List[str]) -> None:
        self.result = result
        self.lines = lines

    def __getitem__(self, field: str) -> str:
        return self.result[field]


@pytest.fixture
def run_round():
    """Run a round the way the route does, with the log captured."""

    def _run(**overrides) -> Round:
        from app.checkpoint import run_checkpoint

        lines: List[str] = []
        arguments = {"namespace": "anhvt-cr", "pod": "vscode-split", "container": "trainer"}
        arguments.update(overrides)
        return Round(run_checkpoint(log=lines.append, **arguments), lines)

    return _run
