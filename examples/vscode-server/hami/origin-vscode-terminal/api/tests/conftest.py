"""Fixtures. Nothing here reaches a cluster: kube.py is replaced wholesale."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

API_ROOT = Path(__file__).resolve().parent.parent
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app import kube  # noqa: E402
from app.manifest import LAST_APPLIED, dump  # noqa: E402

PARKED_STATUS = json.dumps({"gpu_workers_alive": 0, "locks": ["/home/jovyan/checkpoints/1/lock"]})
BUSY_STATUS = json.dumps({"gpu_workers_alive": 1, "locks": []})
ARCHIVE = (
    "/var/lib/kubelet/checkpoints/"
    "checkpoint-vscode-origin_anhvt-cr-trainer-2026-09-19T17:41:04+09:00.tar"
)

# The manifest as it was applied: the form the hami-dra webhook rewrites on
# admission, and the form a restore has to start from again.
APPLIED = {
    "apiVersion": "v1",
    "kind": "Pod",
    "metadata": {
        "name": "vscode-origin",
        "namespace": "anhvt-cr",
        "labels": {"app": "vscode-origin"},
    },
    "spec": {
        "nodeSelector": {"kubernetes.io/hostname": "gpu-1"},
        "restartPolicy": "Never",
        "containers": [
            {"name": "vscode", "image": "kernel:3.2.3"},
            {
                "name": "trainer",
                "image": "kernel:3.2.3",
                "resources": {"limits": {"nvidia.com/gpumem": 8192, "nvidia.com/gpucores": 30}},
            },
        ],
    },
}
# Through the same dumper the API uses, so the two cannot drift apart.
POD_YAML = dump(APPLIED)


def result(exit_code: int = 0, stdout: str = "", stderr: str = "", command: str = "fake") -> kube.CommandResult:
    return kube.CommandResult(command=command, exit_code=exit_code, stdout=stdout, stderr=stderr)


def running_pod(
    container: str = "trainer",
    ready: bool = True,
    phase: str = "Running",
    applied: Optional[Dict[str, Any]] = APPLIED,
) -> Dict[str, Any]:
    """A pod as the API server holds it, last-applied annotation and all."""
    annotations = {LAST_APPLIED: json.dumps(applied)} if applied else {}
    return {
        "metadata": {"name": "vscode-origin", "namespace": "anhvt-cr", "annotations": annotations},
        "spec": {"nodeName": "gpu-1"},
        "status": {
            "phase": phase,
            "hostIP": "10.0.0.1",
            "containerStatuses": [{"name": container, "ready": ready, "state": {"running": {}}}],
        },
    }


def waiting_pod(reason: str, message: str = "", container: str = "trainer") -> Dict[str, Any]:
    """A pod whose container has not started, with the kubelet's reason for it."""
    pod = running_pod(container=container, ready=False, phase="Pending")
    pod["status"]["containerStatuses"] = [
        {"name": container, "ready": False, "state": {"waiting": {"reason": reason, "message": message}}}
    ]
    return pod


def _next(sequence: List[Any]) -> Any:
    """Pop until one is left, then keep answering with it."""
    return sequence.pop(0) if len(sequence) > 1 else sequence[0]


class FakeCluster:
    """Stands in for kube.py, and records what was asked of it."""

    def __init__(self) -> None:
        self.commands: List[str] = []
        self.execs: List[Sequence[str]] = []
        self.applied: List[str] = []

        self.pause = result(0, "PID 123: checkpoint-signalled")
        self.statuses: List[kube.CommandResult] = [result(0, PARKED_STATUS)]
        self.resume = result(0, "")
        self.apply = result(0, "pod/vscode-origin created")

        self.post_response: Any = (200, json.dumps({"items": [ARCHIVE]}))
        self.pods: List[Any] = [running_pod()]
        # What find_pod answers, in order. None is "no such pod", which is what
        # a restore needs to see before it creates one.
        self.found: List[Any] = [None, running_pod()]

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

    def find_pod(self, namespace, pod):
        self.commands.append(f"find pod {namespace}/{pod}")
        return self._answer(_next(self.found))

    def apply_manifest(self, document, timeout=None):
        self.commands.append("apply -f -")
        self.applied.append(document)
        return self._answer(self.apply)

    @staticmethod
    def _answer(value: Any) -> Any:
        if isinstance(value, Exception):
            raise value
        return value

    def install(self, monkeypatch: pytest.MonkeyPatch) -> "FakeCluster":
        for name in ("exec_in_container", "post_checkpoint", "get_pod", "find_pod", "apply_manifest"):
            monkeypatch.setattr(kube, name, getattr(self, name))
        return self


@pytest.fixture
def cluster(monkeypatch: pytest.MonkeyPatch) -> FakeCluster:
    return FakeCluster().install(monkeypatch)


@pytest.fixture(autouse=True)
def fast_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real intervals are seconds, for waits that last minutes."""
    monkeypatch.setattr("app.workers.PARK_POLL_INTERVAL", 0)
    monkeypatch.setattr("app.restore.READY_POLL_INTERVAL", 0)


class Round:
    """One finished round: the fields it answered, and what it logged."""

    def __init__(self, result: Dict[str, str], lines: List[str]) -> None:
        self.result = result
        self.lines = lines

    def __getitem__(self, field: str) -> str:
        return self.result[field]


@pytest.fixture
def run_round():
    """Run a checkpoint the way the route does, with the log captured."""

    def _run(**overrides) -> Round:
        from app.checkpoint import run_checkpoint

        lines: List[str] = []
        arguments = {"namespace": "anhvt-cr", "pod": "vscode-origin", "container": "trainer"}
        arguments.update(overrides)
        return Round(run_checkpoint(log=lines.append, **arguments), lines)

    return _run


@pytest.fixture
def run_restore_round():
    """Run a restore the way the route does, with the log captured."""

    def _run(**overrides) -> Round:
        from app.restore import run_restore

        lines: List[str] = []
        arguments = {
            "namespace": "anhvt-cr",
            "pod": "vscode-origin",
            "container": "trainer",
            "pod_yaml": POD_YAML,
            "node": "gpu-1",
            "checkpoint_path": ARCHIVE,
        }
        arguments.update(overrides)
        return Round(run_restore(log=lines.append, **arguments), lines)

    return _run
