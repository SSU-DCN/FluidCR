"""In-memory job store.

A checkpoint takes minutes -- the pause alone is allowed 330s and the dump 600s
-- so the HTTP call that starts one cannot also carry its answer. Each request
creates a Job, a worker thread fills in its steps, and the caller polls.

The store is deliberately not durable. Restarting the pod loses the history,
and that is acceptable because the one output that matters, the archive path a
checkpoint produces, is the caller's to keep: this API never reads it back.
"""

import itertools
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

# Enough to look back over a demo session without letting a long-lived pod grow
# without bound. Finished jobs are dropped oldest first; running ones are never
# dropped, however many there are.
MAX_JOBS = 100


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobBusy(RuntimeError):
    """Another job is already acting on the same container."""

    def __init__(self, job_id: str, target: str) -> None:
        super().__init__(f"job {job_id} is already running against {target}")
        self.job_id = job_id
        self.target = target


class JobFailure(RuntimeError):
    """A step decided the job cannot go on. Carries the message the caller sees."""


@dataclass
class Step:
    """One command, and what it printed."""

    name: str
    command: str
    started_at: str = field(default_factory=_now)
    finished_at: Optional[str] = None
    exit_code: Optional[int] = None
    stdout: str = ""
    stderr: str = ""
    note: Optional[str] = None

    def snapshot(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "command": self.command,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "note": self.note,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class Job:
    """A unit of work, readable from the HTTP thread while a worker fills it in.

    Every mutation and every read goes through the same lock: the worker thread
    appends steps at the same moment a GET on /jobs/{id} walks them.
    """

    def __init__(self, job_id: str, kind: str, target: str, request: Any) -> None:
        self.id = job_id
        self.kind = kind
        self.target = target
        self.request = request
        self.phase = "pending"
        self.created_at = _now()
        self.finished_at: Optional[str] = None
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        # Set by a restore, so that GET /jobs/{id}/manifest can serve the exact
        # YAML that was applied rather than rendering the template a second time.
        self.manifest_path: Optional[str] = None
        self._steps: List[Step] = []
        self._lock = threading.Lock()

    def begin(self, name: str, command: str) -> Step:
        """Open a step. The caller closes it with :meth:`finish_step`."""
        step = Step(name=name, command=command)
        with self._lock:
            self._steps.append(step)
        return step

    def finish_step(
        self,
        step: Step,
        exit_code: Optional[int] = None,
        stdout: str = "",
        stderr: str = "",
        note: Optional[str] = None,
    ) -> None:
        with self._lock:
            step.exit_code = exit_code
            step.stdout = stdout
            step.stderr = stderr
            if note is not None:
                step.note = note
            step.finished_at = _now()

    def note(self, step: Step, text: str) -> None:
        """Replace a step's note while it is still running."""
        with self._lock:
            step.note = text

    def start(self) -> None:
        with self._lock:
            self.phase = "running"

    def complete(
        self,
        phase: str,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        """Close the job. One place sets the terminal phase and its timestamp."""
        with self._lock:
            self.phase = phase
            self.result = result
            self.error = error
            self.finished_at = _now()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "job_id": self.id,
                "kind": self.kind,
                "phase": self.phase,
                "target": self.target,
                "steps": [s.snapshot() for s in self._steps],
                "result": self.result,
                "error": self.error,
                "created_at": self.created_at,
                "finished_at": self.finished_at,
            }

    @property
    def done(self) -> bool:
        return self.phase in ("succeeded", "failed")


class JobStore:
    """Every job this process has run, and which containers are busy."""

    def __init__(self, max_jobs: int = MAX_JOBS) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Job] = {}
        self._order: List[str] = []
        self._active: Dict[str, str] = {}
        self._ids = itertools.count(1)
        self._max_jobs = max_jobs

    def create(self, kind: str, target: str, request: Any) -> Job:
        """Register a job, or refuse because its container is already busy.

        One round at a time per container, for the reason the panel extension
        guards the same way: a second dump while the first is still running is
        refused by the kubelet anyway, having first disturbed a job that is
        already paused.
        """
        with self._lock:
            running = self._active.get(target)
            if running is not None:
                raise JobBusy(running, target)

            job_id = f"{kind}-{next(self._ids):04d}"
            job = Job(job_id, kind, target, request)
            self._jobs[job_id] = job
            self._order.append(job_id)
            self._active[target] = job_id
            self._prune()
            return job

    def release(self, job: Job) -> None:
        """Let the next job for this container through."""
        with self._lock:
            if self._active.get(job.target) == job.id:
                del self._active[job.target]

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> List[Job]:
        """Newest first."""
        with self._lock:
            return [self._jobs[i] for i in reversed(self._order)]

    def _prune(self) -> None:
        """Drop finished jobs past the cap. Caller holds the lock."""
        while len(self._order) > self._max_jobs:
            for index, job_id in enumerate(self._order):
                if self._jobs[job_id].done:
                    del self._order[index]
                    del self._jobs[job_id]
                    break
            else:
                # Everything still running: nothing may be dropped.
                return


STORE = JobStore()
