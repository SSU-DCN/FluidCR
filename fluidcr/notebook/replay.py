"""
fluidcr.notebook.replay -- Append-only log of cells executed by the GPU worker.

Why a replay log exists
-----------------------
In the script case the Launcher respawns ``python train.py`` after a migration
and the script rebuilds its own state from the top, while the patched
``enumerate``/``range`` skip the work that the checkpoint already covers.

A notebook has no such script. The replay log takes its place: it records the
cells the worker ran, in order, so a respawned worker can re-execute them to
rebuild its namespace (model, optimizer, dataloader) before the FluidCR
checkpoint restores the tensors and the loop resumes mid-epoch.

Replay rules
------------
- ``done`` / ``running`` / ``queued`` entries are replayed. A ``running`` entry
  is the cell that the migration interrupted -- normally the training cell.
- ``error`` entries are skipped: re-running them would fail the same way.
- ``replay=False`` entries are skipped, for cells whose side effects must not
  happen twice.
- When several entries share a ``tag``, only the last one is replayed. Re-running
  a tagged setup cell in the notebook therefore supersedes the earlier version
  instead of stacking another copy onto the replay.
"""

import json
import os
import threading
from typing import Any, Dict, List, Optional

from fluidcr.notebook.protocol import (
    STATUS_DONE,
    STATUS_ERROR,
    STATUS_QUEUED,
    STATUS_RUNNING,
)

# Statuses that describe work which did not complete but should be retried on
# the next generation of the worker.
_REPLAYABLE_STATUSES = frozenset((STATUS_DONE, STATUS_RUNNING, STATUS_QUEUED))


class ReplayEntry(object):
    """One recorded cell execution."""

    __slots__ = (
        "seq",
        "job_id",
        "code",
        "tag",
        "replay",
        "status",
        "generation",
        "error",
    )

    def __init__(
        self,
        seq: int,
        job_id: str,
        code: str,
        tag: Optional[str] = None,
        replay: bool = True,
        status: str = STATUS_QUEUED,
        generation: int = 0,
        error: Optional[str] = None,
    ) -> None:
        self.seq = seq
        self.job_id = job_id
        self.code = code
        self.tag = tag
        self.replay = replay
        self.status = status
        self.generation = generation
        self.error = error

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "job_id": self.job_id,
            "code": self.code,
            "tag": self.tag,
            "replay": self.replay,
            "status": self.status,
            "generation": self.generation,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReplayEntry":
        return cls(
            seq=int(data.get("seq", 0)),
            job_id=str(data.get("job_id", "")),
            code=str(data.get("code", "")),
            tag=data.get("tag"),
            replay=bool(data.get("replay", True)),
            status=str(data.get("status", STATUS_QUEUED)),
            generation=int(data.get("generation", 0)),
            error=data.get("error"),
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "ReplayEntry(seq=%d, tag=%r, status=%r)" % (
            self.seq,
            self.tag,
            self.status,
        )


class ReplayLog(object):
    """JSON-lines log of cell executions, owned exclusively by the worker.

    Only one worker generation is ever alive at a time (the Launcher respawns
    only after the previous worker has exited), so no cross-process locking is
    needed. Status updates rewrite the file atomically; the log holds one small
    record per executed cell, so rewriting is cheaper than patching in place.

    Within the worker there are two writers: the control thread appends entries as
    cells are submitted, and the main thread updates their status as it executes
    them. Both go through one lock, because they share the entry list and rewrite
    the same temporary file.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self._entries = []  # type: List[ReplayEntry]
        self._lock = threading.Lock()
        self.load()

    # -- persistence --------------------------------------------------------

    def load(self) -> None:
        """Re-read the log from disk, tolerating a truncated final line."""
        entries = self._read()
        with self._lock:
            self._entries = entries

    def _read(self) -> List["ReplayEntry"]:
        entries = []  # type: List[ReplayEntry]
        try:
            with open(self.path, "r") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except ValueError:
                        # A partial trailing line can only be the last record,
                        # written while the process was killed mid-append.
                        continue
                    if isinstance(data, dict):
                        entries.append(ReplayEntry.from_dict(data))
        except OSError:
            entries = []
        return entries

    def _flush_locked(self) -> None:
        """Rewrite the log. Callers must hold ``self._lock``."""
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        tmp_path = self.path + ".tmp"
        with open(tmp_path, "w") as fh:
            for entry in self._entries:
                fh.write(json.dumps(entry.to_dict()) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self.path)

    # -- accessors ----------------------------------------------------------

    def entries(self) -> List[ReplayEntry]:
        with self._lock:
            return list(self._entries)

    def next_seq(self) -> int:
        with self._lock:
            return max((e.seq for e in self._entries), default=0) + 1

    def find(self, job_id: str) -> Optional[ReplayEntry]:
        with self._lock:
            for entry in self._entries:
                if entry.job_id == job_id:
                    return entry
        return None

    # -- mutation -----------------------------------------------------------

    def append(self, entry: ReplayEntry) -> ReplayEntry:
        """Record a new execution and persist the log."""
        with self._lock:
            self._entries.append(entry)
            self._flush_locked()
        return entry

    def set_status(
        self, job_id: str, status: str, error: Optional[str] = None
    ) -> None:
        """Update one entry's status and persist."""
        with self._lock:
            for entry in self._entries:
                if entry.job_id == job_id:
                    entry.status = status
                    entry.error = error
                    self._flush_locked()
                    return

    def reset(self) -> None:
        """Drop every entry (used by an explicit session reset)."""
        with self._lock:
            self._entries = []
            self._flush_locked()

    # -- replay -------------------------------------------------------------

    def replayable(self) -> List[ReplayEntry]:
        """Return the entries a respawned worker must re-execute, in order.

        Applies the tag-supersession rule: for a tagged cell only the most
        recent entry survives, so repeatedly re-running a setup cell in the
        notebook does not make the replay grow without bound.
        """
        candidates = [
            e
            for e in self.entries()
            if e.replay and e.status in _REPLAYABLE_STATUSES
        ]

        # Keep only the last entry per tag; untagged entries always stand alone.
        last_seq_for_tag = {}  # type: Dict[str, int]
        for entry in candidates:
            if entry.tag:
                last_seq_for_tag[entry.tag] = entry.seq

        result = []  # type: List[ReplayEntry]
        for entry in candidates:
            if entry.tag and last_seq_for_tag.get(entry.tag) != entry.seq:
                continue
            result.append(entry)
        return result

    def pending(self) -> List[ReplayEntry]:
        """Return entries that never reached a terminal state."""
        return [
            e
            for e in self.entries()
            if e.status in (STATUS_QUEUED, STATUS_RUNNING)
        ]

    def failed(self) -> List[ReplayEntry]:
        return [e for e in self.entries() if e.status == STATUS_ERROR]
