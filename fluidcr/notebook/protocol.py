"""
fluidcr.notebook.protocol -- Session layout and control-socket wire format.

The kernel-side client and the GPU worker exchange newline-delimited JSON over a
pod-local Unix domain socket.

Job *output* deliberately never travels over that socket. The worker is killed
and respawned on every migration (process death is the only reliable way to tear
a CUDA context down before the pod is snapshotted and restored on a GPU of a
different architecture), so any stream held open across a migration would break.
Instead the worker appends output to a per-job file and the reader reattaches at
a byte offset, which survives both worker death and CRIU.
"""

import errno
import json
import os
import socket
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Session layout
# ---------------------------------------------------------------------------
#
# Everything lives under a single pod-local directory so the Launcher can buffer
# the whole tree into RAM across a snapshot (see FLUIDCR_BUFFER_DIRS in
# fluidcr.launcher). Keep the path short: Unix socket paths are limited to
# ~107 bytes.

DEFAULT_BASE_DIR = "/tmp/fluidcr-notebook"
DEFAULT_SESSION_NAME = "default"

# Request kinds understood by the worker's control server.
REQ_PING = "ping"
REQ_INFO = "info"
REQ_SUBMIT = "submit"
REQ_STATUS = "status"
REQ_INTERRUPT = "interrupt"
REQ_SHUTDOWN = "shutdown"
REQ_RESET = "reset"
REQ_VARS = "vars"
REQ_GET = "get"

# Terminal job states.
STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_ERROR = "error"
TERMINAL_STATUSES = frozenset((STATUS_DONE, STATUS_ERROR))

# Default timeout for a single control request (seconds). Requests are all
# non-blocking on the worker side, so this only needs to cover scheduling.
DEFAULT_REQUEST_TIMEOUT = 10.0


class WorkerUnavailable(Exception):
    """The worker's control socket could not be reached.

    Raised both when no worker has ever been started and during the migration
    window, when the worker has exited for checkpointing and the Launcher has
    not respawned it yet. Callers that can wait should retry.
    """


class SessionPaths(object):
    """Filesystem layout for one notebook session."""

    def __init__(self, base_dir: str, name: str) -> None:
        self.base_dir = base_dir
        self.name = name
        self.root = os.path.join(base_dir, name)

    @classmethod
    def from_env(cls, env: Optional[Dict[str, str]] = None) -> "SessionPaths":
        """Build the layout from ``FLUIDCR_NOTEBOOK_DIR`` / ``_SESSION``."""
        src = os.environ if env is None else env
        return cls(
            src.get("FLUIDCR_NOTEBOOK_DIR", DEFAULT_BASE_DIR) or DEFAULT_BASE_DIR,
            src.get("FLUIDCR_NOTEBOOK_SESSION", DEFAULT_SESSION_NAME)
            or DEFAULT_SESSION_NAME,
        )

    # -- paths --------------------------------------------------------------

    @property
    def socket_path(self) -> str:
        return os.path.join(self.root, "control.sock")

    @property
    def replay_path(self) -> str:
        return os.path.join(self.root, "replay.jsonl")

    @property
    def worker_meta_path(self) -> str:
        return os.path.join(self.root, "worker.json")

    @property
    def worker_log_path(self) -> str:
        return os.path.join(self.root, "worker.log")

    @property
    def jobs_dir(self) -> str:
        return os.path.join(self.root, "jobs")

    @property
    def cells_dir(self) -> str:
        # Cell sources are written here as real .py files. This is not a
        # convenience: fluidcr._ast_scan.is_training_loop_site() refuses
        # synthetic filenames ("<...>") and reads the source from disk, so the
        # transparent epoch-range patch only works for on-disk cell sources.
        return os.path.join(self.root, "cells")

    def job_out_path(self, job_id: str) -> str:
        return os.path.join(self.jobs_dir, job_id + ".out")

    def job_status_path(self, job_id: str) -> str:
        return os.path.join(self.jobs_dir, job_id + ".json")

    def cell_path(self, seq: int) -> str:
        return os.path.join(self.cells_dir, "cell_%05d.py" % seq)

    def ensure_dirs(self) -> None:
        for path in (self.root, self.jobs_dir, self.cells_dir):
            os.makedirs(path, exist_ok=True)


# ---------------------------------------------------------------------------
# Atomic JSON helpers
# ---------------------------------------------------------------------------


def write_json_atomic(path: str, payload: Dict[str, Any]) -> None:
    """Write *payload* to *path* atomically so readers never see a partial file."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as fh:
        json.dump(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def read_json(path: str) -> Optional[Dict[str, Any]]:
    """Read a JSON object, returning ``None`` when missing or malformed."""
    try:
        with open(path, "r") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------
# Control-socket framing
# ---------------------------------------------------------------------------


def send_message(conn: socket.socket, payload: Dict[str, Any]) -> None:
    """Send one newline-delimited JSON message."""
    data = (json.dumps(payload) + "\n").encode("utf-8")
    conn.sendall(data)


def recv_message(conn: socket.socket) -> Optional[Dict[str, Any]]:
    """Read one newline-delimited JSON message, or ``None`` on EOF/garbage."""
    chunks = []
    while True:
        try:
            chunk = conn.recv(65536)
        except socket.timeout:
            return None
        if not chunk:
            break
        chunks.append(chunk)
        if b"\n" in chunk:
            break
    if not chunks:
        return None
    raw = b"".join(chunks).split(b"\n", 1)[0]
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def request(
    socket_path: str,
    payload: Dict[str, Any],
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
) -> Dict[str, Any]:
    """Send a request to the worker and return its response.

    Raises :class:`WorkerUnavailable` when the socket is absent or refuses the
    connection, which is the normal state while a migration is in flight.
    """
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.settimeout(timeout)
    try:
        try:
            conn.connect(socket_path)
        except socket.error as exc:
            # ENOENT: no worker ever started (or session dir wiped).
            # ECONNREFUSED: stale socket file, worker gone.
            code = getattr(exc, "errno", None)
            if code in (errno.ENOENT, errno.ECONNREFUSED, errno.ECONNRESET):
                raise WorkerUnavailable(str(exc))
            raise WorkerUnavailable(str(exc))
        try:
            send_message(conn, payload)
            response = recv_message(conn)
        except OSError as exc:
            # A reset mid-exchange means the worker went away between connect and
            # reply -- most often a shutdown, or a checkpoint exit. Report it the
            # same way as an unreachable socket so callers can wait and retry.
            raise WorkerUnavailable(str(exc))
    finally:
        try:
            conn.close()
        except socket.error:
            pass
    if response is None:
        raise WorkerUnavailable("no response from worker")
    return response


def ping(socket_path: str, timeout: float = 2.0) -> bool:
    """Return ``True`` when a worker is listening and answering."""
    try:
        response = request(socket_path, {"kind": REQ_PING}, timeout=timeout)
    except WorkerUnavailable:
        return False
    return bool(response.get("ok"))
