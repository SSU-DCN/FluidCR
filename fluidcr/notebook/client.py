"""
fluidcr.notebook.client -- Kernel-side client for a FluidCR notebook session.

This module runs inside the Jupyter kernel and must stay CPU-only: it never
imports torch and never touches CUDA. The moment the kernel holds a CUDA context
the pod can no longer be migrated to a GPU of a different architecture, because
a live context cannot survive that move and the only reliable way to tear one
down is to kill the process holding it -- which for a kernel means destroying
the user's session.

Responsibilities:

- Start the GPU worker under the Launcher, or adopt one that is already running
  (the usual case after a CRIU restore, or after the kernel itself restarted).
- Submit cells and follow their output by byte offset, so a migration that kills
  and respawns the worker mid-cell is a pause in the stream rather than an error.
"""

import os
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional

from fluidcr.notebook.protocol import (
    DEFAULT_REQUEST_TIMEOUT,
    REQ_GET,
    REQ_INFO,
    REQ_INTERRUPT,
    REQ_RESET,
    REQ_SHUTDOWN,
    REQ_SUBMIT,
    REQ_VARS,
    STATUS_RUNNING,
    TERMINAL_STATUSES,
    SessionPaths,
    WorkerUnavailable,
    ping,
    read_json,
    request,
    write_json_atomic,
)

# How long to wait for the worker to come back before giving up. A migration
# covers checkpoint + CRIU dump + image/state transfer + restore, so this has to
# tolerate minutes rather than seconds.
DEFAULT_MIGRATION_TIMEOUT = float(
    os.environ.get("FLUIDCR_NOTEBOOK_MIGRATION_TIMEOUT", "1800")
)

# Delay between polls while following a job's output.
_FOLLOW_INTERVAL = 0.15

# Delay between polls while waiting for a worker to appear or come back.
_WAIT_INTERVAL = 0.5

# A second interrupt within this many seconds detaches from a job. A single one
# does not: see :meth:`NotebookSession.follow`.
_DETACH_INTERRUPT_WINDOW = 5.0


class SessionError(Exception):
    """Raised for unrecoverable session problems (worker refuses to start)."""


class _KeepFollowing(Exception):
    """Internal: one poll finished without a verdict, carry state to the next."""

    def __init__(
        self, offset: int, announced_migration: bool,
        migration_deadline: Optional[float],
    ) -> None:
        Exception.__init__(self)
        self.offset = offset
        self.announced_migration = announced_migration
        self.migration_deadline = migration_deadline


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    return os.path.exists(os.path.join("/proc", str(pid)))


def _covers(candidate: str, path: str) -> bool:
    """True when *candidate* is *path* or one of its ancestor directories.

    Used to avoid asking the Launcher to buffer the same files twice when the
    webhook already listed a parent of the session directory.
    """
    candidate = os.path.normpath(candidate)
    path = os.path.normpath(path)
    if candidate == path:
        return True
    return path.startswith(candidate.rstrip(os.sep) + os.sep)


class NotebookSession(object):
    """Owns the GPU worker for one notebook session."""

    def __init__(self, session: Optional[SessionPaths] = None) -> None:
        self.session = session or SessionPaths.from_env()
        self.session.ensure_dirs()
        self._proc = None  # type: Optional[subprocess.Popen]
        # Byte offset the current follow() has already emitted; see follow().
        self._follow_offset = 0

    # -- launcher lifecycle -------------------------------------------------

    @property
    def _launcher_meta_path(self) -> str:
        return os.path.join(self.session.root, "launcher.json")

    def _record_launcher(self, pid: int) -> None:
        write_json_atomic(self._launcher_meta_path, {"pid": pid})

    def _recorded_launcher_pid(self) -> int:
        meta = read_json(self._launcher_meta_path) or {}
        try:
            return int(meta.get("pid", 0))
        except (TypeError, ValueError):
            return 0

    def launcher_alive(self) -> bool:
        """True when a Launcher for this session is still running.

        A live Launcher with an unreachable worker means a migration is in
        flight: the worker exited for checkpointing and will be respawned.
        """
        if self._proc is not None and self._proc.poll() is None:
            return True
        return _pid_alive(self._recorded_launcher_pid())

    def worker_alive(self) -> bool:
        return ping(self.session.socket_path)

    def _build_worker_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        # Pin the worker to this session so both sides agree on the layout.
        env["FLUIDCR_NOTEBOOK_DIR"] = self.session.base_dir
        env["FLUIDCR_NOTEBOOK_SESSION"] = self.session.name
        # The kernel may run with the payload inert; the worker must not.
        env.pop("FLUIDCR_INERT", None)
        # Do not mirror job output to the worker's stdout. Modern ipykernel runs
        # with capture_fd_output=True, meaning it captures file descriptor 1 and
        # republishes it to the front-end; the Launcher and worker inherit that
        # very descriptor, so a mirrored line would reach the notebook twice --
        # once from this client tailing the job file, once through the kernel's fd
        # capture. The job file is the authoritative copy.
        env.setdefault("FLUIDCR_NOTEBOOK_MIRROR", "0")
        # Ask the Launcher to carry this session's directory (replay log, cell
        # sources, job output) through the snapshot in RAM, exactly as it already
        # does for the checkpoint file.
        existing = env.get("FLUIDCR_BUFFER_DIRS", "")
        parts = [p for p in existing.split(os.pathsep) if p]
        if not any(_covers(part, self.session.root) for part in parts):
            parts.append(self.session.root)
        env["FLUIDCR_BUFFER_DIRS"] = os.pathsep.join(parts)
        return env

    def _launcher_command(self) -> List[str]:
        launcher = shutil.which("fluidcr-launcher")
        cmd = [launcher] if launcher else [sys.executable, "-m", "fluidcr.launcher"]
        if os.environ.get("FLUIDCR_NOTEBOOK_LAUNCHER_DEBUG", "").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            cmd.append("--debug")
        cmd += [sys.executable, "-u", "-m", "fluidcr.notebook.worker"]
        return cmd

    def start(self, wait: float = 60.0) -> Dict[str, Any]:
        """Spawn the Launcher + worker and wait until the worker answers."""
        cmd = self._launcher_command()
        # Redirect the Launcher's own output to a log file rather than letting it
        # inherit the kernel's descriptors. ipykernel captures fd 1/2 and
        # republishes them to the front-end, so an inherited descriptor would put
        # worker lifecycle output into whichever cell happens to be running.
        # `%fluidcr logs` reads this file.
        log = open(self.session.worker_log_path, "a")
        try:
            # start_new_session detaches the Launcher from the kernel's process
            # group, so interrupting a notebook cell (SIGINT to the group) cannot
            # kill the worker. Cell interruption goes through the control socket.
            proc = subprocess.Popen(
                cmd,
                env=self._build_worker_env(),
                cwd=os.getcwd(),
                start_new_session=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        finally:
            # The child holds its own duplicate of the descriptor.
            log.close()
        self._proc = proc
        self._record_launcher(proc.pid)

        deadline = time.time() + wait
        while time.time() < deadline:
            if self.worker_alive():
                return self.info()
            if proc.poll() is not None:
                raise SessionError(
                    "worker exited during startup with code %s; check the "
                    "container log and %s" % (proc.returncode, self.session.worker_log_path)
                )
            time.sleep(_WAIT_INTERVAL)
        raise SessionError(
            "worker did not become ready within %.0fs (socket %s)"
            % (wait, self.session.socket_path)
        )

    def ensure_started(self, wait: float = 60.0) -> None:
        """Make sure a worker is reachable, starting or awaiting one as needed."""
        if self.worker_alive():
            return
        if self.launcher_alive():
            # Migration window, or a worker still booting: do not spawn a second
            # Launcher, just wait for this one to bring its worker back.
            self.wait_for_worker(timeout=DEFAULT_MIGRATION_TIMEOUT)
            return
        self.start(wait=wait)

    def wait_for_worker(self, timeout: float = DEFAULT_MIGRATION_TIMEOUT) -> bool:
        """Block until the worker answers again. Returns False on timeout."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.worker_alive():
                return True
            if not self.launcher_alive():
                return False
            time.sleep(_WAIT_INTERVAL)
        return False

    # -- control requests ---------------------------------------------------

    def _request(
        self, payload: Dict[str, Any], timeout: float = DEFAULT_REQUEST_TIMEOUT
    ) -> Dict[str, Any]:
        return request(self.session.socket_path, payload, timeout=timeout)

    def info(self) -> Dict[str, Any]:
        response = self._request({"kind": REQ_INFO})
        return response.get("info", {}) if response.get("ok") else response

    def variables(self) -> List[Dict[str, str]]:
        response = self._request({"kind": REQ_VARS})
        return response.get("variables", []) if response.get("ok") else []

    def get(self, name: str) -> Dict[str, Any]:
        return self._request({"kind": REQ_GET, "name": name})

    def interrupt(self) -> Dict[str, Any]:
        try:
            return self._request({"kind": REQ_INTERRUPT})
        except WorkerUnavailable as exc:
            return {"ok": False, "error": str(exc)}

    def reset(self) -> Dict[str, Any]:
        return self._request({"kind": REQ_RESET})

    def shutdown(self, wait: float = 15.0) -> Dict[str, Any]:
        try:
            response = self._request({"kind": REQ_SHUTDOWN})
        except WorkerUnavailable as exc:
            return {"ok": False, "error": str(exc)}
        deadline = time.time() + wait
        while time.time() < deadline and self.worker_alive():
            time.sleep(_WAIT_INTERVAL)
        return response

    def restart(self) -> Dict[str, Any]:
        """Stop the current worker and start a fresh one, replaying its cells."""
        if self.worker_alive():
            self.shutdown()
        if self._proc is not None:
            try:
                self._proc.wait(timeout=15)
            except (subprocess.TimeoutExpired, OSError):
                pass
            self._proc = None
        return self.start()

    # -- job submission and output ------------------------------------------

    def submit(
        self,
        code: str,
        tag: Optional[str] = None,
        replay: bool = True,
        migration_timeout: float = DEFAULT_MIGRATION_TIMEOUT,
    ) -> Dict[str, Any]:
        """Submit a cell, tolerating a migration window in progress."""
        payload = {"kind": REQ_SUBMIT, "code": code, "tag": tag, "replay": replay}
        try:
            response = self._request(payload)
        except WorkerUnavailable:
            self.ensure_started()
            if not self.wait_for_worker(timeout=migration_timeout):
                raise SessionError(
                    "worker unavailable: no Launcher is running for session %s"
                    % self.session.root
                )
            response = self._request(payload)
        if not response.get("ok"):
            raise SessionError(str(response.get("error", "submit failed")))
        return response

    def job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Read a job's status file (readable even while the worker is gone)."""
        return read_json(self.session.job_status_path(job_id))

    def latest_job(self) -> Optional[Dict[str, Any]]:
        """Return the running job, or the most recent one.

        Lets a reader reattach without having to look a job id up. That matters
        after a migration: the kernel keeps publishing output under the original
        cell's message id, but a front-end that reconnected has lost the mapping
        from message id to cell, so the output has nowhere to land. Reattaching
        from a new cell is the way back to the stream.
        """
        from fluidcr.notebook.replay import ReplayLog

        entries = ReplayLog(self.session.replay_path).entries()
        if not entries:
            return None
        for entry in entries:
            if entry.status == STATUS_RUNNING:
                return {"job_id": entry.job_id, "seq": entry.seq, "status": entry.status}
        last = max(entries, key=lambda e: e.seq)
        return {"job_id": last.job_id, "seq": last.seq, "status": last.status}

    def _read_output(self, job_id: str, offset: int) -> Any:
        """Return ``(text, new_offset)`` for output appended since *offset*."""
        path = self.session.job_out_path(job_id)
        try:
            size = os.path.getsize(path)
        except OSError:
            return "", offset
        if size <= offset:
            # A worker that was restored from an earlier snapshot can leave the
            # file shorter than our offset; resync rather than block forever.
            if size < offset:
                offset = size
            return "", offset
        try:
            with open(path, "rb") as fh:
                fh.seek(offset)
                chunk = fh.read(size - offset)
        except OSError:
            return "", offset
        return chunk.decode("utf-8", errors="replace"), offset + len(chunk)

    def follow(
        self,
        job_id: str,
        offset: int = 0,
        writer: Optional[Callable[[str], Any]] = None,
        timeout: Optional[float] = None,
        migration_timeout: float = DEFAULT_MIGRATION_TIMEOUT,
        notify: Optional[Callable[[str], Any]] = None,
    ) -> Dict[str, Any]:
        """Stream a job's output until it reaches a terminal state.

        Survives the worker being killed and respawned for migration: output is
        read from a file by offset, so the stream simply pauses and resumes.

        A single ``KeyboardInterrupt`` does not end the cell. It never interrupts
        the training either: it prints how to detach and keeps following.

        Detaching ends the cell's execution, and an execution that has ended
        cannot be resumed. That matters because a cell has to still be in flight
        when the pod is checkpointed for the restored kernel to carry on
        streaming into it. A stray interrupt -- and shutting a kernel down
        delivers one -- would otherwise quietly cost the session that ability,
        with nothing to show for it but a cell stuck on ``[*]`` after the
        restore. Requiring a second interrupt within
        ``_DETACH_INTERRUPT_WINDOW`` seconds keeps the escape from a blocking
        follow while making the accidental case harmless.

        Use ``%fluidcr interrupt`` to actually stop the work.
        """
        emit = writer or (lambda text: sys.stdout.write(text))
        note = notify or (lambda text: sys.stdout.write(text))

        deadline = None if timeout is None else time.time() + timeout
        migration_deadline = None  # type: Optional[float]
        announced_migration = False
        last_interrupt = None  # type: Optional[float]

        # _follow_once publishes its progress here so an interrupt in the middle
        # of a poll does not rewind the stream and re-emit output already shown.
        self._follow_offset = offset

        while True:
            try:
                return self._follow_once(
                    job_id, offset, emit, note, deadline, migration_timeout,
                    announced_migration, migration_deadline,
                )
            except _KeepFollowing as again:
                offset = again.offset
                announced_migration = again.announced_migration
                migration_deadline = again.migration_deadline
            except KeyboardInterrupt:
                offset = self._follow_offset
                now = time.time()
                if (
                    last_interrupt is not None
                    and now - last_interrupt <= _DETACH_INTERRUPT_WINDOW
                ):
                    note(
                        "\n[FluidCR] detached from %s; it is still running on "
                        "the worker.\n"
                        "          reattach: %%fluidcr follow\n"
                        "          stop it : %%fluidcr interrupt\n" % job_id
                    )
                    return {
                        "status": STATUS_RUNNING,
                        "offset": offset,
                        "detail": self.job_status(job_id) or {},
                        "detached": True,
                    }
                last_interrupt = now
                note(
                    "\n[FluidCR] still following %s; the job was not touched.\n"
                    "          interrupt again within %ds to detach\n"
                    "          stop the job    : %%fluidcr interrupt\n"
                    % (job_id, int(_DETACH_INTERRUPT_WINDOW))
                )

    def _follow_once(
        self,
        job_id: str,
        offset: int,
        emit: Callable[[str], Any],
        note: Callable[[str], Any],
        deadline: Optional[float],
        migration_timeout: float,
        announced_migration: bool,
        migration_deadline: Optional[float],
    ) -> Dict[str, Any]:
        """One poll of :meth:`follow`.

        Split out so a ``KeyboardInterrupt`` anywhere in the poll -- not only
        inside the sleep -- is caught by the caller and turned into a detach.
        Raises :class:`_KeepFollowing` to continue, returns to finish.
        """
        text, offset = self._read_output(job_id, offset)
        self._follow_offset = offset
        if text:
            emit(text)

        status = self.job_status(job_id) or {}
        state = status.get("status")

        if state in TERMINAL_STATUSES:
            # Final drain: the worker may have appended after our read.
            text, offset = self._read_output(job_id, offset)
            self._follow_offset = offset
            if text:
                emit(text)
            return {"status": state, "offset": offset, "detail": status}

        alive = self.worker_alive()
        if alive:
            if announced_migration:
                note("[FluidCR] worker is back; following output again.\n")
                announced_migration = False
            migration_deadline = None
        else:
            # The worker is gone while the job is unfinished: either a
            # migration is in flight or the Launcher died.
            if not self.launcher_alive():
                return {
                    "status": state or "unknown",
                    "offset": offset,
                    "detail": status,
                    "error": "worker and launcher are both gone",
                }
            if not announced_migration:
                note(
                    "[FluidCR] worker checkpointed and exited for migration; "
                    "waiting for it to be restored...\n"
                )
                announced_migration = True
            if migration_deadline is None:
                migration_deadline = time.time() + migration_timeout
            elif time.time() > migration_deadline:
                return {
                    "status": state or STATUS_RUNNING,
                    "offset": offset,
                    "detail": status,
                    "error": "worker did not return within %.0fs"
                    % migration_timeout,
                }

        if deadline is not None and time.time() > deadline:
            return {
                "status": state or STATUS_RUNNING,
                "offset": offset,
                "detail": status,
                "error": "timeout",
            }

        time.sleep(_FOLLOW_INTERVAL)
        raise _KeepFollowing(offset, announced_migration, migration_deadline)

    def run(
        self,
        code: str,
        tag: Optional[str] = None,
        replay: bool = True,
        follow: bool = True,
        timeout: Optional[float] = None,
        writer: Optional[Callable[[str], Any]] = None,
    ) -> Dict[str, Any]:
        """Submit a cell and, by default, stream its output to completion."""
        self.ensure_started()
        submitted = self.submit(code, tag=tag, replay=replay)
        if not follow:
            return submitted
        # follow() turns an interrupt into a detach, so the job outlives it.
        result = self.follow(
            submitted["job_id"], offset=0, writer=writer, timeout=timeout
        )
        result["job_id"] = submitted["job_id"]
        result["seq"] = submitted["seq"]
        return result

    # -- diagnostics --------------------------------------------------------

    def worker_log(self, lines: int = 50) -> str:
        try:
            with open(self.session.worker_log_path, "r") as fh:
                content = fh.readlines()
        except OSError:
            return ""
        return "".join(content[-lines:])

    def replay_summary(self) -> List[Dict[str, Any]]:
        """Summarise the replay log without importing the worker's writer."""
        from fluidcr.notebook.replay import ReplayLog

        log = ReplayLog(self.session.replay_path)
        return [
            {
                "seq": e.seq,
                "tag": e.tag,
                "status": e.status,
                "replay": e.replay,
                "generation": e.generation,
            }
            for e in log.entries()
        ]


# ---------------------------------------------------------------------------
# Process-wide session handle
# ---------------------------------------------------------------------------

_session = None  # type: Optional[NotebookSession]


def get_session() -> NotebookSession:
    """Return the kernel's singleton :class:`NotebookSession`."""
    global _session
    if _session is None:
        _session = NotebookSession()
    return _session
