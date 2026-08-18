"""
fluidcr.notebook.worker -- GPU worker process for notebook sessions.

Run under the Launcher so the existing migration machinery applies unchanged::

    fluidcr-launcher python -u -m fluidcr.notebook.worker

This process owns the GPU. The notebook kernel stays CPU-only and merely submits
cells to it over a Unix socket (see fluidcr.notebook.client). That split is what
makes heterogeneous migration possible: FluidCR tears a CUDA context down by
killing the process that holds it, which would destroy an interactive kernel but
is harmless for a worker the Launcher respawns.

Migration lifecycle
-------------------
1. SIGUSR1 arrives (from ``fluidcr-ctrl checkpoint`` / the operator's REST call).
2. The payload's handler -- installed by ``import fluidcr`` via sitecustomize --
   saves the checkpoint and calls ``os._exit(99)``. The CUDA context dies with
   the process, leaving only CPU-only processes in the pod for CRIU to snapshot.
3. The Launcher buffers the checkpoint (and this session's directory) into RAM,
   raises the lock file, and waits for the controller to snapshot and restore.
4. The Launcher respawns this module on the destination node. ``_replay`` re-runs
   the recorded cells to rebuild the namespace; the checkpoint restore and the
   patched ``enumerate``/``range`` then resume the loop where it stopped.

User code runs on the MAIN thread on purpose. Python only runs signal handlers in
the main thread, so this keeps SIGUSR1 semantics identical to the script case:
the handler interrupts the training loop at a bytecode boundary.
"""

import os
import socket
import sys
import threading
import traceback
import _thread
from typing import Any, Dict, List, Optional

try:  # Python 3
    import queue
except ImportError:  # pragma: no cover - Python 2 is unsupported
    import Queue as queue  # type: ignore

from fluidcr.notebook.protocol import (
    REQ_GET,
    REQ_INFO,
    REQ_INTERRUPT,
    REQ_PING,
    REQ_RESET,
    REQ_SHUTDOWN,
    REQ_STATUS,
    REQ_SUBMIT,
    REQ_VARS,
    STATUS_DONE,
    STATUS_ERROR,
    STATUS_QUEUED,
    STATUS_RUNNING,
    SessionPaths,
    ping,
    read_json,
    recv_message,
    send_message,
    write_json_atomic,
)
from fluidcr.notebook.replay import ReplayEntry, ReplayLog

# Mirror job output to the process stdout (the container log) as well as to the
# per-job file, so `kubectl logs` shows training progress like a normal pod.
_MIRROR_OUTPUT = os.environ.get("FLUIDCR_NOTEBOOK_MIRROR", "1").strip().lower() in (
    "1",
    "true",
    "yes",
)

# How long the executor waits on the job queue before looping again. Bounded so
# Python gets frequent bytecode boundaries to run signal handlers on.
_QUEUE_POLL_INTERVAL = 0.2

_MAX_REPR_CHARS = 4000


def _log(session: SessionPaths, msg: str) -> None:
    """Log a worker lifecycle message to stdout and the session log."""
    line = "[FluidCR-notebook] %s" % msg
    print(line, flush=True)
    try:
        with open(session.worker_log_path, "a") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Output stream
# ---------------------------------------------------------------------------


class _JobStream(object):
    """File-like object that appends a job's output and flushes on every write.

    Every write is flushed because the payload terminates the process with
    ``os._exit(99)`` for migration, which skips buffer flushing entirely -- any
    buffered output would be lost exactly when the user needs it most.
    """

    def __init__(self, path: str, mirror: Optional[Any] = None) -> None:
        self.path = path
        self.mirror = mirror
        self.encoding = "utf-8"
        self.errors = "replace"
        self._fh = open(path, "a", encoding="utf-8", errors="replace")

    def _ensure_open(self) -> None:
        # A background thread the user started may outlive its job and write
        # after the stream was closed; reopening keeps that from raising.
        if self._fh.closed:
            self._fh = open(self.path, "a", encoding="utf-8", errors="replace")

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            text = str(text)
        self._ensure_open()
        written = self._fh.write(text)
        self._fh.flush()
        if self.mirror is not None:
            try:
                self.mirror.write(text)
                self.mirror.flush()
            except (OSError, ValueError):
                pass
        return written

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        try:
            self._ensure_open()
            self._fh.flush()
        except (OSError, ValueError):
            pass

    def isatty(self) -> bool:
        return False

    def readable(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def fileno(self) -> int:
        # Returning a real fd lets subprocesses spawned from a cell inherit it,
        # so their output lands in the job file too.
        self._ensure_open()
        return self._fh.fileno()

    def close(self) -> None:
        try:
            self._fh.flush()
            self._fh.close()
        except (OSError, ValueError):
            pass


# ---------------------------------------------------------------------------
# Execution engine
# ---------------------------------------------------------------------------


class ExecEngine(object):
    """Runs submitted cells on the main thread against a persistent namespace."""

    def __init__(self, session: SessionPaths) -> None:
        self.session = session
        self.replay_log = ReplayLog(session.replay_path)
        self.generation = 0
        self.namespace = self._fresh_namespace()
        self._queue = queue.Queue()  # type: queue.Queue
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._current_job = None  # type: Optional[str]
        self._replaying = False
        self._exit_code = 0

    @staticmethod
    def _fresh_namespace() -> Dict[str, Any]:
        # Matches notebook semantics: __name__ is "__main__" and __file__ is
        # left undefined so user code never resolves paths against a cell file.
        return {"__name__": "__main__", "__builtins__": __builtins__}

    # -- state reporting ----------------------------------------------------

    @property
    def current_job(self) -> Optional[str]:
        return self._current_job

    @property
    def replaying(self) -> bool:
        return self._replaying

    def info(self) -> Dict[str, Any]:
        """Describe the worker for `%fluidcr status`."""
        payload_active = False
        inert = None
        try:
            import fluidcr

            inert = bool(getattr(fluidcr, "INERT", False))
            payload_active = not inert
        except ImportError:
            pass

        cuda = {"torch_imported": "torch" in sys.modules}
        if cuda["torch_imported"]:
            try:
                import torch

                cuda["available"] = bool(torch.cuda.is_available())
                cuda["device_count"] = int(torch.cuda.device_count())
                if cuda["available"] and torch.cuda.current_device() >= 0:
                    cuda["device_name"] = torch.cuda.get_device_name(
                        torch.cuda.current_device()
                    )
            except Exception as exc:  # pragma: no cover - driver dependent
                cuda["error"] = str(exc)

        return {
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "generation": self.generation,
            "cwd": os.getcwd(),
            "session": self.session.root,
            "checkpoint_path": os.environ.get("FLUIDCR_CHECKPOINT_PATH", ""),
            "payload_active": payload_active,
            "payload_inert": inert,
            "replaying": self._replaying,
            "current_job": self._current_job,
            "replay_entries": len(self.replay_log.entries()),
            "queued": self._queue.qsize(),
            "cuda": cuda,
        }

    def variables(self) -> List[Dict[str, str]]:
        """List user-visible namespace bindings and their types."""
        result = []
        for name in sorted(self.namespace):
            if name.startswith("__"):
                continue
            value = self.namespace[name]
            result.append({"name": name, "type": type(value).__name__})
        return result

    def get_repr(self, name: str) -> Dict[str, Any]:
        if name not in self.namespace:
            return {"ok": False, "error": "name %r is not defined" % name}
        try:
            text = repr(self.namespace[name])
        except Exception as exc:
            text = "<repr failed: %s>" % exc
        if len(text) > _MAX_REPR_CHARS:
            text = text[:_MAX_REPR_CHARS] + "... (truncated)"
        return {"ok": True, "name": name, "repr": text}

    # -- submission ---------------------------------------------------------

    def submit(
        self, code: str, tag: Optional[str] = None, replay: bool = True
    ) -> Dict[str, Any]:
        """Record and enqueue a cell. Safe to call from the control thread."""
        with self._lock:
            seq = self.replay_log.next_seq()
            job_id = "job-%05d" % seq
            entry = ReplayEntry(
                seq=seq,
                job_id=job_id,
                code=code,
                tag=tag,
                replay=replay,
                status=STATUS_QUEUED,
                generation=self.generation,
            )
            self.replay_log.append(entry)
            self._write_status(entry, STATUS_QUEUED)
            # Create the output file up front so the client can start tailing
            # before execution begins.
            out_path = self.session.job_out_path(job_id)
            if not os.path.exists(out_path):
                open(out_path, "a").close()
        self._queue.put(job_id)
        return {
            "ok": True,
            "job_id": job_id,
            "seq": seq,
            "out_path": out_path,
            "status_path": self.session.job_status_path(job_id),
        }

    def interrupt(self) -> Dict[str, Any]:
        """Raise KeyboardInterrupt in the main thread if a job is running."""
        if self._current_job is None:
            return {"ok": True, "interrupted": False, "reason": "no job running"}
        _thread.interrupt_main()
        return {"ok": True, "interrupted": True, "job_id": self._current_job}

    def shutdown(self) -> Dict[str, Any]:
        """Ask the executor loop to stop after the current job."""
        self._stop.set()
        if self._current_job is not None:
            _thread.interrupt_main()
        return {"ok": True, "stopping": True}

    def reset(self) -> Dict[str, Any]:
        """Clear the namespace and the replay log.

        The checkpoint file is left alone; drop it separately if the intent is a
        completely fresh training run rather than a fresh Python namespace.
        """
        with self._lock:
            self.namespace = self._fresh_namespace()
            self.replay_log.reset()
        return {"ok": True, "reset": True}

    # -- execution ----------------------------------------------------------

    def _write_status(
        self,
        entry: ReplayEntry,
        status: str,
        error: Optional[str] = None,
        tb: Optional[str] = None,
    ) -> None:
        write_json_atomic(
            self.session.job_status_path(entry.job_id),
            {
                "job_id": entry.job_id,
                "seq": entry.seq,
                "status": status,
                "generation": self.generation,
                "tag": entry.tag,
                "error": error,
                "traceback": tb,
            },
        )

    def _cell_file(self, entry: ReplayEntry) -> str:
        """Materialise the cell as a real .py file and return its path.

        Required for the transparent epoch-range patch: is_training_loop_site()
        rejects synthetic filenames and re-reads the source from disk.
        """
        path = self.session.cell_path(entry.seq)
        code = entry.code if entry.code.endswith("\n") else entry.code + "\n"
        existing = None
        try:
            with open(path, "r") as fh:
                existing = fh.read()
        except OSError:
            pass
        if existing != code:
            with open(path, "w") as fh:
                fh.write(code)
                fh.flush()
                os.fsync(fh.fileno())
        return path

    def _execute(self, entry: ReplayEntry, resumed: bool = False) -> None:
        """Run one cell, streaming output to its job file."""
        out_path = self.session.job_out_path(entry.job_id)
        stream = _JobStream(out_path, mirror=sys.__stdout__ if _MIRROR_OUTPUT else None)

        saved_stdout, saved_stderr = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = stream

        self._current_job = entry.job_id
        self.replay_log.set_status(entry.job_id, STATUS_RUNNING)
        self._write_status(entry, STATUS_RUNNING)

        if resumed:
            stream.write(
                "\n[FluidCR] --- resumed on worker generation %d "
                "(migration complete) ---\n" % self.generation
            )

        status = STATUS_DONE
        error_text = None  # type: Optional[str]
        tb_text = None  # type: Optional[str]

        try:
            path = self._cell_file(entry)
            compiled = compile(entry.code, path, "exec")
            exec(compiled, self.namespace)
        except KeyboardInterrupt:
            status = STATUS_ERROR
            error_text = "KeyboardInterrupt"
            tb_text = traceback.format_exc()
            stream.write("\n[FluidCR] cell interrupted.\n")
        except SystemExit as exc:
            # A cell calling sys.exit() must not take the worker down.
            status = STATUS_DONE
            stream.write("\n[FluidCR] cell called sys.exit(%r); ignored.\n" % exc.code)
        except BaseException:
            status = STATUS_ERROR
            tb_text = traceback.format_exc()
            error_text = tb_text.strip().splitlines()[-1] if tb_text else "error"
            stream.write("\n" + (tb_text or ""))
        finally:
            sys.stdout, sys.stderr = saved_stdout, saved_stderr
            self._current_job = None
            self.replay_log.set_status(entry.job_id, status, error_text)
            self._write_status(entry, status, error_text, tb_text)
            stream.close()

    def replay(self) -> None:
        """Re-execute recorded cells to rebuild the namespace after a respawn."""
        entries = self.replay_log.replayable()
        if not entries:
            return

        self._replaying = True
        _log(
            self.session,
            "replaying %d cell(s) on generation %d" % (len(entries), self.generation),
        )
        try:
            for entry in entries:
                if self._stop.is_set():
                    break
                # An entry left RUNNING is the cell the migration interrupted:
                # its output file continues where it left off.
                resumed = entry.status == STATUS_RUNNING
                _log(
                    self.session,
                    "replay cell seq=%d tag=%s%s"
                    % (entry.seq, entry.tag, " (resumed)" if resumed else ""),
                )
                self._execute(entry, resumed=resumed)
        finally:
            self._replaying = False
        _log(self.session, "replay complete")

    def run_forever(self) -> int:
        """Executor loop. Returns the process exit code."""
        while not self._stop.is_set():
            try:
                job_id = self._queue.get(timeout=_QUEUE_POLL_INTERVAL)
            except queue.Empty:
                continue
            except KeyboardInterrupt:
                # An interrupt that arrived between jobs has nothing to cancel.
                continue

            entry = self.replay_log.find(job_id)
            if entry is None:
                continue
            self._execute(entry)

        return self._exit_code


# ---------------------------------------------------------------------------
# Control server
# ---------------------------------------------------------------------------


class ControlServer(object):
    """Unix-socket JSON server. Runs on a daemon thread; never executes cells."""

    def __init__(self, session: SessionPaths, engine: ExecEngine) -> None:
        self.session = session
        self.engine = engine
        self._sock = None  # type: Optional[socket.socket]
        self._thread = None  # type: Optional[threading.Thread]

    def start(self) -> None:
        path = self.session.socket_path
        # A socket file left behind by the previous generation (or by CRIU)
        # would make bind() fail with EADDRINUSE.
        try:
            os.unlink(path)
        except OSError:
            pass
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(path)
        sock.listen(16)
        self._sock = sock
        self._thread = threading.Thread(
            target=self._serve, name="fluidcr-notebook-ctrl", daemon=True
        )
        self._thread.start()

    def _serve(self) -> None:
        assert self._sock is not None
        while True:
            try:
                conn, _addr = self._sock.accept()
            except OSError:
                return
            try:
                conn.settimeout(10.0)
                request = recv_message(conn)
                response = (
                    {"ok": False, "error": "malformed request"}
                    if request is None
                    else self._dispatch(request)
                )
                send_message(conn, response)
            except (OSError, ValueError):
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def _dispatch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        kind = request.get("kind")
        engine = self.engine

        if kind == REQ_PING:
            return {"ok": True, "generation": engine.generation, "pid": os.getpid()}
        if kind == REQ_INFO:
            return {"ok": True, "info": engine.info()}
        if kind == REQ_SUBMIT:
            code = request.get("code")
            if not isinstance(code, str) or not code.strip():
                return {"ok": False, "error": "missing 'code'"}
            tag = request.get("tag")
            return engine.submit(
                code,
                tag=tag if isinstance(tag, str) and tag else None,
                replay=bool(request.get("replay", True)),
            )
        if kind == REQ_STATUS:
            job_id = request.get("job_id")
            if not isinstance(job_id, str):
                return {"ok": False, "error": "missing 'job_id'"}
            status = read_json(self.session.job_status_path(job_id))
            if status is None:
                return {"ok": False, "error": "unknown job %r" % job_id}
            return {"ok": True, "status": status}
        if kind == REQ_INTERRUPT:
            return engine.interrupt()
        if kind == REQ_SHUTDOWN:
            return engine.shutdown()
        if kind == REQ_RESET:
            return engine.reset()
        if kind == REQ_VARS:
            return {"ok": True, "variables": engine.variables()}
        if kind == REQ_GET:
            name = request.get("name")
            if not isinstance(name, str) or not name:
                return {"ok": False, "error": "missing 'name'"}
            return engine.get_repr(name)

        return {"ok": False, "error": "unknown request kind %r" % kind}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _bump_generation(session: SessionPaths) -> int:
    """Return this worker's generation number (1 on a fresh session)."""
    meta = read_json(session.worker_meta_path) or {}
    try:
        previous = int(meta.get("generation", 0))
    except (TypeError, ValueError):
        previous = 0
    return previous + 1


def _write_worker_meta(session: SessionPaths, generation: int) -> None:
    write_json_atomic(
        session.worker_meta_path,
        {
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "generation": generation,
            "socket": session.socket_path,
        },
    )


def main(argv: Optional[List[str]] = None) -> int:
    """Run the notebook GPU worker until shutdown."""
    session = SessionPaths.from_env()
    session.ensure_dirs()

    # Refuse to displace a worker that is already serving this session. Binding
    # the socket unlinks any existing path, so without this check a second
    # Launcher would silently steal the socket from a live worker and the kernel
    # would start talking to an empty namespace. An answering socket is proof of
    # a live worker; a stale socket file left by the previous generation (the
    # normal case after a migration) does not answer.
    if ping(session.socket_path, timeout=2.0):
        print(
            "[FluidCR-notebook] another worker is already serving %s; exiting."
            % session.socket_path,
            file=sys.stderr,
            flush=True,
        )
        return 1

    engine = ExecEngine(session)
    engine.generation = _bump_generation(session)
    _write_worker_meta(session, engine.generation)

    server = ControlServer(session, engine)
    # Bind before replaying: a replay can take minutes and the client must be
    # able to see that the worker is back and busy.
    server.start()

    _log(
        session,
        "worker ready (pid=%d generation=%d socket=%s)"
        % (os.getpid(), engine.generation, session.socket_path),
    )

    try:
        import fluidcr

        if getattr(fluidcr, "INERT", False):
            print(
                "[FluidCR] WARNING -- payload is inert in the worker process; "
                "migration will not work. Ensure the Launcher spawned this "
                "worker (it sets FLUIDCR_ROLE=worker).",
                file=sys.__stderr__,
                flush=True,
            )
    except ImportError:  # pragma: no cover - payload always importable here
        pass

    engine.replay()
    return engine.run_forever()


if __name__ == "__main__":  # pragma: no cover - process entry point
    raise SystemExit(main())
