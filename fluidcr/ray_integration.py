"""
fluidcr.ray_integration -- Ray (Ray Train and Ray Core) support.

Under ``fluidcr-launcher python train.py`` the Worker is the Ray *driver*, but
the model and the optimizer live in Ray worker processes: a Ray Train worker
actor or a ``@ray.remote`` task, forked by a raylet. That raylet is either one
the driver started itself (``ray.init()`` with no cluster around: a local Ray
instance inside the same container) or one of a Ray cluster the driver joined
(e.g. the head pod of a KubeRay RayCluster, with GPU workers in other pods).

FluidCR therefore runs in two roles:

* **Driver** -- the first process in the Launcher's tree that imports ``ray``.
  It hands FluidCR to every worker of its job through the job's
  ``runtime_env`` (``PYTHONPATH`` to the bootstrap, the checkpoint location
  and its own identity), so Ray workers on other nodes load it too; the
  ``fluidcr`` wheel only has to be installed there. On SIGUSR1 it asks every
  registered training worker to checkpoint, waits until each one reports its
  save, shuts down the Ray instance it started (if any) and exits with the
  snapshot code. The Launcher then parks at its lock as for a plain script.
  On resume the Launcher respawns the driver, which submits the job again.

* **Ray process** -- every worker of the driver's job. A training worker
  registers when it creates its first optimizer and starts a background
  thread that waits for a request. Ray Train runs the training function in a
  thread, and Python runs signal handlers only on the main thread, so the
  request does not travel as a signal: it is a key in the Ray cluster's
  internal KV store (any node), mirrored by a marker file for workers on the
  driver's own node. With one training process the background thread holds
  the training thread at its next call and saves at once, like a SIGUSR1 to
  a plain FluidCR Worker (see ``checkpoint_now``). With several ranks every
  rank agrees at the same step boundary instead (one all-reduce). Either way
  the rank saves to ``<checkpoint dir>/ray/rank<N>/latest.pt`` and exits.

The per-rank files must be on storage every node mounts at the same path.
The Launcher's in-memory handover descriptors are never used by Ray
processes: they are not inherited through the raylet.

One training run per job is assumed: checkpoints are keyed by rank only, so
concurrent trials (Ray Tune sweeps) or several independent training tasks
would overwrite each other's files.
"""

import atexit
import functools
import json
import os
import signal
import socket
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from fluidcr import _config
from fluidcr._config import EXIT_CODE, RESUME_FD_ENV, SAVE_FD_ENV, log, warn

# "<hostname>:<pid>" of the driver; set when it imports ray and handed to every
# Ray process of its job. PIDs alone are not unique across pods.
DRIVER_ENV = "FLUIDCR_RAY_DRIVER"

# FluidCR settings the driver hands down to the workers of its job.
_PROPAGATED_ENV = (
    "FLUIDCR_CHECKPOINT_PATH",
    "FLUIDCR_CHECKPOINT_DIR",
    "FLUIDCR_LOG_LEVEL",
    "FLUIDCR_EXIT_CODE",
    "FLUIDCR_RAY_POLL_INTERVAL",
)

# Node-local directory: training workers register here, the driver drops
# request markers here, and the driver announces itself to fluidcr-ctrl.
_REGISTRY_DIR: str = os.environ.get("FLUIDCR_RAY_REGISTRY_DIR", "/tmp/fluidcr-ray")
_REQUEST_SUFFIX = ".checkpoint"
_DRIVER_PREFIX = "driver-"

# Namespace of FluidCR's keys in the Ray cluster's internal KV store.
_KV_NAMESPACE = "fluidcr"

# How long the driver waits for its workers to save.
_WORKER_EXIT_TIMEOUT: float = float(
    os.environ.get(
        "FLUIDCR_RAY_CHECKPOINT_TIMEOUT",
        os.environ.get("FLUIDCR_CHECKPOINT_WATCHDOG_TIMEOUT", "120"),
    )
)

# How often a worker looks for a request in the KV store (background thread).
_REQUEST_POLL_INTERVAL: float = float(os.environ.get("FLUIDCR_RAY_POLL_INTERVAL", "0.5"))

# How often a worker looks for the driver's marker file on its own node.
_LOCAL_POLL_INTERVAL: float = float(os.environ.get("FLUIDCR_RAY_LOCAL_POLL_INTERVAL", "0.05"))

# One training process: pause the training thread and save at once (1), or
# wait for the next optimizer.step() (0).
_IMMEDIATE_CHECKPOINT: bool = os.environ.get(
    "FLUIDCR_RAY_IMMEDIATE_CHECKPOINT", "1"
).strip().lower() not in ("0", "false", "no")

# How long an immediate save waits for the training thread to stop.
_PAUSE_GRACE: float = float(os.environ.get("FLUIDCR_RAY_PAUSE_GRACE", "0.2"))

# The standard library (site-packages below it excluded), where the training
# thread is never held.
_STDLIB_DIR = os.path.dirname(os.__file__).replace("\\", "/") + "/"

# How long an RLlib driver may take to finish the training iteration in flight.
_RLLIB_ITERATION_TIMEOUT: float = float(os.environ.get("FLUIDCR_RLLIB_ITERATION_TIMEOUT", "600"))

# Grace period between SIGTERM and SIGKILL when tearing down the Ray instance.
_TEARDOWN_GRACE: float = float(os.environ.get("FLUIDCR_RAY_TEARDOWN_GRACE", "5"))

_POLL_INTERVAL = 0.2

_HOST = socket.gethostname()

_round_lock = threading.Lock()
_round_started = False
_round_done = threading.Event()
_registered = False


# ---------------------------------------------------------------------------
# Roles
# ---------------------------------------------------------------------------


def _self_id() -> str:
    return f"{_HOST}:{os.getpid()}"


def _driver_id() -> Optional[str]:
    return os.environ.get(DRIVER_ENV) or None


def is_ray_process() -> bool:
    """True in a Ray process of the driver's job (any node)."""
    driver = _driver_id()
    return driver is not None and driver != _self_id()


def is_driver() -> bool:
    """True in the Ray driver the Launcher supervises."""
    return _driver_id() == _self_id() and "ray" in sys.modules


def _driver_marker(pid: int) -> str:
    return os.path.join(_REGISTRY_DIR, f"{_DRIVER_PREFIX}{pid}")


def is_ray_driver_pid(pid: int) -> bool:
    """True when *pid* (on this node) claimed the Ray driver role.

    Lets fluidcr-ctrl checkpoint a driver that holds no GPU itself because
    its training workers run in other pods.
    """
    return os.path.exists(_driver_marker(pid))


def _announce_driver() -> None:
    try:
        os.makedirs(_REGISTRY_DIR, exist_ok=True)
        with open(_driver_marker(os.getpid()), "w") as fh:
            fh.write(_self_id())
    except OSError as exc:
        warn(f"could not announce the Ray driver in {_REGISTRY_DIR}: {exc}")


def _keep_sigusr1_handler() -> None:
    """Stop Ray from taking SIGUSR1 away from FluidCR in the driver.

    Ray Tune, which runs underneath Ray Train V1's ``Trainer.fit()``, installs
    its own SIGUSR1 handler on every run to end the experiment early. In the
    driver that handler would replace FluidCR's, and a checkpoint request would
    stop the training instead of parking it. Any other signal is passed through.
    """
    original = signal.signal
    if getattr(original, "_fluidcr_guard", False):
        return

    def _guarded_signal(signalnum: Any, handler: Any) -> Any:
        if signalnum == signal.SIGUSR1 and is_driver():
            import fluidcr

            if handler is not fluidcr._sigusr1_handler:
                log("Keeping FluidCR's SIGUSR1 handler in the Ray driver.", level="DEBUG")
                return signal.getsignal(signal.SIGUSR1)
        return original(signalnum, handler)

    _guarded_signal._fluidcr_guard = True  # type: ignore[attr-defined]
    signal.signal = _guarded_signal  # type: ignore[assignment]


def _bootstrap_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "_bootstrap")


def runtime_env_with_fluidcr(runtime_env: Any) -> Any:
    """Return *runtime_env* extended with what a Ray worker needs to load FluidCR.

    Keys the caller already set win, except that the bootstrap directory is
    always put first on ``PYTHONPATH``: Python imports ``sitecustomize`` from
    the first directory that has one.
    """
    env = dict(runtime_env or {})
    env_vars = dict(env.get("env_vars") or {})
    for name in _PROPAGATED_ENV:
        if name in os.environ and name not in env_vars:
            env_vars[name] = os.environ[name]
    env_vars[DRIVER_ENV] = _self_id()

    bootstrap = _bootstrap_dir()
    path = env_vars.get("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    entries = [p for p in path.split(os.pathsep) if p and p != bootstrap]
    env_vars["PYTHONPATH"] = os.pathsep.join([bootstrap] + entries)

    env["env_vars"] = env_vars
    if runtime_env is None or type(runtime_env) is dict:
        return env
    try:
        return type(runtime_env)(**env)
    except Exception:
        return env


def _hand_fluidcr_to_workers(ray_module: Any) -> None:
    """Make ``ray.init`` carry FluidCR to every worker of the job."""
    original = getattr(ray_module, "init", None)
    if original is None or getattr(original, "_fluidcr_wrapped", False):
        return

    @functools.wraps(original)
    def init(*args: Any, **kwargs: Any) -> Any:
        if not is_driver():
            return original(*args, **kwargs)
        kwargs["runtime_env"] = runtime_env_with_fluidcr(kwargs.get("runtime_env"))
        context = original(*args, **kwargs)
        _publish_main_source()
        return context

    init._fluidcr_wrapped = True  # type: ignore[attr-defined]
    ray_module.init = init


# Largest script the driver publishes for its workers' source lookups.
_MAX_SOURCE_BYTES = 4 * 1024 * 1024


def _publish_main_source() -> None:
    """Put the driver script's source where the job's workers can read it.

    Ray ships functions defined in ``__main__`` by value, so a worker in
    another pod runs the training loop without the file it came from. FluidCR
    finds the epoch loop by parsing that file; without it a resumed rank skips
    the saved batches but restarts its epoch counter at 0.
    """
    main = sys.modules.get("__main__")
    path = getattr(main, "__file__", None)
    if not path:
        return
    try:
        if os.path.getsize(path) > _MAX_SOURCE_BYTES:
            return
        with open(path, encoding="utf-8", errors="replace") as fh:
            source = fh.read()
    except OSError:
        return
    kvj = _kv()
    if kvj is not None:
        _kv_put(kvj, f"source/{path}", source)


def _load_published_sources(kvj: Tuple[Any, str]) -> None:
    """Register the driver's script in linecache for files missing on this node."""
    import linecache

    for path, raw in _kv_ids(kvj, "source").items():
        if not raw or os.path.exists(path):
            continue
        lines = raw.decode("utf-8", errors="replace").splitlines(True)
        # mtime None: linecache.checkcache() keeps the entry (no file to stat).
        linecache.cache[path] = (len(raw), None, lines, path)


def _on_ray_imported(module: Any) -> None:
    """Claim the driver role for the first process in the tree importing ray.

    Runs before ``ray.init()`` can start any Ray process, so a local Ray
    instance inherits the marker; workers on other nodes get it through the
    job's runtime_env.
    """
    if _driver_id() is None:
        os.environ[DRIVER_ENV] = _self_id()
        log("Ray imported: this process is the Ray driver.", level="DEBUG")
    if not is_driver():
        return
    _announce_driver()
    if hasattr(signal, "SIGUSR1"):
        _keep_sigusr1_handler()
    _hand_fluidcr_to_workers(module)


# ---------------------------------------------------------------------------
# Cluster-wide channel: the Ray internal KV store
# ---------------------------------------------------------------------------


def _kv() -> Optional[Tuple[Any, str]]:
    """``(internal_kv module, job id)`` when this process is connected to Ray."""
    ray = sys.modules.get("ray")
    if ray is None:
        return None
    try:
        if not ray.is_initialized():
            return None
        from ray.experimental import internal_kv

        if not internal_kv._internal_kv_initialized():
            return None
        return internal_kv, ray.get_runtime_context().get_job_id()
    except Exception:
        return None


def _kv_put(kvj: Tuple[Any, str], key: str, value: str) -> bool:
    kv, job = kvj
    try:
        kv._internal_kv_put(f"{job}/{key}", value, overwrite=True, namespace=_KV_NAMESPACE)
        return True
    except Exception as exc:
        warn(f"Ray KV put {key} failed: {exc}")
        return False


def _kv_ids(kvj: Tuple[Any, str], kind: str) -> Dict[str, bytes]:
    """``{worker id: value}`` for every ``<job>/<kind>/<worker id>`` key."""
    kv, job = kvj
    prefix = f"{job}/{kind}/"
    out: Dict[str, bytes] = {}
    try:
        keys = kv._internal_kv_list(prefix, namespace=_KV_NAMESPACE)
    except Exception:
        return out
    for key in keys:
        name = key.decode() if isinstance(key, bytes) else str(key)
        try:
            value = kv._internal_kv_get(name, namespace=_KV_NAMESPACE)
        except Exception:
            value = None
        out[name[len(prefix):]] = value or b""
    return out


def _kv_cleanup(kvj: Tuple[Any, str]) -> None:
    kv, job = kvj
    try:
        kv._internal_kv_del(f"{job}/", del_by_prefix=True, namespace=_KV_NAMESPACE)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Ray process side
# ---------------------------------------------------------------------------


def world_rank() -> int:
    """Rank of this training worker within its Ray Train group (0 otherwise)."""
    dist = sys.modules.get("torch.distributed")
    if dist is not None:
        try:
            if dist.is_available() and dist.is_initialized():
                return int(dist.get_rank())
        except Exception:
            pass
    rank = os.environ.get("RANK")
    if rank is not None:
        try:
            return int(rank)
        except ValueError:
            pass
    if "ray.train" in sys.modules:
        try:
            import ray.train

            return int(ray.train.get_context().get_world_rank())
        except Exception:
            pass
    return 0


def rank_checkpoint_path() -> str:
    """Per-rank checkpoint file of a Ray process: ``<dir>/ray/rank<N>/latest.pt``."""
    base = _config.CHECKPOINT_PATH
    return os.path.join(
        os.path.dirname(base), "ray", f"rank{world_rank()}", os.path.basename(base)
    )


def _registry_entry(pid: int) -> str:
    return os.path.join(_REGISTRY_DIR, str(pid))


def _request_marker(pid: int) -> str:
    return _registry_entry(pid) + _REQUEST_SUFFIX


def _request_names_me(raw: Optional[bytes]) -> bool:
    """True when the driver's request lists this worker.

    The request names the workers registered when it was made. A worker Ray
    starts afterwards -- a task retry or a restarted Ray Train group replacing
    one that just exited for its checkpoint -- is not asked, so it cannot
    overwrite the checkpoint its predecessor saved.
    """
    if raw is None:
        return False
    try:
        workers = json.loads(raw).get("workers", [])
    except (ValueError, AttributeError):
        return False
    return _self_id() in workers


def _watch_for_request(kvj: Optional[Tuple[Any, str]]) -> None:
    """Background thread: wait for the driver's request, then serve it.

    The driver marks workers on its own node with a file and names every
    registered worker in the KV store. Looking here keeps the training loop
    free of per-step checks.
    """
    marker = _request_marker(os.getpid())
    next_kv = 0.0
    while True:
        try:
            asked = os.path.exists(marker)
            if not asked and kvj is not None and time.monotonic() >= next_kv:
                next_kv = time.monotonic() + _REQUEST_POLL_INTERVAL
                kv, job = kvj
                asked = _request_names_me(
                    kv._internal_kv_get(f"{job}/request", namespace=_KV_NAMESPACE)
                )
        except Exception:
            asked = False
        if asked:
            _serve_request()
            return
        time.sleep(_LOCAL_POLL_INTERVAL)


def _serve_request() -> None:
    """Checkpoint now when this is the only training process, else at the step boundary."""
    import fluidcr

    if _IMMEDIATE_CHECKPOINT and _single_training_process() and _can_pause_threads():
        checkpoint_now()  # does not return
    log("Ray: checkpoint at the next optimizer-step boundary.", level="DEBUG")
    fluidcr.request_checkpoint()


def _single_training_process() -> bool:
    """True unless this worker is one rank of a process group with peers.

    Stopping one rank at once would leave the others inside a collective, so
    several ranks keep agreeing on a step boundary first.
    """
    dist = sys.modules.get("torch.distributed")
    if dist is None:
        return True
    try:
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size() <= 1
    except Exception:
        return False
    return True


def _can_pause_threads() -> bool:
    """``threading.setprofile_all_threads`` exists from Python 3.12."""
    return hasattr(threading, "setprofile_all_threads")


def _holds_no_stdlib_lock(frame: Any) -> bool:
    """False for frames in the Python standard library.

    The training thread is never held there: it might own a lock (logging,
    threading, import) that the save needs.
    """
    if frame is None:
        return False
    filename = frame.f_code.co_filename.replace("\\", "/")
    if filename.startswith("<"):
        return False
    if filename.startswith(_STDLIB_DIR):
        return "/site-packages/" in filename or "/dist-packages/" in filename
    return True


def checkpoint_now() -> None:
    """Hold the training thread at its next call, save, and exit for the snapshot.

    What a SIGUSR1 does to a plain FluidCR Worker, for a Ray worker whose
    training runs on a thread no signal handler reaches. A profile hook on
    every thread holds the training thread when it next calls a function --
    not while it is inside ``optimizer.step()``, so the step in flight
    completes first. The save then runs here, and ``os._exit`` releases the
    GPU. Never returns.
    """
    import fluidcr
    from fluidcr.backends import pytorch as pt

    target = pt._training_thread
    paused = threading.Event()
    forever = threading.Event()

    def _hold(frame: Any, event: str, _arg: Any) -> None:
        if (
            threading.get_ident() == target
            and pt._step_depth == 0
            and event in ("call", "c_call")
            and _holds_no_stdlib_lock(frame)
        ):
            paused.set()
            forever.wait()

    log("Ray: checkpoint request -- pausing the training thread and saving now.")
    try:
        threading.setprofile_all_threads(_hold)
        sys.setprofile(None)  # not this thread: the save would only slow down
        # A step in flight finishes first; after it the training thread cannot
        # start another without being held, so saving is safe even before it is.
        deadline = time.monotonic() + _PAUSE_GRACE
        while not paused.is_set():
            if pt._step_depth == 0 and time.monotonic() >= deadline:
                log("Ray: training thread busy outside optimizer.step(); saving anyway.", level="DEBUG")
                break
            time.sleep(0.001)
    except Exception as exc:  # pragma: no cover - the save must still happen
        warn(f"could not pause the training thread: {exc}")
    fluidcr._start_watchdog_thread()
    fluidcr.perform_checkpoint_and_exit()


def register_training_worker() -> None:
    """Announce this Ray process as one that holds training state.

    Called on the first optimizer creation; a no-op outside Ray processes.
    """
    global _registered
    if _registered or not is_ray_process():
        return
    _registered = True
    pid = os.getpid()
    rank = world_rank()
    try:
        os.makedirs(_REGISTRY_DIR, exist_ok=True)
        try:
            os.remove(_request_marker(pid))
        except OSError:
            pass
        with open(_registry_entry(pid), "w") as fh:
            fh.write(str(_driver_id()))
    except OSError as exc:
        warn(f"could not register Ray training worker {pid} locally: {exc}")

    kvj = _kv()
    if kvj is not None:
        _load_published_sources(kvj)
    if kvj is not None and not _kv_put(kvj, f"worker/{_self_id()}", str(rank)):
        kvj = None
    threading.Thread(
        target=_watch_for_request, args=(kvj,), name="fluidcr-ray-request", daemon=True
    ).start()
    log(f"Ray training worker registered ({_self_id()}, rank {rank}).")


def poll_checkpoint_request() -> bool:
    """True once the driver asked this Ray process to checkpoint.

    Called at every optimizer step of a registered worker: one ``stat`` on a
    node-local path. Workers on other nodes learn of the request from the KV
    watcher thread, which sets the same flag the SIGUSR1 handler does.
    """
    if not _registered:
        return False
    return os.path.exists(_request_marker(os.getpid()))


def report_checkpoint_saved(step: int) -> None:
    """Tell the driver this worker's checkpoint is complete (any node)."""
    if not _registered:
        return
    kvj = _kv()
    if kvj is None:
        return
    _kv_put(
        kvj,
        f"saved/{_self_id()}",
        json.dumps({"rank": world_rank(), "step": int(step), "path": _config.checkpoint_path()}),
    )


def install() -> None:
    """Set FluidCR up for the role of the current process.

    Called once from ``fluidcr/__init__.py``.
    """
    if is_ray_process():
        # The handover descriptors belong to the driver and are not inherited
        # through the raylet; the numbers may name unrelated files here.
        os.environ.pop(SAVE_FD_ENV, None)
        os.environ.pop(RESUME_FD_ENV, None)
        _config.set_checkpoint_path_resolver(rank_checkpoint_path)
        from fluidcr import rllib_integration

        rllib_integration.install_learner_patch()  # RLlib learners run here
        return

    from fluidcr import rllib_integration
    from fluidcr._hook import install_hook

    install_hook("ray", _on_ray_imported)
    rllib_integration.install()


# ---------------------------------------------------------------------------
# Driver side
# ---------------------------------------------------------------------------


def _pid_alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as fh:
            stat = fh.read()
    except OSError:
        return False
    # A zombie has exited; only its parent has not reaped it yet.
    return stat[stat.rindex(")") + 2:].split()[0] != "Z"


def training_workers() -> List[int]:
    """Registered training workers on this node that run below this driver."""
    from fluidcr import _gpu

    try:
        names = os.listdir(_REGISTRY_DIR)
    except OSError:
        return []
    below = set(_gpu.descendants(os.getpid()))
    workers = []
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid in below and _pid_alive(pid):
            workers.append(pid)
        elif not _pid_alive(pid):
            _forget(pid)
    return sorted(workers)


def _forget(pid: int) -> None:
    for path in (_registry_entry(pid), _request_marker(pid)):
        try:
            os.remove(path)
        except OSError:
            pass


def _kv_pending(
    kvj: Tuple[Any, str], asked: Optional[Set[str]] = None
) -> Tuple[Set[str], Dict[str, bytes]]:
    """Workers (any node) that have not reported a save, and the saves.

    *asked* limits the wait to the workers a request named; by default every
    registered worker counts.
    """
    registered = set(_kv_ids(kvj, "worker")) if asked is None else set(asked)
    saved = _kv_ids(kvj, "saved")
    pending = set()
    for wid in registered - set(saved):
        host, _, pid = wid.rpartition(":")
        # One of ours that is already gone will never report; the local wait
        # below covers it.
        if host == _HOST and pid.isdigit() and not _pid_alive(int(pid)):
            continue
        pending.add(wid)
    return pending, saved


def _teardown_ray_instance() -> None:
    """Terminate every process below the driver: a Ray instance it started.

    Nothing is below a driver that joined an existing cluster; that cluster
    ends the job (and its remaining actors) when the driver exits.
    """
    from fluidcr import _gpu

    pids = _gpu.descendants(os.getpid())
    if not pids:
        return
    log("Shutting down the local Ray instance.")
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in pids:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        deadline = time.time() + (_TEARDOWN_GRACE if sig == signal.SIGTERM else 2)
        while time.time() < deadline:
            pids = [p for p in pids if _pid_alive(p)]
            if not pids:
                return
            time.sleep(_POLL_INTERVAL)
    if pids:
        warn(f"Ray processes still alive after teardown: {pids}")


def _driver_round() -> None:
    """Checkpoint every training worker, tear Ray down, exit for the snapshot."""
    try:
        local = training_workers()
        for pid in local:
            try:
                with open(_request_marker(pid), "w") as fh:
                    fh.write(_self_id())
            except OSError as exc:
                warn(f"could not request a checkpoint from Ray worker {pid}: {exc}")

        kvj = _kv()
        remote: Set[str] = set()
        if kvj is not None:
            remote = set(_kv_ids(kvj, "worker"))
            _kv_put(kvj, "request", json.dumps({"driver": _self_id(), "workers": sorted(remote)}))
        if not local and not remote:
            log("No Ray training worker holds an optimizer yet -- nothing to save.")
        else:
            log(f"Asking Ray training workers to checkpoint: "
                f"{sorted(remote) or [f'{_HOST}:{p}' for p in local]}")

        deadline = time.time() + _WORKER_EXIT_TIMEOUT
        saved: Dict[str, bytes] = {}
        while True:
            local_pending = [p for p in local if _pid_alive(p)]
            remote_pending: Set[str] = set()
            if kvj is not None:
                remote_pending, saved = _kv_pending(kvj, remote)
                # A local worker that reported its save is only exiting now.
                remote_pending = {
                    w for w in remote_pending if not w.startswith(f"{_HOST}:")
                }
            if not local_pending and not remote_pending:
                break
            if time.time() >= deadline:
                warn(
                    f"Ray workers {sorted(remote_pending) or local_pending} did not "
                    f"checkpoint within {_WORKER_EXIT_TIMEOUT:.0f}s; they resume from "
                    "their last checkpoint."
                )
                break
            time.sleep(_POLL_INTERVAL)

        for wid, raw in sorted(saved.items()):
            try:
                info = json.loads(raw)
                log(f"Ray rank {info['rank']} saved at step {info['step']} ({wid}).")
            except (ValueError, KeyError, TypeError):
                pass
        if local or saved:
            log("Ray training workers saved.")

        for pid in local:
            _forget(pid)
        if kvj is not None:
            _kv_cleanup(kvj)
        _teardown_ray_instance()
    except Exception as exc:  # pragma: no cover - never leave the driver hanging
        warn(f"Ray checkpoint round failed: {exc}")
    finally:
        _round_done.set()
        log("Exiting for migration.")
        os._exit(EXIT_CODE)


def exit_for_snapshot() -> None:
    """Shut down the Ray instance this driver started and exit for the snapshot."""
    try:
        kvj = _kv()
        if kvj is not None:
            _kv_cleanup(kvj)
        _teardown_ray_instance()
    except Exception as exc:  # pragma: no cover - never leave the driver hanging
        warn(f"Ray teardown failed: {exc}")
    finally:
        _round_done.set()
        log("Exiting for migration.")
        os._exit(EXIT_CODE)


def _exit_after_round() -> None:
    """atexit hook: keep the driver alive until the round has finished.

    A worker exiting for its checkpoint makes Ray report a failure to the
    driver's main thread, which typically ends the script with an exception.
    Without this hook the driver would exit with that error code and the
    Launcher would abort instead of parking.
    """
    from fluidcr import rllib_integration

    if rllib_integration.save_pending_on_exit():
        return  # saved and exited
    _round_done.wait(_WORKER_EXIT_TIMEOUT + _TEARDOWN_GRACE + 10)
    os._exit(EXIT_CODE)


def driver_checkpoint_and_exit() -> None:
    """Start the driver's checkpoint round (called from the SIGUSR1 handler).

    Returns at once: the round runs in a thread so the main thread keeps
    servicing Ray while the workers save.
    """
    global _round_started
    with _round_lock:
        if _round_started:
            return
        _round_started = True
    atexit.register(_exit_after_round)

    from fluidcr import rllib_integration

    if rllib_integration.has_algorithm():
        # RLlib keeps state beyond torch modules (step counters, connector
        # filters, metrics): save it with RLlib's own checkpoint between two
        # training iterations.
        log("SIGUSR1 received. Ray driver: checkpointing the RLlib algorithm "
            "before its next training iteration.")
        rllib_integration.request_checkpoint()
        threading.Thread(
            target=rllib_integration.wait_for_iteration_end,
            args=(_RLLIB_ITERATION_TIMEOUT,),
            name="fluidcr-rllib-watchdog",
            daemon=True,
        ).start()
        return

    log("SIGUSR1 received. Ray driver: checkpointing the Ray training workers.")
    threading.Thread(target=_driver_round, name="fluidcr-ray-round", daemon=True).start()
