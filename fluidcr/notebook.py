"""
fluidcr.notebook -- checkpoint/restore of a Jupyter kernel run as the Worker.

Enabled with ``FLUIDCR_NOTEBOOK=1`` for an ipykernel spawned by
``fluidcr-launcher``. The kernel itself is the Worker: GPU cells run in it and
every cell shares one namespace. A CUDA context cannot be torn down inside a
process, so the only way to drop it is to end the process:

* On SIGUSR1 the kernel pickles its user namespace into the Launcher's
  checkpoint handover (CUDA tensors are stored as bytes, independent of the GPU
  model) and exits with the checkpoint exit code. The Launcher parks as usual.
* The kernel the Launcher respawns loads the namespace onto whatever GPU it now
  has and, if a cell was interrupted, runs that cell again. The enumerate/range
  patches skip the epochs and batches the cell had already done.

Models and optimizers the interrupted cell created itself, e.g. as locals of a
``main()`` it calls, are not in the namespace. They are saved the way a script
checkpoint saves them and loaded into the objects the re-run creates, matched
by position among the objects created in that cell.

Variables that cannot be pickled (generators, open files, live DataLoader
iterators, ...) are left out and reported after the restore.

Nothing here runs unless ``FLUIDCR_NOTEBOOK`` is set and an ipykernel starts,
so scripts and every other workload keep the regular Worker behaviour.
"""

import contextlib
import functools
import importlib
import os
import pickle
import re
import signal
import sys
import types
from typing import Any, Dict, List, Optional, Tuple

from fluidcr._config import (
    CHECKPOINT_PATH,
    EXIT_CODE,
    SAVE_FD_ENV,
    inherited_fd,
    open_checkpoint,
    release_checkpoint_handover,
)

ENABLED: bool = os.environ.get("FLUIDCR_NOTEBOOK", "").strip().lower() in {"1", "true", "yes"}

# Re-run the interrupted cell as soon as the respawned kernel is up. With 0 the
# restored kernel waits for the user to run that cell again.
RERUN: bool = os.environ.get("FLUIDCR_NOTEBOOK_RERUN", "1").strip().lower() in {"1", "true", "yes"}

FORMAT = "fluidcr-notebook/1"

# IPython's own entries in user_ns: output cache, input history, dunders.
_IPYTHON_NAME = re.compile(r"^(_+|_i+|_i\d+|_\d+|_[ido]h|__\w+__)$")

_shell: Any = None
_kernel: Any = None
# Source of the cell being executed, None while the kernel is idle.
_running_cell: Optional[str] = None
# id(optimizer) -> its _fluidcr_step when the running cell started.
_cell_base: Dict[int, int] = {}
# What the restored kernel needs to resume the interrupted cell.
_rerun: Optional[Dict[str, Any]] = None
# Restore summary, shown once in the output of the next cell.
_notice: Optional[str] = None
# Names the snapshot put back; never treated as IPython's own (see _collect).
_restored_names: set = set()

last_restore: Optional[Dict[str, Any]] = None


def _report(msg: str) -> None:
    """Write to the container log. The kernel's sys.stdout/stderr go to IOPub."""
    try:
        print(f"[FluidCR] {msg}", file=sys.__stderr__, flush=True)
    except Exception:
        pass


def attached() -> bool:
    return _shell is not None


# ---------------------------------------------------------------------------
# Kernel hook
# ---------------------------------------------------------------------------


def install() -> None:
    """Hook ipykernel's startup when notebook mode is enabled."""
    if not ENABLED:
        return
    from fluidcr._hook import install_hook

    install_hook("ipykernel.kernelapp", _patch_kernelapp)


def _patch_kernelapp(module: Any) -> None:
    app_cls = getattr(module, "IPKernelApp", None)
    if app_cls is None or getattr(app_cls, "_fluidcr_patched", False):
        return
    original = app_cls.initialize

    # After the whole initialize(), not after init_kernel(): init_code() runs
    # later and adds everything already in user_ns to user_ns_hidden, which
    # would hide the restored variables from the next checkpoint.
    @functools.wraps(original)
    def initialize(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        try:
            attach(self.kernel.shell, self.kernel)
        except Exception as exc:
            _report(f"WARNING -- notebook mode not enabled: {exc}")
        return result

    app_cls.initialize = initialize
    app_cls._fluidcr_patched = True


def attach(shell: Any, kernel: Any = None) -> None:
    """Take over checkpointing for this kernel and restore a snapshot if there is one."""
    global _shell, _kernel
    _shell = shell
    _kernel = kernel

    # The EG kernel launcher registers its own SIGUSR1 handler (re-send of the
    # connection info) before the kernel starts. Respawning sends the info
    # anyway, so FluidCR takes the signal back.
    import fluidcr

    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, fluidcr._sigusr1_handler)

    shell.events.register("pre_run_cell", _pre_run_cell)
    shell.events.register("post_run_cell", _post_run_cell)

    pt = _pytorch()
    if pt is not None:
        # A snapshot is a whole namespace, never matched into freshly built
        # models by index the way a script checkpoint is.
        pt._checkpoint_loaded = True

    snapshot = _read_snapshot()
    if snapshot is not None:
        _restore(snapshot)
    _report(f"Notebook mode enabled (pid {os.getpid()}).")


def _pytorch() -> Optional[types.ModuleType]:
    try:
        from fluidcr.backends import pytorch as pt
    except Exception:
        return None
    return pt


def _live_optimizers() -> List[Any]:
    pt = _pytorch()
    return pt._live_refs(pt._tracked_optimizers) if pt is not None else []


# ---------------------------------------------------------------------------
# Cell bookkeeping
# ---------------------------------------------------------------------------


def _pre_run_cell(info: Any) -> None:
    global _running_cell, _notice
    _running_cell = info.raw_cell
    _cell_base.clear()
    for opt in _live_optimizers():
        _cell_base[id(opt)] = getattr(opt, "_fluidcr_step", 0)

    pt = _pytorch()
    if pt is not None:
        pt._scope_start = (len(pt._tracked_models), len(pt._tracked_optimizers))
        if _rerun is not None and info.raw_cell == _rerun["cell"]:
            _apply_progress(pt, _rerun)
        else:
            # Epoch bookkeeping is learned per training loop. A script has one;
            # a notebook can run several, each in its own cell.
            pt._steps_per_epoch = None
            pt._epoch_site = None
            pt._saved_epoch = 0
            pt._dataloader_skip = 0
            pt._epoch_range_patch_consumed = False

    # Not into the automatic re-run: nobody sees its output in the notebook.
    if _notice and not (RERUN and _rerun is not None and info.raw_cell == _rerun["cell"]):
        print(_notice, flush=True)
        _notice = None


def _post_run_cell(result: Any) -> None:
    global _running_cell, _rerun
    _running_cell = None
    pt = _pytorch()
    if pt is not None:
        pt._checkpoint_loaded = True
        pt._pending_checkpoint = None
    if _rerun is not None and result.info is not None and result.info.raw_cell == _rerun["cell"]:
        _rerun = None
        pt = _pytorch()
        if pt is not None:
            # Whatever the re-run did not consume must not leak into later cells.
            pt._saved_epoch = 0
            pt._dataloader_skip = 0


def _cell_progress(pt: Any) -> Dict[str, Any]:
    """Steps the running cell has done, in the form the epoch/batch skip needs."""
    steps = [
        getattr(opt, "_fluidcr_step", 0) - _cell_base.get(id(opt), 0)
        for opt in _live_optimizers()
    ]
    # The optimizer that advanced most in this cell is the one its loop drives.
    done = max(steps, default=0)
    progress: Dict[str, Any] = {"cell_steps": done}
    batches = done * int(pt._gradient_accumulation_steps)
    spe = pt._steps_per_epoch
    if spe and spe > 0:
        progress.update(
            epoch=batches // spe,
            step_in_epoch=batches % spe,
            steps_per_epoch=spe,
            epoch_site=list(pt._epoch_site) if pt._epoch_site is not None else None,
        )
    else:
        progress["skip"] = batches
    return progress


def _apply_progress(pt: Any, rerun: Dict[str, Any]) -> None:
    progress = rerun["progress"]
    for opt, cell_steps in rerun["optimizers"]:
        _cell_base[id(opt)] = getattr(opt, "_fluidcr_step", 0) - cell_steps
    pt._epoch_range_patch_consumed = False
    if "steps_per_epoch" in progress:
        pt._steps_per_epoch = int(progress["steps_per_epoch"])
        pt._saved_epoch = int(progress["epoch"])
        pt._dataloader_skip = int(progress["step_in_epoch"])
        pt._epoch_site = _rebase_site(progress.get("epoch_site"), rerun["cell"])
    else:
        pt._steps_per_epoch = None
        pt._saved_epoch = 0
        pt._dataloader_skip = int(progress.get("skip", 0))
        pt._epoch_site = None
    checkpoint = rerun.get("cell_checkpoint")
    if checkpoint:
        checkpoint = dict(checkpoint)
        if checkpoint.get("epoch_site"):
            checkpoint["epoch_site"] = list(_rebase_site(checkpoint["epoch_site"], rerun["cell"]))
        # Loaded by the backend when the re-run creates its first optimizer.
        pt._pending_checkpoint = checkpoint
        pt._checkpoint_loaded = False


def _rebase_site(site: Optional[List[Any]], cell: str) -> Optional[Tuple[str, int]]:
    """Point a saved epoch-loop site at the same cell in this kernel.

    ipykernel names a cell after a hash of its source, under a directory named
    after the kernel PID, so only the directory changes across a respawn.
    """
    if not site:
        return None
    path, line = str(site[0]), int(site[1])
    try:
        name = _shell.compile.get_code_name(cell, cell, 0)
        path = os.path.realpath(os.path.join(os.path.dirname(name), os.path.basename(path)))
    except Exception:
        pass
    return (path, line)


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


class _NullSink:
    def write(self, data: Any) -> int:
        return len(data)

    def flush(self) -> None:
        pass


def _pickle_module() -> types.ModuleType:
    # cloudpickle stores functions and classes defined in cells by value; plain
    # pickle would look them up by name in a __main__ that no longer has them.
    try:
        import cloudpickle

        return cloudpickle
    except ImportError:
        return pickle


@contextlib.contextmanager
def _optimizer_state(cell_steps: Dict[int, int]):
    """Carry FluidCR's step count through Optimizer pickling.

    ``Optimizer.__getstate__`` keeps only defaults/state/param_groups, and
    ``__setstate__`` puts whatever the dict holds back into ``__dict__``.
    Patched only while the snapshot is written.
    """
    if "torch" not in sys.modules:
        yield
        return
    from torch.optim import Optimizer

    original = Optimizer.__getstate__

    def __getstate__(self: Any) -> Dict[str, Any]:
        state = dict(original(self))
        state["_fluidcr_step"] = getattr(self, "_fluidcr_step", 0)
        state["_fluidcr_cell_steps"] = cell_steps.get(id(self), 0)
        return state

    Optimizer.__getstate__ = __getstate__
    try:
        yield
    finally:
        Optimizer.__getstate__ = original


def _picklable(values: Dict[str, Any], module: types.ModuleType) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Split *values* into the ones that pickle and the reason each other one fails."""
    ok: Dict[str, Any] = {}
    failed: Dict[str, str] = {}
    for name, value in values.items():
        try:
            module.Pickler(_NullSink(), protocol=pickle.HIGHEST_PROTOCOL).dump(value)
            ok[name] = value
        except Exception as exc:
            failed[name] = f"{type(value).__name__} -- {type(exc).__name__}: {exc}"[:200]
    return ok, failed


def _labels(skipped: Dict[str, str]) -> str:
    """``g (generator), f (TextIOWrapper)`` from the reasons _picklable records."""
    return ", ".join(f"{name} ({reason.split(' -- ', 1)[0]})" if " -- " in reason else name
                     for name, reason in sorted(skipped.items()))


def _collect() -> Tuple[Dict[str, Any], Dict[str, str]]:
    hidden = getattr(_shell, "user_ns_hidden", {})
    values: Dict[str, Any] = {}
    modules: Dict[str, str] = {}
    for name, value in list(_shell.user_ns.items()):
        if (name in hidden and name not in _restored_names) or _IPYTHON_NAME.match(name):
            continue
        if isinstance(value, types.ModuleType):
            modules[name] = value.__name__
        else:
            values[name] = value
    return values, modules


def _write(payload: Dict[str, Any], module: types.ModuleType) -> None:
    fd = inherited_fd(SAVE_FD_ENV)
    if fd is not None:
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        with os.fdopen(os.dup(fd), "wb") as fh:
            _dump(payload, fh, module)
        return
    directory = os.path.dirname(CHECKPOINT_PATH)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = CHECKPOINT_PATH + ".tmp"
    with open(tmp, "wb") as fh:
        _dump(payload, fh, module)
    os.replace(tmp, CHECKPOINT_PATH)


def _dump(payload: Dict[str, Any], fh: Any, module: types.ModuleType) -> None:
    if "torch" in sys.modules:
        import torch

        torch.save(payload, fh, pickle_module=module, pickle_protocol=pickle.HIGHEST_PROTOCOL)
    else:
        module.Pickler(fh, protocol=pickle.HIGHEST_PROTOCOL).dump(payload)


def save() -> Dict[str, str]:
    """Write the namespace snapshot. Returns the variables that were left out."""
    pt = _pytorch()
    module = _pickle_module()
    values, modules = _collect()
    skipped: Dict[str, str] = {}

    running = _running_cell
    progress: Dict[str, Any] = {}
    cell_steps: Dict[int, int] = {}
    cell_checkpoint = None
    if running is not None and pt is not None:
        for opt in _live_optimizers():
            cell_steps[id(opt)] = getattr(opt, "_fluidcr_step", 0) - _cell_base.get(id(opt), 0)
        progress = _cell_progress(pt)
        if "torch" in sys.modules and pt._scoped_optimizers():
            cell_checkpoint = pt._checkpoint_payload()

    rng = None
    if pt is not None and "torch" in sys.modules:
        try:
            rng = _rng_states(pt)
        except Exception:
            rng = None

    def payload(namespace: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "format": FORMAT,
            "namespace": namespace,
            "modules": modules,
            "skipped": skipped,
            "running_cell": running,
            "progress": progress,
            "cell_checkpoint": cell_checkpoint,
            "execution_count": getattr(_shell, "execution_count", None),
            "rng_states": rng,
        }

    with _optimizer_state(cell_steps):
        try:
            _write(payload(values), module)
        except Exception:
            # One bad variable fails the whole dump: find which, drop them, retry.
            values, failed = _picklable(values, module)
            skipped.update(failed)
            _write(payload(values), module)

    try:
        from fluidcr.distributed import write_checkpoint_meta

        done = int(progress.get("cell_steps", 0))
        write_checkpoint_meta(CHECKPOINT_PATH, done, [done])
    except Exception:
        pass
    return skipped


def _rng_states(pt: Any) -> Dict[str, Any]:
    import torch

    if torch.cuda.is_initialized():
        return pt._collect_rng_states()
    # A kernel that never used the GPU must not create a CUDA context now.
    rng: Dict[str, Any] = {"torch_cpu": torch.random.get_rng_state()}
    if "random" in sys.modules:
        import random

        rng["python"] = random.getstate()
    if "numpy" in sys.modules:
        import numpy

        rng["numpy"] = numpy.random.get_state()
    return rng


def _stop_children() -> None:
    """Kill the kernel's direct children before it exits.

    The EG launcher forks a server_listener that would outlive the kernel,
    holding the comm port the respawned kernel's listener needs.
    """
    me = os.getpid()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as f:
                stat = f.read()
            ppid = int(stat[stat.rindex(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        if ppid == me:
            try:
                os.kill(int(entry), signal.SIGKILL)
            except OSError:
                pass


def checkpoint_and_exit() -> None:
    """SIGUSR1 in notebook mode: snapshot the namespace, then end the kernel."""
    import fluidcr

    where = "idle" if _running_cell is None else "while a cell was running"
    _report(f"SIGUSR1 received ({where}). Saving the notebook namespace...")
    try:
        skipped = save()
    except Exception as exc:
        # No snapshot means exiting would lose the session: keep the kernel.
        fluidcr.cancel_checkpoint_watchdog()
        _report(f"WARNING -- notebook snapshot failed, kernel keeps running: {exc}")
        return
    if skipped:
        _report(f"These variables cannot be saved: {_labels(skipped)}. They will be missing after restore.")
    _report(f"Notebook namespace saved ({_snapshot_size() / 1e6:.1f} MB). "
            "Kernel exiting for checkpoint; it comes back on resume.")
    _flush_output()
    _stop_children()
    os._exit(EXIT_CODE)


def _snapshot_size() -> int:
    fd = inherited_fd(SAVE_FD_ENV)
    try:
        return os.fstat(fd).st_size if fd is not None else os.path.getsize(CHECKPOINT_PATH)
    except OSError:
        return 0


def _flush_output() -> None:
    """Let the lines above reach the cell before the process ends.

    ipykernel forwards what is written to fd 2 from a reader thread, then sends
    it on IOPub from its IO thread; os._exit would drop both on the floor.
    """
    import time

    time.sleep(0.2)
    try:
        sys.stderr.flush()
        sys.stdout.flush()
    except Exception:
        pass
    time.sleep(0.3)


# ---------------------------------------------------------------------------
# Restore
# ---------------------------------------------------------------------------


def _map_location(storage: Any, location: str) -> Any:
    """Every CUDA tensor lands on this kernel's GPU, whichever model it is.

    Called per storage, so a snapshot without CUDA tensors never touches CUDA.
    """
    if not location.startswith("cuda"):
        return storage
    import torch

    return storage.cuda(0) if torch.cuda.is_available() else storage


@contextlib.contextmanager
def _collect_optimizers(found: List[Any]):
    if "torch" not in sys.modules:
        yield
        return
    from torch.optim import Optimizer

    original = Optimizer.__setstate__

    def __setstate__(self: Any, state: Dict[str, Any]) -> None:
        original(self, state)
        found.append(self)

    Optimizer.__setstate__ = __setstate__
    try:
        yield
    finally:
        Optimizer.__setstate__ = original


def _read_snapshot() -> Optional[Dict[str, Any]]:
    try:
        with open_checkpoint() as stream:
            if stream is None:
                return None
            snapshot = _load(stream)
    except Exception as exc:
        _report(f"WARNING -- could not read the notebook snapshot: {exc}")
        return None
    if not isinstance(snapshot, dict) or snapshot.get("format") != FORMAT:
        return None
    return snapshot


def _load(stream: Any) -> Any:
    found: List[Any] = []
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        with _collect_optimizers(found):
            try:
                snapshot = torch.load(stream, map_location=_map_location, weights_only=False)
            except Exception:
                stream.seek(0)
                snapshot = pickle.load(stream)
    else:
        snapshot = pickle.load(stream)
    if isinstance(snapshot, dict):
        snapshot["_optimizers"] = found
    return snapshot


def _restore(snapshot: Dict[str, Any]) -> None:
    global _rerun, _notice, last_restore
    release_checkpoint_handover()
    ns = _shell.user_ns
    skipped = dict(snapshot.get("skipped") or {})
    unimported: Dict[str, str] = {}

    for name, module_name in (snapshot.get("modules") or {}).items():
        try:
            ns[name] = importlib.import_module(module_name)
        except Exception as exc:
            unimported[name] = f"{module_name} -- {exc}"
    ns.update(snapshot.get("namespace") or {})
    _restored_names.update(snapshot.get("namespace") or {})
    _restored_names.update(name for name in (snapshot.get("modules") or {}) if name in ns)

    pt = _pytorch()
    optimizers = snapshot.get("_optimizers") or []
    if pt is not None:
        for opt in optimizers:
            pt.adopt_optimizer(opt)
        rng = snapshot.get("rng_states")
        if rng:
            try:
                pt._restore_rng_states(rng)
            except Exception as exc:
                _report(f"WARNING -- RNG state not restored: {exc}")

    count = snapshot.get("execution_count")
    if isinstance(count, int):
        _shell.execution_count = count

    cell = snapshot.get("running_cell")
    if cell is not None:
        _rerun = {
            "cell": cell,
            "progress": snapshot.get("progress") or {},
            "cell_checkpoint": snapshot.get("cell_checkpoint"),
            "optimizers": [(opt, getattr(opt, "_fluidcr_cell_steps", 0)) for opt in optimizers],
        }

    last_restore = {
        "restored": sorted(set(ns) & (set(snapshot.get("namespace") or {}) | set(snapshot.get("modules") or {}))),
        "skipped": skipped,
        "unimported": unimported,
        "interrupted_cell": cell,
    }
    lines = [f"Notebook restored: {len(last_restore['restored'])} variable(s)."]
    if skipped:
        lines.append(f"These variables could not be saved at checkpoint: {_labels(skipped)}. "
                     "To get them back, run the cells that create them again.")
    if unimported:
        lines.append(f"These modules could not be imported again: {_labels(unimported)}")
    if cell is not None and not RERUN:
        lines.append(f"A cell was paused by the checkpoint (first line: {_first_line(cell)}). "
                     "Run it again without editing it to continue from where it stopped.")
    _notice = "\n".join("[FluidCR] " + line for line in lines)
    _report(" ".join(lines))

    if cell is not None:
        progress = _rerun["progress"]
        _report(f"Interrupted cell resumes at {progress or 'its start'}.")
        if RERUN:
            _schedule_rerun(cell)


def _first_line(cell: str) -> str:
    line = next((l.strip() for l in cell.splitlines() if l.strip()), "")
    return repr(line if len(line) <= 60 else line[:57] + "...")


class _Tee:
    """Mirror cell output to the container log during the automatic re-run.

    The re-run has no request behind it, so the notebook front end does not
    show its output.
    """

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    def write(self, data: str) -> int:
        try:
            sys.__stderr__.write(data)
        except Exception:
            pass
        return self._stream.write(data)

    def flush(self) -> None:
        try:
            sys.__stderr__.flush()
        except Exception:
            pass
        self._stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _schedule_rerun(cell: str) -> None:
    def run() -> None:
        _report("Re-running the interrupted cell.")
        out, err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(out), _Tee(err)
        try:
            _shell.run_cell(cell, store_history=False)
        finally:
            sys.stdout, sys.stderr = out, err
        _report("Interrupted cell finished.")

    from tornado.ioloop import IOLoop

    IOLoop.current().add_callback(run)
