"""
fluidcr.rllib_integration -- RLlib support (new API stack).

An RLlib run keeps state FluidCR's generic tracking cannot see: environment
step counters that drive schedules, connector state such as observation
filters, metrics, and the iteration counter itself. Its training loop is a
plain ``for i in range(n): algo.train()`` with no DataLoader to resume from.
So for an RLlib ``Algorithm`` built in the Ray driver, FluidCR checkpoints
through RLlib's own ``save_to_path`` / ``restore_from_path``:

* A checkpoint request (SIGUSR1 to the driver) is served between two
  training iterations: when the script calls ``algo.train()`` again after the
  iteration in flight (or, if it does not, when it exits). Sampling and
  learner updates are then complete. The algorithm is saved to
  ``<checkpoint dir>/rllib`` and the driver exits for the snapshot, taking
  the Ray instance it started (env runners, learners) with it.

* When the driver comes back, every ``Algorithm`` it builds is restored from
  that directory right after construction, and the ``range()`` loop around
  ``algo.train()`` resumes at the saved iteration.

The training script needs no change. One algorithm per driver is assumed.
Algorithms run by Ray Tune (as trial actors, not in the driver) are not
covered.
"""

import functools
import json
import os
import shutil
import sys
import threading
import time
import weakref
from typing import Any, Optional

from fluidcr import _config
from fluidcr._config import log, warn

_ALGORITHM_MODULE = "ray.rllib.algorithms.algorithm"
_TORCH_LEARNER_MODULE = "ray.rllib.core.learner.torch.torch_learner"
_META_NAME = "fluidcr-rllib.json"

_algorithms: "weakref.WeakSet[Any]" = weakref.WeakSet()
_requested = threading.Event()
_loop_site: Optional[tuple] = None
_patched = False


def checkpoint_dir() -> str:
    """Where the driver's algorithm is saved: ``<checkpoint dir>/rllib``."""
    return os.path.join(os.path.dirname(_config.CHECKPOINT_PATH), "rllib")


def has_algorithm() -> bool:
    """True while an RLlib Algorithm built in this process is alive."""
    return len(_algorithms) > 0


def request_checkpoint() -> None:
    """Ask for a checkpoint at the end of the training iteration in flight."""
    _requested.set()


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


def _note_loop_site(frame: Any) -> None:
    """Remember the user's ``range()`` loop around the first ``algo.train()``."""
    global _loop_site
    if _loop_site is not None:
        return
    from fluidcr._ast_scan import enclosing_range_site
    from fluidcr.backends.pytorch import _is_user_frame_file

    for _ in range(32):
        if frame is None:
            return
        filename = frame.f_code.co_filename
        if _is_user_frame_file(filename):
            site = enclosing_range_site(filename, frame.f_lineno)
            if site is not None:
                _loop_site = (site[0], site[1], filename)
            return
        frame = frame.f_back


def _save(algo: Any) -> None:
    """Save *algo* next to the Launcher's lock, replacing the previous save."""
    final = checkpoint_dir()
    tmp, old = final + ".tmp", final + ".old"
    for path in (tmp, old):
        shutil.rmtree(path, ignore_errors=True)
    algo.save_to_path(tmp)
    with open(os.path.join(tmp, _META_NAME), "w") as fh:
        json.dump({"iteration": int(algo.iteration), "loop_site": _loop_site}, fh)
    if os.path.isdir(final):
        os.rename(final, old)
    os.rename(tmp, final)
    shutil.rmtree(old, ignore_errors=True)

    # The sidecar fluidcr-ctrl status reads (own_global_step = iterations).
    try:
        from fluidcr.distributed import write_checkpoint_meta

        write_checkpoint_meta(_config.CHECKPOINT_PATH, int(algo.iteration), [int(algo.iteration)])
    except Exception as exc:  # pragma: no cover - never fail a save over metadata
        warn(f"could not write checkpoint metadata: {exc}")


def _checkpoint_and_exit(algo: Any) -> None:
    from fluidcr import ray_integration

    log(f"RLlib: saving the algorithm at iteration {algo.iteration} to {checkpoint_dir()}.")
    try:
        _save(algo)
        log("RLlib: algorithm saved.")
    except Exception as exc:
        warn(f"RLlib checkpoint failed: {exc}")
    ray_integration.exit_for_snapshot()


# ---------------------------------------------------------------------------
# Restore
# ---------------------------------------------------------------------------


def _restore(algo: Any) -> None:
    """Load the saved algorithm into *algo* and resume the loop around train()."""
    path = checkpoint_dir()
    meta_path = os.path.join(path, _META_NAME)
    if not os.path.isfile(meta_path):
        return
    try:
        with open(meta_path) as fh:
            meta = json.load(fh)
        algo.restore_from_path(path)
    except Exception as exc:
        warn(f"RLlib restore from {path} failed, starting fresh: {exc}")
        return
    iteration = int(algo.iteration)
    log(f"RLlib: algorithm restored from {path} at iteration {iteration}.")

    site = meta.get("loop_site")
    if iteration <= 0 or not site:
        return
    from fluidcr.backends import pytorch as pt

    site = (str(site[0]), int(site[1])) + tuple(str(x) for x in site[2:])
    if not pt._site_is_range_loop(site):
        return
    global _loop_site
    _loop_site = site
    pt._saved_epoch = iteration
    pt._epoch_site = site
    pt._epoch_range_patch_consumed = False


def _plain(value: Any) -> Any:
    """A saved hyperparameter as a Python number (numpy scalars included)."""
    if isinstance(value, (tuple, list)):
        return type(value)(_plain(v) for v in value)
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def _is_tensorish(value: Any) -> bool:
    import torch

    if isinstance(value, torch.Tensor):
        return True
    return isinstance(value, (tuple, list)) and any(isinstance(v, torch.Tensor) for v in value)


def _patch_torch_learner(module: Any) -> None:
    """Keep optimizer hyperparameters plain numbers across an RLlib restore.

    ``TorchLearner._set_optimizer_state`` passes the whole optimizer state
    dict, ``param_groups`` included, through ``convert_to_torch_tensor``, so
    ``betas``, ``eps``... come back as device tensors. On a GPU learner torch's
    Adam then refuses its next step ("beta1 as a Tensor is not supported for
    capturable=False and foreach=True"). The saved state still holds the exact
    numbers; put them back after RLlib has loaded the rest.
    """
    learner_cls = getattr(module, "TorchLearner", None)
    original = getattr(learner_cls, "_set_optimizer_state", None)
    if original is None or getattr(original, "_fluidcr_wrapped", False):
        return

    @functools.wraps(original)
    def _set_optimizer_state(self: Any, state: Any) -> None:
        original(self, state)
        optimizers = getattr(self, "_named_optimizers", None) or {}
        for name, entry in (state or {}).items():
            optimizer = optimizers.get(name)
            saved = ((entry or {}).get("state") or {}).get("param_groups")
            if optimizer is None or not saved:
                continue
            for live, kept in zip(optimizer.param_groups, saved):
                for key, value in kept.items():
                    if key != "params" and _is_tensorish(live.get(key)) and not _is_tensorish(value):
                        live[key] = _plain(value)

    _set_optimizer_state._fluidcr_wrapped = True  # type: ignore[attr-defined]
    learner_cls._set_optimizer_state = _set_optimizer_state


# ---------------------------------------------------------------------------
# Patches
# ---------------------------------------------------------------------------


def _patch(module: Any) -> None:
    global _patched
    if _patched:
        return
    _patched = True
    algorithm_cls = module.Algorithm
    original_init = algorithm_cls.__init__
    original_train = algorithm_cls.train

    @functools.wraps(original_init)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        _algorithms.add(self)
        _restore(self)

    @functools.wraps(original_train)
    def train(self: Any, *args: Any, **kwargs: Any) -> Any:
        # Served when the next iteration is about to start, so the script's own
        # code after the previous train() (logging, its own saves) has run.
        if _requested.is_set() and self in _algorithms:
            _checkpoint_and_exit(self)
        _note_loop_site(sys._getframe(1))
        return original_train(self, *args, **kwargs)

    algorithm_cls.__init__ = __init__
    algorithm_cls.train = train
    log("RLlib Algorithm patched for checkpoint/restore.", level="DEBUG")


def install() -> None:
    """Patch RLlib's Algorithm once it is imported (driver only)."""
    from fluidcr._hook import install_hook

    install_hook(_ALGORITHM_MODULE, _patch)
    install_learner_patch()


def install_learner_patch() -> None:
    """Patch RLlib's TorchLearner once imported (every process: learners are actors)."""
    from fluidcr._hook import install_hook

    install_hook(_TORCH_LEARNER_MODULE, _patch_torch_learner)


def save_pending_on_exit() -> bool:
    """atexit: serve a pending request when the script ends before the next
    iteration boundary (its loop finished, or it raised). Exits if it saves."""
    if not _requested.is_set():
        return False
    for algo in list(_algorithms):
        _checkpoint_and_exit(algo)
    return False


def wait_for_iteration_end(timeout: float) -> None:
    """Driver watchdog: exit anyway if no iteration boundary comes within *timeout*."""
    from fluidcr import ray_integration

    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(0.5)
    warn(
        f"RLlib: no training iteration ended within {timeout:.0f}s of the "
        "checkpoint request; exiting without a new checkpoint."
    )
    ray_integration.exit_for_snapshot()
