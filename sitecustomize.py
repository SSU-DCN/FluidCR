"""
sitecustomize.py — HeGM Payload
================================
Heterogeneous GPU Migration Framework

Automatically loaded by the Python interpreter when placed on ``PYTHONPATH``
(or in a site-packages directory).  Provides:

    1. **Import Hook** — intercepts ``import torch`` via a PEP-451
       ``MetaPathFinder`` so that monkey-patches are applied the instant
       PyTorch is available.
    2. **Model / Optimizer Tracking** — wraps ``torch.nn.Module.__init__``
       and ``torch.optim.Optimizer.__init__`` to register every instance in
       global tracking lists (``__tracked_models`` / ``__tracked_optimizers``).
    3. **Auto-Resume** — on the first ``Optimizer`` creation, checks for a
       checkpoint file and calls ``load_state_dict`` on all tracked root
       models and optimizers.
    4. **SIGUSR1 Handler** — serializes all tracked state to disk and
       performs a clean exit (code 99) so the Launcher can respawn the
       worker on new hardware.
    5. **DataParallel / DDP** — transparently unwraps wrapper modules when
       saving and loading state dicts.

Configuration (environment variables)
--------------------------------------
    HEGM_CHECKPOINT_PATH  — checkpoint file location
                            (default: ``/checkpoint/latest.pt``)
    HEGM_EXIT_CODE        — exit code on SIGUSR1 (default: ``99``)

Architecture Reference
----------------------
See ``docs/HeGM_Architecture.md`` for the Launcher-Worker design.
"""

import functools
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import signal
import sys
import threading
import weakref
from typing import Any, Dict, List, Optional, Set

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
CHECKPOINT_PATH: str = os.environ.get("HEGM_CHECKPOINT_PATH", "/checkpoint/latest.pt")
EXIT_CODE: int = int(os.environ.get("HEGM_EXIT_CODE", "99"))

# ──────────────────────────────────────────────────────────────────────────────
# Global tracking state
# ──────────────────────────────────────────────────────────────────────────────
__tracked_models: List[weakref.ref] = []
__tracked_optimizers: List[weakref.ref] = []

_checkpoint_loaded: bool = False
_torch_patched: bool = False
_lock: threading.Lock = threading.Lock()


# ──────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ──────────────────────────────────────────────────────────────────────────────

def _unwrap_model(model: Any) -> Any:
    """Unwrap ``DataParallel`` / ``DistributedDataParallel``.

    Iterates through any number of ``.module`` wrappers until the bare
    ``nn.Module`` is reached.  Also handles custom wrappers that follow the
    same convention.
    """
    while hasattr(model, "module"):
        model = model.module
    return model


def _live_refs(ref_list):
    # type: (List[weakref.ref]) -> List[Any]
    """Dereference a list of weak-refs and return only live objects."""
    alive = []
    for r in ref_list:
        obj = r()
        if obj is not None:
            alive.append(obj)
    return alive


def _has_parameters(module: Any) -> bool:
    """Return True if *module* owns at least one parameter (recursively).

    This is an O(1) early-out check — we stop at the first parameter found.
    """
    try:
        next(module.parameters())
        return True
    except StopIteration:
        return False


def _root_models() -> List[Any]:
    """Return tracked models that are **not** sub-modules of another model
    **and** that carry learnable parameters.

    ``Module.__init__`` fires for every layer, so the tracking list contains
    every ``nn.Module`` ever created.  This function filters to the
    outermost (root) models only — the ones whose ``state_dict`` fully
    represents a model.

    Stateless modules (e.g. ``nn.ReLU()``, HuggingFace ``ACT2FN`` singletons)
    are excluded because they have no parameters to checkpoint and would
    pollute the creation-order index used for save/restore matching.
    """
    all_models = _live_refs(__tracked_models)
    if not all_models:
        return []

    # Collect the ``id()`` of every module that is a *child* of another.
    child_ids = set()  # type: Set[int]
    for m in all_models:
        for child in m.modules():
            if child is not m:
                child_ids.add(id(child))

    return [
        m for m in all_models
        if id(m) not in child_ids and _has_parameters(m)
    ]


# ──────────────────────────────────────────────────────────────────────────────
# Checkpoint save
# ──────────────────────────────────────────────────────────────────────────────

def _collect_rng_states() -> Dict[str, Any]:
    """Snapshot all RNG states so training can resume deterministically."""
    import torch

    rng = {}  # type: Dict[str, Any]
    rng["torch_cpu"] = torch.random.get_rng_state()
    if torch.cuda.is_available():
        rng["torch_cuda"] = torch.cuda.get_rng_state_all()

    # Only save if already imported (don't pull in new deps).
    if "random" in sys.modules:
        import random
        rng["python"] = random.getstate()
    if "numpy" in sys.modules:
        import numpy
        rng["numpy"] = numpy.random.get_state()
    return rng


def _restore_rng_states(rng: Dict[str, Any]) -> None:
    """Restore RNG states captured by ``_collect_rng_states``."""
    import torch

    if "torch_cpu" in rng:
        torch.random.set_rng_state(rng["torch_cpu"])
    if "torch_cuda" in rng and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["torch_cuda"])
    if "python" in rng:
        import random
        random.setstate(rng["python"])
    if "numpy" in rng:
        import numpy
        numpy.random.set_state(rng["numpy"])


def _save_checkpoint() -> None:
    """Serialize all tracked state to *CHECKPOINT_PATH*.

    The checkpoint dict contains:
        * ``models``      — list of ``{idx, cls, state_dict}``
        * ``optimizers``  — list of ``{idx, cls, state_dict}``
        * ``step_counts`` — list of per-optimizer global step counts
        * ``rng_states``  — torch / CUDA / Python / NumPy RNG snapshots
    """
    import torch

    models = _root_models()
    optimizers = _live_refs(__tracked_optimizers)

    payload = {}  # type: Dict[str, Any]
    payload["models"] = []
    payload["optimizers"] = []

    for idx, mdl in enumerate(models):
        inner = _unwrap_model(mdl)
        payload["models"].append(
            {
                "idx": idx,
                "cls": type(inner).__qualname__,
                "state_dict": inner.state_dict(),
            }
        )

    for idx, opt in enumerate(optimizers):
        payload["optimizers"].append(
            {
                "idx": idx,
                "cls": type(opt).__qualname__,
                "state_dict": opt.state_dict(),
            }
        )

    # ── step counts ──────────────────────────────────────────────────────
    payload["step_counts"] = [
        getattr(opt, "_hegm_step", 0) for opt in optimizers
    ]

    # ── RNG states (for deterministic resumption) ────────────────────────
    payload["rng_states"] = _collect_rng_states()

    ckpt_dir = os.path.dirname(CHECKPOINT_PATH)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)

    # Atomic-ish write: save to a tmp file, then rename.
    tmp_path = CHECKPOINT_PATH + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, CHECKPOINT_PATH)


# ──────────────────────────────────────────────────────────────────────────────
# Checkpoint load (auto-resume)
# ──────────────────────────────────────────────────────────────────────────────

def _move_optimizer_state_to_device(optimizer: Any) -> None:
    """Move optimizer internal state tensors to match their parameter devices.

    After ``load_state_dict`` with ``map_location="cpu"``, momentum buffers
    and similar tensors may reside on CPU while the parameters have already
    been moved to GPU.  This helper resolves the mismatch.
    """
    import torch

    for group in optimizer.param_groups:
        for p in group["params"]:
            if p not in optimizer.state:
                continue
            state = optimizer.state[p]
            for key, val in state.items():
                if isinstance(val, torch.Tensor) and val.device != p.device:
                    state[key] = val.to(p.device)


def _try_load_checkpoint() -> None:
    """Load checkpoint into tracked root models and optimizers if it exists.

    Invoked exactly **once** — on the first ``Optimizer.__init__`` call —
    which naturally happens after all models have been fully constructed.
    Matching between saved and live objects is by creation-order index.
    """
    global _checkpoint_loaded

    with _lock:
        if _checkpoint_loaded:
            return
        _checkpoint_loaded = True  # prevent re-entry regardless of outcome

    if not os.path.isfile(CHECKPOINT_PATH):
        return

    import torch

    # --- read checkpoint -----------------------------------------------------
    try:
        ckpt = torch.load(
            CHECKPOINT_PATH, map_location="cpu", weights_only=False
        )
    except TypeError:
        # Older PyTorch builds without the *weights_only* parameter.
        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")  # type: ignore[call-overload]
    except Exception as exc:
        print(f"[HeGM] WARNING — failed to read checkpoint: {exc}", file=sys.stderr)
        return

    # --- restore models ------------------------------------------------------
    models = _root_models()
    for entry in ckpt.get("models", []):
        idx = entry["idx"]
        if idx < len(models):
            inner = _unwrap_model(models[idx])
            try:
                inner.load_state_dict(entry["state_dict"])
                print(f"[HeGM] Restored model[{idx}] ({entry['cls']})")
            except Exception as exc:
                print(
                    f"[HeGM] WARNING — model[{idx}] restore failed: {exc}",
                    file=sys.stderr,
                )
        else:
            print(
                f"[HeGM] WARNING — checkpoint has model[{idx}] "
                f"but only {len(models)} root model(s) tracked",
                file=sys.stderr,
            )

    # --- restore optimizers --------------------------------------------------
    optimizers = _live_refs(__tracked_optimizers)
    for entry in ckpt.get("optimizers", []):
        idx = entry["idx"]
        if idx < len(optimizers):
            try:
                optimizers[idx].load_state_dict(entry["state_dict"])
                _move_optimizer_state_to_device(optimizers[idx])
                print(f"[HeGM] Restored optimizer[{idx}] ({entry['cls']})")
            except Exception as exc:
                print(
                    f"[HeGM] WARNING — optimizer[{idx}] restore failed: {exc}",
                    file=sys.stderr,
                )
        else:
            print(
                f"[HeGM] WARNING — checkpoint has optimizer[{idx}] "
                f"but only {len(optimizers)} optimizer(s) tracked",
                file=sys.stderr,
            )

    # --- restore step counts -------------------------------------------------
    step_counts = ckpt.get("step_counts", [])
    for idx, count in enumerate(step_counts):
        if idx < len(optimizers):
            optimizers[idx]._hegm_step = count  # type: ignore[attr-defined]
            print(f"[HeGM] Optimizer[{idx}] resuming from global step {count}")

    # --- restore RNG states --------------------------------------------------
    rng = ckpt.get("rng_states")
    if rng:
        try:
            _restore_rng_states(rng)
            print("[HeGM] RNG states restored (torch/CUDA/Python/NumPy)")
        except Exception as exc:
            print(
                f"[HeGM] WARNING — RNG state restore failed: {exc}",
                file=sys.stderr,
            )

    print(f"[HeGM] Checkpoint resumed from {CHECKPOINT_PATH}")


# ──────────────────────────────────────────────────────────────────────────────
# Signal handling — SIGUSR1
# ──────────────────────────────────────────────────────────────────────────────

def _sigusr1_handler(signum: int, frame: Any) -> None:
    """Save checkpoint, log, exit with *EXIT_CODE* (default 99)."""
    if "torch" not in sys.modules:
        print(
            "[HeGM] SIGUSR1 received but torch was never imported — "
            "nothing to save.",
            file=sys.stderr,
        )
        sys.exit(EXIT_CODE)

    print("[HeGM] SIGUSR1 received. Saving checkpoint…", file=sys.stderr)
    try:
        _save_checkpoint()
    except Exception as exc:
        print(f"[HeGM] ERROR saving checkpoint: {exc}", file=sys.stderr)

    print("[HeGM] Checkpoint saved. Exiting for migration.")
    sys.exit(EXIT_CODE)


# Register early — the handler is harmless when torch has not been imported.
if hasattr(signal, "SIGUSR1"):
    signal.signal(signal.SIGUSR1, _sigusr1_handler)


# ──────────────────────────────────────────────────────────────────────────────
# Monkey-patching (applied once, after torch is fully initialised)
# ──────────────────────────────────────────────────────────────────────────────

def _apply_patches() -> None:
    """Wrap ``nn.Module.__init__`` and ``optim.Optimizer.__init__``."""
    global _torch_patched

    with _lock:
        if _torch_patched:
            return
        _torch_patched = True

    import torch.nn as nn
    import torch.optim as optim

    # ── nn.Module.__init__ ──────────────────────────────────────────────────
    _original_module_init = nn.Module.__init__

    @functools.wraps(_original_module_init)
    def _patched_module_init(self: nn.Module, *args: Any, **kwargs: Any) -> None:
        _original_module_init(self, *args, **kwargs)
        __tracked_models.append(weakref.ref(self))

    nn.Module.__init__ = _patched_module_init  # type: ignore[method-assign]

    # ── optim.Optimizer.__init__ ────────────────────────────────────────────
    _original_optimizer_init = optim.Optimizer.__init__

    @functools.wraps(_original_optimizer_init)
    def _patched_optimizer_init(
        self: optim.Optimizer, *args: Any, **kwargs: Any
    ) -> None:
        _original_optimizer_init(self, *args, **kwargs)
        __tracked_optimizers.append(weakref.ref(self))

        # ── per-instance step() wrapper ──────────────────────────────────
        # Subclasses (Adam, SGD, …) override step(), so we must wrap the
        # *bound method on each instance* rather than the base class.
        self._hegm_step = 0  # type: ignore[attr-defined]
        _orig_step = self.step

        def _counted_step(*a: Any, **kw: Any) -> Any:
            result = _orig_step(*a, **kw)
            self._hegm_step += 1  # type: ignore[attr-defined]
            return result

        self.step = _counted_step  # type: ignore[assignment]

        # Auto-resume: triggered on the first optimizer creation.  At this
        # point every model is fully constructed and (typically) already on
        # the target device, so load_state_dict will succeed.
        _try_load_checkpoint()

    optim.Optimizer.__init__ = _patched_optimizer_init  # type: ignore[method-assign]

    print("[HeGM] Patches applied — tracking torch.nn.Module & torch.optim.Optimizer")


# ──────────────────────────────────────────────────────────────────────────────
# PEP-451 Import Hook — MetaPathFinder + Loader
# ──────────────────────────────────────────────────────────────────────────────

class _HeGMLoader(importlib.abc.Loader):
    """Wraps the real ``torch`` loader to apply patches after exec_module."""

    def __init__(self, original_loader: importlib.abc.Loader) -> None:
        self._original = original_loader

    def create_module(
        self, spec: importlib.machinery.ModuleSpec
    ) -> Optional[Any]:
        if hasattr(self._original, "create_module"):
            return self._original.create_module(spec)
        return None  # default module-creation semantics

    def exec_module(self, module: Any) -> None:
        """Execute the real ``torch/__init__.py``, then apply patches."""
        self._original.exec_module(module)
        # By this point torch.nn and torch.optim are fully initialised
        # inside torch's own __init__.py, so patching is safe.
        _apply_patches()


class _HeGMFinder(importlib.abc.MetaPathFinder):
    """One-shot ``MetaPathFinder`` that intercepts ``import torch``.

    Strategy
    --------
    1. Remove ourselves from ``sys.meta_path`` (prevents infinite recursion).
    2. Ask the *remaining* finders for the real ``torch`` ``ModuleSpec``.
    3. Swap the spec's loader with ``_HeGMLoader`` (a thin wrapper that
       delegates to the original loader and then calls ``_apply_patches``).
    4. Return the modified spec to the import machinery.
    """

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> Optional[importlib.machinery.ModuleSpec]:
        if fullname != "torch":
            return None

        # One-shot — remove ourselves so the next find_spec call reaches
        # the real finders (PathFinder, etc.) without recursion.
        try:
            sys.meta_path.remove(self)
        except ValueError:
            return None  # already removed (concurrent import race)

        # Locate the *real* ModuleSpec for torch.
        real_spec = importlib.util.find_spec("torch")
        if real_spec is None:
            # torch is not installed — silently bail out.  The normal
            # ImportError will be raised by the import machinery.
            return None

        # Wrap the loader so we can apply patches after exec_module.
        real_spec.loader = _HeGMLoader(real_spec.loader)  # type: ignore[assignment]
        return real_spec


# ──────────────────────────────────────────────────────────────────────────────
# Public API — ``import hegm``
# ──────────────────────────────────────────────────────────────────────────────
# Injected as a virtual module so training scripts can query HeGM state with
# minimal code changes:
#
#     try:
#         from hegm import global_step
#     except ImportError:
#         global_step = lambda: 0
#
#     step = global_step()          # resumes from checkpoint, or 0
# ──────────────────────────────────────────────────────────────────────────────

import types as _types

_hegm_mod = _types.ModuleType("hegm")
_hegm_mod.__doc__ = "HeGM — Heterogeneous GPU Migration public API."


def _public_global_step(optimizer: Any = None) -> int:
    """Return the global training step for *optimizer*.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer, optional
        If omitted, returns the step count of the **first** tracked
        optimizer (covers the single-optimizer common case).

    Returns
    -------
    int
        Number of ``optimizer.step()`` calls completed so far.
        Returns ``0`` on a fresh run (no checkpoint).
    """
    if optimizer is not None:
        return getattr(optimizer, "_hegm_step", 0)
    live = _live_refs(__tracked_optimizers)
    return getattr(live[0], "_hegm_step", 0) if live else 0


_hegm_mod.global_step = _public_global_step  # type: ignore[attr-defined]
sys.modules["hegm"] = _hegm_mod


# ──────────────────────────────────────────────────────────────────────────────
# Install
# ──────────────────────────────────────────────────────────────────────────────

if "torch" in sys.modules:
    # Rare: torch was already imported (e.g. embedded interpreter).
    _apply_patches()
else:
    sys.meta_path.insert(0, _HeGMFinder())
