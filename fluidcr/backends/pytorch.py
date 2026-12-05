"""
fluidcr.backends.pytorch -- PyTorch backend.

Handles monkey-patching of ``torch.nn.Module`` and ``torch.optim.Optimizer``,
checkpoint save/load, RNG state management, and GPU resource cleanup.
"""

import functools
import itertools
import operator
import os
import sys
import threading
import types
import weakref
from typing import Any, Dict, List, Optional, Set

from fluidcr._config import (
    RESUME_FD_ENV,
    SAVE_FD_ENV,
    inherited_fd,
    log,
    checkpoint_path,
    open_checkpoint,
    release_checkpoint_handover,
    warn,
)
from fluidcr import _safepoint
from fluidcr.backends import AbstractBackend, register

# ---------------------------------------------------------------------------
# Tracking state
# ---------------------------------------------------------------------------

_tracked_models: List[weakref.ref] = []
_tracked_optimizers: List[weakref.ref] = []

_checkpoint_loaded: bool = False
_patched: bool = False
_lock: threading.Lock = threading.Lock()

# Number of batches to skip on the next enumerate(DataLoader) call.
# Set by _try_load_checkpoint() and consumed by the patched enumerate().
_dataloader_skip: int = 0

# Epoch-mode: when set, checkpoint saves (epoch, step_in_epoch) and _dataloader_skip
# uses step_in_epoch (skip within current epoch only) instead of full global_step.
_steps_per_epoch: Optional[int] = None
_saved_epoch: int = 0

# range() patch: only patch the first matching range(stop) call (see option 3).
_epoch_range_patch_consumed: bool = False

# (resolved script path, line of the range() call) of the loop that drives one DataLoader
# epoch per iteration. Found while training, stored in the checkpoint, and used after a
# restore to resume exactly that loop, whatever shape the training loop has.
_epoch_site: Optional[tuple] = None
_site_path_cache: Dict[str, str] = {}

_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/") + "/"
_STDLIB_DIR = os.path.dirname(os.__file__).replace("\\", "/") + "/"

# For Hugging Face Trainer: optimizer steps -> batches (step_count * gradient_accumulation_steps).
_gradient_accumulation_steps: int = 1

# LR schedulers and AMP grad scalers, tracked the same way as optimizers.
#
# Neither can be restored where the optimizer is: on a migration target either
# may be built after the optimizer, by which time the checkpoint read has
# already happened. Their states are handed to whatever exists and
# parked for the rest -- see _adopt_pending_scheduler_state and
# _adopt_pending_scaler_state.
_tracked_schedulers: List[weakref.ref] = []
_tracked_scalers: List[weakref.ref] = []
_pending_scheduler_states: Optional[List[Any]] = None
_pending_scaler_states: Optional[List[Any]] = None

# Where the run is in its data, counted rather than inferred. Deriving it as
# optimizer_steps * gradient_accumulation_steps is wrong whenever a step did
# not consume exactly that many batches -- an fp16 scaler overflow skips the
# update but not the batches, and the last window of an epoch is short.
_batches_consumed: int = 0
_batches_at_last_update: Optional[int] = None

# True once a wrapper around the DataLoader is doing the counting. accelerate's
# DataLoaderShard holds one batch back to spot the end of the epoch, so the
# loader underneath it always runs ahead of what the training loop was handed;
# only the outermost iterator reports the real position.
_outer_counting: bool = False

# State that belongs to a framework layered on torch (today: the Hugging Face
# Trainer's TrainerState). Each entry is a (collect, apply) pair; "extras" in
# the checkpoint is whatever they return, keyed by name.
_state_providers: Dict[str, tuple] = {}


def register_state_provider(name: str, collect: Any, apply: Any) -> None:
    """Have *collect* run on every save and *apply* on every restore, under *name*."""
    _state_providers[name] = (collect, apply)

# Index into (_tracked_models, _tracked_optimizers) from which save and load
# match objects by position. A script tracks everything from the start; the
# notebook mode moves it to the start of the running cell, since earlier cells
# leave their own models and optimizers alive in the same process.
_scope_start: tuple = (0, 0)

# Checkpoint payload to load on the next optimizer creation instead of reading
# the handover (set by the notebook mode for the cell it re-runs).
_pending_checkpoint: Optional[Dict[str, Any]] = None

# What the epoch peek deserialized, held for the restore that follows it. The
# Hugging Face Trainer asks for the saved epoch before the optimizer that
# triggers the restore exists; reading the payload again there would mean
# deserializing an LLM's weights and optimizer state twice.
_cached_checkpoint: Optional[Dict[str, Any]] = None

# Set on a rank that saves as the target of a partial migration, and recorded
# in its payload. The survivors keep training while that rank is restored, so
# when it rebuilds its model it must not issue a collective they never will
# (see _patch_tensor_parallel).
_saving_as_partial_target: bool = False

# torch.distributed.pipelining schedules, tracked so that a survivor of a
# partial migration can make them run their first-step initialization again
# (see fluidcr.distributed.reset_pipeline_schedules).
_tracked_pipeline_schedules: List[weakref.ref] = []

# The thread that trains (created the optimizer, steps it). Whether it is
# inside optimizer.step() right now is tracked by fluidcr._safepoint, so
# parameters and optimizer state are never saved half updated.
_training_thread: Optional[int] = None

# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _live_refs(ref_list: List[weakref.ref]) -> List[Any]:
    """Dereference weak-refs and return only live objects."""
    alive = []
    for r in ref_list:
        obj = r()
        if obj is not None:
            alive.append(obj)
    return alive


def _is_fsdp(model: Any) -> bool:
    """True for a FullyShardedDataParallel wrapper, without importing FSDP."""
    return any(
        base.__name__ == "FullyShardedDataParallel"
        for base in type(model).__mro__
    )


def _unwrap_model(model: Any) -> Any:
    """Unwrap ``DataParallel`` / ``DistributedDataParallel``.

    FSDP is left wrapped on purpose. It also exposes ``.module``, but it has
    replaced that module's parameters with one flat tensor, so unwrapping it
    yields ``{'_flat_param': ...}`` -- and under FULL_SHARD only this rank's
    piece of it. The state dict has to come from the wrapper; see
    :func:`_model_state_dict`.
    """
    while hasattr(model, "module") and not _is_fsdp(model):
        model = model.module
    return model


PEFT_ADAPTER = "peft-adapter"


def _is_peft(model: Any) -> bool:
    """True for a PEFT-wrapped model, without importing peft."""
    return any(base.__name__ == "PeftModel" for base in type(model).__mro__)


def _peft_adapter_state(model: Any) -> Optional[Dict[str, Any]]:
    """*model*'s adapter, when it accounts for everything the run is training.

    None when it does not -- a base parameter left trainable is off the usual
    LoRA contract, but dropping it from the checkpoint without saying so would
    lose training that did happen.
    """
    try:
        from peft import get_peft_model_state_dict
    except ImportError:  # pragma: no cover - peft is optional
        return None
    adapter = get_peft_model_state_dict(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if sum(v.numel() for v in adapter.values()) < trainable:
        log("some trainable parameters are outside the PEFT adapter; "
            "saving the whole model", level="DEBUG")
        return None
    return adapter


def _fsdp_full_state_dict_context(model: Any) -> Any:
    from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel, StateDictType

    return FullyShardedDataParallel.state_dict_type(
        model, StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
    )


def _model_state_dict(model: Any) -> tuple:
    """*model*'s state and the format it is in, whatever wraps it.

    FSDP has to be asked through the wrapper, which gathers the shards back
    into the tensors the training script declared. A PEFT model is saved as
    its adapter alone: the base model it is frozen onto comes back from
    wherever the script loads it, as it did on the first run.
    """
    if _is_peft(model):
        adapter = _peft_adapter_state(model)
        if adapter is not None:
            return adapter, PEFT_ADAPTER
    if _is_fsdp(model):
        with _fsdp_full_state_dict_context(model):
            return model.state_dict(), None
    return model.state_dict(), None


def _load_model_state_dict(
    model: Any, state: Dict[str, Any], fmt: Optional[str] = None
) -> None:
    """Put *state* back on *model*, in whatever form it was saved."""
    if fmt == PEFT_ADAPTER:
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(model, state)
        return
    if _is_fsdp(model):
        with _fsdp_full_state_dict_context(model):
            model.load_state_dict(state)
        return
    model.load_state_dict(state)


def _has_parameters(module: Any) -> bool:
    """Return ``True`` if *module* owns at least one parameter."""
    try:
        next(module.parameters())
        return True
    except StopIteration:
        return False


def _root_models() -> List[Any]:
    """Return tracked models that are root-level and carry learnable parameters.

    Filters out sub-modules and stateless singletons (``nn.ReLU``, etc.).
    """
    all_models = _live_refs(_tracked_models[_scope_start[0]:])
    if not all_models:
        return []

    child_ids: Set[int] = set()
    for m in all_models:
        for child in m.modules():
            if child is not m:
                child_ids.add(id(child))

    return [
        m for m in all_models
        if id(m) not in child_ids and _has_parameters(m)
    ]


# ---------------------------------------------------------------------------
# Epoch-mode API
# ---------------------------------------------------------------------------


def set_gradient_accumulation_steps(n: int) -> None:
    """Set batches per optimizer step for Hugging Face Trainer.

    FluidCR counts optimizer steps; the Trainer consumes
    gradient_accumulation_steps batches per step. Call before trainer.train()::

        fluidcr.set_gradient_accumulation_steps(training_args.gradient_accumulation_steps)
        trainer.train()
    """
    global _gradient_accumulation_steps
    _gradient_accumulation_steps = max(1, int(n))


def set_steps_per_epoch(n: int) -> None:
    """Enable epoch-mode checkpointing.

    When set, the checkpoint stores (epoch, step_in_epoch) instead of
    only global_step. On resume, ``enumerate(DataLoader)`` skips only
    batches within the current epoch, and ``start_epoch()`` returns
    the epoch to resume from.

    Call before the epoch loop, e.g. after creating the dataloader::

        fluidcr.set_steps_per_epoch(len(dataloader))
        for epoch in range(fluidcr.start_epoch(), num_epochs):
            for step, batch in enumerate(dataloader):
                ...
    """
    global _steps_per_epoch
    _steps_per_epoch = n


def start_epoch() -> int:
    """Return the epoch index to start (or resume) from.

    On a fresh run returns 0. After checkpoint restore returns the
    saved epoch so the epoch loop can resume transparently.
    """
    return _saved_epoch


def _maybe_patch_range(stop: int) -> Optional[object]:
    """If epoch-resume mode and range(stop) matches, return range(saved_epoch, stop).

    Used by the transparent range() patch. Returns None if no patch applied.
    """
    global _epoch_range_patch_consumed
    if _epoch_range_patch_consumed:
        return None
    if _saved_epoch <= 0:
        return None
    if _steps_per_epoch is None:
        return None
    if stop <= _saved_epoch:
        return None
    _epoch_range_patch_consumed = True
    log("Patching epoch range: range(%d) -> range(%d, %d)" % (stop, _saved_epoch, stop))
    return range(_saved_epoch, stop)


def _resolved_site_path(filename: str) -> str:
    cached = _site_path_cache.get(filename)
    if cached is None:
        try:
            cached = os.path.realpath(filename)
        except (OSError, ValueError):
            cached = filename
        _site_path_cache[filename] = cached
    return cached


def _resolve_epoch_range(args: tuple, filename: str, lineno: int) -> Optional[range]:
    """range(*args) resumed at the saved epoch, when this call is the recorded epoch loop."""
    global _epoch_range_patch_consumed
    if _epoch_range_patch_consumed or _saved_epoch <= 0 or _epoch_site is None:
        return None
    if lineno != _epoch_site[1] or not _site_file_matches(filename, _epoch_site):
        return None
    try:
        values = [operator.index(a) for a in args]
    except TypeError:
        return None
    if len(values) == 1:
        start, stop, step = 0, values[0], 1
    elif len(values) == 2:
        start, stop, step = values[0], values[1], 1
    elif len(values) == 3:
        start, stop, step = values
    else:
        return None
    if step <= 0:
        return None
    new_start = start + _saved_epoch * step
    if new_start >= stop:
        return None
    _epoch_range_patch_consumed = True
    log("Patching epoch range: range(%s) -> range(%d, %d, %d)" % (", ".join(map(str, values)), new_start, stop, step))
    return range(new_start, stop, step)


def _site_file_matches(filename: str, site: tuple) -> bool:
    """True if *filename* is the file of the recorded epoch-loop *site*.

    The resolved path alone is not stable across a migration: a script mounted
    from a Kubernetes ConfigMap is a symlink into a ``..<timestamp>`` directory
    that differs in every pod, so a worker restored into a new pod would never
    match and silently restart its epoch loop at 0 while still skipping the
    saved number of batches. The path the code was loaded from (the third
    element, when recorded) is what stays the same.
    """
    if len(site) > 2 and site[2] and filename == site[2]:
        return True
    return _resolved_site_path(filename) == site[0]


def _site_is_range_loop(site: tuple) -> bool:
    """True unless the current source shows *site* is not a ``for ... in range()`` line.

    Unreadable source gives the benefit of the doubt.
    """
    import linecache
    from pathlib import Path

    from fluidcr._ast_scan import _range_loop_spans

    for name in ([site[2]] if len(site) > 2 and site[2] else []) + [site[0]]:
        if os.path.exists(name):
            source = None
        else:
            lines = linecache.getlines(name)
            if not lines:
                continue
            source = "".join(lines)
        try:
            spans = _range_loop_spans(Path(name).resolve(), source)
        except (OSError, ValueError):
            continue
        return any(call_line == site[1] for _start, _end, call_line in spans)
    return True


def _is_user_frame_file(filename: str) -> bool:
    if not filename or filename.startswith("<"):
        return False
    norm = filename.replace("\\", "/")
    if "/site-packages/" in norm or "/dist-packages/" in norm:
        return False
    return not norm.startswith(_PACKAGE_DIR) and not norm.startswith(_STDLIB_DIR)


def _discover_epoch_site() -> Optional[tuple]:
    """Innermost range() loop, in the user's own code, around the DataLoader loop being entered."""
    from fluidcr._ast_scan import enclosing_range_site

    frame = sys._getframe(1)
    for _ in range(64):
        if frame is None:
            break
        filename = frame.f_code.co_filename
        if _is_user_frame_file(filename):
            site = enclosing_range_site(filename, frame.f_lineno)
            if site is not None:
                # (resolved path, line, path as loaded) -- see _site_file_matches.
                return (site[0], site[1], filename)
        frame = frame.f_back
    return None


def _loader_len(loader: Any) -> Optional[int]:
    try:
        return len(loader)
    except (TypeError, NotImplementedError):
        return None


def _note_dataloader_iteration(loader: Any) -> None:
    """Learn steps_per_epoch and the epoch loop from the first training DataLoader iterated."""
    global _steps_per_epoch, _epoch_site
    length = _loader_len(loader)
    if _steps_per_epoch is None and length:
        _steps_per_epoch = length
    if _epoch_site is None and length and length == _steps_per_epoch:
        _epoch_site = _discover_epoch_site()


def _is_training_loader(loader: Any) -> bool:
    """Whether batches from *loader* advance the run's data position.

    The training loader is the one whose epoch length the run is measured in.
    An eval loader of a different length must not move the position.
    """
    length = _loader_len(loader)
    return _steps_per_epoch is None or length is None or length == _steps_per_epoch


class _CountingIterator:
    """*iterator*, counting the batches handed out, and otherwise transparent.

    A generator would do the counting just as well but would not be the
    iterator it wrapped: DataLoader iterators carry state other code reads off
    them (``_workers``, ``_index_sampler``), including FluidCR's own child
    cleanup. Everything but iteration is forwarded.
    """

    __slots__ = ("_fluidcr_inner",)

    def __init__(self, iterator: Any) -> None:
        object.__setattr__(self, "_fluidcr_inner", iterator)

    def __iter__(self) -> "_CountingIterator":
        return self

    def __next__(self) -> Any:
        global _batches_consumed
        batch = next(self._fluidcr_inner)
        _batches_consumed += 1
        return batch

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_fluidcr_inner"), name)

    def __len__(self) -> int:
        return len(self._fluidcr_inner)


def _counting(iterator: Any) -> Any:
    """Wrap *iterator* so the batches it hands out are counted."""
    return _CountingIterator(iter(iterator))


def count_wrapped_loader(build_iterator: Any) -> Any:
    """Count at the iterator *build_iterator* returns, not at the loader under it.

    The flag goes up before the iterator is built, because building it is what
    reaches the DataLoader underneath -- which must not count the same batches
    a second time.
    """
    global _outer_counting
    _outer_counting = True
    return _counting(build_iterator())


def _install_dataloader_patch(dataloader_cls: Any) -> None:
    """Route every way of iterating a DataLoader (plain for, enumerate, iter, next)
    through the epoch bookkeeping and the post-restore batch skip."""
    original_iter = dataloader_cls.__iter__

    @functools.wraps(original_iter)
    def _patched_iter(self: Any) -> Any:
        global _dataloader_skip
        _note_dataloader_iteration(self)
        iterator = original_iter(self)
        training = _is_training_loader(self) and not _outer_counting
        skip = _dataloader_skip
        if skip > 0:
            length = _loader_len(self)
            if length is None or _steps_per_epoch is None or length == _steps_per_epoch:
                _dataloader_skip = 0
                log("Resuming dataloader -- skipping %d batches." % skip)
                iterator = itertools.islice(iterator, skip, None)
        return _counting(iterator) if training else iterator

    dataloader_cls.__iter__ = _patched_iter


# ---------------------------------------------------------------------------
# RNG state helpers
# ---------------------------------------------------------------------------


def _collect_rng_states() -> Dict[str, Any]:
    """Snapshot all RNG states for deterministic resumption."""
    import torch

    rng: Dict[str, Any] = {}
    rng["torch_cpu"] = torch.random.get_rng_state()
    if torch.cuda.is_available():
        rng["torch_cuda"] = torch.cuda.get_rng_state_all()
    if "random" in sys.modules:
        import random
        rng["python"] = random.getstate()
    if "numpy" in sys.modules:
        import numpy
        rng["numpy"] = numpy.random.get_state()
    return rng


def _restore_rng_states(rng: Dict[str, Any]) -> None:
    """Restore RNG states captured by :func:`_collect_rng_states`."""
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


# ---------------------------------------------------------------------------
# Checkpoint save
# ---------------------------------------------------------------------------


def _scoped_optimizers() -> List[Any]:
    return _live_refs(_tracked_optimizers[_scope_start[1]:])


def _checkpoint_payload() -> Dict[str, Any]:
    """All tracked training state, as written to the checkpoint."""
    models = _root_models()
    optimizers = _scoped_optimizers()

    step_counts = [getattr(opt, "_fluidcr_step", 0) for opt in optimizers]
    global_step = step_counts[0] if step_counts else 0

    payload: Dict[str, Any] = {
        "models": [],
        "optimizers": [],
        "lr_schedulers": [],
        "grad_scalers": [],
        "extras": {},
        "step_counts": step_counts,
        "rng_states": _collect_rng_states(),
        # FSDP2 state is this rank's shard only; a restore must land on the
        # same rank of a world of the same size (see _apply_checkpoint_payload).
        "dist": _dist_identity(),
        "partial_migration_target": _saving_as_partial_target,
    }

    # Epoch-mode: save epoch and step_in_epoch for transparent resume.
    #
    # The position is the number of DataLoader batches that went into the last
    # completed update, counted as the loader hands them out. Only when nothing
    # was counted (a framework that owns its own iteration) is it derived from
    # optimizer steps * gradient_accumulation_steps -- which is wrong whenever
    # an update did not consume exactly that many batches.
    batch_step = (
        _batches_at_last_update
        if _batches_at_last_update is not None
        else int(global_step) * int(_gradient_accumulation_steps)
    )
    payload.update(resume_position_fields(batch_step))

    for idx, mdl in enumerate(models):
        inner = _unwrap_model(mdl)
        state, fmt = _model_state_dict(inner)
        entry = {"idx": idx, "cls": type(inner).__qualname__, "state_dict": state}
        if fmt is not None:
            entry["format"] = fmt
        payload["models"].append(entry)

    for idx, opt in enumerate(optimizers):
        payload["optimizers"].append({
            "idx": idx,
            "cls": type(opt).__qualname__,
            "state_dict": opt.state_dict(),
        })

    for idx, sched in enumerate(_live_refs(_tracked_schedulers)):
        payload["lr_schedulers"].append({
            "idx": idx,
            "cls": type(sched).__qualname__,
            "state_dict": sched.state_dict(),
        })

    for idx, scaler in enumerate(_live_refs(_tracked_scalers)):
        # A scaler that never scaled anything has no state to save, and asking
        # a disabled one for its state_dict returns an empty dict.
        if not scaler.is_enabled():
            continue
        payload["grad_scalers"].append({
            "idx": idx,
            "state_dict": scaler.state_dict(),
        })

    for name, (collect, _apply) in _state_providers.items():
        value = collect()
        if value is not None:
            payload["extras"][name] = value

    return payload


def start_data_position() -> None:
    """Begin counting this run's data from zero.

    A process can train more than once -- a notebook kernel does -- and the
    batch count is what the epoch position and the next checkpoint's resume
    point are read from. Only a run that is not resuming calls this.
    """
    global _batches_consumed, _batches_at_last_update
    _batches_consumed = 0
    _batches_at_last_update = None


def _local_shard(tensor: Any) -> Any:
    """This rank's piece of a DTensor (FSDP2), or *tensor* itself.

    ``numel()`` of a DTensor is the global size; what this rank writes is its
    local shard.
    """
    to_local = getattr(tensor, "to_local", None)
    return to_local() if callable(to_local) else tensor


def _holds_sharded_state(ckpt: Dict[str, Any]) -> bool:
    """True when a model in *ckpt* was saved as DTensor shards (FSDP2)."""
    for entry in ckpt.get("models", []):
        for value in entry.get("state_dict", {}).values():
            if hasattr(value, "device_mesh") and hasattr(value, "placements"):
                return True
    return False


def _dist_identity() -> Optional[Dict[str, int]]:
    """This process's rank and world size, or None outside a process group."""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return {"rank": dist.get_rank(), "world_size": dist.get_world_size()}
    except Exception:  # pragma: no cover - defensive
        pass
    return None


def estimated_checkpoint_bytes() -> int:
    """Roughly what the next checkpoint will weigh, without building it.

    Walking the live tensors is cheap; serializing them to find out is not,
    and the number is wanted *before* the save, to size the watchdog that
    guards it.
    """
    total = 0
    try:
        for model in _root_models():
            inner = _unwrap_model(model)
            for tensor in list(inner.parameters()) + list(inner.buffers()):
                tensor = _local_shard(tensor)
                total += tensor.numel() * tensor.element_size()
        for opt in _scoped_optimizers():
            for state in getattr(opt, "state", {}).values():
                for value in state.values():
                    if hasattr(value, "numel") and hasattr(value, "element_size"):
                        value = _local_shard(value)
                        total += value.numel() * value.element_size()
    except Exception as exc:  # pragma: no cover - an estimate is never worth failing over
        log(f"could not size the checkpoint: {exc}", level="DEBUG")
    return total


def resume_position_fields(batch_step: int) -> Dict[str, Any]:
    """Epoch-mode fields for a checkpoint taken after *batch_step* DataLoader batches.

    Empty until the training DataLoader has been iterated (its length is the
    number of batches per epoch).
    """
    if not _steps_per_epoch or _steps_per_epoch <= 0:
        return {}
    fields: Dict[str, Any] = {
        "epoch": batch_step // _steps_per_epoch,
        "step_in_epoch": batch_step % _steps_per_epoch,
        "steps_per_epoch": _steps_per_epoch,
    }
    if _epoch_site is not None:
        fields["epoch_site"] = list(_epoch_site)
    return fields


def apply_resume_position(ckpt: Dict[str, Any], fallback_skip: Optional[int] = None) -> None:
    """Set the epoch loop and DataLoader skip from *ckpt*'s epoch-mode fields.

    Without them the next training DataLoader skips *fallback_skip* batches.
    """
    global _dataloader_skip, _steps_per_epoch, _saved_epoch, _epoch_site
    global _batches_consumed, _batches_at_last_update
    epoch = ckpt.get("epoch")
    step_in_epoch = ckpt.get("step_in_epoch")
    steps_per_epoch = ckpt.get("steps_per_epoch")
    if (
        epoch is not None
        and step_in_epoch is not None
        and steps_per_epoch is not None
    ):
        _saved_epoch = int(epoch)
        _steps_per_epoch = int(steps_per_epoch)
        _dataloader_skip = int(step_in_epoch)
        # The count is the run's total: every batch of the epochs already done
        # plus the ones done in this one. Seeding only the latter would put the
        # next checkpoint back in epoch 0.
        _batches_consumed = _saved_epoch * _steps_per_epoch + int(step_in_epoch)
        _batches_at_last_update = _batches_consumed
        site = ckpt.get("epoch_site")
        if site and len(site) in (2, 3):
            _epoch_site = (str(site[0]), int(site[1])) + tuple(str(x) for x in site[2:])
            if not _site_is_range_loop(_epoch_site):
                # The script changed since the save (the line moved): fall back
                # to finding the loop by its shape, and record the new line.
                log(f"Saved epoch loop {_epoch_site[2] if len(_epoch_site) > 2 else _epoch_site[0]}:"
                    f"{_epoch_site[1]} is no longer a range() loop; locating it again.")
                _epoch_site = None
        log(f"Resuming from epoch {_saved_epoch} (step {step_in_epoch}/{steps_per_epoch})")
    elif fallback_skip is not None:
        _dataloader_skip = int(fallback_skip)


def _save_checkpoint(path: str) -> None:
    """Serialize all tracked state to *path*."""
    import torch

    payload = _checkpoint_payload()
    step_counts = payload["step_counts"]
    global_step = step_counts[0] if step_counts else 0

    ckpt_dir = os.path.dirname(path)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)

    fd = inherited_fd(SAVE_FD_ENV)
    on_the_volume = fd is None
    if fd is not None:
        # Anonymous memory the Launcher opened before spawning us. It survives
        # this process, so the weights reach the Launcher's heap without a round
        # trip through the shared volume. Rewind and truncate first: a second
        # save must not leave the tail of a longer first one behind.
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        with os.fdopen(os.dup(fd), "wb") as fh:
            torch.save(payload, fh)
        # The seal is what tells the Launcher the bytes are whole. A save cut
        # short leaves the payload without it, and the Launcher ignores the
        # descriptor rather than handing a truncated pickle to the next Worker.
        from fluidcr.launcher import _seal_checkpoint

        _seal_checkpoint(fd)
    else:
        tmp_path = path + ".tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

    # Sidecar last, saying where the payload it describes ended up: beside it
    # on the volume, or in the Launcher's memory, where there is no file to
    # read. It is the only way an external controller (or any torch-free
    # process) learns which step this rank is at, and so the only way a restore
    # can check that the ranks agree -- but a reader must not take it as proof
    # that a checkpoint file is there.
    try:
        from fluidcr.distributed import write_checkpoint_meta

        write_checkpoint_meta(
            path, global_step, step_counts,
            payload_location="file" if on_the_volume else "handover",
        )
    except Exception as exc:  # pragma: no cover - never fail a save over metadata
        warn(f"could not write checkpoint metadata sidecar for {path}: {exc}")


# ---------------------------------------------------------------------------
# Checkpoint load (auto-resume)
# ---------------------------------------------------------------------------


def _move_optimizer_state_to_device(optimizer: Any) -> None:
    """Move optimizer internal state tensors to match their parameter devices."""
    import torch

    for group in optimizer.param_groups:
        for p in group["params"]:
            if p not in optimizer.state:
                continue
            state = optimizer.state[p]
            for key, val in state.items():
                if isinstance(val, torch.Tensor) and val.device != p.device:
                    state[key] = val.to(p.device)


def _read_checkpoint() -> Optional[Any]:
    """Deserialize the checkpoint to resume from, or None when there is none.

    Reads whatever ``open_checkpoint`` resolves to, so the Launcher's in-memory
    handover and the file on the shared volume are the same code path.
    """
    import torch

    with open_checkpoint() as stream:
        if stream is None:
            return None
        try:
            return torch.load(stream, map_location="cpu", weights_only=False)
        except TypeError:
            # Older torch without weights_only. The failed attempt consumed part
            # of the stream, so rewind before retrying.
            stream.seek(0)
            return torch.load(stream, map_location="cpu")


def peek_checkpoint_epoch_resume() -> Optional[tuple]:
    """Peek at checkpoint for epoch/step_in_epoch (no model/optimizer restore).

    Returns (epoch, steps_trained_in_current_epoch) if epoch-mode data exists,
    else None. Used by HF Trainer before optimizer exists.

    What it reads is kept for the restore that follows, so the payload is
    deserialized once per resume rather than once per reader.
    """
    global _cached_checkpoint
    if _cached_checkpoint is not None:
        ckpt = _cached_checkpoint
    else:
        try:
            ckpt = _read_checkpoint()
        except Exception:
            return None
    _cached_checkpoint = ckpt
    if ckpt is None:
        return None
    epoch = ckpt.get("epoch")
    step_in_epoch = ckpt.get("step_in_epoch")
    steps_per_epoch = ckpt.get("steps_per_epoch")
    if (
        epoch is not None
        and step_in_epoch is not None
        and steps_per_epoch is not None
    ):
        return (int(epoch), int(step_in_epoch))
    return None


def _restoring_partial_migration_target() -> bool:
    """True when this process is about to load a payload saved as the target
    of a partial migration.

    Asked while the model is being built, before the optimizer whose creation
    triggers the restore exists. What it reads is kept for that restore, as
    the epoch peek does, so the payload is still deserialized once.
    """
    global _cached_checkpoint
    if _checkpoint_loaded:
        return False
    ckpt = _pending_checkpoint
    if ckpt is None:
        if _cached_checkpoint is None:
            try:
                _cached_checkpoint = _read_checkpoint()
            except Exception:
                return False
        ckpt = _cached_checkpoint
    return isinstance(ckpt, dict) and bool(ckpt.get("partial_migration_target"))


def _patch_tensor_parallel(module: Any) -> None:
    """Build a restored partial-migration target's TP model without collectives.

    ``parallelize_module`` defaults to ``src_data_rank=0``: every weight is
    scattered from rank 0 while it is split. A target of a partial migration
    rebuilds its model while the survivors are already training, so that
    scatter is never matched and the restored rank hangs. On such a rank only,
    each rank's slice is cut from its local copy instead; the checkpoint loaded
    right after replaces those values anyway. A fresh start and a full restore
    keep torch's default.
    """
    import inspect

    original = getattr(module, "parallelize_module", None)
    if original is None or getattr(original, "_fluidcr_patched", False):
        return
    try:
        if "src_data_rank" not in inspect.signature(original).parameters:
            return  # torch before src_data_rank: nothing to override
    except (TypeError, ValueError):
        return

    @functools.wraps(original)
    def _patched_parallelize_module(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("src_data_rank", 0) is not None and _restoring_partial_migration_target():
            log("Restoring a partial-migration target: parallelize_module splits "
                "weights locally (src_data_rank=None); the checkpoint replaces them.")
            kwargs["src_data_rank"] = None
        return original(*args, **kwargs)

    _patched_parallelize_module._fluidcr_patched = True  # type: ignore[attr-defined]
    module.parallelize_module = _patched_parallelize_module
    api = sys.modules.get(module.__name__ + ".api")
    if api is not None and getattr(api, "parallelize_module", None) is original:
        api.parallelize_module = _patched_parallelize_module


def _patch_pipeline_schedules(module: Any) -> None:
    """Track every ``torch.distributed.pipelining`` schedule.

    All schedules derive from ``_PipelineSchedule``, so wrapping its
    ``__init__`` records each one, whatever schedule class the script picks.
    """
    base = getattr(module, "_PipelineSchedule", None)
    if base is None or getattr(base.__init__, "_fluidcr_patched", False):
        return
    original = base.__init__

    @functools.wraps(original)
    def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        _tracked_pipeline_schedules.append(weakref.ref(self))

    _patched_init._fluidcr_patched = True  # type: ignore[attr-defined]
    base.__init__ = _patched_init


def _patch_pipeline_stage(module: Any) -> None:
    """Remember whether a manual ``PipelineStage`` infers its shapes at runtime.

    A stage built without ``input_args`` (torch <= 2.10) leaves ``inputs_meta``
    unset and fills it from its neighbours on the first schedule step. Only
    such a stage may have its shapes cleared for that exchange to run again.
    """
    stage_cls = getattr(module, "PipelineStage", None)
    if stage_cls is None or getattr(stage_cls.__init__, "_fluidcr_patched", False):
        return
    original = stage_cls.__init__

    @functools.wraps(original)
    def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        self._fluidcr_runtime_shapes = getattr(self, "inputs_meta", False) is None

    _patched_init._fluidcr_patched = True  # type: ignore[attr-defined]
    stage_cls.__init__ = _patched_init


def collective_device() -> Any:
    """The device a collective on the default process group has to live on.

    Taken from the backend rather than from the model: NCCL refuses a CPU
    tensor outright, and the model's first parameter is not a reliable guide --
    under ``device_map="auto"`` it can be on the host while the group is NCCL,
    which makes every collective raise.
    """
    import torch
    import torch.distributed as dist

    try:
        backend = dist.get_backend()
    except Exception:
        backend = ""
    if "nccl" in str(backend).lower() and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


# Whether the ranks have already compared where they are. Checked once, at the
# first rendezvous of this process.
_resume_consensus_done: bool = False


def check_resume_consensus_once(opt: Any) -> None:
    """Compare where the ranks are, the first time they all meet.

    Not from the restore path: a survivor of a partial migration keeps running
    and never re-reads a checkpoint, so a collective there would block on a
    peer that is not coming. The rendezvous inside the optimizer step is the
    one point every rank reaches in lockstep -- a restored rank, a survivor
    that rebuilt in place, and a rank that found no checkpoint at all.
    """
    global _resume_consensus_done
    if _resume_consensus_done:
        return
    _resume_consensus_done = True
    check_resume_consensus(int(getattr(opt, "_fluidcr_step", 0)))


def check_resume_consensus(resumed_step: int) -> None:
    """Make every rank agree on the step it is at, or end the job.

    Each rank reads its own checkpoint, and a rank that finds none starts from
    zero -- right for a fresh job, wrong for one rank of a migration. Its peers
    resume at step N while it starts over, and from then on they issue
    different numbers of collectives: the job hangs rather than failing, and
    one rank quietly retrains from scratch.

    A no-op outside distributed mode, and before the process group exists.
    """
    import fluidcr

    if not fluidcr.distributed_checkpoint_enabled():
        return
    import torch
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return

    try:
        device = collective_device()
        highest = torch.tensor([resumed_step], dtype=torch.int64, device=device)
        lowest = highest.clone()
        dist.all_reduce(highest, op=dist.ReduceOp.MAX)
        dist.all_reduce(lowest, op=dist.ReduceOp.MIN)
        lowest_step, highest_step = int(lowest.item()), int(highest.item())
    except Exception as exc:
        # The collective could not be issued at all. That says nothing about
        # whether the ranks agree, so it must not end the run the way a real
        # disagreement does -- the rendezvous beside it treats a failed
        # all-reduce the same way.
        warn(f"could not check that the ranks resumed from the same step: {exc}")
        return
    if highest_step == lowest_step:
        return
    raise RuntimeError(
        "FluidCR ranks disagree about where this run is resuming from: "
        f"this rank is at step {resumed_step}, and across the job the steps "
        f"range from {lowest_step} to {highest_step}. A rank "
        "whose checkpoint is missing or unreadable would otherwise train from "
        "scratch while its peers continue, and the job would hang on the next "
        "collective instead of failing here."
    )


def _strict_resume() -> bool:
    """Whether a checkpoint that cannot be applied should end the run.

    On by default. The alternative -- carrying on with freshly initialised
    weights -- costs whatever the job had already spent, and looks like success
    from the outside.
    """
    return os.environ.get("FLUIDCR_STRICT_RESUME", "1").strip().lower() not in {"0", "false", "no"}


def _report_restore_failures(failures: List[str]) -> None:
    """Raise, or warn and leave the run at step 0, depending on FLUIDCR_STRICT_RESUME."""
    detail = "; ".join(failures)
    if _strict_resume():
        raise RuntimeError(
            f"FluidCR could not restore the checkpoint: {detail}. "
            "Training would continue from freshly initialised weights while "
            "reporting the saved step, so it is stopped here. Set "
            "FLUIDCR_STRICT_RESUME=0 to carry on from step 0 instead."
        )
    warn(
        f"checkpoint not restored: {detail}. Continuing from step 0 "
        "(FLUIDCR_STRICT_RESUME=0)."
    )


# Hyperparameters of each param group as the checkpoint saved them, set on the
# optimizer at restore time.
_SAVED_GROUPS_ATTR = "_fluidcr_saved_param_groups"


def _adopt_pending_scheduler_state(sched: Any) -> None:
    """Give *sched* the state the checkpoint saved for the scheduler in its position.

    Schedulers are matched by construction order, the way models and optimizers
    are matched by position. ``load_state_dict`` only writes the scheduler's own
    attributes, so the learning rate it was last on is pushed back onto the
    optimizer here -- that is the rate the first update after a restore uses.
    """
    if not _pending_scheduler_states:
        return
    state = _pending_scheduler_states.pop(0)
    sched.load_state_dict(state)
    last_lr = state.get("_last_lr")
    if last_lr:
        for group, lr in zip(sched.optimizer.param_groups, last_lr):
            group["lr"] = lr
        sched._last_lr = list(last_lr)
    # Constructing the scheduler stepped it once, which rewrote every
    # hyperparameter it schedules -- not only lr: OneCycleLR and CyclicLR also
    # cycle the momentum (betas[0] for Adam). The values the optimizer held
    # when it was saved are the ones its next update has to use.
    saved_groups = getattr(sched.optimizer, _SAVED_GROUPS_ATTR, None)
    if saved_groups:
        for group, hyper in zip(sched.optimizer.param_groups, saved_groups):
            group.update(hyper)
    log(f"Restored {type(sched).__qualname__} at last_epoch={sched.last_epoch}")


def _adopt_pending_scaler_state(scaler: Any) -> None:
    """Give *scaler* the scale the checkpoint saved for the scaler in its position.

    Without this an fp16 run restarts at ``init_scale`` and overflows its way
    back down, throwing away a few updates on every migration.
    """
    if not _pending_scaler_states:
        return
    state = _pending_scaler_states.pop(0)
    scaler.load_state_dict(state)
    log(f"Restored GradScaler at scale={state.get('scale')}")


def _try_load_checkpoint() -> None:
    """Load checkpoint if it exists (called once on first optimizer creation)."""
    global _checkpoint_loaded

    with _lock:
        if _checkpoint_loaded:
            return
        _checkpoint_loaded = True

    import torch

    # Read checkpoint -------------------------------------------------------
    # Recorded before the read: releasing the handover clears the variable that
    # says where the bytes came from, and a log line naming the wrong source is
    # worse than none when the handover is what is being debugged.
    origin = (
        "the Launcher's memory handover"
        if inherited_fd(RESUME_FD_ENV) is not None
        else checkpoint_path()
    )
    global _pending_checkpoint, _cached_checkpoint
    try:
        if _pending_checkpoint is not None:
            ckpt, _pending_checkpoint = _pending_checkpoint, None
            origin = "the notebook snapshot"
        elif _cached_checkpoint is not None:
            # Already deserialized by the epoch peek; origin is unchanged,
            # since it is still the handover or the file it came from.
            ckpt, _cached_checkpoint = _cached_checkpoint, None
        else:
            ckpt = _read_checkpoint()
    except Exception as exc:
        warn(f"failed to read checkpoint: {exc}")
        return
    finally:
        # Released on every path out of the read, not just the successful one.
        # The payload is fully deserialized into ``ckpt`` by this point, and the
        # Worker holds the last reference to the handover: returning without
        # closing it would pin the checkpoint in memory for the whole run, which
        # is precisely what a failed read does not need.
        release_checkpoint_handover()
    if ckpt is None:
        return

    _apply_checkpoint_payload(ckpt)
    log(f"Checkpoint resumed from {origin}")


def _apply_checkpoint_payload(ckpt: Dict[str, Any]) -> None:
    """Put the state in *ckpt* back on the objects this process has built.

    Models and optimizers exist by the time this runs. LR schedulers and grad
    scalers may not -- the HF Trainer builds its scaler before the optimizer
    and its scheduler after -- so each is given its state now if it exists and
    picks it up on construction otherwise.
    """
    global _pending_scheduler_states, _pending_scaler_states

    failures: List[str] = []

    # Sharded state (FSDP2 DTensors) is one rank's piece of every tensor, and
    # every rank's piece has the same shape: loading rank 2's shard on rank 3
    # succeeds and silently produces a different model. Refuse it instead.
    saved, here = ckpt.get("dist"), _dist_identity()
    if saved and _holds_sharded_state(ckpt) and saved != here:
        failures.append(
            f"the checkpoint holds the DTensor shards (FSDP2/tensor parallel) of rank {saved['rank']} of "
            f"{saved['world_size']}, but this process is "
            + (f"rank {here['rank']} of {here['world_size']}" if here else "not in a process group")
            + "; sharded state can only be restored onto the same rank and world size"
        )
        _report_restore_failures(failures)
        return

    # Restore models --------------------------------------------------------
    models = _root_models()
    for entry in ckpt.get("models", []):
        idx = entry["idx"]
        if idx < len(models):
            inner = _unwrap_model(models[idx])
            try:
                _load_model_state_dict(inner, entry["state_dict"], entry.get("format"))
                log(f"Restored model[{idx}] ({entry['cls']})")
            except Exception as exc:
                failures.append(f"model[{idx}] ({entry['cls']}): {exc}")
        else:
            failures.append(
                f"model[{idx}]: the checkpoint has it but only "
                f"{len(models)} root model(s) are tracked"
            )

    # Restore optimizers ----------------------------------------------------
    optimizers = _scoped_optimizers()
    for entry in ckpt.get("optimizers", []):
        idx = entry["idx"]
        if idx < len(optimizers):
            try:
                optimizers[idx].load_state_dict(entry["state_dict"])
            except Exception as exc:
                failures.append(f"optimizer[{idx}] ({entry['cls']}): {exc}")
                continue
            # Kept for a scheduler built after this point; see
            # _adopt_pending_scheduler_state.
            setattr(optimizers[idx], _SAVED_GROUPS_ATTR, [
                {k: v for k, v in group.items() if k != "params"}
                for group in entry["state_dict"].get("param_groups", [])
            ])
            try:
                # Placement only: the state is already restored, so a failure
                # here is not a reason to end the run.
                _move_optimizer_state_to_device(optimizers[idx])
            except Exception as exc:
                warn(f"optimizer[{idx}] state left on its saved device: {exc}")
            log(f"Restored optimizer[{idx}] ({entry['cls']})")
        else:
            failures.append(
                f"optimizer[{idx}]: the checkpoint has it but only "
                f"{len(optimizers)} optimizer(s) are tracked"
            )

    if failures:
        _report_restore_failures(failures)
        # Tolerated: the weights are whatever the script built, so the run is at
        # step 0. Claiming the saved step here is what turns a failed restore
        # into a job that silently retrains from scratch while reporting
        # progress it does not have.
        return

    # Restore step counts ---------------------------------------------------
    step_counts = ckpt.get("step_counts", [])
    for idx, count in enumerate(step_counts):
        if idx < len(optimizers):
            optimizers[idx]._fluidcr_step = count  # type: ignore[attr-defined]
            log(f"Optimizer[{idx}] resuming from global step {count}")

    # Epoch-mode: skip within the current epoch only. Otherwise step_counts are
    # optimizer steps; multiply by gradient_accumulation_steps to get the batch
    # count (for Hugging Face Trainer).
    apply_resume_position(
        ckpt,
        step_counts[0] * _gradient_accumulation_steps if step_counts else None,
    )

    # Schedulers and grad scalers -------------------------------------------
    # Which of the two exists yet depends on the framework: the HF Trainer
    # builds the scaler in its constructor (before the optimizer, so before
    # this runs) and the scheduler after it. Hand the state to whatever is
    # already there, and park the rest for _adopt_pending_* to pick up.
    _pending_scheduler_states = [e["state_dict"] for e in ckpt.get("lr_schedulers", [])]
    _pending_scaler_states = [e["state_dict"] for e in ckpt.get("grad_scalers", [])]
    for sched in _live_refs(_tracked_schedulers):
        _adopt_pending_scheduler_state(sched)
    for scaler in _live_refs(_tracked_scalers):
        _adopt_pending_scaler_state(scaler)

    for name, value in ckpt.get("extras", {}).items():
        provider = _state_providers.get(name)
        if provider is None:
            warn(f"checkpoint carries '{name}' state but nothing claims it")
            continue
        provider[1](value)

    # Restore RNG states ----------------------------------------------------
    rng = ckpt.get("rng_states")
    if rng:
        try:
            _restore_rng_states(rng)
            log("RNG states restored (torch/CUDA/Python/NumPy)")
        except Exception as exc:
            warn(f"RNG state restore failed: {exc}")


# ---------------------------------------------------------------------------
# GPU resource release
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Coordinated (distributed) checkpoint -- the optimizer-step rendezvous
# ---------------------------------------------------------------------------


def _device_for_optimizer(opt: Any) -> Any:
    """Where the rendezvous flag tensor lives.

    The process group's backend decides, not the optimizer's parameters. Under
    ``device_map="auto"`` the first parameter can sit on the host while the
    group is NCCL, and the all_reduce then raises on every optimizer step --
    swallowed by the caller, so the checkpoint request is simply never served
    and the job never parks.
    """
    return collective_device()


def _coordinate_checkpoint_request(device: Any, requested: bool) -> bool:
    """All-reduce (MAX) the per-rank "checkpoint requested" flag.

    Returns ``True`` on every rank iff *any* rank passed ``requested=True``.
    This is the one collective that makes coordinated checkpointing safe: it is
    issued at the optimizer-step boundary, so all ranks call it in the same
    order with the same shape -- it never races the in-flight DDP gradient
    all-reduce the way a signal-handler ``dist.barrier()`` did.

    Factored out (no CUDA-exit side effects) so it is unit-testable over gloo.
    """
    import torch
    import torch.distributed as dist

    flag = torch.tensor([1 if requested else 0], device=device, dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def _maybe_coordinated_checkpoint(opt: Any) -> None:
    """At each optimizer-step boundary, coordinate a manifest-driven action.

    Runs every step in distributed mode (the collective must be issued by every
    rank in lockstep). One tiny ``all_reduce(MAX)`` propagates the "coordinate
    now" trigger; when it fires, every rank reads the shared manifest and diverges
    by role:
      * target rank  -> save, free GPU, exit(99)   (full checkpoint if all ranks
                                                     are targets)
      * survivor     -> pause, keep VRAM, rebuild NCCL + DDP
    The manifest (not the signal) decides roles, so any number of targets is
    handled without a signalling race.
    """
    global _saving_as_partial_target
    import fluidcr
    from fluidcr import deepspeed_integration

    # A DeepSpeed engine steps its optimizer from inside engine.step(); the
    # boundary is engine.step() returning (see fluidcr.deepspeed_integration).
    if deepspeed_integration.owns_checkpoint():
        return

    if not fluidcr.distributed_checkpoint_enabled():
        return

    import torch.distributed as dist

    from fluidcr import ray_integration

    # A Ray worker's request arrives through its background thread
    # (ray_integration._watch_for_request), which sets the same flag.
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        # A single process: no peer to agree with, the step boundary is enough.
        # Ray Train builds a process group even for one worker; skipping the
        # all-reduce there keeps NCCL from being initialised just for this.
        if fluidcr.checkpoint_requested():
            log("Checkpoint at the optimizer-step boundary.")
            fluidcr.perform_checkpoint_and_exit(_active_backend_for_exit())
        return

    # Every rank is here, in lockstep: a restored one, a survivor that rebuilt
    # in place, and one that found no checkpoint at all. The only point in the
    # run where they can be compared without blocking on a peer that is not
    # coming (see check_resume_consensus_once).
    check_resume_consensus_once(opt)

    device = _device_for_optimizer(opt)
    try:
        pending = _coordinate_checkpoint_request(device, fluidcr.checkpoint_requested())
    except Exception as exc:
        warn(f"checkpoint coordination all-reduce failed: {exc}")
        return

    if not pending:
        return

    if ray_integration.is_ray_process():
        # Ray Train restarts the whole worker group, so every rank is a target.
        log("Coordinated checkpoint: all Ray ranks reached the step boundary together.")
        fluidcr.perform_checkpoint_and_exit(_active_backend_for_exit())
        return

    from fluidcr.distributed import (
        _MANIFEST_WAIT_SECONDS,
        is_full,
        rank_is_target,
        read_migration_targets,
        survivor_pause_and_rebuild,
    )

    # The all-reduce already established that a round is pending, so the manifest
    # exists by construction -- any failure to see it is a stale directory lookup on
    # this node's NFS client, not an absent file. Waiting is the correct answer;
    # guessing "all" would make a rank on another node drop VRAM it should keep.
    targets = read_migration_targets(wait_seconds=_MANIFEST_WAIT_SECONDS)
    if isinstance(targets, list) and not targets:
        warn("Migration triggered but manifest target list is empty -- no-op.")
        # This rank rendezvoused and will keep training, not exit -- so if it was
        # the signalled rank, disarm the watchdog before it force-exits us.
        fluidcr.cancel_checkpoint_watchdog()
        fluidcr.clear_migration_flags()
        return

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    if rank_is_target(rank, targets):
        # The request may have reached another node only: the launcher process
        # above this rank (torchrun) must wait for its exit, not fail on it.
        from fluidcr import agent

        agent.notify_parent()
        if is_full(targets, world_size):
            log("Coordinated full checkpoint: this rank saves and exits.")
        else:
            _saving_as_partial_target = True
            log(f"Partial migration: rank {rank} is a target -- save, free GPU, exit.")
        fluidcr.perform_checkpoint_and_exit(_active_backend_for_exit())
        return

    # Survivor: this rank parks for an unbounded time keeping its VRAM. If it was
    # the rank that received SIGUSR1, its watchdog would otherwise force-exit it
    # after the timeout -- disarm it now that we have safely rendezvoused.
    fluidcr.cancel_checkpoint_watchdog()
    log(f"Partial migration: rank {rank} is a survivor -- pause and rebuild NCCL.")
    survivor_pause_and_rebuild()


def _active_backend_for_exit() -> Any:
    """The registered backend instance used to save before exit."""
    from fluidcr.backends import get_active

    return get_active()


def _release_gpu() -> None:
    """Best-effort CUDA teardown before exit.

    The weights are not moved to the host. The only caller exits the process
    moments later (``perform_checkpoint_and_exit``), so a device-to-host pass
    over every parameter would be copied and then freed unread -- half a second
    for a 0.5B model, and proportionally more for an LLM, spent inside the
    window the checkpoint watchdog is counting. What CRIU needs is that no
    surviving process holds an NVIDIA device file, which the exit itself
    provides; see fluidcr._gpu and the same choice in the DeepSpeed backend.
    """
    import torch

    if not torch.cuda.is_available():
        return

    try:
        torch.cuda.synchronize()
    except Exception:
        pass

    try:
        torch.cuda.empty_cache()
    except Exception:
        pass

    try:
        torch.cuda.synchronize()
    except Exception:
        pass

    log("GPU resources released.")


# ---------------------------------------------------------------------------
# Monkey-patching
# ---------------------------------------------------------------------------


# Whether an optimizer's update is being held open for its scheduler, and
# whether its scheduler was seen not to step per update (a per-epoch schedule,
# say) and so must never be waited for again, are recorded on the optimizer
# itself: keying them by id() would let a later optimizer inherit them when the
# interpreter reuses the address.
_HOLD_ATTR = "_fluidcr_scheduler_hold"
_NO_HOLD_ATTR = "_fluidcr_no_scheduler_hold"
# Set while the coordinated rendezvous of the last update waits for the
# scheduler (see _counted_step): every rank defers it the same way, since the
# hold decision depends only on step counts the ranks share.
_RENDEZVOUS_ATTR = "_fluidcr_rendezvous_pending"


def _schedulers_of(opt: Any) -> List[Any]:
    return [s for s in _live_refs(_tracked_schedulers) if getattr(s, "optimizer", None) is opt]


def _hold_for_scheduler(opt: Any) -> None:
    """Keep the update open while *opt*'s scheduler is a step behind it.

    A hand-written loop writes ``opt.step()`` then ``sched.step()``. Between
    the two the optimizer has taken one more step than the scheduler, and a
    checkpoint saved there resumes on a learning rate that is permanently one
    step stale. Nothing is held when no scheduler follows this optimizer.
    """
    if getattr(opt, _NO_HOLD_ATTR, False):
        return
    behind = [
        s for s in _schedulers_of(opt)
        if getattr(s, "last_epoch", None) is not None
        and s.last_epoch < getattr(opt, "_fluidcr_step", 0)
    ]
    if not behind:
        return
    _safepoint.enter_update()
    setattr(opt, _HOLD_ATTR, True)


def _release_scheduler_hold(opt: Any, stepped: bool = True) -> None:
    """Drop the hold taken for *opt*, if one is outstanding.

    *stepped* is False when the release is the next optimizer step forcing it
    rather than the scheduler arriving: this loop does not advance its
    scheduler once per update, so waiting for it would hold every checkpoint of
    an epoch. It is not waited for again.
    """
    if not getattr(opt, _HOLD_ATTR, False):
        return
    setattr(opt, _HOLD_ATTR, False)
    if not stepped:
        setattr(opt, _NO_HOLD_ATTR, True)
        log("scheduler for this optimizer does not step every update; "
            "checkpoints will not wait for it", level="DEBUG")
    _safepoint.exit_update()


def _release_scheduler_holds_for(sched: Any) -> None:
    """The scheduler stepped: whatever optimizer was waiting on it is complete."""
    opt = getattr(sched, "optimizer", None)
    if opt is not None:
        _release_scheduler_hold(opt)


def _install_step_counter(opt: Any) -> None:
    """Per-instance step() wrapper that counts optimizer steps in ``_fluidcr_step``."""
    _orig_step = opt.step

    # Must remain a bound method: PyTorch LRScheduler (LambdaLR, etc.) uses
    # optimizer.step.__func__ when wrapping step; assigning a plain function
    # breaks with AttributeError on newer torch.
    def _counted_step(o: Any, *a: Any, **kw: Any) -> Any:
        global _training_thread
        _training_thread = threading.get_ident()
        if getattr(o, _RENDEZVOUS_ATTR, False):
            # The previous update's rendezvous waited for a scheduler that did
            # not step (it is not a per-update schedule): meet here instead,
            # before this update changes anything.
            _release_scheduler_hold(o, stepped=False)
            setattr(o, _RENDEZVOUS_ATTR, False)
            _maybe_coordinated_checkpoint(o)
        _safepoint.enter_update()
        global _batches_at_last_update
        _release_scheduler_hold(o, stepped=False)
        try:
            result = _orig_step(*a, **kw)
            o._fluidcr_step += 1
            # The run's data position: the batches that went into the update
            # that just completed, whatever number of them there were.
            _batches_at_last_update = _batches_consumed
            _hold_for_scheduler(o)
        finally:
            # Serves a checkpoint requested during this step (one process).
            _safepoint.exit_update()
        # Coordinated-checkpoint rendezvous: a lockstep point across all
        # ranks where the backward all-reduce is done and no training
        # collective is in flight (no-op unless FLUIDCR_DISTRIBUTED=1).
        # While the scheduler is still a step behind, the update is not
        # complete: a rank saved here resumes with its LR one step stale,
        # while a survivor goes on to step its scheduler. The rendezvous then
        # happens in LRScheduler.step instead.
        if getattr(o, _HOLD_ATTR, False):
            setattr(o, _RENDEZVOUS_ATTR, True)
        else:
            _maybe_coordinated_checkpoint(o)
        return result

    opt.step = types.MethodType(_counted_step, opt)


def adopt_optimizer(opt: Any) -> None:
    """Track an optimizer that was unpickled rather than constructed.

    ``Optimizer.__setstate__`` does not run the patched ``__init__``, so the
    step counter and the tracking reference have to be put back by hand. The
    count itself survives in ``_fluidcr_step`` when the pickler stored it.
    """
    _tracked_optimizers.append(weakref.ref(opt))
    if not hasattr(opt, "_fluidcr_step"):
        opt._fluidcr_step = 0
    _install_step_counter(opt)


def _apply_patches(_module: Any) -> None:
    """Wrap ``nn.Module.__init__`` and ``optim.Optimizer.__init__``."""
    global _patched

    with _lock:
        if _patched:
            return
        _patched = True

    import torch
    import torch.nn as nn
    import torch.optim as optim

    # Some virtual-GPU shims (e.g. HAMi's libvgpu.so loaded via LD_PRELOAD)
    # install their own SIGUSR1 handler when CUDA initialises, which silently
    # overrides the one FluidCR registered before ``import torch``.  Re-install
    # the FluidCR handler after torch has been imported so it always wins.
    try:
        import signal as _signal
        from fluidcr import _sigusr1_handler as _fluidcr_handler  # noqa: WPS433

        if hasattr(_signal, "SIGUSR1"):
            _signal.signal(_signal.SIGUSR1, _fluidcr_handler)
    except Exception as exc:  # pragma: no cover - defensive
        log(f"Could not re-install signal handlers: {exc}", level="DEBUG")

    # -- torch.distributed.init_process_group (generation-scoped rendezvous) --
    # A migration target comes back as a brand-new process and calls
    # init_process_group itself, while survivors rebuild in place.  Both must land
    # on the same store key namespace for the round, and it must not be the
    # namespace of the communicator that was just destroyed -- see
    # fluidcr.distributed.generation_scoped_store for why reusing it makes NCCL
    # bootstrap against a dead socket.
    import torch.distributed as _dist

    _original_init_pg = _dist.init_process_group

    @functools.wraps(_original_init_pg)
    def _patched_init_process_group(*args: Any, **kwargs: Any) -> Any:
        from fluidcr.distributed import scope_init_process_group_kwargs

        try:
            kwargs = scope_init_process_group_kwargs(args, kwargs)
        except Exception as exc:  # pragma: no cover - defensive
            warn(f"could not scope rendezvous to the migration generation: {exc}")
        return _original_init_pg(*args, **kwargs)

    _dist.init_process_group = _patched_init_process_group  # type: ignore[assignment]

    # -- nn.Module.__init__ -------------------------------------------------
    _original_module_init = nn.Module.__init__

    @functools.wraps(_original_module_init)
    def _patched_module_init(self: nn.Module, *args: Any, **kwargs: Any) -> None:
        _original_module_init(self, *args, **kwargs)
        _tracked_models.append(weakref.ref(self))

    nn.Module.__init__ = _patched_module_init  # type: ignore[method-assign]

    # -- DistributedDataParallel.__init__ (record for survivor rebuild) ------
    import torch.nn.parallel as _parallel

    _DDP = _parallel.DistributedDataParallel
    _original_ddp_init = _DDP.__init__

    @functools.wraps(_original_ddp_init)
    def _patched_ddp_init(self: Any, module: Any, *args: Any, **kwargs: Any) -> None:
        _original_ddp_init(self, module, *args, **kwargs)
        from fluidcr.distributed import record_ddp

        record_ddp(self, args, kwargs)

    _DDP.__init__ = _patched_ddp_init  # type: ignore[method-assign]

    # -- optim.Optimizer.__init__ -------------------------------------------
    _original_optimizer_init = optim.Optimizer.__init__

    @functools.wraps(_original_optimizer_init)
    def _patched_optimizer_init(
        self: optim.Optimizer, *args: Any, **kwargs: Any
    ) -> None:
        _original_optimizer_init(self, *args, **kwargs)

        # Built by a DeepSpeed engine: the engine saves and restores it.
        from fluidcr import deepspeed_integration

        if deepspeed_integration.constructing_engine():
            return

        _tracked_optimizers.append(weakref.ref(self))

        self._fluidcr_step = 0  # type: ignore[attr-defined]
        _install_step_counter(self)

        # A Ray training worker announces itself to the driver (no-op elsewhere).
        from fluidcr import ray_integration

        global _training_thread
        _training_thread = threading.get_ident()
        ray_integration.register_training_worker()

        # Auto-resume on first optimizer creation
        _try_load_checkpoint()

    optim.Optimizer.__init__ = _patched_optimizer_init  # type: ignore[method-assign]

    # -- lr_scheduler.LRScheduler.__init__ ----------------------------------
    # Every stock scheduler routes through this base constructor, and all of
    # them call it last, so the instance is complete by the time the saved
    # state is applied.
    _LRScheduler = optim.lr_scheduler.LRScheduler
    _original_scheduler_init = _LRScheduler.__init__

    @functools.wraps(_original_scheduler_init)
    def _patched_scheduler_init(self: Any, *args: Any, **kwargs: Any) -> None:
        _original_scheduler_init(self, *args, **kwargs)
        _tracked_schedulers.append(weakref.ref(self))
        _adopt_pending_scheduler_state(self)

    _LRScheduler.__init__ = _patched_scheduler_init  # type: ignore[method-assign]

    _original_scheduler_step = _LRScheduler.step

    @functools.wraps(_original_scheduler_step)
    def _patched_scheduler_step(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = _original_scheduler_step(self, *args, **kwargs)
        # The update its optimizer took is now fully recorded. May not return:
        # this is where a request made during the update is served.
        _release_scheduler_holds_for(self)
        opt = getattr(self, "optimizer", None)
        if opt is not None and getattr(opt, _RENDEZVOUS_ATTR, False):
            setattr(opt, _RENDEZVOUS_ATTR, False)
            _maybe_coordinated_checkpoint(opt)
        return result

    _LRScheduler.step = _patched_scheduler_step  # type: ignore[method-assign]

    # -- amp.GradScaler.__init__ --------------------------------------------
    _GradScaler = torch.amp.GradScaler
    _original_scaler_init = _GradScaler.__init__

    @functools.wraps(_original_scaler_init)
    def _patched_scaler_init(self: Any, *args: Any, **kwargs: Any) -> None:
        _original_scaler_init(self, *args, **kwargs)
        if not self.is_enabled():
            return
        _tracked_scalers.append(weakref.ref(self))
        _adopt_pending_scaler_state(self)

    _GradScaler.__init__ = _patched_scaler_init  # type: ignore[method-assign]

    if os.environ.get("FLUIDCR_DISABLE_DATALOADER_PATCH", "").strip().lower() in {"1", "true", "yes"}:
        log("FLUIDCR_DISABLE_DATALOADER_PATCH set; leaving DataLoader iteration unmodified.", level="INFO")
    else:
        try:
            from torch.utils.data import DataLoader

            _install_dataloader_patch(DataLoader)
        except Exception as exc:  # pragma: no cover - defensive
            warn(f"could not patch DataLoader iteration: {exc}")

    try:
        from fluidcr._hook import install_hook

        install_hook("torch.distributed.tensor.parallel", _patch_tensor_parallel)
    except Exception as exc:  # pragma: no cover - defensive
        warn(f"could not patch tensor parallel: {exc}")

    try:
        from fluidcr._hook import install_hook

        install_hook("torch.distributed.pipelining.schedules", _patch_pipeline_schedules)
        install_hook("torch.distributed.pipelining.stage", _patch_pipeline_stage)
    except Exception as exc:  # pragma: no cover - defensive
        warn(f"could not patch pipeline parallel: {exc}")

    log("Patches applied -- tracking torch.nn.Module & torch.optim.Optimizer")


# ---------------------------------------------------------------------------
# Backend class
# ---------------------------------------------------------------------------


class PyTorchBackend(AbstractBackend):
    """FluidCR backend for PyTorch."""

    @property
    def name(self) -> str:
        return "pytorch"

    @property
    def target_module(self) -> str:
        return "torch"

    def apply_patches(self, module: Any) -> None:
        _apply_patches(module)

    def save_checkpoint(self, path: str) -> None:
        _save_checkpoint(path)

    def load_checkpoint(self, path: str) -> None:
        _try_load_checkpoint()

    def release_gpu(self) -> None:
        _release_gpu()

    def global_step(self, optimizer: Any = None) -> int:
        if optimizer is not None:
            return getattr(optimizer, "_fluidcr_step", 0)
        live = _live_refs(_tracked_optimizers)
        return getattr(live[0], "_fluidcr_step", 0) if live else 0

    def set_steps_per_epoch(self, n: int) -> None:
        set_steps_per_epoch(n)

    def start_epoch(self) -> int:
        return start_epoch()

    def estimated_checkpoint_bytes(self) -> int:
        return estimated_checkpoint_bytes()

    def is_active(self) -> bool:
        return "torch" in sys.modules


# ---------------------------------------------------------------------------
# Auto-register
# ---------------------------------------------------------------------------

register(PyTorchBackend())
