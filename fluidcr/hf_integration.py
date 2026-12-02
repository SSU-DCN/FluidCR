"""
fluidcr.hf_integration -- Transparent Hugging Face Trainer integration.

When transformers.trainer is imported, patches the Trainer class so that:
- FluidCRProgressCallback replaces the default ProgressCallback, and restores
  TrainerState -- step, epoch, loss history, best metric -- after a migration
- gradient_accumulation_steps is set for correct batch skip on resume
- the saved epoch reaches _init_training_state, so the epoch loop resumes

The LR scheduler and the AMP grad scaler are not handled here: the PyTorch
backend saves and restores their state_dicts, which is exact for every
scheduler rather than only for the closed-form ones.

No changes to user training scripts are required.
Disable with FLUIDCR_DISABLE_HF_INTEGRATION=1, and add get_fluidcr_callback()
by hand if you still want the progress and state restore.
"""

import functools
import os
import weakref
from typing import Any, Optional

from fluidcr._config import log, warn
from fluidcr._hook import install_hook

# The Trainer currently running, and the TrainerState a restore is holding for
# it. The state cannot be applied where the checkpoint is read (that happens
# inside Optimizer.__init__, before the Trainer has built its state), so it
# waits here until on_train_begin.
_active_trainer: Optional[Any] = None
_pending_trainer_state: Optional[dict] = None

# What a Trainer knows about a run that the weights do not carry. Fields absent
# from a given transformers version are simply skipped.
_TRAINER_STATE_FIELDS = (
    "global_step",
    "epoch",
    "log_history",
    "total_flos",
    "num_input_tokens_seen",
    "best_metric",
    "best_model_checkpoint",
    "best_global_step",
)


def collect_trainer_state() -> Optional[dict]:
    """The running Trainer's state, or None when no Trainer is training."""
    trainer = _active_trainer() if _active_trainer is not None else None
    state = getattr(trainer, "state", None)
    if state is None:
        return None
    collected = {
        field: getattr(state, field)
        for field in _TRAINER_STATE_FIELDS
        if hasattr(state, field)
    }
    # _globalstep_last_logged is deliberately not saved: whatever it was, the
    # restore has to set it to the restored step (see adopt_trainer_state).
    collected["_total_loss_scalar"] = getattr(trainer, "_total_loss_scalar", 0.0)
    return collected


def park_trainer_state(state: dict) -> None:
    """Hold *state* until the Trainer that will use it reaches on_train_begin."""
    global _pending_trainer_state
    _pending_trainer_state = state


def adopt_trainer_state(saved: dict, trainer: Any) -> None:
    """Put *saved* back on *trainer*, so the run continues its own history.

    Without this the loss curve restarts empty and the first loss logged after
    a restore is divided by the whole run instead of by the logging interval.
    """
    global _pending_trainer_state

    state = trainer.state
    for field in _TRAINER_STATE_FIELDS:
        if field in saved and hasattr(state, field):
            setattr(state, field, saved[field])
    # Always the restored step, never the saved value. The running loss HF
    # divides by this is a local of the training loop, so it restarts at zero
    # in the new process; carrying a stale denominator over makes the first
    # loss logged after a restore a fraction of the real one.
    trainer._globalstep_last_logged = state.global_step
    trainer._total_loss_scalar = saved.get("_total_loss_scalar", 0.0)
    _pending_trainer_state = None
    log("Restored TrainerState (global_step=%s, %d log entries)"
        % (state.global_step, len(getattr(state, "log_history", []) or [])))


def _report_epoch_from_data_position(state: Any) -> None:
    """Set ``state.epoch`` from the batches the run has consumed.

    The Trainer recomputes it every step as ``epoch + (step + 1) /
    steps_in_epoch``, where ``step`` counts batches *in this process*. After a
    migration that count starts over, so a run half an epoch in reports a
    quarter. FluidCR already counts the batches the run has consumed in total,
    which is what an epoch position means.
    """
    try:
        from fluidcr.backends import pytorch as _pt

        per_epoch = _pt._steps_per_epoch
        consumed = _pt._batches_consumed
        if per_epoch:
            state.epoch = consumed / per_epoch
    except Exception:
        pass


def _register_state_provider() -> None:
    """Have the PyTorch backend carry the TrainerState in its checkpoint."""
    try:
        from fluidcr.backends import pytorch as _pt
    except ImportError:  # pragma: no cover - torch not installed
        return
    _pt.register_state_provider(
        "hf_trainer_state", collect_trainer_state, park_trainer_state
    )


def _get_fluidcr_progress_callback():
    """Build FluidCRProgressCallback (lazy to avoid importing transformers at module load)."""
    try:
        from tqdm.auto import tqdm
        from transformers import ProgressCallback
    except ImportError:
        return None

    class FluidCRProgressCallback(ProgressCallback):
        """ProgressCallback that initializes bar and HF state at FluidCR-restored step.

        Also holds the step open across its bookkeeping. FluidCR's safepoint
        covers the inside of optimizer.step(), but the Trainer advances the LR
        scheduler and state.global_step after that call returns. A checkpoint
        request arriving in between would be saved with an optimizer one step
        ahead of its scheduler and of the step counter, so the hold runs from
        just before the optimizer step to the end of the step's bookkeeping.
        """

        _holding = False

        def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            from fluidcr import _safepoint

            _safepoint.enter_update()
            self._holding = True
            return control

        def _release(self) -> None:
            from fluidcr import _safepoint

            if self._holding:
                self._holding = False
                # May not return: this is where a request that arrived during
                # the step is served, now that the step is fully recorded.
                _safepoint.exit_update()

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            control = super().on_step_end(args, state, control, **kwargs)
            _report_epoch_from_data_position(state)
            self._release()
            return control

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            # A step that ended by raising never reached on_step_end; the hold
            # must not outlive training, or no checkpoint could ever be served.
            self._release()
            return super().on_train_end(args, state, control, **kwargs)

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            from fluidcr import global_step

            step = global_step()
            trainer = getattr(self, "trainer", None)
            if step > 0:
                # Sync Trainer global_step with FluidCR optimizer step. The LR
                # scheduler is not touched here: the PyTorch backend saves and
                # restores its state_dict, which is exact for every scheduler
                # rather than only for the closed-form ones.
                state.global_step = step

                try:
                    from fluidcr.backends import pytorch as _pt

                    steps_per_epoch = getattr(_pt, "_steps_per_epoch", None) or 0
                    grad_accum = getattr(_pt, "_gradient_accumulation_steps", 1) or 1
                    if steps_per_epoch > 0:
                        # HF's TrainerState.epoch is a float like 3.4
                        state.epoch = (step * grad_accum) / steps_per_epoch
                except Exception:
                    pass

                log("Restored Trainer state.global_step = %d" % step)
            elif _pending_trainer_state is None:
                # Not resuming: this run's data position starts at zero, even
                # if an earlier run in this process left a count behind.
                try:
                    from fluidcr.backends import pytorch as _pt

                    _pt.start_data_position()
                except Exception:
                    pass
                log("FluidCRProgressCallback: fresh run (global_step=0)", level="DEBUG")

            if trainer is not None and _pending_trainer_state is not None:
                adopt_trainer_state(_pending_trainer_state, trainer)
                state.global_step = trainer.state.global_step

            if state.is_world_process_zero:
                self.training_bar = tqdm(
                    total=state.max_steps,
                    initial=state.global_step,
                    dynamic_ncols=True,
                )
            self.current_step = state.global_step
            return control

    return FluidCRProgressCallback


def get_fluidcr_callback() -> Any:
    """The callback that restores Trainer progress after a FluidCR restore.

    Normally not needed: Trainer is patched on import and installs this itself.
    Use it when that was turned off with FLUIDCR_DISABLE_HF_INTEGRATION=1 and
    the script adds the callback by hand.
    """
    callback_cls = _get_fluidcr_progress_callback()
    if callback_cls is None:
        raise ImportError("transformers and tqdm are required for get_fluidcr_callback()")
    return callback_cls()


def _apply_trainer_patches(trainer_module: Any) -> None:
    """Patch Trainer for FluidCR: callback, gradient accumulation, epoch-mode resume."""
    Trainer = getattr(trainer_module, "Trainer", None)
    if Trainer is None:
        return

    _original_init = Trainer.__init__
    _original_init_training_state = getattr(Trainer, "_init_training_state", None)
    _original_set_initial_values = getattr(Trainer, "set_initial_training_values", None)
    if _original_init_training_state is None or _original_set_initial_values is None:
        warn(
            "this transformers version has no Trainer._init_training_state / "
            "set_initial_training_values, so FluidCR cannot restore the Trainer's "
            "progress; checkpointing still works but the resumed run reports step 0"
        )
        return

    @functools.wraps(_original_init)
    def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        _original_init(self, *args, **kwargs)
        try:
            from fluidcr import set_gradient_accumulation_steps
            from fluidcr.hf_integration import _get_fluidcr_progress_callback

            global _active_trainer
            _active_trainer = weakref.ref(self)
            _register_state_provider()

            args_obj = getattr(self, "args", None)
            if args_obj is not None and hasattr(args_obj, "gradient_accumulation_steps"):
                set_gradient_accumulation_steps(args_obj.gradient_accumulation_steps)

            fluidcr_cb = _get_fluidcr_progress_callback()
            if fluidcr_cb is not None and hasattr(self, "callback_handler"):
                callbacks = getattr(self.callback_handler, "callbacks", [])
                new_callbacks = [
                    cb for cb in callbacks
                    if type(cb).__name__ != "ProgressCallback"
                ]
                new_callbacks.append(fluidcr_cb())
                self.callback_handler.callbacks = new_callbacks

                # Give callbacks a back-reference to the Trainer.
                # Transformers' callbacks don't always store this themselves,
                # and the restore needs it to put TrainerState back.
                for cb in self.callback_handler.callbacks:
                    try:
                        setattr(cb, "trainer", self)
                    except Exception:
                        pass
        except Exception as exc:
            # Loud on purpose: without this patch the run still checkpoints,
            # but it resumes with the progress bar and TrainerState at zero and
            # with gradient_accumulation_steps unset, which is a wrong batch
            # position rather than an obvious failure.
            warn(f"Hugging Face Trainer integration not installed: {exc}")

    @functools.wraps(_original_set_initial_values)
    def _patched_set_initial_values(self: Any, args_obj: Any, dataloader: Any) -> tuple:
        # The epoch length, from the dataloader the Trainer has already built.
        #
        # It has to be the *training* loader and it has to be known before the
        # first checkpoint: _note_dataloader_iteration would otherwise take it
        # from whichever loader is iterated first, which is the eval one when
        # eval_on_start is set. Reading it here costs nothing -- calling
        # get_train_dataloader() again would build a second sampler, collator
        # and worker pool on every run.
        try:
            from fluidcr.backends import pytorch as _pt

            if _pt._steps_per_epoch is None and hasattr(dataloader, "__len__"):
                _pt.set_steps_per_epoch(len(dataloader))
                log("FluidCR: steps_per_epoch=%d from the train dataloader" % len(dataloader),
                    level="DEBUG")
        except Exception:
            pass
        return _original_set_initial_values(self, args_obj, dataloader)

    @functools.wraps(_original_init_training_state)
    def _patched_init_training_state(
        self: Any, max_steps: Any, num_update_steps_per_epoch: Any,
        num_train_epochs: Any, resume_from_checkpoint: Any, trial: Any
    ) -> tuple:
        result = _original_init_training_state(
            self, max_steps, num_update_steps_per_epoch,
            num_train_epochs, resume_from_checkpoint, trial
        )
        epochs_trained, steps_trained_in_current_epoch = result
        # When not using HF resume, peek FluidCR checkpoint for epoch-mode (e.g. vit-resnet)
        if resume_from_checkpoint is None:
            try:
                from fluidcr.backends import pytorch as _pt
                peeked = _pt.peek_checkpoint_epoch_resume()
                if peeked is not None:
                    epochs_trained, steps_trained_in_current_epoch = peeked
                    log("FluidCR epoch-mode resume: epochs_trained=%d, steps_in_epoch=%d" % (epochs_trained, steps_trained_in_current_epoch))
            except ImportError:
                pass
        return (epochs_trained, steps_trained_in_current_epoch)

    Trainer.__init__ = _patched_init  # type: ignore[method-assign]
    Trainer._init_training_state = _patched_init_training_state  # type: ignore[method-assign]
    Trainer.set_initial_training_values = _patched_set_initial_values  # type: ignore[method-assign]
    log("FluidCR: Trainer patched for transparent checkpoint resume", level="DEBUG")


def _maybe_install_hf_hook() -> None:
    """Install import hook for transformers.trainer (no-op if transformers not installed)."""
    try:
        import importlib.util
        spec = importlib.util.find_spec("transformers")
        if spec is not None:
            install_hook("transformers.trainer", _apply_trainer_patches)
    except ImportError:
        pass


# Install hook when this module is loaded (transformers may not be imported yet).
if os.environ.get("FLUIDCR_DISABLE_HF_INTEGRATION", "").strip().lower() not in ("1", "true", "yes"):
    _maybe_install_hf_hook()
