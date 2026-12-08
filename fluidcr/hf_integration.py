"""
fluidcr.hf_integration -- Transparent Hugging Face Trainer integration.

When transformers.trainer is imported, patches the Trainer class so that:
- FluidCRProgressCallback replaces the default ProgressCallback (resume-aware progress bar)
- gradient_accumulation_steps is set for correct batch skip on resume

No changes to user training scripts are required.
Disable with FLUIDCR_DISABLE_HF_INTEGRATION=1.
"""

import functools
import os
from typing import Any

from fluidcr._config import log
from fluidcr._hook import install_hook


def _get_fluidcr_progress_callback():
    """Build FluidCRProgressCallback (lazy to avoid importing transformers at module load)."""
    try:
        from tqdm.auto import tqdm
        from transformers import ProgressCallback
    except ImportError:
        return None

    class FluidCRProgressCallback(ProgressCallback):
        """ProgressCallback that initializes bar and HF state at FluidCR-restored step."""

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            from fluidcr import global_step

            step = global_step()
            if step > 0:
                # Sync Trainer global_step with FluidCR optimizer step
                state.global_step = step

                # Try to set state.epoch and LR scheduler to match the resumed step
                try:
                    from fluidcr.backends import pytorch as _pt

                    steps_per_epoch = getattr(_pt, "_steps_per_epoch", None) or 0
                    grad_accum = getattr(_pt, "_gradient_accumulation_steps", 1) or 1
                    if steps_per_epoch > 0:
                        total_batches = step * grad_accum
                        # HF's TrainerState.epoch is a float like 3.4
                        state.epoch = total_batches / steps_per_epoch

                    # Fast-forward LR scheduler if available
                    trainer = getattr(self, "trainer", None)
                    sched = getattr(trainer, "lr_scheduler", None) if trainer is not None else None
                    if sched is not None and hasattr(sched, "last_epoch"):
                        try:
                            sched.last_epoch = step - 1
                            sched.step()
                        except Exception:
                            pass
                except Exception:
                    # Best-effort only; never break training if this fails.
                    pass

                log("Restored Trainer state.global_step = %d" % step)
            else:
                log("FluidCRProgressCallback: fresh run (global_step=0)", level="DEBUG")

            if state.is_world_process_zero:
                self.training_bar = tqdm(
                    total=state.max_steps,
                    initial=state.global_step,
                    dynamic_ncols=True,
                )
            self.current_step = state.global_step
            return control

    return FluidCRProgressCallback


def _apply_trainer_patches(trainer_module: Any) -> None:
    """Patch Trainer for FluidCR: callback, gradient accumulation, epoch-mode resume."""
    Trainer = getattr(trainer_module, "Trainer", None)
    if Trainer is None:
        return

    _original_init = Trainer.__init__
    _original_init_training_state = getattr(Trainer, "_init_training_state", None)
    if _original_init_training_state is None:
        return

    @functools.wraps(_original_init)
    def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        _original_init(self, *args, **kwargs)
        try:
            from fluidcr import set_gradient_accumulation_steps
            from fluidcr.hf_integration import _get_fluidcr_progress_callback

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
                # but we need it to fast-forward lr_scheduler on resume.
                for cb in self.callback_handler.callbacks:
                    try:
                        setattr(cb, "trainer", self)
                    except Exception:
                        pass
        except Exception as exc:
            log("FluidCR HF integration skipped: %s" % exc, level="DEBUG")

    @functools.wraps(_original_init_training_state)
    def _patched_init_training_state(
        self: Any, max_steps: Any, num_update_steps_per_epoch: Any,
        num_train_epochs: Any, resume_from_checkpoint: Any, trial: Any
    ) -> tuple:
        # Ensure steps_per_epoch is set for epoch-mode checkpoint (Trainer uses iter(), not enumerate)
        try:
            from fluidcr.backends import pytorch as _pt
            if _pt._steps_per_epoch is None:
                try:
                    dl = self.get_train_dataloader()
                    if hasattr(dl, "__len__"):
                        _pt.set_steps_per_epoch(len(dl))
                        log("FluidCR: set steps_per_epoch=%d from train dataloader" % len(dl), level="DEBUG")
                except Exception:
                    pass
        except ImportError:
            pass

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
