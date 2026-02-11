"""
HeGM -- Heterogeneous GPU Migration Framework.

Importing this package:
    1. Registers the SIGUSR1 signal handler.
    2. Installs PEP-451 import hooks for every registered backend
       (PyTorch today, TensorFlow in the future).
    3. Exposes the public API: :func:`global_step`.

Usage in training scripts::

    try:
        from hegm import global_step
    except ImportError:
        global_step = lambda: 0

    step = global_step()   # resumes from checkpoint, or 0
"""

import signal
import sys
from typing import Any

from hegm._config import CHECKPOINT_PATH, EXIT_CODE, log, warn
from hegm._hook import install_hook
from hegm.backends import get_active, get_backends

# Re-import all built-in backends so they auto-register.
import hegm.backends.pytorch  # noqa: F401

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def global_step(optimizer: Any = None) -> int:
    """Return the current global training step.

    Parameters
    ----------
    optimizer : optional
        If omitted, returns the step count of the **first** tracked
        optimizer (covers the single-optimizer common case).

    Returns
    -------
    int
        Number of ``optimizer.step()`` calls completed so far.
        Returns ``0`` on a fresh run (no checkpoint).
    """
    backend = get_active()
    if backend is None:
        return 0
    return backend.global_step(optimizer)


# ---------------------------------------------------------------------------
# SIGUSR1 signal handler
# ---------------------------------------------------------------------------


def _sigusr1_handler(signum: int, frame: Any) -> None:
    """Save checkpoint via the active backend, then ``sys.exit(EXIT_CODE)``."""
    backend = get_active()

    if backend is None:
        log("SIGUSR1 received but no ML framework imported -- nothing to save.")
        sys.exit(EXIT_CODE)

    log("SIGUSR1 received. Saving checkpoint...")
    try:
        backend.save_checkpoint(CHECKPOINT_PATH)
    except Exception as exc:
        warn(f"Error saving checkpoint: {exc}")

    log("Checkpoint saved. Exiting for migration.")

    try:
        backend.release_gpu()
    except Exception:
        pass

    sys.exit(EXIT_CODE)


if hasattr(signal, "SIGUSR1"):
    signal.signal(signal.SIGUSR1, _sigusr1_handler)


# ---------------------------------------------------------------------------
# Install import hooks for all registered backends
# ---------------------------------------------------------------------------

for _backend in get_backends():
    install_hook(_backend.target_module, _backend.apply_patches)
