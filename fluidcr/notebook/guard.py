"""
fluidcr.notebook.guard -- Keep the notebook kernel process CPU-only.

The whole notebook design rests on one invariant: the kernel must never hold a
CUDA context. A live CUDA context cannot be moved to a GPU of a different
architecture, and the only reliable way to tear one down is to kill the process
holding it -- which for a kernel means destroying the user's session. GPU work
therefore belongs in the FluidCR worker, reached with ``%%fluidcr``.

This guard makes a violation loud instead of silent. It intercepts
``torch.cuda._lazy_init`` -- the single gateway torch funnels every context
creation through -- so merely importing torch or calling
``torch.cuda.is_available()`` in the kernel stays fine.

Controlled by ``FLUIDCR_NOTEBOOK_GUARD``:

- ``warn`` (default): print a warning the first time, let the call proceed.
- ``strict``: raise ``RuntimeError`` and refuse to initialise CUDA.
- ``off``: install nothing.
"""

import os
import sys
from typing import Any

from fluidcr._hook import install_hook

_MESSAGE = (
    "CUDA is being initialised in the notebook KERNEL process. The kernel must "
    "stay CPU-only: a live CUDA context cannot migrate to a different GPU "
    "architecture, so a kernel that holds one makes this pod unmigratable. Run "
    "GPU code on the FluidCR worker instead:\n"
    "\n"
    "    %%fluidcr\n"
    "    import torch\n"
    "    ...\n"
)

_installed = False
_warned = False


def _mode() -> str:
    return os.environ.get("FLUIDCR_NOTEBOOK_GUARD", "warn").strip().lower()


def _patch_torch_cuda(module: Any) -> None:
    """Wrap ``torch.cuda._lazy_init`` to report or block kernel-side CUDA use."""
    mode = _mode()
    if mode == "off":
        return

    try:
        cuda = module.cuda
        original = cuda._lazy_init
    except AttributeError:  # pragma: no cover - torch layout changed
        return

    if getattr(original, "_fluidcr_guarded", False):
        return

    def _guarded_lazy_init(*args: Any, **kwargs: Any) -> Any:
        global _warned
        if mode == "strict":
            raise RuntimeError("[FluidCR] " + _MESSAGE)
        if not _warned:
            _warned = True
            print("[FluidCR] WARNING -- " + _MESSAGE, file=sys.stderr, flush=True)
        return original(*args, **kwargs)

    _guarded_lazy_init._fluidcr_guarded = True  # type: ignore[attr-defined]
    cuda._lazy_init = _guarded_lazy_init


def install() -> bool:
    """Install the kernel-side CUDA guard. Returns whether it was installed."""
    global _installed
    if _installed or _mode() == "off":
        return False
    _installed = True
    install_hook("torch", _patch_torch_cuda)
    return True
