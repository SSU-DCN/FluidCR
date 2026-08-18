"""
fluidcr.notebook -- Migratable GPU sessions for Jupyter kernels.

FluidCR migrates a job across GPU architectures by killing the process that
holds the CUDA context and respawning it after the pod has been snapshotted and
restored. Applied directly to a Jupyter kernel that would destroy the session:
the kernel's whole purpose is to keep interpreter state alive.

This package splits the two roles instead:

- the **kernel** stays CPU-only and interactive, submitting cells over a
  pod-local Unix socket (:mod:`fluidcr.notebook.client`);
- a **worker** process owns the GPU under ``fluidcr-launcher``, so the existing
  kill-and-respawn migration path applies to it unchanged
  (:mod:`fluidcr.notebook.worker`).

A replay log takes the place a training script has in the non-notebook case: it
records the cells the worker ran so a respawned worker can rebuild its namespace,
after which the FluidCR checkpoint restores the tensors and the patched
``enumerate``/``range`` resume the loop mid-epoch.

Usage::

    %load_ext fluidcr.notebook
    %fluidcr status

    %%fluidcr --tag setup
    import torch
    model = torch.nn.Linear(128, 1).cuda()

Requires the pod to be injected in notebook mode (annotation
``fluidcr.dcnlab.com/mode: notebook``), which mounts the payload and
``/checkpoint`` without rewriting the kernel's entrypoint.
"""

import os
import sys
from typing import Any

from fluidcr.notebook.client import NotebookSession, SessionError, get_session
from fluidcr.notebook.protocol import SessionPaths, WorkerUnavailable

__all__ = [
    "NotebookSession",
    "SessionError",
    "SessionPaths",
    "WorkerUnavailable",
    "get_session",
    "load_ipython_extension",
    "unload_ipython_extension",
]


def _flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes")


def load_ipython_extension(ipython: Any) -> None:
    """Entry point for ``%load_ext fluidcr.notebook``."""
    from fluidcr.notebook import guard, magics

    magics.register(ipython)
    guard.install()

    # Opt-in auto mode: route every ordinary cell to the worker so GPU cells need
    # no %%fluidcr marker. Off by default -- the marker is what makes it visible
    # which of the two namespaces a cell runs in, and routed cells lose rich
    # display. Set FLUIDCR_NOTEBOOK_AUTO=1 to have it on from the start.
    auto = _flag("FLUIDCR_NOTEBOOK_AUTO", "0")
    if auto:
        magics._set_auto(True)

    # Start the worker eagerly so the in-pod control API (which the operator
    # calls to trigger a checkpoint) is listening from the moment the extension
    # loads, rather than only after the first %%fluidcr cell.
    if _flag("FLUIDCR_NOTEBOOK_AUTOSTART"):
        try:
            get_session().ensure_started()
        except (SessionError, WorkerUnavailable, OSError) as exc:
            print(
                "[FluidCR] worker autostart failed: %s\n"
                "          Run `%%fluidcr start` to retry." % exc,
                file=sys.stderr,
                flush=True,
            )

    print(
        "[FluidCR] notebook extension loaded. Run GPU code with %%fluidcr "
        "(or `%fluidcr auto on` to route every cell); `%fluidcr status` shows "
        "the worker."
        if not auto
        else "[FluidCR] notebook extension loaded with auto mode ON: ordinary "
        "cells run on the GPU worker."
    )


def unload_ipython_extension(ipython: Any) -> None:
    """Entry point for ``%unload_ext fluidcr.notebook``.

    The worker is intentionally left running: it owns training state, and
    unloading the magics is not a request to throw that away. Use
    ``%fluidcr stop`` to shut it down.
    """
    return None
