"""
fluidcr.torchrun -- Ranks started by torchrun (``torch.distributed.run``).

``fluidcr-launcher torchrun train.py`` makes torchrun the Launcher's Worker and
the training processes its children. torchrun itself is an agent (see
:mod:`fluidcr.agent`): on SIGUSR1 it forwards the request to its ranks and
waits for them. This is the shape of a Kubeflow Trainer TrainJob, whose torch
runtime starts torchrun on every node with the ``PET_*`` variables.

What changes for the ranks:

* Every rank inherits the Launcher's ``FLUIDCR_CHECKPOINT_PATH``, so with more
  than one rank per node they would all write the same file. Each rank saves to
  ``<dir of FLUIDCR_CHECKPOINT_PATH>/torchrun/rank<RANK>/latest.pt`` instead;
  ``RANK`` is the global rank torchrun assigns, the same on every restart of a
  job of the same shape.
* With several nodes, the request usually reaches one node only and the others
  learn about it at the optimizer-step agreement. Their torchrun was never
  signalled and would treat ranks exiting with the snapshot code as a failure.
  A rank therefore signals its parent agent before saving (see
  :func:`fluidcr.agent.notify_parent`), which then waits for every rank of its
  node and exits with the snapshot code like a signalled one.
"""

import os

from fluidcr import _config

# Set by torchrun in the environment of every rank it starts.
_RUN_ID_ENV = "TORCHELASTIC_RUN_ID"


def is_rank() -> bool:
    """True in a training process started by torchrun (not in torchrun itself)."""
    return bool(os.environ.get(_RUN_ID_ENV)) and "LOCAL_RANK" in os.environ


def global_rank() -> int:
    try:
        return int(os.environ.get("RANK", "0"))
    except ValueError:
        return 0


def rank_checkpoint_path() -> str:
    """``<dir>/torchrun/rank<N>/latest.pt`` next to the Launcher's checkpoint path."""
    base = _config.CHECKPOINT_PATH
    return os.path.join(
        os.path.dirname(base), "torchrun", f"rank{global_rank()}", os.path.basename(base)
    )


def install() -> None:
    """Give a torchrun rank its own checkpoint file. Called from ``fluidcr/__init__.py``."""
    if not is_rank():
        return
    _config.set_checkpoint_path_resolver(rank_checkpoint_path)
