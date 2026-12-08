"""FluidCR bootstrap, injected into the Worker via ``PYTHONPATH``.

This file is deliberately alone in its directory. The Launcher prepends that
directory to the Worker's ``PYTHONPATH``, and ``PYTHONPATH`` entries precede
the standard library on ``sys.path``: anything else living here would shadow
stdlib modules for the whole training process.

Being ahead of the standard library is the point. Python imports exactly one
``sitecustomize`` -- the first one found -- and interpreters ship one of their
own inside the standard library directory, which outranks the copy pip writes
into site-packages. Without this directory the Worker would silently start with
no SIGUSR1 handler and the checkpoint trigger would kill it with signal 10
instead of the snapshot exit code.

Winning that race displaces whatever the interpreter would have run, so this
file runs it first. The displaced hook is not always inert: Debian symlinks an
empty one, but conda ships a hook that repairs ``sys.path`` for noarch packages
older conda versions installed in the wrong prefix. Skipping it would make
those packages unimportable in the Worker and nowhere else.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _run_displaced_sitecustomize():
    """Execute the ``sitecustomize`` this file displaced, if there is one."""
    import importlib.machinery
    import importlib.util

    here = os.path.realpath(_HERE)
    rest = [p for p in sys.path if os.path.realpath(p or os.curdir) != here]

    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is None or spec.loader is None:
        return

    # Deliberately not registered under the ``sitecustomize`` name: this module
    # already owns it, and the displaced file is wanted only for its side
    # effects on sys.path and the import system.
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


try:
    _run_displaced_sitecustomize()
except Exception:  # pragma: no cover - a broken site hook must not kill the Worker
    pass

import fluidcr  # noqa: E402,F401
