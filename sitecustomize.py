"""
sitecustomize.py -- FluidCR bootstrap.

Automatically loaded by the Python interpreter when placed on PYTHONPATH.
Importing the ``fluidcr`` package installs import hooks, the SIGUSR1 signal
handler, and the ``fluidcr.global_step`` public API.
"""

import fluidcr  # noqa: F401
