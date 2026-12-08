#!/usr/bin/env python3
"""
launcher.py -- FluidCR Launcher
============================
Heterogeneous GPU Migration Framework

A lightweight, CPU-only supervisor that spawns the user's training script
(the *Worker*) as a subprocess with the FluidCR ``sitecustomize.py`` payload
injected via ``PYTHONPATH``.

Lifecycle
---------
    1. Spawn the Worker with the user-supplied command.
    2. Wait for it to exit.
    3. **Exit 0**  -> training finished, exit normally.
       **Exit 99** -> Worker saved its state and exited cleanly.
           a. Buffer the checkpoint file into RAM (survives CRIU).
           b. Create the lock file so the controller can snapshot.
           c. Poll until the lock is removed (snapshot complete).
           d. Flush the buffer back to disk and respawn.
       **Other**   -> unexpected failure, propagate the exit code.

Usage
-----
    python launcher.py <user_command> [args ...]

Examples
--------
    python launcher.py train.py --epochs 100
    python launcher.py python train.py --epochs 100

Multi-process support
---------------------
Each Launcher isolates its checkpoint and lock file under a PID-based
subdirectory::

    /checkpoint/<PID>/latest.pt
    /checkpoint/<PID>/lock

The external controller can discover all ready instances by globbing
``/checkpoint/*/lock``.

Environment
-----------
    FLUIDCR_EXIT_CODE       -- exit code for "snapshot done" (default ``99``).
    FLUIDCR_CHECKPOINT_DIR  -- base directory for per-instance checkpoints
                            (default ``/checkpoint``).
    FLUIDCR_CHECKPOINT_PATH -- explicit checkpoint file path.  When set, PID-
                            based isolation is disabled (single-instance mode).
    FLUIDCR_POLL_INTERVAL   -- seconds between lock-file polls (default ``1``).

Architecture Reference
----------------------
See ``docs/FluidCR_Architecture.md`` -- The Launcher.
"""

import os
import subprocess
import sys
import time
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SNAPSHOT_EXIT_CODE: int = int(os.environ.get("FLUIDCR_EXIT_CODE", "99"))
POLL_INTERVAL: float = float(os.environ.get("FLUIDCR_POLL_INTERVAL", "1"))

# Per-instance checkpoint path (PID-isolated by default).
_BASE_DIR: str = os.environ.get("FLUIDCR_CHECKPOINT_DIR", "/checkpoint")
_EXPLICIT_PATH: str = os.environ.get("FLUIDCR_CHECKPOINT_PATH", "")

if _EXPLICIT_PATH:
    # User set an explicit path -- single-instance mode, no PID isolation.
    CHECKPOINT_PATH: str = _EXPLICIT_PATH
else:
    CHECKPOINT_PATH = os.path.join(_BASE_DIR, str(os.getpid()), "latest.pt")

# Lock file always lives next to the checkpoint.
LOCK_PATH: str = os.path.join(os.path.dirname(CHECKPOINT_PATH), "lock")

# Directory that contains sitecustomize.py (this script lives beside it).
_PAYLOAD_DIR: str = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_env() -> Dict[str, str]:
    """Return a copy of the environment with ``PYTHONPATH`` prepended.

    Also injects ``FLUIDCR_CHECKPOINT_PATH`` so the Worker's
    ``sitecustomize.py`` picks up the correct per-instance path.
    """
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    if existing:
        env["PYTHONPATH"] = f"{_PAYLOAD_DIR}{os.pathsep}{existing}"
    else:
        env["PYTHONPATH"] = _PAYLOAD_DIR
    env["FLUIDCR_CHECKPOINT_PATH"] = CHECKPOINT_PATH
    return env


def _create_lock() -> None:
    """Create the lock file that signals readiness for CRIU snapshot."""
    lock_dir = os.path.dirname(LOCK_PATH)
    if lock_dir and not os.path.isdir(lock_dir):
        os.makedirs(lock_dir, exist_ok=True)
    try:
        with open(LOCK_PATH, "w") as fh:
            fh.write(str(os.getpid()))
    except FileNotFoundError:
        os.makedirs(lock_dir, exist_ok=True)
        with open(LOCK_PATH, "w") as fh:
            fh.write(str(os.getpid()))


def _wait_for_lock_removal() -> None:
    """Block until the external controller removes the lock file."""
    while os.path.exists(LOCK_PATH):
        time.sleep(POLL_INTERVAL)


def _slurp_checkpoint() -> Optional[bytes]:
    """Read the checkpoint into heap memory (survives CRIU)."""
    if not os.path.isfile(CHECKPOINT_PATH):
        print(f"[Launcher] No checkpoint at {CHECKPOINT_PATH} to buffer.",
              flush=True)
        return None
    with open(CHECKPOINT_PATH, "rb") as fh:
        buf = fh.read()
    size_mb = len(buf) / (1024 * 1024)
    print(f"[Launcher] Checkpoint buffered ({size_mb:.1f} MB).", flush=True)
    return buf


def _flush_checkpoint(buf: bytes) -> None:
    """Write the buffered checkpoint back to disk with ``fsync``."""
    ckpt_dir = os.path.dirname(CHECKPOINT_PATH)
    if ckpt_dir and not os.path.isdir(ckpt_dir):
        os.makedirs(ckpt_dir, exist_ok=True)
    with open(CHECKPOINT_PATH, "wb") as fh:
        fh.write(buf)
        fh.flush()
        os.fsync(fh.fileno())
    size_mb = len(buf) / (1024 * 1024)
    print(f"[Launcher] Checkpoint flushed to disk ({size_mb:.1f} MB).",
          flush=True)


def _spawn_worker(command: List[str], env: Dict[str, str]) -> int:
    """Spawn the user command and return its exit code."""
    print(f"[Launcher] Spawning: {' '.join(command)}", flush=True)
    proc = subprocess.Popen(command, env=env)
    proc.wait()
    return proc.returncode


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main(command: List[str]) -> int:
    """Run the Launcher-Worker loop.

    Returns the final exit code to propagate to the caller.
    """
    env = _build_env()
    iteration = 0
    checkpoint_buffer: Optional[bytes] = None

    while True:
        # Flush RAM buffer -> disk before (re)spawning.
        if checkpoint_buffer is not None:
            _flush_checkpoint(checkpoint_buffer)
            checkpoint_buffer = None

        iteration += 1
        print(f"[Launcher] ---- iteration {iteration} ----", flush=True)

        rc = _spawn_worker(command, env)
        print(f"[Launcher] Worker exited with code {rc}", flush=True)

        if rc == 0:
            print("[Launcher] Training complete.", flush=True)
            return 0

        if rc == SNAPSHOT_EXIT_CODE:
            print("[Launcher] Worker ready for snapshot.", flush=True)

            checkpoint_buffer = _slurp_checkpoint()

            _create_lock()
            print(f"[Launcher] Lock at {LOCK_PATH}. Waiting for controller...",
                  flush=True)

            _wait_for_lock_removal()
            print("[Launcher] Snapshot complete. Resuming...", flush=True)
            continue

        # Unexpected failure.
        print(f"[Launcher] Unexpected exit code {rc}. Aborting.", flush=True)
        return rc


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _normalize_command(argv: List[str]) -> List[str]:
    """Prepend the Python interpreter for bare ``.py`` scripts."""
    if argv and argv[0].endswith(".py"):
        return [sys.executable, "-u"] + argv
    return argv


def main_cli() -> int:
    """CLI entrypoint so we can expose ``fluidcr-launcher`` via setuptools."""
    if len(sys.argv) < 2:
        print(
            "Usage: fluidcr-launcher <command> [args ...]\n"
            "Example: fluidcr-launcher python train.py --epochs 100",
            file=sys.stderr,
        )
        return 1

    user_command = _normalize_command(sys.argv[1:])
    return main(user_command)


if __name__ == "__main__":
    sys.exit(main_cli())
