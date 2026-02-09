#!/usr/bin/env python3
"""
launcher.py — HeGM Launcher
============================
Heterogeneous GPU Migration Framework

A lightweight, CPU-only supervisor that spawns the user's training script
(the *Worker*) as a subprocess with the HeGM ``sitecustomize.py`` payload
injected via ``PYTHONPATH``.

Lifecycle
---------
    1. Spawn the Worker with the user-supplied command.
    2. Wait for it to exit.
    3. **Exit 0**  → training finished, exit normally.
       **Exit 99** → Worker saved its state and died (GPU context cleared).
           a. Write the flag file ``/tmp/READY_FOR_CRIU``.
           b. Poll (1 s) until the external controller removes the flag
              (signalling that the Kubelet checkpoint is complete).
           c. Respawn a new Worker (go to step 1).
       **Other**   → unexpected failure, propagate the exit code.

Usage
-----
    python launcher.py <user_command> [args ...]

Examples
--------
    python launcher.py train.py --epochs 100
    python launcher.py python train.py --epochs 100
    python launcher.py python -m torch.distributed.launch train.py

If the first argument ends with ``.py`` and is not already preceded by
a Python interpreter, ``sys.executable`` is automatically prepended so
that ``launcher.py train.py`` works identically to
``launcher.py python train.py``.

Environment
-----------
    HEGM_EXIT_CODE       — exit code the Worker uses for "snapshot done"
                           (default ``99``; must match sitecustomize.py).
    HEGM_READY_FLAG      — path of the CRIU-ready flag file
                           (default ``/checkpoint/READY_FOR_CRIU``).
    HEGM_POLL_INTERVAL   — seconds between flag-file polls (default ``1``).
    HEGM_CHECKPOINT_PATH — checkpoint file written by the Worker
                           (default ``/checkpoint/latest.pt``;
                           must match sitecustomize.py).

Architecture Reference
----------------------
See ``docs/HeGM_Architecture.md`` §2 — The Launcher.
"""

import os
import subprocess
import sys
import time
from typing import Dict, List, Optional

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
SNAPSHOT_EXIT_CODE: int = int(os.environ.get("HEGM_EXIT_CODE", "99"))
READY_FLAG: str = os.environ.get("HEGM_READY_FLAG", "/checkpoint/READY_FOR_CRIU")
POLL_INTERVAL: float = float(os.environ.get("HEGM_POLL_INTERVAL", "1"))
CHECKPOINT_PATH: str = os.environ.get("HEGM_CHECKPOINT_PATH", "/checkpoint/latest.pt")

# Directory that contains sitecustomize.py (this script lives beside it).
_PAYLOAD_DIR: str = os.path.dirname(os.path.abspath(__file__))


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _build_env():
    # type: () -> Dict[str, str]
    """Return a copy of the current environment with ``PYTHONPATH`` extended.

    The directory containing ``sitecustomize.py`` is **prepended** to
    ``PYTHONPATH`` so that every Python subprocess automatically loads the
    HeGM payload on startup.
    """
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    if existing:
        env["PYTHONPATH"] = f"{_PAYLOAD_DIR}{os.pathsep}{existing}"
    else:
        env["PYTHONPATH"] = _PAYLOAD_DIR
    return env


def _create_ready_flag() -> None:
    """Create the flag file that signals "Worker is down, ready for CRIU".

    Tries to write the file directly first.  Only falls back to
    ``os.makedirs`` when the parent directory genuinely does not exist
    (``FileNotFoundError``), avoiding a ``mkdir`` syscall on existing
    root-level directories like ``/tmp`` which can fail with
    ``PermissionError`` in restricted containers.
    """
    try:
        with open(READY_FLAG, "w") as fh:
            fh.write(str(os.getpid()))
    except FileNotFoundError:
        flag_dir = os.path.dirname(READY_FLAG)
        if flag_dir:
            os.makedirs(flag_dir, exist_ok=True)
        with open(READY_FLAG, "w") as fh:
            fh.write(str(os.getpid()))


def _wait_for_flag_removal() -> None:
    """Block until the external controller removes the ready-flag file.

    The controller's workflow is:
        1. Detect ``READY_FLAG`` → confirms GPU context is clean.
        2. Trigger Kubelet checkpoint (``POST /checkpoint/...``).
        3. Delete ``READY_FLAG`` → lets the Launcher resume.
    """
    while os.path.exists(READY_FLAG):
        time.sleep(POLL_INTERVAL)


def _slurp_checkpoint():
    # type: () -> Optional[bytes]
    """Read the checkpoint file into a Python ``bytes`` object (heap memory).

    Returns ``None`` if the file does not exist.  The returned bytes will
    live in the Launcher's heap, which CRIU captures as part of the
    process image — eliminating the need for shared/persistent storage.
    """
    if not os.path.isfile(CHECKPOINT_PATH):
        print(
            f"[Launcher] No checkpoint at {CHECKPOINT_PATH} to buffer.",
            flush=True,
        )
        return None
    with open(CHECKPOINT_PATH, "rb") as fh:
        buf = fh.read()
    size_mb = len(buf) / (1024 * 1024)
    print(
        f"[Launcher] Checkpoint buffered into RAM ({size_mb:.1f} MB).",
        flush=True,
    )
    return buf


def _flush_checkpoint(buf):
    # type: (bytes) -> None
    """Write a buffered checkpoint back to disk so the Worker can load it.

    Called before (re)spawning a Worker — critical on CRIU restore where
    the filesystem is empty but the buffer survived in process memory.
    """
    ckpt_dir = os.path.dirname(CHECKPOINT_PATH)
    if ckpt_dir and not os.path.isdir(ckpt_dir):
        os.makedirs(ckpt_dir, exist_ok=True)
    with open(CHECKPOINT_PATH, "wb") as fh:
        fh.write(buf)
    size_mb = len(buf) / (1024 * 1024)
    print(
        f"[Launcher] Checkpoint flushed to {CHECKPOINT_PATH} ({size_mb:.1f} MB).",
        flush=True,
    )


def _spawn_worker(command, env):
    # type: (List[str], Dict[str, str]) -> int
    """Spawn the user command and return its exit code."""
    print(f"[Launcher] Spawning worker: {' '.join(command)}", flush=True)
    proc = subprocess.Popen(command, env=env)
    proc.wait()
    return proc.returncode


# ──────────────────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────────────────

def main(command):
    # type: (List[str]) -> int
    """Run the Launcher–Worker loop.

    Returns the final exit code that should be propagated to the caller.

    **RAM buffering** — After the Worker exits with code 99, the checkpoint
    file is read into a Python ``bytes`` variable that lives on the heap.
    CRIU captures heap memory, so the checkpoint travels inside the CRIU
    image to the destination node without requiring a PVC.  Before
    respawning, the buffer is written back to disk so the new Worker can
    load it normally.
    """
    env = _build_env()
    iteration = 0
    checkpoint_buffer = None  # type: Optional[bytes]

    while True:
        # ── Flush buffer → disk before (re)spawning ─────────────────────
        # Critical on CRIU restore: the filesystem is empty, but the
        # buffer survived in the Launcher's heap.
        if checkpoint_buffer is not None:
            _flush_checkpoint(checkpoint_buffer)
            checkpoint_buffer = None

        iteration += 1
        print(
            f"[Launcher] ──── iteration {iteration} ────",
            flush=True,
        )

        rc = _spawn_worker(command, env)
        print(f"[Launcher] Worker exited with code {rc}", flush=True)

        if rc == 0:
            # Training completed successfully.
            print("[Launcher] Worker finished successfully. Exiting.", flush=True)
            return 0

        if rc == SNAPSHOT_EXIT_CODE:
            # Worker saved state and destroyed its GPU context.
            print("[Launcher] Worker ready for snapshot.", flush=True)

            # Slurp checkpoint into RAM so CRIU carries it.
            checkpoint_buffer = _slurp_checkpoint()

            _create_ready_flag()
            print(
                f"[Launcher] Flag created at {READY_FLAG}. "
                "Waiting for controller to remove it…",
                flush=True,
            )

            _wait_for_flag_removal()
            # ← CRIU snapshot was taken while we were waiting above.
            #   On the source node we continue here after --leave-running.
            #   On the destination node CRIU restores us right here.
            print("[Launcher] Snapshot complete. Resuming…", flush=True)
            # Loop back → flush buffer → respawn worker.
            continue

        # Any other exit code is an unexpected failure.
        print(
            f"[Launcher] Worker failed with unexpected exit code {rc}. "
            "Aborting.",
            flush=True,
        )
        return rc


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def _normalize_command(argv):
    # type: (List[str]) -> List[str]
    """Prepend the Python interpreter when the user passes a bare .py script.

    Allows both ``launcher.py train.py`` and ``launcher.py python train.py``
    to work correctly.
    """
    if argv and argv[0].endswith(".py"):
        return [sys.executable, "-u"] + argv
    return argv


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(
            "Usage: python launcher.py <command> [args ...]\n"
            "Example: python launcher.py python train.py --epochs 100",
            file=sys.stderr,
        )
        sys.exit(1)

    user_command = _normalize_command(sys.argv[1:])
    sys.exit(main(user_command))
