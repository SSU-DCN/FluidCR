"""
fluidcr.hami -- Seed the HAMi shared region before a restored job resumes.

HAMi's libvgpu keeps per-container GPU accounting in one shared file named by
``CUDA_DEVICE_MEMORY_SHARED_CACHE``. Whichever process creates that file writes
the memory and SM limits from its own environment into it; every later process
reads them from the file. After a CRIU restore the new host directory is empty,
and a respawned worker carries the environment of the checkpoint, so if it is
the first CUDA process it locks the old limits in.

``fluidcr-ctrl resume`` runs through ``kubectl exec`` and carries the limits of
the current allocation, so it creates the file first, by running ``nvidia-smi``.
"""

import os
import shutil
import subprocess
from typing import Optional

from fluidcr._config import warn

_SHARED_CACHE_ENV: str = "CUDA_DEVICE_MEMORY_SHARED_CACHE"

# Environment of the container's first process, which a restore brings back
# verbatim from the checkpoint.
_PID1_ENVIRON: str = "/proc/1/environ"

_SEED_TIMEOUT: float = float(os.environ.get("FLUIDCR_HAMI_SEED_TIMEOUT", "60"))


def _pid1_shared_cache() -> Optional[str]:
    try:
        with open(_PID1_ENVIRON, "rb") as f:
            data = f.read()
    except OSError:
        return None
    prefix = (_SHARED_CACHE_ENV + "=").encode()
    for entry in data.split(b"\0"):
        if entry.startswith(prefix):
            return entry[len(prefix):].decode(errors="replace")
    return None


def seed_shared_region() -> None:
    """Create the HAMi shared region with this process's limits if it is missing.

    The region is created at the path the restored processes use, taken from
    PID 1. On a CRI-O that already points exec'ed processes there both paths
    are equal; on an older one the override keeps the region where the worker
    will look for it. Does nothing outside HAMi or when the region exists,
    which covers every resume that does not follow a restore.
    """
    own = os.environ.get(_SHARED_CACHE_ENV)
    if not own:
        return
    target = _pid1_shared_cache() or own
    if os.path.exists(target):
        return

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        warn(f"HAMi shared region {target} is missing and nvidia-smi is not "
             "available; the resumed worker will keep the checkpoint's GPU limits.")
        return

    env = dict(os.environ)
    env[_SHARED_CACHE_ENV] = target
    try:
        rc = subprocess.run(
            [nvidia_smi],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_SEED_TIMEOUT,
        ).returncode
    except (OSError, subprocess.TimeoutExpired) as exc:
        warn(f"Seeding HAMi shared region {target} failed: {exc}")
        return
    if not os.path.exists(target):
        warn(f"Seeding HAMi shared region {target} failed (nvidia-smi exit {rc}); "
             "the resumed worker will keep the checkpoint's GPU limits.")
