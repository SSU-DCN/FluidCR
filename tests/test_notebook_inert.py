"""Test that the payload stays inert in every process except the FluidCR worker.

PYTHONPATH makes Python's sitecustomize load FluidCR into EVERY process in the
container, which in notebook mode includes the Jupyter kernel. Two things must
not happen there:

- the SIGUSR1 handler must not be installed: it ends in ``os._exit(99)``, so a
  stray checkpoint signal would destroy the user's kernel session;
- builtins must not be patched: that would alter unrelated user code in a process
  that has no training loop to resume.

The Launcher marks the processes it spawns with FLUIDCR_ROLE=worker, and only
those run the live payload.

Each case runs in a subprocess because inert mode is decided from the environment
at import time.

    python tests/test_notebook_inert.py     # direct
    pytest tests/test_notebook_inert.py     # if pytest available
"""

import json
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# Reports how the payload configured the process it was imported into.
_PROBE = """
import builtins, json, signal, sys
import fluidcr

handler = signal.getsignal(signal.SIGUSR1)
print(json.dumps({
    "inert": bool(fluidcr.INERT),
    "range_patched": builtins.range is not fluidcr._original_range,
    "enumerate_patched": builtins.enumerate is not fluidcr._original_enumerate,
    "iter_patched": builtins.iter is not fluidcr._original_iter,
    "sigusr1_is_fluidcr": handler is fluidcr._sigusr1_handler,
}))
"""


def _probe(extra_env):
    env = os.environ.copy()
    env["PYTHONPATH"] = REPO_ROOT
    # Start from a clean slate so the ambient environment cannot skew the result.
    for key in ("FLUIDCR_NOTEBOOK_MODE", "FLUIDCR_ROLE", "FLUIDCR_INERT"):
        env.pop(key, None)
    env.update(extra_env)
    out = subprocess.check_output(
        [sys.executable, "-c", _PROBE], env=env, stderr=subprocess.DEVNULL
    )
    return json.loads(out.decode("utf-8").strip().splitlines()[-1])


def test_kernel_process_in_notebook_mode_is_inert():
    result = _probe({"FLUIDCR_NOTEBOOK_MODE": "1"})
    assert result["inert"] is True, result
    assert result["sigusr1_is_fluidcr"] is False, (
        "the kernel must not carry the checkpoint handler: it exits the process"
    )
    assert result["range_patched"] is False, result
    assert result["enumerate_patched"] is False, result
    assert result["iter_patched"] is False, result


def test_worker_process_in_notebook_mode_is_live():
    result = _probe({"FLUIDCR_NOTEBOOK_MODE": "1", "FLUIDCR_ROLE": "worker"})
    assert result["inert"] is False, result
    assert result["sigusr1_is_fluidcr"] is True, (
        "the worker must handle SIGUSR1 or it can never be checkpointed"
    )
    assert result["range_patched"] is True, result
    assert result["enumerate_patched"] is True, result
    assert result["iter_patched"] is True, result


def test_script_mode_is_unchanged_by_notebook_support():
    # No notebook mode: every process behaves exactly as it did before.
    result = _probe({})
    assert result["inert"] is False, result
    assert result["sigusr1_is_fluidcr"] is True, result
    assert result["range_patched"] is True, result


def test_explicit_inert_flag_is_honoured():
    result = _probe({"FLUIDCR_INERT": "1"})
    assert result["inert"] is True, result
    assert result["sigusr1_is_fluidcr"] is False, result


def test_range_proxy_stays_a_type():
    # torch's dynamo evaluates `value: slice | range` at import time, which fails
    # with TypeError if range has been replaced by a plain function.
    probe = """
import builtins, json
import fluidcr
result = {"is_type": isinstance(builtins.range, type)}
try:
    slice | builtins.range
    result["union_ok"] = True
except TypeError as exc:
    result["union_ok"] = False
    result["error"] = str(exc)
result["isinstance_ok"] = isinstance(builtins.range(3), builtins.range)
result["values"] = list(builtins.range(2, 7, 2))
print(json.dumps(result))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = REPO_ROOT
    for key in ("FLUIDCR_NOTEBOOK_MODE", "FLUIDCR_ROLE", "FLUIDCR_INERT"):
        env.pop(key, None)
    out = subprocess.check_output(
        [sys.executable, "-c", probe], env=env, stderr=subprocess.DEVNULL
    )
    result = json.loads(out.decode("utf-8").strip().splitlines()[-1])

    assert result["is_type"] is True, result
    assert result["union_ok"] is True, result
    assert result["isinstance_ok"] is True, result
    assert result["values"] == [2, 4, 6], result


def _run_all():
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print("PASS %s" % name)
        except AssertionError as exc:
            failures += 1
            print("FAIL %s: %s" % (name, exc))
        except Exception as exc:  # noqa: BLE001 - surface harness errors too
            failures += 1
            print("ERROR %s: %s: %s" % (name, type(exc).__name__, exc))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
