# HeGM - Heterogeneous GPU Migration Framework

HeGM lets you live-migrate long-running deep learning jobs between GPUs
using CRIU (Checkpoint/Restore in Userspace), **without** requiring code
changes in your training script. It targets PyTorch today and is structured
to support additional backends (e.g. TensorFlow) in the future.

### High-level architecture

HeGM is split into two main pieces:

- **Launcher (`launcher.py`)**: a small supervisor process that:
  - spawns your training script as a child process (the *Worker*)
  - injects `sitecustomize.py` via `PYTHONPATH`
  - watches the Worker's exit code:
    - `0`   → training finished, exit normally
    - `99`  → Worker saved a checkpoint and exited for migration
  - buffers the checkpoint file into RAM so CRIU can carry it across nodes
  - creates a per-process lock file so an external controller knows when it
    is safe to snapshot

- **Payload (`sitecustomize.py` + `hegm/` package)**: automatically loaded
  into the Worker by Python. It:
  - installs a PEP‑451 import hook for `torch`
  - monkey-patches `torch.nn.Module` and `torch.optim.Optimizer` to track
    models and optimizers
  - tracks global training steps and RNG state
  - handles `SIGUSR1` by saving a checkpoint and exiting with code `99`

All of this is delivered to your Pods via a ConfigMap (`examples/dra/hegm-scripts.yaml`).

### Key files

- `launcher.py`
  - Entry point you run instead of `python train.py`.
  - For each Launcher process, checkpoints and lock files are isolated by
    **PID**:
    - `/checkpoint/<PID>/latest.pt`
    - `/checkpoint/<PID>/lock`
  - The external controller can discover all ready instances via
    `/checkpoint/*/lock`.

- `sitecustomize.py`
  - Thin bootstrap that simply does `import hegm`.
  - Needs to stay at the top level of your `PYTHONPATH` so Python’s
    `sitecustomize` mechanism can find it.

- `hegm/`
  - `__init__.py`: public API (`hegm.global_step()`), installs the SIGUSR1
    handler and import hooks.
  - `_config.py`: env‑driven configuration and lightweight logging.
  - `_hook.py`: generic PEP‑451 import hook logic.
  - `backends/__init__.py`: `AbstractBackend` interface and registry.
  - `backends/pytorch.py`: PyTorch backend (tracking, checkpointing, RNG,
    GPU teardown).

### Why `launcher.py` and `sitecustomize.py` live at the top level

The **package code** lives under `hegm/`, but we intentionally keep:

- `sitecustomize.py` at the top level so that Python’s automatic
  `sitecustomize` import works as soon as `/opt/hegm` is on `PYTHONPATH`.
- `launcher.py` at the top level so Kubernetes manifests can invoke it as
  `/opt/hegm/launcher.py` without needing to worry about Python module
  import paths.

Internally, both of these files are very thin:

- `sitecustomize.py` just imports the `hegm` package.
- `launcher.py` is a small script that wires the environment and hands off
  most logic to the shared configuration/checkpointing scheme.

In other words, the **reusable logic** already lives in `hegm/`; the two
top‑level scripts are just ergonomic entry points for Python and Kubernetes.
We can still add more entry points later (e.g. `hegm.launcher` console
script) without changing this layout.

### Examples

Working DRA examples live under `examples/dra/`:

- `training-pod.yaml` – single training job.
- `multiple-training-pod.yaml` – two `launcher.py` processes in one Pod,
  useful for testing PID‑isolated checkpoints and locks.
- `restore-pod.yaml` – example restore workflow using CRIU.

See `docs/HeGM_Architecture.md` for a more detailed architectural walk‑through.
