# Project HeGM: Heterogeneous GPU Migration Framework
**Objective:** Build a framework to enable "Live Snapshotting" and migration of PyTorch training jobs across heterogeneous GPUs (e.g., NVIDIA V100 -> A100) using the Kubernetes Kubelet Checkpoint API.

## 0. High Level View
![High Level Architecture](diagrams/hegm-highlevel-architecture.png)

## 1. Core Architecture
The system uses a **Launcher-Worker** pattern combined with **Monkey Patching** and the **Kubelet API**.

### Components:
1.  **The Payload (`sitecustomize.py`):**
    * Automatically injected into the Python runtime via `PYTHONPATH`.
    * **Monkey Patches** `torch.nn.Module`, `torch.optim.Optimizer`, and `torch.save/load`.
    * **Signal Handler:** Catches `SIGUSR1`. On signal:
        1.  Dumps model/optimizer state to disk (`/checkpoint/ckpt.pt`).
        2.  Performs a clean suicide (`sys.exit(99)`) to destroy CUDA Context.
    * **Auto-Resume:** On startup, checks for `/checkpoint/ckpt.pt` and loads it automatically.

2.  **The Launcher (`launcher.py`):**
    * A CPU-only process that spawns the User Script (Worker) as a subprocess.
    * **Loop Logic:**
        * Spawns Worker.
        * Waits for exit code.
        * **If Code == 99:** (Worker saved state and died).
            * Create a flag file `/tmp/READY_FOR_CRIU` to signal readiness.
            * Enter a **Wait Loop** (sleep 1s) checking for the removal of `/tmp/READY_FOR_CRIU`.
            * **Resume:** Once the file is removed (by the external controller after checkpointing), continue the loop to RESPAWN a new Worker.

3.  **The Migration Controller (External Script/Operator):**
    * Orchestrates the snapshot.
    * **Step 1:** Sends `SIGUSR1` to the Worker.
    * **Step 2:** Waits for `/tmp/READY_FOR_CRIU` to appear (confirming GPU context is clean).
    * **Step 3:** Calls **Kubelet API** (`POST /checkpoint/...`) to create the system snapshot. *Note: Kubelet implicitly leaves the process running.*
    * **Step 4:** Removes `/tmp/READY_FOR_CRIU` to let the Source Pod resume training.

## 2. Key Constraints
* **Zero-Code-Change:** The user must not need to edit their `train.py`.
* **Hardware Agnostic:** The Worker process MUST die to clear the GPU context.
* **Kubelet API:** We utilize the native `Kubelet Checkpoint API` which handles the low-level `runc checkpoint --leave-running` logic.

## 3. Technology Stack
* **Language:** Python 3.10+
* **Libraries:** PyTorch, Dill, Requests (for Kubelet API).
* **Infrastructure:** Kubernetes (v1.25+ with `ContainerCheckpoint` feature gate enabled).

## 4. Workflow
![High Level Architecture](diagrams/workflow.png)