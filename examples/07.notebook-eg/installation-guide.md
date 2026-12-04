# Installation: FluidCR on an existing Jupyter + Enterprise Gateway system

For a platform that already runs JupyterLab/JupyterHub with Enterprise
Gateway (EG) launching kernels as pods, as in
[z-notebook-vitu.yaml](z-notebook-vitu.yaml). Section 1 and the
checkpoint/restore sequence are the same as for the terminal pod
([../normal-terminal/installation-guilde.md](../normal-terminal/installation-guilde.md));
sections 2 and 3 are specific to notebooks. A worked example on this cluster,
with a stand-in for EG, is in [README.md](README.md).

## 1. Environment setup

### 1.1. CRIU and CRI-O

- General guide: [GPU Workload Migration](https://rural-summer-338.notion.site/GPU-Workload-Migration-256d7c82e8288028b372cf40f17ff437)

**CRIU**
- Repo: [lehuannhatrang/leehun-criu](https://github.com/lehuannhatrang/leehun-criu)
- Branch: `2026-08-17/fix-nvidia-mount-skip-flag`

**CRI-O**
- Repo: [lehuannhatrang/leehun-cri-o](https://github.com/lehuannhatrang/leehun-cri-o)
- Branch: `2026-10-22/hami-shared-cache-env`

### 1.2. FluidCR wheel

Clone the repo and build the wheel:

```bash
git clone https://github.com/lehuannhatrang/FluidCR.git
cd FluidCR
git checkout anhvt-op
python -m build
```

This produces `dist/` with the wheel (>= 0.3.8 for notebook mode). Copy it to
NFS shared storage the kernel pods can read, for example the folder backing the
`notebook-workspace` PVC ([../notebook/workspace-pvc.yaml](../notebook/workspace-pvc.yaml)),
or bake it into the kernel image. This is temporary; a webhook will replace it
later.

### 1.3. Cluster prerequisites

Create these two CRIU config files on every node involved:

`/etc/criu/runc.conf`

```
tcp-close
skip-in-flight
log-file /tmp/criu.log
ghost-limit 100M
enable-external-masters
external mnt[]
ext-mount-map auto
```

`/etc/criu/default.conf`

```
tcp-close
skip-in-flight
```

Also needed:

- HAMi DRA (turns `nvidia.com/gpumem` / `gpucores` into a ResourceClaim).
- ServiceAccount `checkpoint-sa` in namespace `default`, allowed to call the
  kubelet checkpoint API. The kernel pod itself needs no RBAC.

## 2. Kernel pod template

EG creates each kernel pod from the kernelspec's Jinja2 template, not from a
manifest. Edit the template where the kernelspecs are stored (PVC, ConfigMap
or the EG image); the kernel pod itself carries nothing to edit. EG reads the
template at every kernel start, so no EG restart is needed.

Find it:

```bash
# Where the kernelspecs come from
kubectl -n <eg-ns> get deploy enterprise-gateway -o yaml | grep -B2 -A6 "jupyter/kernels"
# The template: <kernelspec>/scripts/kernel-pod.yaml.j2, or <kernelspec>/kernel-pod.yaml.j2
kubectl -n <eg-ns> exec deploy/enterprise-gateway -- ls -R /usr/local/share/jupyter/kernels/<kernelspec>
```

In the kernel container of the template:

- FluidCR >= 0.3.8 must be importable: baked into the kernel image, or
  installed at startup from a volume as in [notebook.yaml](notebook.yaml).
- Replace the image entrypoint (`bootstrap-kernel.sh`) with a command that
  starts `launch_ipykernel.py` under `fluidcr-launcher`. The launcher cannot
  wrap `bootstrap-kernel.sh`: the checkpoint signal would go to bash.
- Add the FluidCR environment.

```yaml
    command: ["sh", "-c"]
    args:
    - |
      exec /usr/bin/tini -g -- fluidcr-launcher python \
        /usr/local/bin/kernel-launchers/python/scripts/launch_ipykernel.py \
        --kernel-id "$KERNEL_ID" --port-range "$PORT_RANGE" \
        --response-address "$RESPONSE_ADDRESS" --public-key "$PUBLIC_KEY" \
        --spark-context-initialization-mode "$KERNEL_SPARK_CONTEXT_INIT_MODE"
    env:
    - name: FLUIDCR_NOTEBOOK
      value: "1"
    - name: FLUIDCR_NOTEBOOK_RERUN
      value: "0"
    - name: FLUIDCR_CHECKPOINT_DIR
      value: /home/jovyan/checkpoints
    - name: FLUIDCR_REGISTRY_DIR
      value: /tmp/fluidcr-workers
    # A profile with c.HistoryManager.enabled = False, so the kernel keeps
    # no history.sqlite open across the checkpoint.
    - name: IPYTHONDIR
      value: /opt/custom_kernels/ipython_config
```

`KERNEL_ID`, `PORT_RANGE`, `RESPONSE_ADDRESS`, `PUBLIC_KEY` and
`KERNEL_SPARK_CONTEXT_INIT_MODE` are added to the env by EG's
`launch_kubernetes.py`, as for any EG kernel.

Notes:

- Keep `FLUIDCR_CHECKPOINT_DIR` inside the container, not on a volume shared
  by several pods: the path is derived from the launcher PID, the same in
  every pod.
- Leave `KERNEL_GPU_MEMORY` unset if the template stages a GPU enforcer that
  imports torch on the first cell.
- Restoring onto nodes with a different CPU: add the AVX2 cap variables
  (`GLIBC_TUNABLES`, ...) from [notebook.yaml](notebook.yaml).

## 3. EG must take the kernel back after resume

A checkpoint ends the kernel process. On resume the launcher starts a new
kernel, with new ports, and after a restore the pod also has a new IP. The new
kernel sends its connection info to `RESPONSE_ADDRESS` again, with the same
kernel id.

Stock EG (checked on 3.2.3) only accepts connection info while it is
launching that kernel. Later ones are dropped with "Kernel id '...' has not
been registered and will not be processed!", EG keeps the old ports and IP,
and the notebook can no longer reach the kernel.

EG needs to accept connection info for a kernel id it already runs: update
the IP, ports and key, and reconnect the kernel's channels. Either patch EG or
use a process proxy derived from `KubernetesProcessProxy` in the kernelspec.
[lab/attach_kernel.py](lab/attach_kernel.py) is the behaviour to reproduce:
it keeps listening, takes the kernel IP from the sender's address, and
connects to the newest kernel. Not yet implemented or tested against a real
EG.

## Checkpoint and restore

Same sequence as the terminal pod: park (`fluidcr-ctrl checkpoint --rank all`),
kubelet checkpoint, restore pod, `fluidcr-ctrl resume --all`. For notebooks:

- The restore pod is created by the checkpoint tooling, not by EG. Keep the
  pod name and the `kernel_id` label; EG finds the kernel pod by them.
- After resume the kernel is idle. The user runs the interrupted cell again,
  unchanged, to continue the job.
- "Restart kernel" through EG deletes the kernel pod and starts a new one; the
  snapshot is lost.
