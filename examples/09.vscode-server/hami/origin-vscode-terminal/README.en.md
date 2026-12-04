# Training jobs from the VS Code terminal that survive a checkpoint: installation

How the feature works, how to use it and how to troubleshoot it is described in [README.vi.md](README.vi.md).

## Installation

### 1. Install on the node (once per node)

Run on the node the pod will be scheduled on. The path must match `volumes.remote-dev.hostPath.path` in both YAML files:

```sh
sudo ./fluidcr-terminal/install.sh /opt/remote-dev-instances/vscode-remote-dev-terminal-origin
```

The target directory does not need to exist; the script creates it along with its subdirectories. The script:

- downloads code-server and kubectl if they are not there yet;
- installs the extension;
- chowns the whole directory to `1000:100`, the pod's `runAsUser:runAsGroup`.

Running it again is safe: binaries already downloaded are kept, and the extension is replaced with the new version.

| Variable | Default | Meaning |
|---|---|---|
| `CODE_SERVER_VERSION` | `4.136.2` | code-server version |
| `KUBECTL_VERSION` | `v1.35.0` | Should match the API server version |
| `FLUIDCR_OWNER` | `1000:100` | Owner of the directory; applies only when run as root |

If the machine already has code-server or kubectl, skip the download with `--no-code-server` or `--no-kubectl`. See all options with `./fluidcr-terminal/install.sh --help`.

Node without internet access, or you want to reuse a code-server that is already downloaded: copy an existing instance to the target path (the path must not exist yet, otherwise `cp` copies into it), then run `install.sh` as above. Binaries that are already there are kept and not downloaded again:

```sh
sudo cp -a /opt/remote-dev-instances/vscode-remote-dev /opt/remote-dev-instances/vscode-remote-dev-terminal-origin
sudo ./fluidcr-terminal/install.sh /opt/remote-dev-instances/vscode-remote-dev-terminal-origin
```

The copied instance must have code-server at `lib/code-server-<CODE_SERVER_VERSION>/`, otherwise the script still downloads a new one. If that instance has no `bin/kubectl` and the node has no internet access, add `--no-kubectl`; `trainer-shell` then uses the `kubectl` on the `PATH` of the `vscode` container.

> The pod uses a hostPath of `type: Directory`. On a node where `install.sh` has not run, the pod does not start, and `kubectl describe pod` reports the missing path.

### 2. Create the prerequisites (once)

```sh
kubectl apply -f prereqs/
```

This creates:

- ServiceAccount `vscode-exec`, allowed `pods/exec` so the editor can exec into the trainer;
- PVC `vscode-workspace-origin`;
- NodePort Service `30893`.

`prereqs/` does **not** create the ServiceAccount `checkpoint-sa` that `checkpoint-pod-vscode-server.sh` uses to call the kubelet. The script takes its token from `kubectl`'s current namespace, `default` unless set otherwise, so that namespace must already have `checkpoint-sa` with checkpoint permission on the kubelet.

### 3. Put the FluidCR wheel and the job on the PVC

On every start, the trainer installs the newest `dist/fluidcr-*.whl` on the PVC. Copy the wheel and `train.py` to the root of the PVC, then chown them to `1000:100`:

```
<PVC>/dist/fluidcr-<version>-py3-none-any.whl
<PVC>/train.py
```

### 4. Create the pod

Set `nodeSelector` in both YAML files to the node you installed on in step 1, then run:

```sh
kubectl apply -f vscode-split-hami.yaml
```

Open the editor at `http://<node>:30893`.
