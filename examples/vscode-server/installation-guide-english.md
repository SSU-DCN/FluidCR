# VSCode Server checkpoint and restore guide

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

This produces `dist/` with the wheel. Copy it to NFS shared storage the pods can read, for example the folder backing the `vscode-workspace` PVC ([workspace-pvc.yaml](hami/vitu/prereqs/workspace-pvc.yaml)). This is temporary; a webhook will replace it later.

## 2. Deploy the example

The images in the examples point at the in-cluster Harbor, and are also on Docker Hub — on another cluster just swap the prefix:

```
192.168.40.246:30080/anhvt/kernel-huggingface-gpu:3.2.3-cu128
docker.io/anhvtssu/kernel-huggingface-gpu:3.2.3-cu128
```

### 2.1. Start vscode-server

The pod mounts the hostPath `/opt/remote-dev-instances/vscode-remote-dev-modified` at `/opt/remote-dev`. Create it before the first apply, owned by the UID the containers run as: `DirectoryOrCreate` would otherwise leave it `root:root`, and code-server runs as `1000` and has to create `extensions/` inside it.

```bash
sudo install -d -o 1000 -g 100 /opt/remote-dev-instances/vscode-remote-dev-modified
```

Leave it empty: the init container installs code-server on first start. Do not seed it from another instance directory -- those carry a `bin/kubectl` shim that runs commands in the editor container instead of exec-ing into `trainer`.

```bash
kubectl apply -f examples/vscode-server/hami/vitu/prereqs
kubectl apply -f examples/vscode-server/hami/vitu/vscode-split-hami.yaml
```

`prereqs/`: ServiceAccount + exec RBAC, the `vscode-workspace` PVC, and a NodePort Service on `30892`. Set `nodeSelector` in `vscode-split-hami.yaml` to the node you want.

### 2.2. Install the vscode-server extension

Run this on the node the pod runs on, once the pod is Running:

```bash
cd FluidCR/examples/vscode-server
./ui/install.sh /opt/remote-dev-instances/vscode-remote-dev-modified
```

The script installs the extension ([ui/extension/](ui/extension/)) and the button row on the panel ([ui/fluidcr-panel.js](ui/fluidcr-panel.js)). The node needs `python3`; refresh the browser when it finishes. A code-server upgrade drops the buttons — run it again.

### 2.3. Open vscode-server and start a training job

Open `http://<node-ip>:30892/`, click the `CNLab bash` button and type:

```bash
python train.py
```

Copy [hami/vitu/train.py](hami/vitu/train.py) into `/home/jovyan/work` (the `vscode-workspace` PVC). The job runs in the `trainer` container and logs to `/home/jovyan/logs/train.log` — click `VIEW LOGS` to follow it.

## 3. Deploy the checkpoint and restore API

[api/](api/) wraps the checkpoint/restore flow behind the panel buttons as two HTTP endpoints, callable from outside the IDE. The default namespace in `deploy/` is `anhvt-cr`.

```bash
cd FluidCR/examples/vscode-server/api
kubectl apply -f deploy/rbac.yaml
kubectl apply -f deploy/deployment.yaml
kubectl apply -f deploy/service.yaml
```

- Image: `docker.io/anhvtssu/fluidcr-api:0.1.0`. Only rebuild it if you change the code in `api/app/`, then push to your own registry and update `image:`.
- Not pinned to a node; the `nodeAffinity` block is left commented out in `deploy/deployment.yaml`.
- NodePort `30088` in `deploy/service.yaml`, change it if it clashes.

Check it:

```bash
curl -s http://<node-ip>:30088/healthz
```

A full round trip (the checkpoint answer is the restore body):

```bash
curl -s -X POST "http://<node-ip>:30088/api/v1/vscode/checkpoint/anhvt-cr/vscode-split/trainer?resume_after_checkpoint=false" > ck.json

kubectl delete pod vscode-split -n anhvt-cr

curl -s -X POST "http://<node-ip>:30088/api/v1/vscode/restore/anhvt-cr/vscode-split/trainer?node=<node>&resume_after_restore=true" \
  --data-binary @ck.json -H 'Content-Type: application/json'
```

Check `ck.json` **before deleting the pod**: a restore is only possible when `jq -r .status ck.json` says `succeeded`. A failed round leaves `checkpoint_path` empty and the restore answers `422` — read `jq -r .message ck.json` to see where it broke, and take another checkpoint while the pod is still there.

- `resume_after_checkpoint` (default `false`): keep the job running once the dump is written. With `false` the job stays exactly in the state the tar describes, so it can be dumped again if the round fails.
- `node` (default: taken from the body): restore onto a different node.
- `resume_after_restore` (default `false`): resume the job once the container is up.
