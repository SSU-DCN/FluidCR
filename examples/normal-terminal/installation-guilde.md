# Installation: normal terminal pod

Main steps only. Background, measurements and pitfalls are in
[README.md](README.md). Run every command from `examples/normal-terminal`.
The manifests use namespace `anhvt-cr` and pod `cnlab-sshd-gpu`; adjust them
together if yours differ.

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

This produces `dist/` with the wheel. Copy it to NFS shared storage the pods can read, for example the folder backing the `cnlab-workspace` PVC ([workspace-pvc.yaml](workspace-pvc.yaml)). This is temporary; a webhook will replace it later.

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
  kubelet checkpoint API. The pod itself needs no RBAC.

# 2. Prepare (once)

```bash
# SSH key and the Secret holding its public half
ssh-keygen -t ed25519 -N '' -C 'cnlab-k8s-test' -f ./cnlab-k8s-key
kubectl create secret generic cnlab-sshd-test-keys -n anhvt-cr \
  --from-literal=authorized_keys_b64="$(base64 -w0 < ./cnlab-k8s-key.pub)" \
  --dry-run=client -o yaml | kubectl apply -f -

# Workspace: the pod installs the FluidCR wheel from it at startup
kubectl apply -f workspace-pvc.yaml
```

Copy `dist/fluidcr-*.whl` and your training script (e.g. `train.py`) into the
root of the `cnlab-workspace` volume, owned by `1000:100`.

## 3. Install the FluidCR shell extension

```bash
./fluidcr-shell/install.sh
```

This publishes `fluidcr.bashrc` and `session-shell` as ConfigMap
`cnlab-fluidcr-shell`; the init container copies them to `/remote-dev`.
Re-run it only after editing either file, then recreate the pod.

## 4. Start the pod

```bash
kubectl apply -f pod-gpu-v2.yaml      # set kubernetes.io/hostname and gpumem/gpucores first
kubectl wait --for=condition=Ready pod/cnlab-sshd-gpu -n anhvt-cr --timeout=300s
kubectl exec -n anhvt-cr cnlab-sshd-gpu -c kernel -- ls /remote-dev
# -> authorized_keys  cnlab-sshd  fluidcr.bashrc  session-shell
```

## 5. Open a shell and run a job

Any of the following gives the FluidCR shell (a plain `kubectl exec ... -- bash`
does not):

```bash
# SSH
kubectl port-forward -n anhvt-cr pod/cnlab-sshd-gpu 12223:2222
ssh -i "$PWD/cnlab-k8s-key" -o IdentitiesOnly=yes -p 12223 cnlabuser@127.0.0.1

# kubectl exec; leave with `exit`, not by closing the terminal
kubectl exec -n anhvt-cr -it cnlab-sshd-gpu -- /remote-dev/session-shell

# kubectl exec, hung up automatically when the client ends
./fluidcr-shell/exec-shell
```

In the shell:

```bash
cd ~/work && python train.py     # runs under fluidcr-launcher, survives the session
```

## 6. Checkpoint

```bash
# Park the job: the worker releases the GPU, the launcher waits for a controller
kubectl -n anhvt-cr exec cnlab-sshd-gpu -c kernel -- fluidcr-ctrl checkpoint --rank all
kubectl -n anhvt-cr exec cnlab-sshd-gpu -c kernel -- tail -1 /home/jovyan/logs/train.log
# -> [Launcher] Lock at ... Waiting for controller...

# Dump through the kubelet of the pod's node; prints the tar path on that node
./checkpoint-pod-terminal.sh
```

Do not skip the park step: a dump taken mid-training reports success but does
not restore.

## 7. Restore

1. To restore on another node, copy the tar to the same path
   (`/var/lib/kubelet/checkpoints/...`) on the target node, owned by root,
   mode 600, and compare `sha256sum` on both nodes.
2. Edit [restore-pod-gpu-v2.yaml](restore-pod-gpu-v2.yaml):
   - `checkpoint-restore.crio.io/kernel`: the tar path;
   - `kubernetes.io/hostname`: the target node;
   - `nvidia.com/gpumem` / `gpucores`: the slice the restored job should get.
3. Recreate the pod and resume:

```bash
kubectl delete pod cnlab-sshd-gpu -n anhvt-cr
kubectl create -f restore-pod-gpu-v2.yaml
kubectl wait --for=condition=Ready pod/cnlab-sshd-gpu -n anhvt-cr --timeout=300s
kubectl -n anhvt-cr exec cnlab-sshd-gpu -c kernel -- fluidcr-ctrl resume --all
kubectl -n anhvt-cr exec cnlab-sshd-gpu -c kernel -- tail -3 /home/jovyan/logs/train.log
```

Always resume through `kubectl exec`, not from an SSH session: SSH sessions
restored with the pod keep the HAMi limits of the first pod in the chain.

## Alternative: fluidcr-api

The `fluidcr-api` service (NodePort 30088 in `anhvt-cr`) runs steps 6 and 7
for you, except the tar copy between nodes. It keeps the pod's resources: to
change gpumem, edit `nvidia.com/gpumem` inside `pod_yaml` in `ck.json` before
the restore call. Its checkpoint call reads the pod's
`last-applied-configuration`, so the pod must have been created with
`kubectl apply`.

```bash
API=http://<node IP>:30088/api/v1/vscode
# add -H "Authorization: Bearer <token>" if FLUIDCR_API_AUTH_TOKEN is set
curl -s -X POST "$API/checkpoint/anhvt-cr/cnlab-sshd-gpu/kernel" > ck.json
kubectl delete pod cnlab-sshd-gpu -n anhvt-cr
# copy the tar to the target node if it differs from .node in ck.json
curl -s -X POST "$API/restore/anhvt-cr/cnlab-sshd-gpu/kernel?node=<target node>&resume_after_restore=true" \
  -H 'Content-Type: application/json' --data-binary @ck.json
```

Each step it ran is logged in `kubectl logs deploy/fluidcr-api -n anhvt-cr`.
