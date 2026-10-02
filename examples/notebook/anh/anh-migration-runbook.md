# Notebook checkpoint/restore: migration runbook

One full cycle: application-level checkpoint, kubelet/CRIU dump of the whole
pod, CRI-O restore, and resume. Verified 2026-09-30 on a same-node restore.

Every step below states what to check before moving on. A step whose check
fails makes the following steps meaningless -- stop there rather than
continuing.

## 0. Prerequisites

- A node with a GPU, CRI-O, and the kubelet `ContainerCheckpoint` feature.
- `checkpoint-sa` in the current namespace, bound to a role granting
  `nodes/checkpoint`.
- The FluidCR admission webhook running, with the target namespace matched by
  its `namespaceSelector` (check with
  `kubectl get mutatingwebhookconfiguration fluidcr-inject -o jsonpath='{.webhooks[0].namespaceSelector}'`).
- A `ReadWriteMany` storage class whose provisioner is on a Ready node.

Pick the node and put it in both manifests:

```
NODE=<node-name>
sed -i "s/kubernetes.io\/hostname: .*/kubernetes.io\/hostname: $NODE/" \
  examples/notebook/anh/anh-kernel-pod.yaml \
  examples/notebook/anh/anh-kernel-pod-restore.yaml
```

The checkpoint tar is written to the kubelet directory of the node that runs
the pod, so source and restore must be pinned to the same node. Use
`nodeSelector`, never `spec.nodeName`: a pod carrying `nodeName` skips
kube-scheduler, and a HAMi DRA ResourceClaim then never gets allocated.

## 1. Create the pod

```
kubectl apply -f examples/notebook/anh/anh-namespace.yaml
kubectl apply -f examples/notebook/anh/anh-checkpoint-pvc.yaml
kubectl apply -f examples/notebook/anh/anh-kernel-service.yaml
kubectl apply -f examples/notebook/anh/anh-kernel-pod.yaml
```

The Service gives JupyterLab a fixed URL, `http://<node-ip>:30888/lab?token=fluidcr`.
It selects both the source and the restored pod by the `app: fluidcr-notebook`
label, so the URL is unchanged after step 6 and no `port-forward` has to be
re-opened. It is not needed for the CRIU part -- skip it if you drive the
notebook headlessly.

The PVC is required, not optional. Without the `checkpoint-claim` annotation
the webhook mounts an `emptyDir` at `/checkpoint`; an `emptyDir` belongs to a
pod UID, so the restored pod gets an empty one and the worker state saved
before the dump is gone.

Check -- the PVC must be `Bound`, the pod `Running`, and:

```
kubectl -n fluidcr-notebook get pod fluidcr-notebook-demo \
  -o jsonpath='{.metadata.annotations.fluidcr\.dcnlab\.com/injected}{"\n"}'
kubectl -n fluidcr-notebook get pod fluidcr-notebook-demo \
  -o jsonpath='{range .spec.volumes[*]}{.name}{" -> "}{.persistentVolumeClaim.claimName}{"\n"}{end}'
```

Expect `true`, and `fluidcr-checkpoint -> fluidcr-notebook-checkpoint`. If the
second line shows no claim name, the volume is an `emptyDir` and the CRIU part
of this runbook cannot work.

## 2. Start training

```
kubectl -n fluidcr-notebook exec -i fluidcr-notebook-demo -c notebook -- \
  sh -c 'cat > /home/jovyan/work/anh.ipynb' < examples/notebook/anh/anh.ipynb

kubectl -n fluidcr-notebook exec -i fluidcr-notebook-demo -c notebook -- \
  sh -c 'cat > /tmp/drive.py && python /tmp/drive.py' \
  < examples/notebook/anh/anh-drive_kernel.py
```

The driver opens the notebook through the contents API, starts a kernel session
bound to it, runs the cells, and returns while the training cell keeps running.

Check:

```
python examples/notebook/run_checkpoint_test.py \
  -n fluidcr-notebook -p fluidcr-notebook-demo --status
```

`-n` and `-p` are required: the script otherwise looks for a pod labelled
`component=kernel`, which only the Enterprise Gateway template sets. Expect a
worker pid, `generation 1`, the pid listed under `gpu pids`, and a growing step
count.

## 3. Baseline: application-level cycle, no CRIU

Run this before the CRIU part. If it fails, the CRIU part cannot succeed, and
the cause is easier to see here.

```
python examples/notebook/run_checkpoint_test.py \
  -n fluidcr-notebook -p fluidcr-notebook-demo
```

It checkpoints the worker, verifies the pod reached a CPU-only state, releases
the lock, and confirms the loop resumed instead of restarting. Expect
`ALL CHECKS PASSED`. Exit code is 0 only when every check passed.

## 4. Enter the snapshot-safe window

CRIU must run while no process holds the GPU. Wait for training to be running
again, then:

```
kubectl -n fluidcr-notebook exec fluidcr-notebook-demo -c notebook -- \
  fluidcr-ctrl checkpoint --all
```

Check, after a few seconds:

```
kubectl -n fluidcr-notebook exec fluidcr-notebook-demo -c notebook -- sh -c '
  test -f /checkpoint/notebook/lock && echo "lock: present" || echo "lock: MISSING"
  ls -l /checkpoint/notebook/latest.pt
  for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q nvidia && echo "still on GPU: $p"; done
  tail -1 /checkpoint/demo-steps.txt'
```

Required: lock present, `latest.pt` written, no `still on GPU` line. Note the
last step -- it is the number the restored pod must continue from.

The pod now stays in this state until the lock is removed, so there is no time
pressure on the next steps.

## 5. Dump the pod

Run on the node itself; the script talks to `localhost:10250`.

```
./examples/notebook/anh/checkpoint-pod-notebook.sh
```

It returns the tar path. Put it in the restore manifest:

```
TAR=<path from the output>
sed -i "s|checkpoint-restore.crio.io/notebook: \".*\"|checkpoint-restore.crio.io/notebook: \"$TAR\"|" \
  examples/notebook/anh/anh-kernel-pod-restore.yaml
```

If this fails with `type DUMP errno 0`, read `/tmp/criu.log` on the node. Known
causes: VS Code's node io_uring, a Coder agent MPTCP listener, a uprobe that
has fired, a CDI mount over `/lib/firmware`.

## 6. Restore

```
kubectl -n fluidcr-notebook delete pod fluidcr-notebook-demo
kubectl apply -f examples/notebook/anh/anh-kernel-pod-restore.yaml
```

Deleting the source pod is required here, and it is a consequence of the shared
PVC: both pods mount the same volume, so `/checkpoint/notebook/lock` is one
file. Resuming on the restored pod removes the lock the source pod's launcher
is also waiting on, which respawns both workers against the same `latest.pt`
and step log.

The delete is safe for the data -- the tar is on the node's disk and
`latest.pt` is on the PVC -- but there is no way back to the source pod if the
restore fails. Re-running from step 1 is the recovery path.

Check that the process tree came back from the CRIU image rather than a fresh
entrypoint:

```
kubectl -n fluidcr-notebook exec fluidcr-notebook-restored -c notebook -- \
  sh -c 'ps -eo pid,ppid,cmd --sort=pid | head -8; cat /tmp/fluidcr-notebook/default/worker.json'
```

The `ipykernel_launcher` kernel id and the `fluidcr-launcher` pid must be the
same as before the dump, and `replay.jsonl` must still be in the session dir.
A brand-new kernel id means the container restarted normally and the checkpoint
was not used.

If the pod does not start, `kubectl describe` usually names the cause:
`Missing bind mounts /opt/fluidcr` means the `inject` annotation is absent;
`name is reserved` is a stale restartCount; `image not known` is the CRI-O
artifacts store.

## 7. Resume and verify

```
kubectl -n fluidcr-notebook exec fluidcr-notebook-restored -c notebook -- \
  fluidcr-ctrl resume --all
```

The worker respawns with a new generation and replays the tagged cells. Then:

```
kubectl -n fluidcr-notebook exec fluidcr-notebook-restored -c notebook -- sh -c '
  echo "steps: $(wc -l < /checkpoint/demo-steps.txt)"
  echo "last: $(tail -1 /checkpoint/demo-steps.txt)"
  echo "duplicates:"; sort /checkpoint/demo-steps.txt | uniq -d'
```

The test passes when the step count keeps growing past the number recorded in
step 4 and `duplicates` prints nothing. An empty duplicate list is the real
result: it means the loop resumed at the saved step rather than replaying work
it had already done.

Confirm the notebook session survived too:

```
kubectl -n fluidcr-notebook exec fluidcr-notebook-restored -c notebook -- python -c "
import requests
H={'Authorization':'token fluidcr'}
print(requests.get('http://localhost:8888/api/contents/work/anh.ipynb',
                   params={'type':'notebook','content':'1'},headers=H,timeout=20).status_code)
print(requests.get('http://localhost:8888/api/kernels',headers=H,timeout=20).json())"
```

Expect `200` and the same kernel id, still `busy`. A non-200 here points at the
nbsignatures sqlite lock, which the pod avoids with
`--NotebookNotary.db_file=:memory:`.

## Expected false alarm

`kubectl exec nvidia-smi` in the restored pod segfaults with `Fail to open
shrreg ... errno=2`. This is a known HAMi mount skew, not a broken restore:
CRIU restores the mount namespace holding the source pod's UID directory, while
a newly exec'd process gets an env pointing at the new pod's UID. Training is
unaffected because the launcher descends from the restored pid 1 and inherits
the matching env. Judge the restore by the step log, not by `nvidia-smi`.

## Cleanup

```
kubectl -n fluidcr-notebook delete pod fluidcr-notebook-restored
kubectl -n fluidcr-notebook delete svc fluidcr-notebook
kubectl -n fluidcr-notebook delete pvc fluidcr-notebook-checkpoint
```

The checkpoint tar stays in the node's kubelet directory and has to be removed
there.

## Not covered

Cross-node restore. Everything above was verified with source and restore on
the same node. A restore onto a different node additionally depends on matching
NVIDIA driver versions, matching CPU instruction sets (a payload built with
AVX-512 dies on SIGILL on a node without it), and that node being able to
provide the same masked-path mounts.
