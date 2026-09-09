#!/bin/bash
# Build a restore manifest from the live Coder workspace pod.
# Run this BEFORE deleting the pod: the manifest is derived from it.
#
# Fill in TAR below, then run ./restore-pod-vscode.sh with no arguments.
# The checkpoint dir is root-only, so list it with:
#   sudo ls -lt /var/lib/kubelet/checkpoints/
set -euo pipefail

NS=anhvt-dcn-ssu-ac-kr
POD=coder-anhvt-anhvt-vscode
CONTAINER=dev
OUT=/home/ubuntu/anhvt/code/FluidCR/examples/vscode/restore-pod-vscode.yaml

# The checkpoint to restore from — edit after every new checkpoint.
TAR=/var/lib/kubelet/checkpoints/checkpoint-coder-anhvt-anhvt-vscode_anhvt-dcn-ssu-ac-kr-dev-2026-09-07T22:42:48+09:00.tar

# A path typed by hand goes stale. Fail here, not later inside kubectl create.
sudo test -f "$TAR" || { echo "no such checkpoint: $TAR" >&2; exit 1; }

kubectl get pod -n "$NS" "$POD" -o yaml | python3 -c '
import sys, yaml

tar, container = sys.argv[1:3]
pod = yaml.safe_load(sys.stdin)

# Traces of the old etcd record. The API server overwrites them on create, but
# a stale resourceVersion turns a later `kubectl apply` of this file into a 409.
for key in ("uid", "resourceVersion", "creationTimestamp", "generation"):
    pod["metadata"].pop(key, None)
pod.pop("status", None)

pod["metadata"].setdefault("annotations", {})[
    "checkpoint-restore.crio.io/" + container] = tar

yaml.safe_dump(pod, sys.stdout)
' "$TAR" "$CONTAINER" > "$OUT"

echo "manifest: $OUT"
echo
echo "next:"
echo "  kubectl delete pod -n $NS $POD"
echo "  kubectl create -f $OUT"
echo "  kubectl wait --for=condition=Ready pod/$POD -n $NS --timeout=300s"
