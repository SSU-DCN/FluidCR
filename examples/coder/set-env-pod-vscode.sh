#!/bin/bash
# Recreate the Coder workspace pod from its own live spec, with GODEBUG added.
# Use when the Coder template (k8s-gpu-workspace/main.tf) cannot be edited.
#
# Everything running inside the container is lost. The pod name, the node, the PVC
# and the RunAI shared-GPU configmaps survive. Same four steps as the README.
set -euo pipefail

NS=anhvt-dcn-ssu-ac-kr
POD=coder-anhvt-anhvt-vscode
OUT=/home/ubuntu/anhvt/code/FluidCR/examples/vscode/pod-godebug.yaml

# 1. The shared-GPU configmaps are owned by the Pod; without this they go with it.
#    A second run errors because they are already gone — ignore it.
for cm in $(kubectl get cm -n "$NS" -o name | grep shared-gpu || true); do
  kubectl patch -n "$NS" "$cm" --type=json \
    -p '[{"op":"remove","path":"/metadata/ownerReferences"}]' 2>/dev/null || true
done

# 2. Take the spec off the live pod.
kubectl get pod -n "$NS" "$POD" -o yaml > "$OUT.live"

# 3. Strip the stale metadata, add the env var. The API server overwrites these
#    on create rather than refusing them; dropping them keeps the file readable
#    as a manifest, and keeps a later `kubectl apply` of it out of a 409.
python3 - "$OUT.live" "$OUT" <<'PY'
import sys, yaml

pod = yaml.safe_load(open(sys.argv[1]))
for key in ("uid", "resourceVersion", "creationTimestamp", "generation"):
    pod["metadata"].pop(key, None)
pod.pop("status", None)

# Only present if the live pod came from restore-pod-vscode.sh. Keeping it would
# restore that old checkpoint instead of starting clean.
pod["metadata"].get("annotations", {}).pop("checkpoint-restore.crio.io/dev", None)

env = pod["spec"]["containers"][0].setdefault("env", [])
env[:] = [e for e in env if e.get("name") != "GODEBUG"]
env.append({"name": "GODEBUG", "value": "multipathtcp=0"})

yaml.safe_dump(pod, open(sys.argv[2], "w"))
PY

# 4. Left to you, so the delete stays a deliberate act.
echo "manifest: $OUT"
echo
echo "next:"
echo "  kubectl delete pod -n $NS $POD"
echo "  kubectl create -f $OUT"
echo "  kubectl wait --for=condition=Ready pod/$POD -n $NS --timeout=300s"
echo "  kubectl exec -n $NS $POD -c dev -- printenv GODEBUG"
