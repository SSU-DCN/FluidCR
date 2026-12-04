#!/bin/bash
# Parks the notebook kernel of the EG-style kernel pod, then checkpoints
# container `k` through the kubelet of the node the pod runs on, and prints the
# tar path on that node. Nothing is dumped unless
# `fluidcr-ctrl checkpoint --wait` reports the kernel parked and no process in
# `k` still holding the GPU; a kernel that declines keeps running and the
# reason is printed.
# checkpoint-sa lives in namespace default.
set -euo pipefail
NS=${NS:-anhvt-cr}
POD=${POD:-k-cb2591c7-188a-449e-b26e-895bb1eb15a2}
NODE_IP=$(kubectl get pod -n "$NS" "$POD" -o jsonpath='{.status.hostIP}')
kubectl exec -n "$NS" "$POD" -c k -- fluidcr-ctrl checkpoint --rank all --wait
TOKEN=$(kubectl create token checkpoint-sa -n default --duration=1h)
curl -sk -XPOST -H "Authorization: Bearer $TOKEN" "https://$NODE_IP:10250/checkpoint/$NS/$POD/k?timeout=600" -d '{}'
