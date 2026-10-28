#!/bin/bash
# Checkpoints container `kernel` of cnlab-sshd-gpu through the kubelet of the
# node the pod runs on (gpu-1 or gpu-3), and prints the tar path on that node.
# checkpoint-sa lives in namespace default.
NS=${NS:-anhvt-cr}
POD=${POD:-cnlab-sshd-gpu}
NODE_IP=$(kubectl get pod "$POD" -n "$NS" -o jsonpath='{.status.hostIP}')
TOKEN=$(kubectl create token checkpoint-sa -n default --duration=1h)
curl -sk -XPOST -H "Authorization: Bearer $TOKEN" "https://$NODE_IP:10250/checkpoint/$NS/$POD/kernel?timeout=600" -d '{}'
