#!/bin/bash
# Checkpoints container `kernel` of cnlab-sshd-gpu through the kubelet of the
# node the pod runs on (gpu-1 or gpu-3), and prints the tar path on that node.
# checkpoint-sa lives in namespace default.
NS=${NS:-anhvt-cr}
POD=${POD:-k-cb2591c7-188a-449e-b26e-895bb1eb15a2}
NODE_IP=192.168.40.209
TOKEN=$(kubectl create token checkpoint-sa -n default --duration=1h)
curl -sk -XPOST -H "Authorization: Bearer $TOKEN" "https://$NODE_IP:10250/checkpoint/$NS/$POD/k?timeout=600" -d '{}'
