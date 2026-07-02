#!/bin/bash
TOKEN=$(kubectl create token checkpoint-sa --duration=1h)
start_ms=$(date +%s%3N)
kubectl exec -it vit-resnet-50-finetunning -n fluidcr-benchmark -- /bin/bash -c "fluidcr-ctrl checkpoint --rank all"
curl -sk -XPOST -H "Authorization: Bearer $TOKEN" https://localhost:10250/checkpoint/fluidcr-benchmark/vit-resnet-50-finetunning/trainer?timeout=600 -d '{}'
end_ms=$(date +%s%3N)
echo "Checkpoint latency: $((end_ms - start_ms)) ms"