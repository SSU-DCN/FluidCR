#!/bin/bash
TOKEN=$(kubectl create token checkpoint-sa --duration=1h)
start_ms=$(date +%s%3N)
kubectl exec -it llm-gpt2-finetunning -n hegm-benchmark -- /bin/bash -c "hegm-ctrl checkpoint --all"
curl -sk -XPOST -H "Authorization: Bearer $TOKEN" https://localhost:10250/checkpoint/hegm-benchmark/llm-gpt2-finetunning/trainer?timeout=600 -d '{}'
end_ms=$(date +%s%3N)
echo "Checkpoint latency: $((end_ms - start_ms)) ms"