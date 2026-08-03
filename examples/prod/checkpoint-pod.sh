#!/bin/bash
TOKEN=$(kubectl create token checkpoint-sa --duration=1h)
# curl -sk -XPOST -H "Authorization: Bearer $TOKEN" https://localhost:10250/checkpoint/fluidcr-demo/fluidcr-train-pip/trainer?timeout=600 -d '{}'
curl -sk -XPOST -H "Authorization: Bearer $TOKEN" https://localhost:10250/checkpoint/fluidcr-demo/fluidcr-ddp-ray-qwr6w-rank-0-worker-mrtqf/trainer?timeout=600 -d '{}'