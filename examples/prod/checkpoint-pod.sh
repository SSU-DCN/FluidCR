#!/bin/bash
TOKEN=$(kubectl create token checkpoint-sa --duration=1h)
curl -sk -XPOST -H "Authorization: Bearer $TOKEN" https://localhost:10250/checkpoint/fluidcr-demo/fluidcr-train-pip-inject-whook/trainer?timeout=600 -d '{}'
# curl -sk -XPOST -H "Authorization: Bearer $TOKEN" https://localhost:10250/checkpoint/fluidcr-demo/fluidcr-ddp-rank1-0/trainer?timeout=600 -d '{}'