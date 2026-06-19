#!/bin/bash
TOKEN=$(kubectl create token checkpoint-sa --duration=1h)
curl -sk -XPOST -H "Authorization: Bearer $TOKEN" https://localhost:10250/checkpoint/fluidcr-demo-dev/fluidcr-train-dev/trainer?timeout=600 -d '{}'