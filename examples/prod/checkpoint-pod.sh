#!/bin/bash
# Trigger a CRIU container checkpoint through the kubelet checkpoint API.
# Must be run on the node itself (the endpoint is only served on localhost:10250).
POD=${POD:-fluidcr-train-pip}
NAMESPACE=${NAMESPACE:-fluidcr-demo}
CONTAINER=${CONTAINER:-trainer}
# The ServiceAccount lives in "default"; do not depend on the ambient
# kubectl context namespace, which may point anywhere.
SA_NAMESPACE=${SA_NAMESPACE:-default}

TOKEN=$(kubectl create token checkpoint-sa -n "$SA_NAMESPACE" --duration=1h)
curl -sk -XPOST -H "Authorization: Bearer $TOKEN" \
  "https://localhost:10250/checkpoint/${NAMESPACE}/${POD}/${CONTAINER}?timeout=600" -d '{}'
