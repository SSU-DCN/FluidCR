#!/usr/bin/env bash
# Publishes this directory as the ConfigMap the init container of
# pod-gpu.yaml / restore-pod-gpu.yaml reads. Re-run after editing either file;
# the pod picks the new copy up the next time it starts.
set -euo pipefail

NS=${NS:-anhvt-cr}
HERE=$(cd "$(dirname "$0")" && pwd)

kubectl create configmap cnlab-fluidcr-shell -n "$NS" \
  --from-file=fluidcr.bashrc="$HERE/fluidcr.bashrc" \
  --from-file=session-shell="$HERE/session-shell" \
  --dry-run=client -o yaml | kubectl apply -f -
