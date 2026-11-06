#!/usr/bin/env bash
# Stage what the pipeline example reads offline onto the shared claim
# fluidcr-checkpoint-shared:
#   /checkpoint/dist/fluidcr-<ver>-py3-none-any.whl   (newest wheel in ../../../dist)
#   /checkpoint/mp-assets/SmolLM2-135M/                (model + tokenizer)
#   /checkpoint/mp-assets/data/tinyshakespeare.txt     (fine-tuning corpus)
# Downloads on this host, then copies through a short-lived pod that mounts the
# claim, so it works from any machine with kubectl access.
set -euo pipefail

NS=fluidcr-demo
CLAIM=fluidcr-checkpoint-shared
POD=fluidcr-mp-stage-assets
MODEL=HuggingFaceTB/SmolLM2-135M
MODEL_FILES="config.json generation_config.json tokenizer.json tokenizer_config.json
  special_tokens_map.json vocab.json merges.txt model.safetensors"
CORPUS_URL=https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

REPO=$(cd "$(dirname "$0")/../../.." && pwd)
WHEEL=$(ls -t "$REPO"/dist/fluidcr-*-py3-none-any.whl | head -1)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"; kubectl -n "$NS" delete pod "$POD" --ignore-not-found --wait=false >/dev/null' EXIT

mkdir -p "$WORK/mp-assets/SmolLM2-135M" "$WORK/mp-assets/data"
for f in $MODEL_FILES; do
  echo "--> $MODEL/$f"
  curl -fsSL --retry 3 -o "$WORK/mp-assets/SmolLM2-135M/$f" \
    "https://huggingface.co/$MODEL/resolve/main/$f"
done
curl -fsSL --retry 3 -o "$WORK/mp-assets/data/tinyshakespeare.txt" "$CORPUS_URL"

kubectl -n "$NS" apply -f - <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: $POD
spec:
  restartPolicy: Never
  containers:
    - name: c
      image: 192.168.40.246:30080/anhvt/curl:8.11.1
      command: ["sleep", "3600"]
      securityContext:
        runAsUser: 0
      volumeMounts:
        - name: checkpoint
          mountPath: /checkpoint
  volumes:
    - name: checkpoint
      persistentVolumeClaim:
        claimName: $CLAIM
EOF
kubectl -n "$NS" wait --for=condition=Ready "pod/$POD" --timeout=5m

# Older wheels go to dist/archive: the pods install /checkpoint/dist/fluidcr-*.whl,
# and two matches make pip refuse the install.
kubectl -n "$NS" exec "$POD" -- sh -c \
  'mkdir -p /checkpoint/dist/archive /checkpoint/mp-assets &&
   for w in /checkpoint/dist/fluidcr-*; do [ -e "$w" ] && mv "$w" /checkpoint/dist/archive/; done; true'
kubectl -n "$NS" cp "$WHEEL" "$POD:/checkpoint/dist/$(basename "$WHEEL")"
kubectl -n "$NS" cp "$WORK/mp-assets/." "$POD:/checkpoint/mp-assets"
kubectl -n "$NS" exec "$POD" -- sh -c 'ls -la /checkpoint/dist /checkpoint/mp-assets/*'
