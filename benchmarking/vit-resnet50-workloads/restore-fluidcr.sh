#!/bin/bash
# Restore FluidCR checkpoint and measure latency: container Ready -> training continues.
# Press Enter when you see the training loop refresh to record the end time.
set -e
POD="vit-resnet-50-finetunning-fluidcr-restore"
NS="fluidcr-benchmark"
MANIFEST="$(dirname "$0")/restore/fluidcr.yaml"

echo "Applying FluidCR restore pod..."
start_ms=$(date +%s%3N)
kubectl apply -f "$MANIFEST"

echo "Waiting for container to be Ready..."
kubectl wait --for=condition=Ready "pod/$POD" -n "$NS" --timeout=300s

echo "Following logs. Press Enter when training continues to record latency."
kubectl logs -f "pod/$POD" -n "$NS" -c trainer 2>&1 &
LOGS_PID=$!
read -r
end_ms=$(date +%s%3N)
kill "$LOGS_PID" 2>/dev/null || true
echo ""
echo "Restore latency: $((end_ms - start_ms)) ms"
