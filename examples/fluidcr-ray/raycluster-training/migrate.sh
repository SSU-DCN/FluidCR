#!/usr/bin/env bash
# Move the Ray job's GPU workers through one FluidCR round: park the driver
# (every rank saves to the shared claim, exits and frees its GPU), resize the
# RayCluster's worker groups, resume, and check that every rank continues from
# the step it saved -- on whatever GPUs the cluster has now.
#
#   ./migrate.sh 1 1    # one rank on a V100 (gpu-1), one on the RTX 5090 (gpu-3)
#   ./migrate.sh 2 0    # both ranks back on V100s
#
# No CRIU dump is involved: the head pod (driver parked at its lock) stays,
# and worker pods hold no state once the ranks have saved.
set -euo pipefail
NS=fluidcr-demo
RC=fluidcr-ray-cluster
V100=${1:-1}
RTX=${2:-1}
WANT=$((V100 + RTX))
ts() { date +%T; }
H=$(kubectl get pod -n $NS -l ray.io/cluster=$RC,ray.io/node-type=head -o jsonpath='{.items[0].metadata.name}')
ranks() {
  kubectl exec -n $NS "$H" -- fluidcr-ctrl status \
    | python3 -c 'import json,sys; print(" ".join(f"{k}={v}" for k, v in sorted(json.load(sys.stdin)["ray_rank_steps"].items())))'
}

echo "$(ts) parking the Ray job driven from $H"
kubectl exec -n $NS "$H" -- fluidcr-ctrl checkpoint --rank all --wait
SAVED=$(ranks)
echo "$(ts) saved: $SAVED"

kubectl patch raycluster -n $NS $RC --type=json -p "[
  {\"op\":\"replace\",\"path\":\"/spec/workerGroupSpecs/0/replicas\",\"value\":$V100},
  {\"op\":\"replace\",\"path\":\"/spec/workerGroupSpecs/1/replicas\",\"value\":$RTX}]"
workers() { kubectl get pods -n $NS -l ray.io/cluster=$RC,ray.io/node-type=worker --no-headers 2>/dev/null; }
timeout 600 bash -c "until [ \"\$(kubectl get pods -n $NS -l ray.io/cluster=$RC,ray.io/node-type=worker --no-headers | wc -l)\" -eq $WANT ] \
  && [ \"\$(kubectl get pods -n $NS -l ray.io/cluster=$RC,ray.io/node-type=worker --no-headers | grep -c ' 1/1 *Running')\" -eq $WANT ]; do sleep 3; done"
echo "$(ts) worker pods:"
kubectl get pods -n $NS -l ray.io/cluster=$RC,ray.io/node-type=worker -o wide --no-headers | awk '{print "  " $1, $7}'

# Ray keeps a deleted worker's node ALIVE until its heartbeats time out
# (~30 s). Resuming before that lets Ray schedule the Train controller onto
# the dead node, and the resumed driver fails. Wait for Ray to agree.
alive() {
  kubectl exec -n $NS "$H" -- ray list nodes --filter state=ALIVE --format json 2>/dev/null \
    | python3 -c 'import json,sys; print(len(json.load(sys.stdin)))' 2>/dev/null || echo 0
}
until [ "$(alive)" -eq $((WANT + 1)) ]; do sleep 3; done
echo "$(ts) Ray sees $((WANT + 1)) alive nodes"

FROM=$(kubectl logs -n $NS "$H" | wc -l)
kubectl exec -n $NS "$H" -- fluidcr-ctrl resume --all
new_logs() { kubectl logs -n $NS "$H" | tail -n +"$((FROM + 1))"; }
N=$(echo "$SAVED" | wc -w)
timeout 600 bash -c "until [ \"\$(kubectl logs -n $NS $H | tail -n +$((FROM + 1)) | grep -c 'resuming from global step')\" -ge $N ]; do sleep 3; done"
RESUMED=$(new_logs | grep -o 'resuming from global step [0-9]*' | awk '{print $5}' | sort -n | xargs)
EXPECT=$(echo "$SAVED" | tr ' ' '\n' | cut -d= -f2 | sort -n | xargs)
echo "$(ts) resumed from global steps: $RESUMED"
new_logs | grep -E '\] on |Resuming from epoch' | sed 's/^.*(RayTrainWorker[^)]*) *//' | sed 's/\x1b\[[0-9;]*m//g'
[ "$RESUMED" = "$EXPECT" ] || { echo "MISMATCH: saved $EXPECT, resumed $RESUMED"; exit 1; }
timeout 300 bash -c "until [ \"\$(kubectl logs -n $NS $H | tail -n +$((FROM + 1)) | grep -c 'Epoch .* | Step')\" -ge $((2 * N)) ]; do sleep 3; done"
# The first epoch the script prints must be the saved one (or the next, when
# the save fell on an epoch's last batch): a restarted epoch counter would
# still pass the step check above.
EPOCH=$(new_logs | grep -o 'Resuming from epoch [0-9]*' | head -1 | awk '{print $4}')
SHOWN=$(new_logs | sed 's/\x1b\[[0-9;]*m//g' | grep -o 'Epoch [0-9]* | Step' | head -1 | awk '{print $2}')
if [ -n "$EPOCH" ] && [ "$SHOWN" != "$EPOCH" ] && [ "$SHOWN" != "$((EPOCH + 1))" ]; then
  echo "EPOCH MISMATCH: resumed epoch $EPOCH, script shows epoch $SHOWN"; exit 1
fi
new_logs | grep 'Epoch .* | Step' | head -4 | sed 's/^.*(RayTrainWorker[^)]*) *//' | sed 's/\x1b\[[0-9;]*m//g'
echo "$(ts) OK"
