#!/usr/bin/env bash
# One FluidCR round for a Ray example pod, without the operator: park the Ray
# job (every Ray Train rank saves at the same step and the local Ray instance
# is shut down), CRIU-dump the container through the apiserver node proxy,
# recreate the pod from the archive, resume, and check that every rank
# continues from the saved step.
#
#   ./checkpoint-restore.sh single-training/training-pod.yaml
#   ./checkpoint-restore.sh distributed-training/training-pod.yaml
#   ./checkpoint-restore.sh rllib-training/training-pod.yaml   (steps = RLlib iterations)
#
# The pod is restored on the node it ran on, unless DEST=<node>:<claim template>
# names another node and the ResourceClaimTemplate for its GPU:
#
#   DEST=gpu-3:fluidcr-ray-single-gpu-5090 ./checkpoint-restore.sh single-training/training-pod.yaml
#
# The archive is then copied over ssh into ~/fluidcr-archives of the ssh account
# on the destination. Set SSH_<node>=<user@host> (dashes as underscores) for
# nodes not reachable by name; SSH defaults to "ssh" (e.g. SSH="sshpass -e ssh"
# with SSHPASS exported). Reading the root-owned archive on the source runs
# "$SUDO cat", SUDO defaulting to "sudo -n".
set -euo pipefail
SSH=${SSH:-ssh}
SUDO=${SUDO:-sudo -n}
cd "$(dirname "$0")"
MANIFEST=${1:?usage: $0 <training-pod.yaml>}
read -r NS POD CTR < <(python3 - "$MANIFEST" <<'PY'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))
print(d["metadata"]["namespace"], d["metadata"]["name"], d["spec"]["containers"][0]["name"])
PY
)
ts() { date +%T; }
on_node() {
  local node=$1; shift
  if [ "$node" = "$(hostname)" ]; then bash -c "$*"; else
    local v="SSH_${node//-/_}"; $SSH "${!v:-$node}" "$*"; fi
}
echo "$(ts) parking $POD"
kubectl exec -n "$NS" "$POD" -- fluidcr-ctrl checkpoint --rank all --wait
# One step per Ray Train rank / Ray task; an RLlib job reports its iteration.
STEPS=$(kubectl exec -n "$NS" "$POD" -- fluidcr-ctrl status | python3 -c '
import json, sys
s = json.load(sys.stdin)
steps = list(s["ray_rank_steps"].values()) or [s["own_global_step"]]
print(" ".join(str(v) for v in steps))')
echo "$(ts) ranks saved at global steps: $STEPS"

NODE=$(kubectl get pod -n "$NS" "$POD" -o jsonpath='{.spec.nodeName}')
ARCHIVE=$(kubectl create --raw "/api/v1/nodes/$NODE/proxy/checkpoint/$NS/$POD/$CTR?timeout=600" -f /dev/null \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["items"][0])')
echo "$(ts) dumped on $NODE: $ARCHIVE"

DST=$NODE
RCT=$(kubectl get pod -n "$NS" "$POD" -o jsonpath='{.spec.resourceClaims[0].resourceClaimTemplateName}')
if [ -n "${DEST:-}" ]; then DST=${DEST%%:*}; RCT=${DEST#*:}; fi

kubectl delete pod -n "$NS" "$POD" --wait=true

# An archive exists only on the node that wrote it.
if [ "$DST" != "$NODE" ]; then
  dir=$(on_node "$DST" 'mkdir -p ~/fluidcr-archives && cd ~/fluidcr-archives && pwd')
  dest="$dir/$(basename "$ARCHIVE")"
  on_node "$NODE" "$SUDO cat '$ARCHIVE'" | on_node "$DST" "cat > '$dest'"
  ARCHIVE=$dest
  echo "$(ts) archive copied $NODE -> $DST:$dest"
fi

python3 - "$MANIFEST" "$CTR" "$ARCHIVE" "$DST" "$RCT" <<'PY' | kubectl create -f -
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))
d["metadata"].setdefault("annotations", {})[f"checkpoint-restore.crio.io/{sys.argv[2]}"] = sys.argv[3]
d["spec"]["nodeSelector"] = {"kubernetes.io/hostname": sys.argv[4]}
d["spec"]["resourceClaims"][0]["resourceClaimTemplateName"] = sys.argv[5]
print(yaml.safe_dump(d))
PY
for _ in $(seq 1 300); do
  st=$(kubectl get pod -n "$NS" "$POD" -o jsonpath='{.status.containerStatuses[0].state}' 2>/dev/null || true)
  case "$st" in *running*) break;; *Error*|*BackOff*)
    echo "$(ts) restore failing: $st"; exit 1;; esac
  sleep 1
done
echo "$(ts) restored on $DST, resuming"
kubectl exec -n "$NS" "$POD" -- fluidcr-ctrl resume --all

# Every rank must report resuming from the step it saved.
for _ in $(seq 1 120); do
  RESUMED=$(kubectl logs -n "$NS" "$POD" 2>/dev/null | sed -n '/Snapshot complete/,$p' \
    | grep -oE 'resuming from global step [0-9]*|restored from .* at iteration [0-9]*' \
    | awk '{print $NF}' | sort -n | xargs || true)
  [ "$(echo "$RESUMED" | wc -w)" -eq "$(echo "$STEPS" | wc -w)" ] && break
  sleep 2
done
SAVED_SORTED=$(echo "$STEPS" | tr ' ' '\n' | sort -n | xargs)
echo "$(ts) ranks resumed from global steps: ${RESUMED:-none}"
[ "$RESUMED" = "$SAVED_SORTED" ] || { echo "MISMATCH: saved $SAVED_SORTED, resumed ${RESUMED:-none}"; exit 1; }
sleep 20
resumed_logs() { kubectl logs -n "$NS" "$POD" | sed -n '/Snapshot complete/,$p'; }
# The first epoch the script prints must be the saved one (or the next, when
# the save fell on an epoch's last batch): a restarted epoch counter would
# still pass the step check above.
EPOCH=$(resumed_logs | grep -o 'Resuming from epoch [0-9]*' | head -1 | awk '{print $4}' || true)
SHOWN=$(resumed_logs | sed 's/\x1b\[[0-9;]*m//g' | grep -o 'Epoch [0-9]* | Step' | head -1 | awk '{print $2}' || true)
if [ -n "$EPOCH" ] && [ "$SHOWN" != "$EPOCH" ] && [ "$SHOWN" != "$((EPOCH + 1))" ]; then
  echo "EPOCH MISMATCH: resumed epoch $EPOCH, script shows epoch $SHOWN"; exit 1
fi
# RLlib: the first iteration the script reports is the one after the saved one.
ITER=$(resumed_logs | grep -o 'restored from .* at iteration [0-9]*' | head -1 | awk '{print $NF}' || true)
SHOWN_ITER=$(resumed_logs | grep -o '^Iter [0-9]*' | head -1 | awk '{print $2}' || true)
if [ -n "$ITER" ] && [ "$SHOWN_ITER" != "$((ITER + 1))" ]; then
  echo "ITERATION MISMATCH: restored at $ITER, script shows iteration $SHOWN_ITER"; exit 1
fi
resumed_logs | grep -E 'Resuming|Epoch|RLlib|^Iter' | head -8 || true
echo "$(ts) OK"
