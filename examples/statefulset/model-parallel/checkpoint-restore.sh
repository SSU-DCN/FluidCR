#!/usr/bin/env bash
# One FluidCR round for pp-statefulset.yaml without the operator: park the
# target ranks, CRIU-dump them through the apiserver node proxy, scale them
# down, restore them (optionally on another node), resume, and check that all
# ranks train on the same batch at the same step again.
#
#   ./checkpoint-restore.sh <coordinator-rank> <target-rank>...
#   ./checkpoint-restore.sh 0 1            # partial: stage 1, same node
#   ./checkpoint-restore.sh 0 0 1 2        # full checkpoint
#   DEST_2=gpu-3:fluidcr-mp-gpu-hami-5090 ./checkpoint-restore.sh 0 2
#
# DEST_<rank>=<node>:<ResourceClaimTemplate> restores that rank on another node.
# The archive is then copied over ssh into ~/fluidcr-archives of the ssh account
# on the destination (crio reads it from there as root). Set SSH_<node>=<user@host>
# for nodes not reachable by name; SSH defaults to "ssh" (e.g. SSH="sshpass -e ssh"
# with SSHPASS exported). Reading the root-owned archive on the source runs
# "$SUDO cat", SUDO defaulting to "sudo -n".
# HOLD=<seconds> keeps the targets down that long before restoring.
set -euo pipefail
NS=fluidcr-demo
SSH=${SSH:-ssh}
SUDO=${SUDO:-sudo -n}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

[ $# -ge 2 ] || { sed -n '2,20p' "$0"; exit 2; }
COORD=$1; shift
TARGETS=("$@")
SPEC=$(IFS=,; echo "${TARGETS[*]}")
[ ${#TARGETS[@]} -eq "$(kubectl get pod -n $NS -l app=fluidcr-mp-sts --no-headers | wc -l)" ] && SPEC=all

ts() { date +%T; }
pod() { echo "fluidcr-mp-rank$1-0"; }
status() { kubectl exec -n $NS "$(pod "$1")" -- fluidcr-ctrl status 2>/dev/null; }
on_node() {
  local node=$1; shift
  if [ "$node" = "$(hostname)" ]; then bash -c "$*"; else
    local v="SSH_${node//-/_}"; $SSH "${!v:-$node}" "$*"; fi
}

echo "$(ts) fluidcr-ctrl checkpoint --rank $SPEC via $(pod "$COORD")"
T0=$(date +%s)
kubectl exec -n $NS "$(pod "$COORD")" -- fluidcr-ctrl checkpoint --rank "$SPEC"

declare -A STEP SRC DST RCT ARCHIVE
for r in "${TARGETS[@]}"; do
  until status "$r" | python3 -c 'import json,sys; s=json.load(sys.stdin); sys.exit(0 if s["own_lock"] and s["gpu_workers_alive"]==0 else 1)'; do sleep 1; done
  STEP[$r]=$(status "$r" | python3 -c 'import json,sys; print(json.load(sys.stdin)["own_global_step"])')
  echo "$(ts) rank $r parked at step ${STEP[$r]}"
done

for r in "${TARGETS[@]}"; do
  SRC[$r]=$(kubectl get pod -n $NS "$(pod "$r")" -o jsonpath='{.spec.nodeName}')
  RCT[$r]=$(kubectl get sts -n $NS "fluidcr-mp-rank$r" -o jsonpath='{.spec.template.spec.resourceClaims[0].resourceClaimTemplateName}')
  DST[$r]=${SRC[$r]}
  v="DEST_$r"
  if [ -n "${!v:-}" ]; then DST[$r]=${!v%%:*}; RCT[$r]=${!v#*:}; fi
done
for r in "${TARGETS[@]}"; do
  ( kubectl create --raw "/api/v1/nodes/${SRC[$r]}/proxy/checkpoint/$NS/$(pod "$r")/trainer" -f /dev/null \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)["items"][0])' > "$WORK/archive-$r" ) &
done
wait
for r in "${TARGETS[@]}"; do
  ARCHIVE[$r]=$(cat "$WORK/archive-$r")
  echo "$(ts) rank $r dumped on ${SRC[$r]}: ${ARCHIVE[$r]}"
done

for r in "${TARGETS[@]}"; do kubectl scale sts -n $NS "fluidcr-mp-rank$r" --replicas=0; done
for r in "${TARGETS[@]}"; do kubectl wait --for=delete pod -n $NS "$(pod "$r")" --timeout=300s; done
echo "$(ts) targets scaled down, GPUs free"
[ -n "${HOLD:-}" ] && { echo "$(ts) holding ${HOLD}s"; sleep "$HOLD"; }

# An archive exists only on the node that wrote it.
for r in "${TARGETS[@]}"; do
  [ "${SRC[$r]}" = "${DST[$r]}" ] && continue
  dir=$(on_node "${DST[$r]}" 'mkdir -p ~/fluidcr-archives && cd ~/fluidcr-archives && pwd')
  dest="$dir/$(basename "${ARCHIVE[$r]}")"
  on_node "${SRC[$r]}" "$SUDO cat '${ARCHIVE[$r]}'" | on_node "${DST[$r]}" "cat > '$dest'"
  ARCHIVE[$r]=$dest
  echo "$(ts) rank $r archive copied ${SRC[$r]} -> ${DST[$r]}:$dest"
done

for r in "${TARGETS[@]}"; do
  kubectl patch sts -n $NS "fluidcr-mp-rank$r" --type=json -p="[
    {\"op\":\"add\",\"path\":\"/spec/template/metadata/annotations\",
     \"value\":{\"checkpoint-restore.crio.io/trainer\":\"${ARCHIVE[$r]}\"}},
    {\"op\":\"replace\",\"path\":\"/spec/template/spec/nodeSelector\",
     \"value\":{\"kubernetes.io/hostname\":\"${DST[$r]}\"}},
    {\"op\":\"replace\",\"path\":\"/spec/template/spec/resourceClaims/0/resourceClaimTemplateName\",
     \"value\":\"${RCT[$r]}\"}]"
  kubectl scale sts -n $NS "fluidcr-mp-rank$r" --replicas=1
done
for r in "${TARGETS[@]}"; do
  for _ in $(seq 1 600); do
    st=$(kubectl get pod -n $NS "$(pod "$r")" -o jsonpath='{.status.containerStatuses[0].state}' 2>/dev/null || true)
    case "$st" in *running*) break;; *Error*|*BackOff*)
      echo "$(ts) rank $r restore failing: $st"; kubectl describe pod -n $NS "$(pod "$r")" | tail -3; exit 1;; esac
    sleep 1
  done
done
echo "$(ts) restored: $(for r in "${TARGETS[@]}"; do echo -n "rank$r=${DST[$r]} "; done)"

# Drop the annotation now: a later recreation of the pod would restore the old
# memory image again and silently rewind that rank.
for r in "${TARGETS[@]}"; do
  kubectl patch sts -n $NS "fluidcr-mp-rank$r" --type=json \
    -p='[{"op":"remove","path":"/spec/template/metadata/annotations"}]'
done
# Seed every restored pod's HAMi shared region with the new claim's limits; the
# pod running the resume is seeded by fluidcr-ctrl itself.
for r in "${TARGETS[@]:1}"; do kubectl exec -n $NS "$(pod "$r")" -- nvidia-smi -L >/dev/null; done
kubectl exec -n $NS "$(pod "${TARGETS[0]}")" -- fluidcr-ctrl resume --all
echo "$(ts) resumed after $(( $(date +%s) - T0 ))s"

CK=${STEP[${TARGETS[0]}]}
WANT=$(( (CK / 10 + 4) * 10 ))
LAST=$(( $(kubectl get pod -n $NS -l app=fluidcr-mp-sts --no-headers | wc -l) - 1 ))
echo "$(ts) waiting for rank $LAST to pass global step $WANT"
timeout 600 bash -c "until kubectl logs -n $NS $(pod $LAST) --tail=3 2>/dev/null | python3 -c 'import re,sys; g=[int(x) for x in re.findall(r\"Global (\\d+)\", sys.stdin.read())]; sys.exit(0 if g and max(g) >= $WANT else 1)'; do sleep 3; done"
sleep 8
python3 - "$NS" "$CK" "$LAST" <<'PY'
import re, subprocess, sys
ns, ck, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
seen = {}
for r in range(last + 1):
    out = subprocess.run(["kubectl", "logs", "-n", ns, f"fluidcr-mp-rank{r}-0", "--tail=40"],
                         capture_output=True, text=True).stdout
    seen[r] = {int(g): (int(e), int(s), b) for e, s, g, b in
               re.findall(r"Epoch (\d+) \| Step (\d+) \| Global (\d+) \| batch_sum (\d+)", out)}
common = [g for g in set.intersection(*(set(v) for v in seen.values())) if g > ck]
if not common:
    sys.exit(f"LOCKSTEP MISMATCH: no common global step after {ck}")
g = max(common)
rows = {r: seen[r][g] for r in seen}
ok = len(set(rows.values())) == 1
print("LOCKSTEP", "OK" if ok else "MISMATCH", "at global", g, "(epoch, step, batch_sum):", rows)
sys.exit(0 if ok else 1)
PY
