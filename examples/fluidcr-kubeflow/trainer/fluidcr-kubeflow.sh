#!/usr/bin/env bash
# fluidcr-kubeflow from this checkout (no install), in namespace fluidcr-demo.
#
#   ./fluidcr-kubeflow.sh checkpoint fluidcr-kf-single     # park and dump, pods stay parked
#   ./fluidcr-kubeflow.sh resume fluidcr-kf-single         # go on in place
#   ./fluidcr-kubeflow.sh migrate fluidcr-kf-single        # checkpoint, restore on the same node
#   ./fluidcr-kubeflow.sh restore fluidcr-kf-single        # restore the last checkpoint again
#   ./fluidcr-kubeflow.sh status fluidcr-kf-multi
#
# To another node, the archives are copied over ssh. With password logins
# export SSHPASS and use sshpass; reading the root-owned archive on a node
# without passwordless sudo needs --sudo:
#
#   export SSHPASS=...
#   ./fluidcr-kubeflow.sh migrate fluidcr-kf-single --to gpu-3 \
#     --ssh "sshpass -e ssh" --ssh-host gpu-3=ubuntu@192.168.40.209 \
#     --sudo "gpu-3=echo \$SSHPASS | sudo -S -p ''"
#   ./fluidcr-kubeflow.sh migrate fluidcr-kf-multi --place 1=gpu-3 ...   # node pod 1 only
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export NAMESPACE=${NAMESPACE:-fluidcr-demo}
exec python3 -m fluidcr.kubeflow.cli "$@"
