#!/bin/sh
# Entrypoint of the lab sidecar: registers the attach provisioner and
# kernelspec, starts the response receiver, then JupyterLab.
set -eu
A=/tmp/attach
mkdir -p "$A/attach_kernel-0.1.dist-info" "$A/share/jupyter/kernels/attached" "$A/config"
cp /etc/notebook-lab/attach_kernel.py "$A/"
cp /etc/notebook-lab/kernel.json "$A/share/jupyter/kernels/attached/"
cp /etc/notebook-lab/jupyter_server_config.py "$A/config/"
printf 'Metadata-Version: 2.1\nName: attach-kernel\nVersion: 0.1\n' \
  > "$A/attach_kernel-0.1.dist-info/METADATA"
printf '[jupyter_client.kernel_provisioners]\nattach-provisioner = attach_kernel:AttachProvisioner\n' \
  > "$A/attach_kernel-0.1.dist-info/entry_points.txt"

export PYTHONPATH="$A" JUPYTER_PATH="$A/share/jupyter" JUPYTER_CONFIG_DIR="$A/config"
python -m attach_kernel receive &
exec /usr/bin/tini -g -- jupyter lab
