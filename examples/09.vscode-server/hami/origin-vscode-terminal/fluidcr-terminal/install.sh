#!/bin/sh
# Installs code-server, kubectl and the FluidCR terminal extension into one
# prefix, which the editor container mounts at /opt/remote-dev.
#
#   usage: install.sh [--no-code-server] [--no-kubectl] [prefix]
#
# On a Kubernetes node, against the hostPath the pod mounts (as root, so the
# files can be handed to the pod's user):
#   sudo ./install.sh /opt/remote-dev-instances/vscode-remote-dev-terminal-origin
#
# Idempotent: a downloaded binary is kept, the extension is replaced. Re-run
# after editing anything in this folder, then recreate the pod: code-server
# reads extensions only when it starts.
#
# Environment:
#   CODE_SERVER_VERSION  default 4.136.2
#   KUBECTL_VERSION      default v1.35.0, the cluster's own version, so the
#                        client cannot drift ahead of the API server
#   FLUIDCR_OWNER        uid:gid the prefix is given to when run as root;
#                        default 1000:100, the pod's runAsUser:runAsGroup
#
# Layout of the prefix:
#   bin/code-server                     -> ../lib/code-server-<version>/...
#   bin/kubectl
#   lib/code-server-<version>/
#   extensions/fluidcr.fluidcr-terminal-<version>/
#       bin/trainer-shell, shell/fluidcr.bashrc
#   user-data/                          code-server --user-data-dir
set -eu

with_code_server=1
with_kubectl=1
while [ $# -gt 0 ]; do
  case $1 in
    --no-code-server) with_code_server= ;;
    --no-kubectl) with_kubectl= ;;
    -h|--help) sed -n '2,/^set -eu/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    -*) echo "install: unknown option $1" >&2; exit 2 ;;
    *) break ;;
  esac
  shift
done

PREFIX=${1:-/opt/remote-dev}
SRC=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
CODE_SERVER_VERSION=${CODE_SERVER_VERSION:-4.136.2}
KUBECTL_VERSION=${KUBECTL_VERSION:-v1.35.0}
FLUIDCR_OWNER=${FLUIDCR_OWNER:-1000:100}

case $(uname -m) in
  x86_64) arch=amd64 ;;
  aarch64|arm64) arch=arm64 ;;
  *) echo "install: unsupported architecture $(uname -m)" >&2; exit 1 ;;
esac

fetch() {
  curl -fsSL --retry 5 --retry-all-errors --retry-delay 2 -o "$2" "$1"
}

mkdir -p "$PREFIX/bin" "$PREFIX/lib" "$PREFIX/extensions" "$PREFIX/user-data/User"

# 1. code-server -----------------------------------------------------------
if [ -n "$with_code_server" ]; then
  dir=$PREFIX/lib/code-server-$CODE_SERVER_VERSION
  if [ -x "$dir/bin/code-server" ]; then
    echo "install: code-server $CODE_SERVER_VERSION already present"
  else
    tmp=$(mktemp -d)
    fetch "https://github.com/coder/code-server/releases/download/v$CODE_SERVER_VERSION/code-server-$CODE_SERVER_VERSION-linux-$arch.tar.gz" "$tmp/cs.tar.gz"
    tar -xzf "$tmp/cs.tar.gz" -C "$tmp"
    rm -rf "$dir"
    mv "$tmp/code-server-$CODE_SERVER_VERSION-linux-$arch" "$dir"
    rm -rf "$tmp"
    echo "install: code-server $CODE_SERVER_VERSION -> $dir"
  fi
  # Relative, so it resolves both on the host and wherever the prefix is
  # mounted in a container.
  ln -sfn "../lib/code-server-$CODE_SERVER_VERSION/bin/code-server" "$PREFIX/bin/code-server"
fi

# 2. kubectl ---------------------------------------------------------------
if [ -n "$with_kubectl" ]; then
  if [ -x "$PREFIX/bin/kubectl" ]; then
    echo "install: kubectl already present"
  else
    fetch "https://dl.k8s.io/release/$KUBECTL_VERSION/bin/linux/$arch/kubectl" "$PREFIX/bin/kubectl.tmp"
    chmod 0755 "$PREFIX/bin/kubectl.tmp"
    mv "$PREFIX/bin/kubectl.tmp" "$PREFIX/bin/kubectl"
    echo "install: kubectl $KUBECTL_VERSION -> $PREFIX/bin/kubectl"
  fi
fi

# 3. the extension ---------------------------------------------------------
version=$(sed -n 's/^ *"version": *"\([^"]*\)".*/\1/p' "$SRC/extension/package.json")
ext=$PREFIX/extensions/fluidcr.fluidcr-terminal-$version
rm -rf "$PREFIX"/extensions/fluidcr.fluidcr-terminal-*
mkdir -p "$ext/bin" "$ext/shell"
cp "$SRC/extension/package.json" "$SRC/extension/extension.js" "$ext/"
cp "$SRC/bin/trainer-shell" "$ext/bin/"
cp "$SRC/shell/fluidcr.bashrc" "$ext/shell/"
chmod 0755 "$ext/bin/trainer-shell"
# code-server takes extensions.json as the full list of installed extensions
# and does not register a folder that is missing from it. Without the file it
# scans the directory on its next start and writes the file again, so the
# extensions already installed are kept.
rm -f "$PREFIX/extensions/extensions.json"
echo "install: extension -> $ext"

if [ "$(id -u)" = 0 ]; then
  chown -R "$FLUIDCR_OWNER" "$PREFIX"
fi
echo "install: done; restart code-server to load the extension"
