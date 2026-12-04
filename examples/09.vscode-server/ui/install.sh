#!/bin/sh
# Install the FluidCR panel buttons and the extension that backs them into a
# code-server tree.
#
# Idempotent: safe to re-run, and re-running is exactly what is needed after
# code-server upgrades itself into a new lib/code-server-<version> directory.
#
#   usage: install.sh [install-prefix]
#
# The prefix defaults to /opt/remote-dev, which is where the pod mounts the
# hostPath. On the node itself pass the real path:
#   ./install.sh /opt/remote-dev-instances/vscode-remote-dev-modified
#
# NOTE: do not run `code-server --list-extensions` (or any other extension CLI
# command) against an instance directory that a running server uses. The CLI
# writes $PREFIX/extensions/extensions.json with the extension location
# serialised as a URI carrying its cached `fsPath` and `external` fields. The
# server reads that same file as the authoritative list of installed
# extensions, registers nothing from it, and the extension never activates --
# so it never opens its bridge port and every panel button fails with
# `bridge returned 500` from code-server's /proxy/<bridgePort>/ route, while
# the buttons themselves still render because they are plain page script.
# Seen on code-server 4.141.0; deleting extensions.json makes the server
# rescan the directory and rewrite the file in its own form.
#
# To check whether the extension loaded, read the log rather than the CLI:
#   grep _doActivateExtension \
#     ~/.local/share/code-server/logs/*/exthost*/remoteexthost.log
set -eu

PREFIX="${1:-/opt/remote-dev}"
SRC_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

VSCODE_DIR="$(ls -d "$PREFIX"/lib/code-server-*/lib/vscode 2>/dev/null | tail -1)"
if [ -z "$VSCODE_DIR" ]; then
  echo "install: no code-server install under $PREFIX" >&2
  exit 1
fi

# 1. the extension --------------------------------------------------------
# Kept outside the code-server tree so a version upgrade cannot take it with
# it; the pod points --extensions-dir here.
mkdir -p "$PREFIX/extensions/fluidcr"
cp "$SRC_DIR/extension/package.json" "$SRC_DIR/extension/extension.js" "$PREFIX/extensions/fluidcr/"
echo "install: extension -> $PREFIX/extensions/fluidcr"

# 2. the panel buttons ----------------------------------------------------
TARGET_DIR="$VSCODE_DIR/out/vs/code/browser/workbench"
HTML="$TARGET_DIR/workbench.html"
[ -f "$HTML" ] || { echo "install: $HTML not found" >&2; exit 1; }

cp "$SRC_DIR/fluidcr-panel.js" "$TARGET_DIR/fluidcr-panel.js"
echo "install: panel script -> $TARGET_DIR/fluidcr-panel.js"

# Keep one pristine copy, and always patch from it: re-running replaces a
# loader written by an older version of this script instead of stacking a
# second one on top.
if [ -f "$HTML.orig" ]; then
  cp "$HTML.orig" "$HTML"
else
  cp "$HTML" "$HTML.orig"
fi

# Static assets are served with max-age=31536000, so the version query string
# (the panel script's own mtime) is what makes a reinstalled fluidcr-panel.js
# load on a plain refresh.
VERSION="$(date -r "$TARGET_DIR/fluidcr-panel.js" +%s 2>/dev/null || date +%s)"

python3 - "$HTML" "$VERSION" <<'PYEOF'
import re
import sys

path, version = sys.argv[1], sys.argv[2]
with open(path, encoding='utf-8') as fh:
    html = fh.read()

# A plain external script, not an inline one. The page's Content-Security-
# Policy allows scripts from its own origin ('self') in every code-server
# version, but allows inline scripts only with a nonce or hash whose form
# changes between versions: code-server 4.136 substitutes a per-request
# {{WORKBENCH_SCRIPT_NONCE}}, while 4.131 has a fixed nonce and hashes and
# leaves that placeholder unexpanded, so an inline loader is blocked there.
#
# The script's URL is taken from the tag the page loads its own workbench.js
# with, so it carries whatever base-URL placeholder this version's server
# expands (and works under a reverse-proxy path prefix the same way).
match = re.search(r'<script[^>]*\ssrc="([^"]*/)workbench\.js"', html)
if not match:
    raise SystemExit('install: no workbench.js <script> tag found in %s' % path)

loader = '\t<!-- FluidCR panel buttons -->\n\t<script src="%sfluidcr-panel.js?v=%s"></script>\n</html>' % (
    match.group(1), version)

if '</html>' not in html:
    raise SystemExit('install: no </html> in %s' % path)

with open(path, 'w', encoding='utf-8') as fh:
    fh.write(html.replace('</html>', loader, 1))
PYEOF

echo "install: loader -> $HTML"
