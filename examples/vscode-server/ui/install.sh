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

if grep -q 'fluidcr-panel.js' "$HTML"; then
  echo "install: loader already present in $HTML"
  exit 0
fi

# Keep one pristine copy so the patch can be reverted without reinstalling.
[ -f "$HTML.orig" ] || cp "$HTML" "$HTML.orig"

python3 - "$HTML" <<'PYEOF'
import sys

path = sys.argv[1]
with open(path, encoding='utf-8') as fh:
    html = fh.read()

# The nonce placeholder is substituted per request by the VS Code web server,
# which is what satisfies the script-src CSP directive. Static assets are
# served with max-age=31536000, so the cache-busting query string is what makes
# an edited fluidcr-panel.js actually reload on a plain refresh.
loader = """	<!-- FluidCR panel buttons -->
	<script nonce="{{WORKBENCH_SCRIPT_NONCE}}">
		(function () {
			var base = document.getElementById('vscode-workbench-web-base-url').getAttribute('data-settings');
			var el = document.createElement('script');
			el.src = new URL(base + '/out/vs/code/browser/workbench/fluidcr-panel.js?v=' + Date.now(), window.location).toString();
			document.head.appendChild(el);
		})();
	</script>
</html>"""

if '</html>' not in html:
    raise SystemExit('install: no </html> in %s' % path)

with open(path, 'w', encoding='utf-8') as fh:
    fh.write(html.replace('</html>', loader, 1))
PYEOF

echo "install: loader -> $HTML"
