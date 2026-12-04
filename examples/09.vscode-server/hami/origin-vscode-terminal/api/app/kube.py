"""The only module that talks to the cluster.

Two channels, for two different servers:

* ``kubectl``, shelled out to. The API server is spoken to with the same
  commands an operator would type, so a failed step can be pasted into a
  terminal as-is, and its stdout/stderr is what the caller reads back.
* the kubelet's own ``/checkpoint`` endpoint, over plain HTTPS. It does not
  belong to the API server and kubectl has no verb for it.
"""

import json
import os
import re
import ssl
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Overridable so the API can also be run outside the cluster, where the
# projected token is not mounted and one has to be minted by hand:
#   kubectl create token fluidcr-api -n anhvt-cr --duration=1h > /tmp/token
TOKEN_FILE = os.environ.get(
    "FLUIDCR_API_TOKEN_FILE", "/var/run/secrets/kubernetes.io/serviceaccount/token"
)

# Shipped in the image next to the app; overridable so the API can be run from
# a workstation against a kubeconfig.
KUBECTL = os.environ.get("FLUIDCR_API_KUBECTL", "kubectl")
KUBELET_PORT = int(os.environ.get("FLUIDCR_API_KUBELET_PORT", "10250"))

# Reading a field out of the API server is a round trip, not a job: a minute is
# already generous, and hanging longer than that hides a broken kubeconfig.
QUERY_TIMEOUT = 60

# `Error from server (NotFound): pods "vscode-origin" not found`. Matched rather
# than parsed: kubectl has no exit code for it.
NOT_FOUND = re.compile(r"\(NotFound\)|not found", re.IGNORECASE)


@dataclass
class CommandResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.exit_code == 0

    @property
    def output(self) -> str:
        """Everything the command said, for a message a human has to read."""
        return "\n".join(part for part in (self.stdout.strip(), self.stderr.strip()) if part)


class CommandError(RuntimeError):
    """A command that failed. Carries its result so the step can record it."""

    def __init__(self, result: CommandResult, message: Optional[str] = None) -> None:
        super().__init__(message or f"`{result.command}` exited {result.exit_code}: {result.output}")
        self.result = result


def run(argv: Sequence[str], timeout: int, stdin: Optional[str] = None) -> CommandResult:
    """Run a command to completion.

    A timeout is reported as an ordinary failed result with exit code -1 rather
    than an exception, so that a step records what the command had printed
    before it was killed.
    """
    printable = " ".join(argv)
    try:
        completed = subprocess.run(
            list(argv),
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as expired:
        return CommandResult(
            command=printable,
            exit_code=-1,
            stdout=_text(expired.stdout),
            stderr=(_text(expired.stderr) + f"\ntimed out after {timeout}s").strip(),
        )
    except FileNotFoundError as missing:
        return CommandResult(printable, -1, "", str(missing))

    return CommandResult(printable, completed.returncode, completed.stdout, completed.stderr)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def kubectl(
    args: Sequence[str], timeout: int = QUERY_TIMEOUT, stdin: Optional[str] = None
) -> CommandResult:
    return run([KUBECTL, *args], timeout=timeout, stdin=stdin)


def exec_in_container(
    namespace: str,
    pod: str,
    container: str,
    argv: Sequence[str],
    timeout: int,
) -> CommandResult:
    """`kubectl exec` without a tty.

    No pty on purpose: this reads the command's output as a stream rather than
    showing it to a person, and a pty would bring terminal formatting with it.
    """
    return kubectl(
        ["exec", "-n", namespace, pod, "-c", container, "--", *argv],
        timeout=timeout,
    )


def get_pod(namespace: str, pod: str) -> Dict[str, Any]:
    """The pod object. Raises CommandError if it cannot be read or parsed."""
    result = kubectl(["get", "pod", "-n", namespace, pod, "-o", "json"])
    if not result.ok:
        raise CommandError(result)
    return _parse_pod(result)


def find_pod(namespace: str, pod: str) -> Optional[Dict[str, Any]]:
    """The pod object, or None if the API server says there is no such pod.

    A restore has to tell "this name is free" from "the API server could not be
    asked", and only the first is an answer. Anything else is still a
    CommandError.
    """
    result = kubectl(["get", "pod", "-n", namespace, pod, "-o", "json"])
    if result.ok:
        return _parse_pod(result)
    if NOT_FOUND.search(result.output):
        return None
    raise CommandError(result)


def apply_manifest(manifest: str, timeout: int = QUERY_TIMEOUT) -> CommandResult:
    """`kubectl apply -f -`, with the manifest on stdin.

    No temporary file: the manifest this API applies is the one it just built
    in memory, and a file would be a second copy to keep in step with it. What
    was applied is in the log.
    """
    return kubectl(["apply", "-f", "-"], timeout=timeout, stdin=manifest)


def _parse_pod(result: CommandResult) -> Dict[str, Any]:
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as err:
        raise CommandError(result, f"cannot parse `{result.command}`: {err}") from err


def service_account_token() -> str:
    """The pod's own token.

    A token is not minted for a dedicated account the way the shell script does
    it: this pod already carries one, and rbac-exec.yaml's pattern is to give
    that account the permission rather than the right to mint a second.
    """
    try:
        with open(TOKEN_FILE, "r", encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError as err:
        raise RuntimeError(f"cannot read the service account token from {TOKEN_FILE}: {err}") from err


def post_checkpoint(
    address: str,
    namespace: str,
    pod: str,
    container: str,
    seconds: int,
    token: Optional[str] = None,
    port: Optional[int] = None,
) -> Tuple[int, str]:
    """Ask the kubelet to dump a container. Returns (status, body).

    An HTTP error is an answer here rather than a failure: the kubelet explains
    a refused dump in the body, and that is what the caller needs to see.
    """
    token = token or service_account_token()
    port = port or KUBELET_PORT
    url = f"https://{address}:{port}/checkpoint/{namespace}/{pod}/{container}?timeout={seconds}"

    request = urllib.request.Request(
        url,
        data=b"{}",
        method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    # The kubelet serves a certificate issued for the node, signed by a CA this
    # container holds no copy of. The shell script passes curl -k for the same
    # reason.
    context = ssl._create_unverified_context()

    # Above the timeout handed to the kubelet, so the answer arrives rather than
    # the wait being cut short from this side.
    deadline = seconds + 30
    try:
        with urllib.request.urlopen(request, timeout=deadline, context=context) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8", "replace")
    except urllib.error.URLError as err:
        raise RuntimeError(f"cannot reach the kubelet at {address}:{port}: {err.reason}") from err


def checkpoint_archives(body: str) -> List[str]:
    """Archive paths out of a kubelet answer, or [] if it said something else."""
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return []
    items = payload.get("items")
    return [str(item) for item in items] if isinstance(items, list) else []
