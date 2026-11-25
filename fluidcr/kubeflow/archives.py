"""Moving container archives between nodes.

The kubelet writes an archive on the node the pod ran on, readable by root
only. A restore on another node needs a copy there first: the archive is
streamed ``<sudo> cat`` on the source into ``~/fluidcr-archives/`` of the ssh
account on the destination (CRI-O reads it as root from there).
"""

import os
import shlex
import socket
import subprocess
from typing import Dict, Optional

ARCHIVE_DIR = "~/fluidcr-archives"


class ArchiveError(RuntimeError):
    pass


class Nodes:
    """Runs shell commands on cluster nodes: locally on this host's node, else over ssh.

    *ssh*: the ssh command, e.g. ``"sshpass -e ssh"`` with ``SSHPASS`` exported.
    *hosts*: node name -> ssh destination for nodes not reachable by name.
    *sudo*: node name -> command prefix that reads root files there; ``"*"`` is
    the default (``"sudo -n"``).
    """

    def __init__(self, ssh: str = "ssh", hosts: Optional[Dict[str, str]] = None,
                 sudo: Optional[Dict[str, str]] = None, local: Optional[str] = None) -> None:
        self.ssh = shlex.split(ssh)
        self.hosts = dict(hosts or {})
        self.sudo = {"*": "sudo -n", **(sudo or {})}
        self.local = local or socket.gethostname()

    def _argv(self, node: str, command: str):
        if node == self.local:
            return ["bash", "-c", command]
        return [*self.ssh, "-o", "StrictHostKeyChecking=accept-new",
                self.hosts.get(node, node), command]

    def run(self, node: str, command: str, timeout: float = 120) -> str:
        proc = subprocess.run(self._argv(node, command), capture_output=True, text=True,
                              timeout=timeout)
        if proc.returncode != 0:
            raise ArchiveError(f"{node}: {command}: {proc.stderr.strip() or proc.stdout.strip()}")
        return proc.stdout

    def sudo_prefix(self, node: str) -> str:
        return self.sudo.get(node, self.sudo["*"])

    def copy(self, archive: str, src: str, dst: str, timeout: float = 1800) -> str:
        """Copy *archive* from node *src* to node *dst*; its path on *dst*."""
        directory = self.run(dst, f"mkdir -p {ARCHIVE_DIR} && cd {ARCHIVE_DIR} && pwd").strip()
        target = f"{directory}/{os.path.basename(archive)}"
        reader = subprocess.Popen(
            self._argv(src, f"{self.sudo_prefix(src)} cat {shlex.quote(archive)}"),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        writer = subprocess.Popen(
            self._argv(dst, f"cat > {shlex.quote(target)}.part && mv {shlex.quote(target)}.part {shlex.quote(target)}"),
            stdin=reader.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert reader.stdout is not None
        reader.stdout.close()  # the writer owns the pipe now
        try:
            _, werr = writer.communicate(timeout=timeout)
            _, rerr = reader.communicate(timeout=60)
        except subprocess.TimeoutExpired as exc:
            reader.kill()
            writer.kill()
            raise ArchiveError(f"copy of {archive} {src} -> {dst} timed out") from exc
        if reader.returncode != 0:
            raise ArchiveError(f"reading {archive} on {src}: {rerr.decode().strip()}")
        if writer.returncode != 0:
            raise ArchiveError(f"writing {target} on {dst}: {werr.decode().strip()}")
        return target
