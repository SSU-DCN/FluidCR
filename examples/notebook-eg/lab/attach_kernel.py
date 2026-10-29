"""Enterprise Gateway stand-in for the gateway pod of ../lab.yaml.

``python -m attach_kernel receive`` listens on the kernel launcher's response
address, decrypts the connection info the launcher sends (at startup, and
again on SIGUSR1 after a restore) and stores it in CONN_FILE, together with
the address it came from: the kernel pod's IP, which changes on restore.

``AttachProvisioner`` makes JupyterLab connect to that kernel instead of
spawning one. Polls, interrupts and signals go through the launcher's comm
port, the way EG drives a remote kernel.
"""

import asyncio
import base64
import json
import os
import socket
import sys
from typing import Any, Dict, List, Optional

from jupyter_client.provisioning import KernelProvisionerBase

CONN_FILE = os.environ.get("ATTACH_CONN_FILE", "/var/run/attach/kernel.json")
PRIVATE_KEY = os.environ.get("ATTACH_PRIVATE_KEY", "/etc/notebook-lab-key/private.pem")
LISTEN = os.environ.get("ATTACH_LISTEN", "0.0.0.0:8877")
# Long enough for a FluidCR checkpoint round: the kernel exits, the launcher
# parks until resume, and only the respawned kernel reports again.
LAUNCH_TIMEOUT = int(os.environ.get("ATTACH_LAUNCH_TIMEOUT", "900"))


def _log(msg: str) -> None:
    print(f"[attach] {msg}", file=sys.stderr, flush=True)


def _decrypt(payload: bytes, private_key: Any) -> Dict[str, Any]:
    """Reverse of launch_ipykernel.py's _encrypt()."""
    from Cryptodome.Cipher import AES, PKCS1_v1_5
    from Cryptodome.Util.Padding import unpad

    data = json.loads(base64.b64decode(payload))
    aes_key = PKCS1_v1_5.new(private_key).decrypt(base64.b64decode(data["key"]), None)
    if aes_key is None:
        raise ValueError("AES key does not decrypt with this private key")
    conn_info = AES.new(aes_key, AES.MODE_ECB).decrypt(base64.b64decode(data["conn_info"]))
    return json.loads(unpad(conn_info, 16))


def receive() -> None:
    from Cryptodome.PublicKey import RSA

    with open(PRIVATE_KEY) as f:
        private_key = RSA.import_key(f.read())
    host, port = LISTEN.rsplit(":", 1)
    server = socket.create_server((host, int(port)))
    _log(f"listening on {LISTEN}")
    while True:
        conn, peer = server.accept()
        chunks = []
        with conn:
            conn.settimeout(10)
            try:
                while True:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    chunks.append(chunk)
            except OSError as e:
                _log(f"receive failed: {e}")
                continue
        payload = b"".join(chunks)
        if not payload:  # startup probe
            continue
        try:
            info = _decrypt(payload, private_key)
        except Exception as e:
            _log(f"dropped payload: {e}")
            continue
        # The kernel binds 0.0.0.0, so its info carries no usable IP.
        info["kernel_ip"] = peer[0]
        tmp = CONN_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(info, f)
        os.replace(tmp, CONN_FILE)
        _log(
            f"kernel {info.get('kernel_id')} pid {info.get('pid')} "
            f"at {peer[0]} comm_port {info.get('comm_port')}"
        )


class AttachProvisioner(KernelProvisionerBase):
    """Connects to the kernel described by CONN_FILE; never starts or kills one."""

    info: Optional[Dict[str, Any]] = None

    @property
    def has_process(self) -> bool:
        return self.info is not None

    async def _comm(self, request: Dict[str, Any]) -> bool:
        """Send one request to the launcher's server_listener."""
        assert self.info is not None

        def send() -> None:
            addr = (self.info["kernel_ip"], self.info["comm_port"])
            with socket.create_connection(addr, timeout=5) as s:
                s.sendall(json.dumps(request).encode())

        try:
            await asyncio.get_running_loop().run_in_executor(None, send)
            return True
        except OSError:
            return False

    async def poll(self) -> Optional[int]:
        if self.info is None:
            return 1
        return None if await self._comm({"signum": 0}) else 1

    async def wait(self) -> Optional[int]:
        return await self.poll()

    async def send_signal(self, signum: int) -> None:
        await self._comm({"signum": signum})

    async def kill(self, restart: bool = False) -> None:
        self.log.warning("attach: not killing the kernel in the kernel pod")

    async def terminate(self, restart: bool = False) -> None:
        self.log.warning("attach: not terminating the kernel in the kernel pod")

    async def pre_launch(self, **kwargs: Any) -> Dict[str, Any]:
        kwargs = await super().pre_launch(**kwargs)
        kwargs["cmd"] = list(self.kernel_spec.argv)
        return kwargs

    async def _live_info(self) -> Optional[Dict[str, Any]]:
        """CONN_FILE, if the kernel it describes still answers on its comm port.

        After a checkpoint the file still names the kernel that exited; the
        respawned kernel overwrites it once it is up.
        """
        try:
            with open(CONN_FILE) as f:
                self.info = json.load(f)
        except (OSError, ValueError):
            return None
        return self.info if await self._comm({"signum": 0}) else None

    async def launch_kernel(self, cmd: List[str], **kwargs: Any) -> Dict[str, Any]:
        for _ in range(LAUNCH_TIMEOUT):
            info = await self._live_info()
            if info is not None:
                break
            await asyncio.sleep(1)
        else:
            self.info = None
            raise RuntimeError(f"no live kernel has reported to {LISTEN} yet")
        self.connection_info = {
            "transport": info["transport"],
            "ip": info["kernel_ip"],
            "shell_port": info["shell_port"],
            "iopub_port": info["iopub_port"],
            "stdin_port": info["stdin_port"],
            "control_port": info["control_port"],
            "hb_port": info["hb_port"],
            "signature_scheme": info["signature_scheme"],
            "key": info["key"].encode(),
        }
        self.log.info(
            f"attach: connected to kernel {info.get('kernel_id')} pid {info.get('pid')} "
            f"at {info['kernel_ip']}"
        )
        return self.connection_info

    async def cleanup(self, restart: bool = False) -> None:
        if not restart:
            self.info = None


if __name__ == "__main__":
    if sys.argv[1:] != ["receive"]:
        sys.exit("usage: python -m attach_kernel receive")
    receive()
