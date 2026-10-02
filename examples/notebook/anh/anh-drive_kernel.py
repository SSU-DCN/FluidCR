"""Drive the notebook headlessly: open it through the contents API, start a
kernel session bound to it, and run its cells over the kernel websocket.

Runs INSIDE the kernel pod, so no port-forward is needed:

    kubectl -n fluidcr-notebook exec -i fluidcr-notebook-demo -c notebook -- \
        sh -c 'cat > /tmp/drive.py && python /tmp/drive.py' \
        < examples/notebook/anh-drive_kernel.py

It exercises both write paths into the notebook trust store (GET signs on load,
PUT signs on save), which is what makes a later checkpoint reproduce the stale
sqlite lock when NotebookNotary.db_file is left on disk.

Copy examples/notebook/anh.ipynb to /home/jovyan/work/anh.ipynb in the pod first.
"""
import json
import sys
import time
import uuid

import requests
import websocket

BASE = "http://localhost:8888"
TOKEN = "fluidcr"
H = {"Authorization": "token " + TOKEN}
PATH = "work/anh.ipynb"


def contents_get():
    r = requests.get(
        BASE + "/api/contents/" + PATH,
        params={"type": "notebook", "content": "1"},
        headers=H,
        timeout=30,
    )
    print("GET /api/contents/%s -> %s" % (PATH, r.status_code), flush=True)
    return r


def main():
    r = contents_get()
    if r.status_code != 200:
        print("contents API failed before we even started:", r.text[:500])
        return 1
    cells = [
        "".join(c["source"]) for c in r.json()["content"]["cells"]
        if c["cell_type"] == "code" and "".join(c["source"]).strip()
    ]
    print("code cells to run: %d" % len(cells), flush=True)

    s = requests.post(
        BASE + "/api/sessions",
        headers=H,
        json={
            "path": PATH,
            "type": "notebook",
            "name": "anh.ipynb",
            "kernel": {"name": "python3"},
        },
        timeout=60,
    )
    s.raise_for_status()
    kid = s.json()["kernel"]["id"]
    print("kernel:", kid, flush=True)

    ws = websocket.create_connection(
        "ws://localhost:8888/api/kernels/%s/channels?token=%s" % (kid, TOKEN),
        timeout=30,
    )

    def run(code, wait_idle=True, collect=20.0):
        msg_id = uuid.uuid4().hex
        ws.send(json.dumps({
            "header": {
                "msg_id": msg_id,
                "username": "driver",
                "session": uuid.uuid4().hex,
                "msg_type": "execute_request",
                "version": "5.3",
            },
            "parent_header": {},
            "metadata": {},
            "content": {
                "code": code,
                "silent": False,
                "store_history": True,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": True,
            },
            "channel": "shell",
        }))
        deadline = time.time() + collect
        while time.time() < deadline:
            ws.settimeout(max(0.5, deadline - time.time()))
            try:
                m = json.loads(ws.recv())
            except Exception:
                break
            if m.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            t = m["msg_type"]
            c = m.get("content", {})
            if t == "stream":
                sys.stdout.write(c.get("text", ""))
                sys.stdout.flush()
            elif t == "error":
                print("ERROR:", c.get("ename"), c.get("evalue"), flush=True)
                print("\n".join(c.get("traceback", []))[:2000], flush=True)
            elif t == "execute_result":
                print(c.get("data", {}).get("text/plain", ""), flush=True)
            elif t == "status" and c.get("execution_state") == "idle" and wait_idle:
                return

    for i, code in enumerate(cells):
        print("\n===== running cell %d =====" % i, flush=True)
        run(code, collect=90.0 if i else 60.0)

    ws.close()
    # Saving signs the notebook -- the other write path into the trust store.
    nb = contents_get().json()
    p = requests.put(
        BASE + "/api/contents/" + PATH,
        headers=H,
        json={"type": "notebook", "format": "json", "content": nb["content"]},
        timeout=60,
    )
    print("PUT /api/contents/%s -> %s" % (PATH, p.status_code), flush=True)
    return 0


sys.exit(main())
