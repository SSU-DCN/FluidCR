"""Jupyter server config: make jupyter-server-nbmodel work with a Gateway kernel.

NOT NEEDED for the recommended setup. Cell execution recovery lives in the
kernel-checkpoint JupyterLab extension, which records the running msg_id in cell
metadata and reattaches to it on load; that path needs no server-side execution
and no server config at all. Keep this file only if you decide to run
jupyter-server-nbmodel anyway, in which case the three patches below are what
make it work against Enterprise Gateway kernels.

Place at ``~/.jupyter/jupyter_server_config.py`` on the notebook server (not on
the kernel pod) and restart the server.

jupyter-server-nbmodel executes cells on the server so that output is written
into the shared document instead of by the browser. It drives the kernel
through the ordinary jupyter_client API, which assumes a client whose channels
are ZMQ sockets. Enterprise Gateway kernels use ``GatewayKernelClient``, which
multiplexes all five channels over a single websocket to the gateway and
represents each one as a ``ChannelQueue``. Three assumptions break as a result,
and this file repairs each.

1. ``KernelClient`` creates and connects each channel lazily on first access, so
   callers may do ``client = km.client(); await client.wait_for_ready()``.
   ``GatewayKernelClient`` opens its websocket only in ``start_channels()`` and
   its channel properties assert the socket already exists::

       File "jupyter_server/gateway/managers.py", line 797, in shell_channel
           assert self.channel_socket is not None
       AssertionError

   ``wait_for_ready`` is the seam every caller already awaits before using the
   client, so opening the websocket there restores the expected behaviour.

2. ``KernelClient.execute_interactive`` multiplexes iopub and stdin with a
   ``zmq.Poller`` over ``channel.socket``::

       File "jupyter_server_nbmodel/actions.py", line 446, in _execute_snippet
       AttributeError: 'ChannelQueue' object has no attribute 'socket'

   The replacement below keeps the same contract -- send the request, feed every
   matching iopub message to ``output_hook``, answer stdin requests, stop on the
   idle status, return the shell reply -- but polls the two queues instead.

   It deliberately does not call ``ChannelQueue.get_msg()``: that helper waits by
   spinning on ``await asyncio.sleep(0)``, which would burn a core for as long as
   a cell runs. Polling ``get_nowait()`` with a real sleep between attempts costs
   nothing while a cell is quiet, and still hands over output as soon as it lands
   in the queue.

3. ``ChannelQueue`` has no ``msg_ready()``. nbmodel calls it on the stdin and
   shell channels in ``send_input()``, so answering an ``input()`` prompt from a
   cell would fail. A queue knows the answer directly.

It also keeps the collaboration room alive. Outputs are written into the shared
document, and jupyter-collaboration deletes a document from memory 60s after the
last client disconnects -- reopening then rebuilds the room from the .ipynb saved
at disconnect, so everything the kernel produced in between is gone. That is why
keeping output across a closed tab worked only sometimes: it depended on whether
the tab was closed for less than a minute.

Note this does not make server-side execution survive a FluidCR migration:
``GatewayKernelClient._route_responses`` has no reconnect, so the websocket that
CRIU drops is never rebuilt. Use ``%%fluidcr --detach`` plus ``%fluidcr follow``
for that; the job output is a file read by offset and needs no live connection.
"""

import asyncio
import inspect
import time
from queue import Empty

c = get_config()  # noqa: F821

# Never drop a document from memory while the server is up. The default (60s
# after the last client disconnects) silently discards the output of a cell that
# is still running server-side, because nbmodel holds a cell of the room that
# was deleted. Cost: one document copy per notebook opened since server start.
c.YDocExtension.document_cleanup_delay = None

from jupyter_client.utils import ensure_async
from jupyter_server.gateway.managers import ChannelQueue, GatewayKernelClient

# How long to wait before looking at the channel queues again. Output is handed
# on as soon as the router thread queues it; this only bounds how quickly an
# empty queue is re-checked.
_POLL_INTERVAL = 0.02

_original_wait_for_ready = GatewayKernelClient.wait_for_ready


async def _wait_for_ready(self, *args, **kwargs):
    """Open the gateway websocket before the readiness handshake needs it."""
    if getattr(self, "channel_socket", None) is None:
        await self.start_channels()
    return await _original_wait_for_ready(self, *args, **kwargs)


def _drain(queue):
    """Return the next message on *queue*, or None when it is empty."""
    try:
        message = queue.get_nowait()
    except Empty:
        return None
    queue.task_done()
    return message


async def _execute_interactive(
    self,
    code,
    silent=False,
    store_history=True,
    user_expressions=None,
    allow_stdin=None,
    stop_on_error=True,
    timeout=None,
    output_hook=None,
    stdin_hook=None,
):
    """``KernelClient.execute_interactive`` without the ZMQ poller."""
    if allow_stdin is None:
        allow_stdin = self.allow_stdin
    if output_hook is None:
        output_hook = self._output_hook_default

    msg_id = await ensure_async(
        self.execute(
            code,
            silent=silent,
            store_history=store_history,
            user_expressions=user_expressions,
            allow_stdin=allow_stdin,
            stop_on_error=stop_on_error,
        )
    )

    deadline = None if timeout is None else time.monotonic() + timeout
    iopub = self.iopub_channel
    stdin = self.stdin_channel if allow_stdin else None

    def expired():
        return deadline is not None and time.monotonic() > deadline

    while True:
        if expired():
            msg = "Timeout waiting for output"
            raise TimeoutError(msg)

        if stdin is not None:
            request = _drain(stdin)
            if request is not None:
                if stdin_hook is not None:
                    result = stdin_hook(request)
                    if inspect.isawaitable(result):
                        await result
                continue

        message = _drain(iopub)
        if message is None:
            if iopub.response_router_finished:
                msg = "Response router had finished"
                raise RuntimeError(msg)
            await asyncio.sleep(_POLL_INTERVAL)
            continue

        if message["parent_header"].get("msg_id") != msg_id:
            # Output of somebody else's request; the gateway broadcasts iopub.
            continue

        output_hook(message)

        if (
            message["header"]["msg_type"] == "status"
            and message["content"]["execution_state"] == "idle"
        ):
            break

    shell = self.shell_channel
    while True:
        if expired():
            msg = "Timeout waiting for reply"
            raise TimeoutError(msg)
        reply = _drain(shell)
        if reply is None:
            if shell.response_router_finished:
                msg = "Response router had finished"
                raise RuntimeError(msg)
            await asyncio.sleep(_POLL_INTERVAL)
            continue
        if reply["parent_header"].get("msg_id") == msg_id:
            return reply


def _msg_ready(self):
    """Whether a message is waiting on this channel.

    jupyter_client channels offer this; ``ChannelQueue`` does not, and nbmodel
    calls it on stdin and shell in ``send_input()`` to decide whether an input
    request is still outstanding. Without it, answering an ``input()`` prompt
    from a cell fails with AttributeError.
    """
    return not self.empty()


ChannelQueue.msg_ready = _msg_ready
GatewayKernelClient.wait_for_ready = _wait_for_ready
GatewayKernelClient.execute_interactive = _execute_interactive
