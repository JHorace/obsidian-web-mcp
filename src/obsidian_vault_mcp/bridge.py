"""The UI bridge: a WebSocket an Obsidian plugin holds open so Claude can act in the live app.

The vault tools work on files; they cannot show the user a note. A phone or a laptop cannot
be reached from a server either, so the device connects out: the plugin opens
``wss://<host>/bridge`` and keeps it open, and a tool sends requests down that connection.

Security model
--------------
- Off unless VAULT_MCP_BRIDGE_TOKEN is set: then the route does not exist and the tools are
  not registered.
- The bearer middleware covers HTTP only; a WebSocket passes it untouched. So the route
  checks its own token, in constant time, BEFORE accepting the connection. The token is not
  VAULT_MCP_TOKEN: it sits in the plugin's settings on every device, and must open nothing
  but this bridge.
- A browser WebSocket cannot set headers, so the token travels as a subprotocol, never in
  the URL, where access logs would keep it.
- A device can only answer requests and report focus. Nothing it sends reads or changes the
  vault, and what it sends is size-capped and never logged.

Protocol (version 1; JSON text messages)
----------------------------------------
The client offers two subprotocols, ``obsidian-bridge.v1`` and ``token.<token>``; the server
selects the first. Then:

  device -> server  {"type": "hello", "device": "<name>"}          first message
  server -> device  {"type": "welcome"}
  device -> server  {"type": "focus"}                              the app came to the front
  server -> device  {"type": "request", "id", "method", "params"}
  device -> server  {"type": "response", "id", "ok": true, "result": {...}}
                    {"type": "response", "id", "ok": false, "error": "<text>"}

Methods: ``open_note`` with params {"path", "heading" (or null), "new_tab"}. When a heading
was asked for, the result holds {"heading_found": true|false}; the note opens either way.
Messages of an unknown type are ignored, so either side can be upgraded first.
"""

from __future__ import annotations

import asyncio
import hmac
import itertools
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from . import config

logger = logging.getLogger(__name__)

SUBPROTOCOL = "obsidian-bridge.v1"
_TOKEN_PREFIX = "token."
HELLO_TIMEOUT_SECONDS = 10.0
REQUEST_TIMEOUT_SECONDS = 10.0
MAX_DEVICES = 10
MAX_MESSAGE_BYTES = 64 * 1024
_DEVICE_NAME = re.compile(r"[\w .()'-]{1,64}")

# Close codes the plugin acts on (4000-4999 are the application's).
CLOSE_BAD_HELLO = 4400
CLOSE_REPLACED = 4409
CLOSE_TOO_MANY = 4429


class BridgeError(Exception):
    """A request that could not be carried out, with a message for the caller."""


@dataclass(eq=False)
class Device:
    """One connected Obsidian app."""

    name: str
    socket: WebSocket
    connected_at: float
    # Order of use across devices: the highest was connected or focused last.
    last_used: int = 0
    pending: dict[str, asyncio.Future] = field(default_factory=dict)

    def fail_pending(self, message: str) -> None:
        for future in self.pending.values():
            if not future.done():
                future.set_exception(BridgeError(message))
        self.pending.clear()


class Bridge:
    """The connected devices. Lives on the server's event loop, so it needs no locks."""

    def __init__(self) -> None:
        self._devices: dict[str, Device] = {}
        self._connecting = 0
        self._uses = itertools.count(1)

    def devices(self) -> list[dict]:
        """The connected devices, the one a request goes to by default first."""
        ordered = sorted(self._devices.values(), key=lambda device: -device.last_used)
        return [
            {
                "device": device.name,
                "connected_at": datetime.fromtimestamp(device.connected_at, tz=timezone.utc).isoformat(),
                "default": index == 0,
            }
            for index, device in enumerate(ordered)
        ]

    def _pick(self, name: str | None) -> Device:
        if not self._devices:
            raise BridgeError("No Obsidian app is connected. Open Obsidian on a device with the bridge plugin.")
        if name is None:
            return max(self._devices.values(), key=lambda device: device.last_used)
        for device in self._devices.values():
            if device.name.casefold() == name.casefold():
                return device
        raise BridgeError(f"No device named {name!r} is connected. Connected: {', '.join(sorted(self._devices))}")

    async def request(self, method: str, params: dict, device: str | None = None) -> tuple[str, dict]:
        """Send one request and wait for its answer; returns (device name, result)."""
        target = self._pick(device)
        request_id = uuid.uuid4().hex
        answer: asyncio.Future = asyncio.get_running_loop().create_future()
        target.pending[request_id] = answer
        try:
            async with asyncio.timeout(REQUEST_TIMEOUT_SECONDS):
                await target.socket.send_json(
                    {"type": "request", "id": request_id, "method": method, "params": params}
                )
                return target.name, await answer
        except TimeoutError:
            raise BridgeError(
                f"{target.name} did not answer within {REQUEST_TIMEOUT_SECONDS:g} seconds; "
                "the app may be in the background"
            ) from None
        except (WebSocketDisconnect, RuntimeError, OSError):
            # Starlette raises either when the socket closed under the send.
            raise BridgeError(f"{target.name} disconnected") from None
        finally:
            target.pending.pop(request_id, None)

    async def endpoint(self, socket: WebSocket) -> None:
        """Serve one device for as long as it stays connected."""
        if not _authorized(socket):
            # Closing before accept answers the handshake with HTTP 403.
            await socket.close()
            return
        if len(self._devices) + self._connecting >= MAX_DEVICES:
            await socket.accept(subprotocol=SUBPROTOCOL)
            await socket.close(CLOSE_TOO_MANY, "too many devices")
            return

        device = None
        self._connecting += 1
        try:
            await socket.accept(subprotocol=SUBPROTOCOL)
            name = await _read_hello(socket)
        except WebSocketDisconnect:
            return
        finally:
            self._connecting -= 1
        if name is None:
            await socket.close(CLOSE_BAD_HELLO, "expected a hello message with a device name")
            return

        try:
            device = Device(name=name, socket=socket, connected_at=time.time(), last_used=next(self._uses))
            replaced = self._devices.get(name)
            self._devices[name] = device
            if replaced is not None:
                # The same device reconnecting: its old connection is usually dead already.
                replaced.fail_pending(f"{name} reconnected")
                try:
                    await replaced.socket.close(CLOSE_REPLACED, "connected again")
                except (RuntimeError, WebSocketDisconnect, OSError):
                    pass
            logger.info("UI bridge: %s connected", name)
            await socket.send_json({"type": "welcome"})
            while True:
                self._receive(device, _parse(await socket.receive()))
        except (WebSocketDisconnect, RuntimeError, OSError):
            pass
        finally:
            device.fail_pending(f"{name} disconnected")
            if self._devices.get(name) is device:
                del self._devices[name]
                logger.info("UI bridge: %s disconnected", name)

    def _receive(self, device: Device, message: dict) -> None:
        kind = message.get("type")
        if kind == "focus":
            device.last_used = next(self._uses)
        elif kind == "response":
            request_id = message.get("id")
            answer = device.pending.get(request_id) if isinstance(request_id, str) else None
            if answer is None or answer.done():
                return  # answered too late, or never asked
            if message.get("ok") is True:
                result = message.get("result")
                answer.set_result(result if isinstance(result, dict) else {})
            else:
                error = message.get("error")
                text = error if isinstance(error, str) and error else "the app refused the request"
                answer.set_exception(BridgeError(f"{device.name}: {text[:500]}"))


def _authorized(socket: WebSocket) -> bool:
    """Whether the handshake offers our protocol and the right token."""
    offered = socket.scope.get("subprotocols") or []
    tokens = [value[len(_TOKEN_PREFIX):] for value in offered if value.startswith(_TOKEN_PREFIX)]
    if SUBPROTOCOL not in offered or len(tokens) != 1 or not config.VAULT_MCP_BRIDGE_TOKEN:
        return False
    return hmac.compare_digest(tokens[0].encode(), config.VAULT_MCP_BRIDGE_TOKEN.encode())


def _parse(event: dict) -> dict:
    """The JSON object in a received message; {} for anything else."""
    if event["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(event.get("code", 1000))
    text = event.get("text")
    if not isinstance(text, str) or len(text) > MAX_MESSAGE_BYTES:
        return {}
    try:
        message = json.loads(text)
    except (ValueError, RecursionError):
        return {}
    return message if isinstance(message, dict) else {}


async def _read_hello(socket: WebSocket) -> str | None:
    """The device name from the first message, or None when it is not a valid hello."""
    try:
        async with asyncio.timeout(HELLO_TIMEOUT_SECONDS):
            message = _parse(await socket.receive())
    except TimeoutError:
        return None
    name = message.get("device")
    if message.get("type") != "hello" or not isinstance(name, str):
        return None
    name = name.strip()
    return name if _DEVICE_NAME.fullmatch(name) else None


bridge = Bridge()


def bridge_route() -> WebSocketRoute:
    return WebSocketRoute(config.BRIDGE_ROUTE, bridge.endpoint)


def require_dependencies() -> None:
    """Raise when uvicorn has nothing to speak WebSocket with; without it every handshake fails."""
    try:
        import websockets  # noqa: F401
    except ImportError:
        raise RuntimeError(
            "VAULT_MCP_BRIDGE_TOKEN is set but the websockets package is missing. "
            'Install the extra: pip install "obsidian-web-mcp[bridge]"'
        ) from None
