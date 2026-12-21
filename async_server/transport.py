"""WebSocket 二进制帧上的 msgpack 传输。"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import math
from threading import Event, Thread, current_thread
from typing import Any

import msgpack
import msgpack_numpy
from websockets.exceptions import ConnectionClosed

try:
    from websockets.asyncio.server import Server, ServerConnection, serve
except ImportError:  # RoboDojo 的 Isaac 环境当前固定使用 websockets 12.x。
    from websockets.legacy.server import WebSocketServer as Server, WebSocketServerProtocol as ServerConnection, serve

from async_server.server import AsyncSimServer


class TransportError(ValueError):
    """网络帧无法按 AsyncSim msgpack 协议解析时抛出。"""


class MsgpackCodec:
    """编码标准容器，并为数组类对象提供兼容转换。"""

    @classmethod
    def encode(cls, value: Mapping[str, Any]) -> bytes:
        if not isinstance(value, Mapping):
            raise TransportError("msgpack root value must be a mapping")
        try:
            return msgpack.packb(dict(value), use_bin_type=True, default=cls._default)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TransportError(f"failed to encode msgpack payload: {exc}") from exc

    @staticmethod
    def decode(message: str | bytes) -> dict[str, Any]:
        if not isinstance(message, bytes):
            raise TransportError("AsyncSim accepts binary msgpack WebSocket frames only")
        try:
            value = msgpack.unpackb(
                message,
                raw=False,
                strict_map_key=False,
                object_hook=msgpack_numpy.decode,
            )
        except (msgpack.UnpackException, ValueError) as exc:
            raise TransportError(f"failed to decode msgpack payload: {exc}") from exc
        if not isinstance(value, Mapping):
            raise TransportError("decoded msgpack root value must be a mapping")
        return dict(value)

    @staticmethod
    def _default(value: Any) -> Any:
        if is_dataclass(value) and not isinstance(value, type):
            return asdict(value)
        if isinstance(value, memoryview):
            return value.tobytes()
        encoded = msgpack_numpy.encode(value)
        if encoded is not value:
            return encoded
        tolist = getattr(value, "tolist", None)
        if callable(tolist):
            return tolist()
        raise TypeError(f"unsupported msgpack value {type(value).__name__}")


class WebSocketTransport:
    """每个 WebSocket 连接映射到一个 AsyncSim session。"""

    def __init__(
        self,
        application: AsyncSimServer,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        max_size: int = 64 * 1024 * 1024,
        ping_timeout_s: float = 20.0,
    ):
        if not math.isfinite(ping_timeout_s) or ping_timeout_s <= 0:
            raise ValueError("ping_timeout_s must be finite and greater than zero")
        self.application = application
        self.host = host
        self.port = port
        self.max_size = max_size
        self.ping_timeout_s = float(ping_timeout_s)
        self._server: Server | None = None

    @property
    def bound_port(self) -> int:
        if self._server is None or not self._server.sockets:
            raise RuntimeError("transport is not started")
        return int(self._server.sockets[0].getsockname()[1])

    @property
    def uri(self) -> str:
        return f"ws://{self.host}:{self.bound_port}"

    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await serve(
            self._handle_connection, self.host, self.port,
            max_size=self.max_size, ping_timeout=self.ping_timeout_s,
        )

    async def close(self) -> None:
        server = self._server
        if server is None:
            return
        server.close()
        await server.wait_closed()
        self._server = None

    async def _handle_connection(self, connection: ServerConnection) -> None:
        session = self.application.open_session()
        try:
            async for message in connection:
                close_after_response = False
                try:
                    data = MsgpackCodec.decode(message)
                    close_after_response = data.get("op") == "close"
                    response = await asyncio.to_thread(self.application.handle_raw, session.session_id, data)
                except TransportError as exc:
                    response = self.application.error_response("invalid-request", "invalid_transport", exc)
                try:
                    encoded = MsgpackCodec.encode(response.to_dict())
                except TransportError as exc:
                    fallback = self.application.error_response(response.request_id, "invalid_transport", exc)
                    encoded = MsgpackCodec.encode(fallback.to_dict())
                    close_after_response = False
                await connection.send(encoded)
                if close_after_response and response.ok:
                    break
        except ConnectionClosed:
            pass
        finally:
            await asyncio.to_thread(self.application.disconnect, session.session_id)


class WebSocketTransportThread:
    """在独立 asyncio 线程中持有传输层，避免占用 Isaac Sim 主线程。"""

    def __init__(self, transport: WebSocketTransport, *, startup_timeout_s: float = 10.0):
        if startup_timeout_s <= 0.0:
            raise ValueError("startup_timeout_s must be greater than zero")
        self.transport = transport
        self.startup_timeout_s = float(startup_timeout_s)
        self._ready = Event()
        self._thread: Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._error: BaseException | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def uri(self) -> str:
        return self.transport.uri

    def start(self) -> None:
        if self.running:
            return
        self._ready.clear()
        self._error = None
        self._thread = Thread(target=self._run, name="asyncsim-network", daemon=True)
        self._thread.start()
        if not self._ready.wait(self.startup_timeout_s):
            raise TimeoutError("WebSocket transport did not start in time")
        if self._error is not None:
            raise RuntimeError(f"WebSocket transport failed to start: {self._error}") from self._error

    def close(self, timeout_s: float | None = None) -> None:
        thread = self._thread
        loop = self._loop
        stop = self._stop
        if loop is not None and stop is not None:
            try:
                loop.call_soon_threadsafe(stop.set)
            except RuntimeError:
                pass
        if thread is None or thread is current_thread():
            return
        thread.join(self.startup_timeout_s if timeout_s is None else timeout_s)
        if thread.is_alive():
            raise TimeoutError("WebSocket transport did not stop in time")
        if self._error is not None:
            raise RuntimeError(f"WebSocket transport stopped with an error: {self._error}") from self._error

    def _run(self) -> None:
        try:
            asyncio.run(self._serve())
        except BaseException as exc:
            self._error = exc
            self._ready.set()

    async def _serve(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        try:
            await self.transport.start()
            self._ready.set()
            await self._stop.wait()
        finally:
            await self.transport.close()
            self._stop = None
            self._loop = None
