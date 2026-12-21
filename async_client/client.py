"""策略侧使用的 AsyncSim 异步客户端。"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
import inspect
import itertools
import math
from typing import Any

from websockets.exceptions import ConnectionClosed

try:
    from websockets.asyncio.client import ClientConnection, connect
except ImportError:  # Isaac Sim's pinned websockets 12 uses the legacy asyncio API.
    from websockets.legacy.client import WebSocketClientProtocol as ClientConnection, connect

from async_runtime.canonical_command import CanonicalCommand
from async_server.protocol import Request, Response
from async_server.transport import MsgpackCodec, TransportError

_CONNECT_SUPPORTS_PROXY = "proxy" in inspect.signature(connect).parameters


class AsyncSimRemoteError(RuntimeError):
    """服务端返回结构化错误时抛出。"""

    def __init__(self, code: str, message: str, error_type: str | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.error_type = error_type


class AsyncSimClient:
    """在单连接上串行关联请求和响应。"""

    def __init__(
        self, uri: str, *, timeout_s: float = 10.0, max_size: int = 64 * 1024 * 1024, env_index: int = 0,
    ):
        if not isinstance(uri, str) or not uri.strip():
            raise ValueError("uri must be a non-empty string")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0.0
        ):
            raise ValueError("timeout_s must be a finite number greater than zero")
        self.uri = uri
        self.timeout_s = float(timeout_s)
        self.max_size = max_size
        if isinstance(env_index, bool) or not isinstance(env_index, int) or env_index < 0:
            raise ValueError("env_index must be a non-negative integer")
        self.env_index = env_index
        self.episode_id: str | None = None
        self._connection: ClientConnection | None = None
        self._request_ids = itertools.count(1)
        self._lock = asyncio.Lock()

    @property
    def connected(self) -> bool:
        return self._connection is not None

    async def connect(self) -> AsyncSimClient:
        if self._connection is None:
            options: dict[str, Any] = {
                "open_timeout": self.timeout_s, "max_size": self.max_size,
                "ping_timeout": max(20.0, self.timeout_s),
            }
            if _CONNECT_SUPPORTS_PROXY:
                options["proxy"] = None
            self._connection = await connect(self.uri, **options)
        return self

    async def request(
        self,
        operation: str,
        payload: Mapping[str, Any] | None = None,
        *,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        connection = self._require_connection()
        request_id = request_id or f"request-{next(self._request_ids):08d}"
        request = Request(request_id, operation, {} if payload is None else payload)
        async with self._lock:
            try:
                await asyncio.wait_for(connection.send(MsgpackCodec.encode(request.to_dict())), self.timeout_s)
                raw_response = await asyncio.wait_for(connection.recv(), self.timeout_s)
                response = Response.from_dict(MsgpackCodec.decode(raw_response))
                if response.request_id != request.request_id:
                    raise RuntimeError(
                        f"response request_id {response.request_id!r} does not match {request.request_id!r}"
                    )
            except BaseException:
                await self.disconnect()
                raise
        if not response.ok:
            error = response.error or {}
            raise AsyncSimRemoteError(
                str(error.get("code", "remote_error")),
                str(error.get("message", "unknown remote error")),
                None if error.get("type") is None else str(error["type"]),
            )
        return dict(response.payload)

    async def health(self) -> dict[str, Any]:
        return await self.request("health", {"env_index": self.env_index})

    async def reset(self, *, seed: int | None = None, episode_id: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"env_index": self.env_index}
        if seed is not None:
            payload["seed"] = seed
        if episode_id is not None:
            payload["episode_id"] = episode_id
        result = await self.request("reset", payload)
        self.episode_id = str(result["episode_id"])
        return result

    async def subscribe(self, streams: Sequence[str]) -> dict[str, Any]:
        return await self.request("subscribe", {"streams": list(streams)})

    async def poll(
        self,
        stream: str,
        *,
        after_seq: int | None = None,
        sim_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"stream": stream}
        if after_seq is not None:
            payload["after_seq"] = after_seq
        if sim_ts is not None:
            payload["sim_ts"] = sim_ts
        result = await self.request("poll", payload)
        return list(result["packets"])

    async def get_latest(self, stream: str, *, sim_ts: float | None = None) -> dict[str, Any] | None:
        payload: dict[str, Any] = {"stream": stream}
        if sim_ts is not None:
            payload["sim_ts"] = sim_ts
        result = await self.request("get_latest", payload)
        packet = result["packet"]
        return None if packet is None else dict(packet)

    async def read_snapshot(self, streams: Sequence[str], *, sim_ts: float | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"streams": list(streams)}
        if sim_ts is not None:
            payload["sim_ts"] = sim_ts
        return await self.request("read_snapshot", payload)

    async def submit_command(
        self, command: CanonicalCommand | Mapping[str, Any], *, request_id: str | None = None
    ) -> dict[str, Any]:
        raw = command.to_dict() if isinstance(command, CanonicalCommand) else dict(command)
        return await self.request("submit_command", {"command": raw}, request_id=request_id)

    async def get_metrics(self) -> dict[str, Any]:
        return await self.request("get_metrics")

    async def submit_action_chunk(self, chunk, *, request_id=None):
        raw = chunk.to_dict() if hasattr(chunk, "to_dict") else dict(chunk)
        return await self.request("submit_action_chunk", {"chunk":raw}, request_id=request_id)

    async def get_result(self) -> dict[str, Any]:
        return await self.request("get_result")

    async def disconnect(self) -> None:
        connection = self._connection
        self._connection = None
        self.episode_id = None
        if connection is not None:
            await connection.close()

    async def close(self) -> None:
        connection = self._connection
        if connection is None:
            return
        try:
            await self.request("close")
        except (AsyncSimRemoteError, ConnectionClosed, OSError, RuntimeError, TimeoutError, TransportError):
            pass
        finally:
            await self.disconnect()

    async def __aenter__(self) -> AsyncSimClient:
        return await self.connect()

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.close()

    def _require_connection(self) -> ClientConnection:
        if self._connection is None:
            raise RuntimeError("client is not connected")
        return self._connection
