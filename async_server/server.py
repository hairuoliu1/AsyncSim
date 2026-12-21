"""AsyncSim 请求分发和独立服务进程入口。"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping, Sequence
import importlib
import math
from pathlib import Path
import signal
from typing import Any

from async_runtime.packet import PacketValidationError
from async_runtime.canonical_command import CanonicalCommand
from async_runtime.action_chunk import CanonicalActionChunk
from async_server.errors import UnstableLayoutError
from async_server.protocol import ProtocolError, Request, Response
from async_server.runtime import EpisodeMismatchError, SimulatorLoop, SimulatorLoopError
from async_server.session import ClientSession, DuplicateRequestError, SessionError, SessionManager


class AsyncSimServer:
    """校验协议并将仿真操作投递到唯一 simulator loop。"""

    def __init__(
        self, simulator: SimulatorLoop, *, request_cache_size: int = 256,
        recording_root: str | Path | None = None,
    ):
        self.simulator = simulator
        self.sessions = SessionManager(cache_size=request_cache_size)
        self.recording_root = None if recording_root is None else Path(recording_root).resolve()

    def open_session(self) -> ClientSession:
        return self.sessions.create()

    def disconnect(self, session_id: str) -> None:
        session = self.sessions.remove(session_id)
        if session is None or session.closed:
            return
        try:
            if session.episode_id is not None and session.owns_episode:
                try:
                    self.simulator.call(
                        "safe_hold", expected_episode=session.episode_id, session_id=session.session_id
                    )
                except (EpisodeMismatchError, SimulatorLoopError, TimeoutError):
                    pass
        finally:
            session.close()

    def handle_raw(self, session_id: str, data: Mapping[str, Any]) -> Response:
        request_id = data.get("request_id", "invalid-request") if isinstance(data, Mapping) else "invalid-request"
        if not isinstance(request_id, str) or not request_id.strip():
            request_id = "invalid-request"
        try:
            request = Request.from_dict(data)
        except (ProtocolError, TypeError, ValueError) as exc:
            return self.error_response(request_id, "invalid_request", exc)
        return self.handle(session_id, request)

    def handle(self, session_id: str, request: Request) -> Response:
        try:
            session = self.sessions.get(session_id)
            cached = session.cached_response(request)
            if cached is not None:
                return cached
            payload = self._dispatch(session, request)
            response = Response(request.request_id, True, payload)
            session.remember(request, response)
            return response
        except DuplicateRequestError as exc:
            return self.error_response(request.request_id, "duplicate_request", exc)
        except EpisodeMismatchError as exc:
            return self.error_response(request.request_id, "episode_mismatch", exc)
        except KeyError as exc:
            return self.error_response(request.request_id, "unknown_stream", exc)
        except (ProtocolError, PacketValidationError, SessionError, TypeError, ValueError) as exc:
            return self.error_response(request.request_id, "invalid_request", exc)
        except TimeoutError as exc:
            return self.error_response(request.request_id, "simulator_timeout", exc)
        except SimulatorLoopError as exc:
            return self.error_response(request.request_id, "simulator_unavailable", exc)
        except UnstableLayoutError as exc:
            return self.error_response(request.request_id, "unstable_layout", exc)
        except RuntimeError as exc:
            return self.error_response(request.request_id, "runtime_error", exc)

    @staticmethod
    def error_response(request_id: str, code: str, error: Exception) -> Response:
        return Response(
            request_id,
            False,
            error={"code": code, "message": str(error), "type": type(error).__name__},
        )

    def _dispatch(self, session: ClientSession, request: Request) -> dict[str, Any]:
        payload = request.payload
        if request.op == "health":
            result = self.simulator.call("health")
            result["session_id"] = session.session_id
            result["session_count"] = self.sessions.count()
            return result
        if request.op == "reset":
            result = self.simulator.call(
                "reset",
                seed=self._optional_seed(payload.get("seed")),
                episode_id=self._optional_string(payload.get("episode_id"), "episode_id"),
                recording_directory=self._recording_directory(payload.get("recording_directory")),
            )
            session.bind_episode(result["episode_id"], owner=True)
            return result
        if request.op == "attach":
            episode_id = self._string(payload.get("episode_id"), "episode_id")
            self.simulator.call("streams", expected_episode=episode_id)
            session.bind_episode(episode_id, owner=False)
            return {"episode_id": episode_id}
        if request.op == "subscribe":
            episode_id = session.require_episode()
            streams = self._streams(payload.get("streams"))
            available = set(self.simulator.call("streams", expected_episode=episode_id))
            unknown = set(streams).difference(available)
            if unknown:
                raise KeyError(f"unknown streams: {sorted(unknown)}")
            return {"episode_id": episode_id, "streams": list(session.subscribe(streams))}
        if request.op == "poll":
            stream = self._string(payload.get("stream"), "stream")
            session.require_subscription(stream)
            packets = self.simulator.call(
                "poll",
                expected_episode=session.require_episode(),
                stream=stream,
                after_seq=self._optional_seq(payload.get("after_seq")),
                sim_ts=self._optional_timestamp(payload.get("sim_ts"), "sim_ts"),
            )
            return {"stream": stream, "packets": packets}
        if request.op == "get_latest":
            stream = self._string(payload.get("stream"), "stream")
            session.require_subscription(stream)
            packet = self.simulator.call(
                "get_latest",
                expected_episode=session.require_episode(),
                stream=stream,
                sim_ts=self._optional_timestamp(payload.get("sim_ts"), "sim_ts"),
            )
            return {"stream": stream, "packet": packet}
        if request.op == "read_snapshot":
            episode_id = session.require_episode()
            streams = self._streams(payload.get("streams"))
            for stream in streams:
                session.require_subscription(stream)
            return self.simulator.call(
                "read_snapshot",
                expected_episode=episode_id,
                streams=streams,
                sim_ts=self._optional_timestamp(payload.get("sim_ts"), "sim_ts"),
            )
        if request.op == "policy_snapshot":
            streams = self._streams(payload.get("streams"))
            for stream in streams:
                session.require_subscription(stream)
            request_seq = self._optional_seq(payload.get("request_seq"))
            if request_seq is None:
                raise ProtocolError("policy snapshot requires request_seq")
            return self.simulator.call(
                "policy_snapshot",
                expected_episode=session.require_episode(),
                streams=streams,
                mode=self._string(payload.get("mode"), "mode"),
                session_id=session.session_id,
                request_seq=request_seq,
                lease_timeout_s=self._positive_float(payload.get("timeout_s", 300), "timeout_s"),
            )
        if request.op == "finish_inference":
            episode_id = session.require_episode()
            command = None if payload.get("command") is None else CanonicalCommand.from_dict(payload["command"])
            chunk = None if payload.get("chunk") is None else CanonicalActionChunk.from_dict(payload["chunk"])
            if chunk is not None and chunk.first.episode_id != episode_id:
                raise EpisodeMismatchError("paused chunk belongs to another episode")
            if command is not None and command.episode_id != episode_id:
                raise EpisodeMismatchError("paused command belongs to another episode")
            return self.simulator.call(
                "finish_inference", expected_episode=episode_id, session_id=session.session_id,
                token=self._string(payload.get("token"), "token"), command=command, chunk=chunk,
                reason=self._string(payload.get("reason", "command_ready"), "reason"),
            )
        if request.op == "submit_command":
            episode_id = session.require_episode()
            command = CanonicalCommand.from_dict(payload.get("command"))
            if command.episode_id != episode_id:
                raise EpisodeMismatchError(
                    f"command episode {command.episode_id!r} does not match session episode {episode_id!r}"
                )
            return self.simulator.call("submit_command", expected_episode=episode_id, command=command)
        if request.op == "submit_action_chunk":
            episode_id = session.require_episode()
            chunk = CanonicalActionChunk.from_dict(payload.get("chunk"))
            if chunk.first.episode_id != episode_id:
                raise EpisodeMismatchError("chunk belongs to another episode")
            return self.simulator.call("submit_action_chunk", expected_episode=episode_id, chunk=chunk)
        if request.op == "get_metrics":
            return self.simulator.call("get_metrics", expected_episode=session.require_episode())
        if request.op == "get_result":
            return self.simulator.call("get_result", expected_episode=session.require_episode())
        if request.op == "close":
            episode_id = session.episode_id
            result: dict[str, Any] = {"closed": True}
            try:
                if episode_id is not None and session.owns_episode:
                    try:
                        result["episode"] = self.simulator.call(
                            "safe_hold", expected_episode=episode_id, session_id=session.session_id
                        )
                    except EpisodeMismatchError:
                        pass
            finally:
                session.close()
            return result
        raise ProtocolError(f"unsupported operation {request.op!r}")

    @staticmethod
    def _string(value: Any, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ProtocolError(f"{name} must be a non-empty string")
        return value

    @classmethod
    def _optional_string(cls, value: Any, name: str) -> str | None:
        return None if value is None else cls._string(value, name)

    @staticmethod
    def _optional_seed(value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ProtocolError("seed must be a non-negative integer or null")
        return value

    def _recording_directory(self, value: Any) -> str | None:
        if value is None:
            return None
        if self.recording_root is None:
            raise ProtocolError("server does not allow episode recording")
        directory = Path(self._string(value, "recording_directory"))
        if not directory.is_absolute():
            raise ProtocolError("recording_directory must be absolute")
        try:
            resolved = directory.resolve(strict=True)
        except OSError as exc:
            raise ProtocolError("recording_directory does not exist") from exc
        if not resolved.is_dir() or not resolved.is_relative_to(self.recording_root):
            raise ProtocolError("recording_directory must be a directory under recording_root")
        return str(resolved)

    @staticmethod
    def _optional_seq(value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < -1:
            raise ProtocolError("after_seq must be an integer greater than or equal to -1")
        return value

    @staticmethod
    def _optional_timestamp(value: Any, name: str) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ProtocolError(f"{name} must be a finite non-negative number")
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise ProtocolError(f"{name} must be a finite non-negative number")
        return number

    @staticmethod
    def _positive_float(value: Any, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ProtocolError(f"{name} must be a finite positive number")
        number = float(value)
        if not math.isfinite(number) or number <= 0.0:
            raise ProtocolError(f"{name} must be a finite positive number")
        return number

    @classmethod
    def _streams(cls, value: Any) -> tuple[str, ...]:
        if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
            raise ProtocolError("streams must be a sequence of stream names")
        streams = tuple(cls._string(stream, "stream") for stream in value)
        if not streams:
            raise ProtocolError("streams must not be empty")
        if len(set(streams)) != len(streams):
            raise ProtocolError("streams must not contain duplicates")
        return streams


def _load_factory(spec: str) -> Any:
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("factory must use module.path:callable format")
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError("factory target must be callable")
    return factory


async def _serve(factory_spec: str, host: str, port: int, tick_interval_s: float) -> None:
    from async_server.transport import WebSocketTransport

    simulator = SimulatorLoop(_load_factory(factory_spec), tick_interval_s=tick_interval_s)
    simulator.start()
    transport = WebSocketTransport(AsyncSimServer(simulator), host=host, port=port)
    await transport.start()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for name in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(name, stop.set)
        except NotImplementedError:
            pass
    try:
        await stop.wait()
    finally:
        await transport.close()
        simulator.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an AsyncSim WebSocket/msgpack server")
    parser.add_argument("--factory", required=True, help="runtime factory in module.path:callable format")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--tick-interval", type=float, default=0.001)
    args = parser.parse_args(argv)
    asyncio.run(_serve(args.factory, args.host, args.port, args.tick_interval))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
