"""验证客户端超时防错位、SimulatorLoop 停机不挂起、观测不滞留大缓存与观察者隔离。"""

from __future__ import annotations

import asyncio
from threading import Event, Thread
import time
import unittest

import numpy as np

from async_client import AsyncSimClient
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime
from async_server.protocol import Request
from async_server.runtime import SimulatorLoop, SimulatorLoopError
from async_server.server import AsyncSimServer
from async_server.transport import WebSocketTransport, WebSocketTransportThread


def _make_runtime() -> AsyncEpisodeRuntime:
    runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.01)
    runtime.register_stream("proprio", 100.0, lambda _s, ts: {"ts": ts}, capacity=8)
    runtime.register_stream(
        "camera.head.rgb",
        25.0,
        lambda _s, _ts: np.zeros((16, 16, 3), dtype=np.uint8),
        capacity=4,
    )
    runtime.set_command_handlers({"arm": 1}, lambda _cmd: None)
    return runtime


class ClientLoopSessionHardeningTests(unittest.IsolatedAsyncioTestCase):
    async def test_client_validates_timeout_and_disconnects_on_recv_timeout(self) -> None:
        for bad_timeout in (True, False, 0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(timeout_s=bad_timeout), self.assertRaises(ValueError):
                AsyncSimClient("ws://127.0.0.1:8765", timeout_s=bad_timeout)  # type: ignore[arg-type]

        client = AsyncSimClient("ws://127.0.0.1:8765", timeout_s=0.05)

        class _SlowConnection:
            def __init__(self) -> None:
                self.closed = False

            async def send(self, _data: bytes) -> None:
                return None

            async def recv(self) -> bytes:
                await asyncio.sleep(1.0)
                return b""

            async def close(self) -> None:
                self.closed = True

        conn = _SlowConnection()
        client._connection = conn  # type: ignore[assignment]
        with self.assertRaises(TimeoutError):
            await client.health()
        self.assertTrue(conn.closed)
        self.assertFalse(client.connected)

    async def test_client_aexit_does_not_mask_original_exception_when_close_fails(self) -> None:
        client = AsyncSimClient("ws://127.0.0.1:8765", timeout_s=0.05)

        class _BrokenConnection:
            def __init__(self) -> None:
                self.closed = False

            async def send(self, _data: bytes) -> None:
                raise ConnectionResetError("broken socket")

            async def recv(self) -> bytes:
                raise ConnectionResetError("broken socket")

            async def close(self) -> None:
                self.closed = True

        conn = _BrokenConnection()
        client._connection = conn  # type: ignore[assignment]
        with self.assertRaisesRegex(KeyError, "primary-error"):
            async with client:
                raise KeyError("primary-error")
        self.assertTrue(conn.closed)
        self.assertFalse(client.connected)

    def test_simulator_loop_stop_wakes_queued_callers_and_accounts_for_tick_work(self) -> None:
        entered = Event()
        release = Event()
        runtime = _make_runtime()

        def slow_physics(_ts: float, _dt: float) -> None:
            entered.set()
            release.wait(timeout=2.0)

        runtime.set_physics_handler(slow_physics)
        loop = SimulatorLoop(runtime, tick_interval_s=0.001, command_timeout_s=5.0)
        loop.start()
        try:
            loop.call("reset", seed=0)
            self.assertTrue(entered.wait(timeout=1.0))

            errors: list[Exception] = []

            def blocked_caller() -> None:
                try:
                    loop.call("health", timeout_s=5.0)
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            thread = Thread(target=blocked_caller)
            thread.start()
            time.sleep(0.02)
            loop.request_stop()
            release.set()
            started = time.monotonic()
            thread.join(timeout=2.0)
            elapsed = time.monotonic() - started
            self.assertFalse(thread.is_alive())
            self.assertLess(elapsed, 1.0)
            self.assertTrue(errors)
            self.assertIsInstance(errors[0], SimulatorLoopError)
        finally:
            release.set()
            loop.close()

    def test_tick_pacing_subtracts_physics_work_duration(self) -> None:
        runtime = _make_runtime()
        runtime.set_physics_handler(lambda _ts, _dt: time.sleep(0.02))
        loop = SimulatorLoop(runtime, tick_interval_s=0.025)
        loop.start()
        try:
            loop.call("reset", seed=0)
            started = time.monotonic()
            deadline = started + 2.0
            while time.monotonic() < deadline:
                ticks = loop.call("get_metrics")["runtime"]["ticks"]
                if ticks >= 4:
                    break
                time.sleep(0.005)
            elapsed = time.monotonic() - started
            # 4 ticks * 25ms period ~= 100ms; before the fix (20ms work + 25ms wait), 4 ticks took >= 180ms.
            self.assertLess(elapsed, 0.16)
        finally:
            loop.close()

    def test_observer_attach_isolation_non_cacheable_snapshots_and_strict_validation(self) -> None:
        runtime = _make_runtime()
        loop = SimulatorLoop(runtime, tick_interval_s=0.002)
        loop.start()
        server = AsyncSimServer(loop)
        owner = server.open_session()
        observer = server.open_session()
        try:
            ep = server.handle(owner.session_id, Request("r1", "reset", {"seed": 1}))
            self.assertTrue(ep.ok)
            episode_id = ep.payload["episode_id"]

            sub = server.handle(
                owner.session_id, Request("r2", "subscribe", {"streams": ["camera.head.rgb"]})
            )
            self.assertTrue(sub.ok)
            time.sleep(0.05)

            # Read-only snapshot ops should not accumulate large frames in ClientSession._responses.
            snap = server.handle(
                owner.session_id,
                Request("snap-1", "read_snapshot", {"streams": ["camera.head.rgb"]}),
            )
            self.assertTrue(snap.ok)
            self.assertNotIn("snap-1", owner._responses)

            # Observer attaches and disconnects without triggering safe_hold on owner's active episode.
            attached = server.handle(observer.session_id, Request("a1", "attach", {"episode_id": episode_id}))
            self.assertTrue(attached.ok)
            server.disconnect(observer.session_id)
            self.assertTrue(observer.closed)
            health = server.handle(owner.session_id, Request("h1", "health"))
            self.assertNotEqual(health.payload["episode"]["state"], "safe_hold")

            # Strict timestamp/timeout validation rejects booleans and nulls.
            bad_ts = server.handle(
                owner.session_id,
                Request("b1", "get_latest", {"stream": "camera.head.rgb", "sim_ts": True}),
            )
            self.assertEqual(bad_ts.error["code"], "invalid_request")
            bad_timeout = server.handle(
                owner.session_id,
                Request(
                    "b2",
                    "policy_snapshot",
                    {"streams": ["camera.head.rgb"], "mode": "stream_paused", "request_seq": 0, "timeout_s": None},
                ),
            )
            self.assertEqual(bad_timeout.error["code"], "invalid_request")

            # Closing a stale session after another session resets succeeds instead of raising EpisodeMismatchError.
            other = server.open_session()
            self.assertTrue(server.handle(other.session_id, Request("r3", "reset", {"seed": 2})).ok)
            closed_old = server.handle(owner.session_id, Request("c1", "close"))
            self.assertTrue(closed_old.ok)
            self.assertTrue(owner.closed)
            server.disconnect(other.session_id)
        finally:
            server.disconnect(owner.session_id)
            loop.close()

    def test_transport_thread_close_tolerates_closed_event_loop(self) -> None:
        runtime = _make_runtime()
        loop = SimulatorLoop(runtime, tick_interval_s=0.002)
        loop.start()
        transport = WebSocketTransportThread(WebSocketTransport(AsyncSimServer(loop), port=0))
        try:
            closed_loop = asyncio.new_event_loop()
            closed_loop.close()
            transport._loop = closed_loop
            transport._stop = asyncio.Event()
            transport.close()
        finally:
            loop.close()


if __name__ == "__main__":
    unittest.main()
