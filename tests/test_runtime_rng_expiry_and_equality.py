"""验证跨流独立随机种子、命令/chunk 过期统计与 NumPy 负载等值判断。"""

from __future__ import annotations

import unittest

import numpy as np

from async_benchmark.result_schema import build_async_metrics
from async_runtime.action_chunk import CanonicalActionChunk
from async_runtime.canonical_command import CanonicalCommand
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime
from async_runtime.latency import LatencyModel
from async_runtime.packet import DuplicateSequenceError, StreamPacket
from async_runtime.stream_buffer import StreamBuffer
from async_server.protocol import Request, Response
from async_server.session import ClientSession, DuplicateRequestError


def _make_command(
    episode_id: str,
    seq: int,
    *,
    issued: float = 0.0,
    apply_after: float = 0.0,
    expires_at: float = 0.05,
    plan_id: str = "plan-1",
) -> CanonicalCommand:
    return CanonicalCommand(
        episode_id=episode_id,
        command_seq=seq,
        issued_sim_ts=issued,
        apply_after_sim_ts=apply_after,
        expires_at_sim_ts=expires_at,
        plan_id=plan_id,
        action_space="joint_position",
        groups={"arm": (float(seq),)},
    )


class RuntimeRngExpiryAndEqualityTests(unittest.TestCase):
    def test_reset_seed_produces_reproducible_but_independent_per_stream_rng(self) -> None:
        def run_once(seed: int) -> dict[str, list[tuple[int, float]]]:
            runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.04)
            for name in ("camera.head.rgb", "camera.left.rgb", "camera.right.rgb"):
                runtime.register_stream(
                    name,
                    25.0,
                    lambda _stream, ts: ts,
                    capacity=4,
                    latency=LatencyModel(latency_s=0.08, jitter_s=0.02, drop_prob=0.25),
                )
            runtime.reset(seed=seed)
            seen: dict[str, list[tuple[int, float]]] = {
                "camera.head.rgb": [],
                "camera.left.rgb": [],
                "camera.right.rgb": [],
            }
            for _ in range(50):
                for packet in runtime.tick():
                    seen[packet.stream].append((packet.seq, round(packet.available_ts - packet.capture_ts, 9)))
            return seen

        first = run_once(42)
        second = run_once(42)
        self.assertEqual(first, second)
        self.assertNotEqual(first["camera.head.rgb"], first["camera.left.rgb"])
        self.assertNotEqual(first["camera.left.rgb"], first["camera.right.rgb"])

    def test_build_async_metrics_preserves_command_delay_expiry(self) -> None:
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.004, command_delay_s=0.05)
        runtime.set_command_handlers({"arm": 1}, lambda _cmd: None)
        runtime.reset(seed=0)

        ack = runtime.submit_command(_make_command(runtime.episode_id, 0, expires_at=0.03))
        self.assertEqual(ack["reason"], "expired")

        raw = runtime.metrics()
        built = build_async_metrics(raw)
        self.assertEqual(raw["runtime"]["commands"]["expired"], 1)
        self.assertEqual(raw["commands"]["expired"], 1)
        self.assertEqual(built["commands"]["expired"], 1)

    def test_action_chunk_expiry_and_metrics_reporting(self) -> None:
        ready_flag = True
        applied: list[int] = []
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.01, command_delay_s=0.02)
        runtime.set_command_handlers(
            {"arm": 1},
            lambda cmd: applied.append(cmd.command_seq),
            ready=lambda: ready_flag,
            chunk_action_dt_s=0.04,
        )
        runtime.reset(seed=0)
        ep = runtime.episode_id

        # 1. Submit-time expiry due to command_delay_s >= expires_at - apply_after.
        delay_expired = CanonicalActionChunk(
            (_make_command(ep, 0, expires_at=0.015), _make_command(ep, 1, expires_at=0.015)),
            action_dt_s=0.04,
        )
        ack = runtime.submit_action_chunk(delay_expired)
        self.assertEqual(ack["reason"], "expired")
        self.assertEqual(runtime.metrics()["commands"]["expired"], 2)

        # 2. Active chunk accepted and executed; report applied_seq & pending in chunk mode.
        active_chunk = CanonicalActionChunk(
            (_make_command(ep, 2, expires_at=1.0), _make_command(ep, 3, expires_at=1.0)),
            action_dt_s=0.04,
        )
        self.assertTrue(runtime.submit_action_chunk(active_chunk)["accepted"])
        runtime.tick()  # t=0.01
        runtime.tick()  # t=0.02 -> applies seq 2
        self.assertEqual(applied, [2])
        metrics_mid = runtime.metrics()
        self.assertEqual(metrics_mid["commands"]["applied_seq"], 2)
        self.assertEqual(metrics_mid["commands"]["pending"], 1)

        # 3. Pending chunk that expires before starting while busy.
        ready_flag = False
        pending_expiring = CanonicalActionChunk(
            (_make_command(ep, 4, issued=0.02, apply_after=0.03, expires_at=0.055, plan_id="plan-2"),),
            action_dt_s=0.04,
        )
        self.assertTrue(runtime.submit_action_chunk(pending_expiring)["accepted"])
        for _ in range(4):
            runtime.tick()  # advance to t=0.06 while ready_flag=False
        ready_flag = True
        runtime.tick()  # t=0.07 -> pending_expiring expires_before_start
        final_metrics = runtime.metrics()
        built = build_async_metrics(final_metrics)
        self.assertEqual(final_metrics["commands"]["expired"], 3)
        self.assertEqual(built["commands"]["expired"], 3)

    def test_stream_buffer_and_session_cache_handle_numpy_payloads(self) -> None:
        buf = StreamBuffer("camera.head.rgb", capacity=2)
        img_a = np.full((4, 4, 3), 7, dtype=np.uint8)
        img_b = np.full((4, 4, 3), 7, dtype=np.uint8)
        img_c = np.full((4, 4, 3), 9, dtype=np.uint8)

        pkt1 = StreamPacket("ep-1", "camera.head.rgb", 0, 0.0, 0.0, {"rgb": img_a}, 1)
        pkt2 = StreamPacket("ep-1", "camera.head.rgb", 0, 0.0, 0.0, {"rgb": img_b}, 1)
        pkt3 = StreamPacket("ep-1", "camera.head.rgb", 0, 0.0, 0.0, {"rgb": img_c}, 1)

        self.assertTrue(buf.push(pkt1))
        self.assertFalse(buf.push(pkt2))
        self.assertEqual(buf.stats().duplicate, 1)
        with self.assertRaises(DuplicateSequenceError):
            buf.push(pkt3)

        session = ClientSession("sess-1")
        req1 = Request("r1", "submit_command", {"arr": img_a})
        req2 = Request("r1", "submit_command", {"arr": img_b})
        req3 = Request("r1", "submit_command", {"arr": img_c})
        resp = Response("r1", True, {"ok": True})
        session.remember(req1, resp)
        self.assertIs(session.cached_response(req2), resp)
        with self.assertRaises(DuplicateRequestError):
            session.cached_response(req3)


if __name__ == "__main__":
    unittest.main()
