"""验证服务端 health profile 摘要上报与 benchmark 控制端握手校验。"""

from __future__ import annotations

from dataclasses import replace
import unittest

from async_benchmark.manimux_runtime_executor import AsyncSimRuntimeBenchmarkExecutor
from async_benchmark.profile_loader import AsyncProfile, ClockProfile, CommandProfile, StreamProfile
from async_benchmark.result_schema import profile_runtime_sha256, profile_sha256
from async_client import AsyncSimClient
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime
from async_server.runtime import SimulatorLoop
from async_server.server import AsyncSimServer
from async_server.transport import WebSocketTransport


def _make_profile(
    *, name: str = "zero", condition: str = "async_zero_delay", apply_delay_ms: float = 0.0
) -> AsyncProfile:
    stream = StreamProfile(25.0, 0.0, 0.0, 0.0, 4, "drop_old")
    return AsyncProfile(
        schema_version=1,
        name=name,
        condition=condition,
        clock=ClockProfile("deterministic", 1.0, 0.004),
        commands=CommandProfile(apply_delay_ms),
        streams={"proprio.canonical_joint_state": stream, "camera.cam_head.rgb": stream},
    )


class ProfileHandshakeTests(unittest.IsolatedAsyncioTestCase):
    def test_verify_server_profile_accepts_legacy_matching_and_ablation_relabeled_profiles(self) -> None:
        base = _make_profile()
        ablation = replace(base, condition="ablation_fresh_paused")
        health_legacy = {"ready": True}
        AsyncSimRuntimeBenchmarkExecutor.verify_server_profile(health_legacy, task="insert_tubes", profile=base)

        health_full = {
            "ready": True,
            "profile": {
                "name": base.name,
                "condition": base.condition,
                "sha256": profile_sha256(base),
                "runtime_sha256": profile_runtime_sha256(base),
                "task": "insert_tubes",
            },
        }
        AsyncSimRuntimeBenchmarkExecutor.verify_server_profile(health_full, task="insert_tubes", profile=base)
        AsyncSimRuntimeBenchmarkExecutor.verify_server_profile(health_full, task="insert_tubes", profile=ablation)

    def test_verify_server_profile_rejects_mismatched_delay_sha_or_task(self) -> None:
        zero = _make_profile(apply_delay_ms=0.0)
        delayed = _make_profile(name="delayed", condition="async_fixed_delay", apply_delay_ms=20.0)

        health_zero = {
            "profile": {
                "name": zero.name,
                "condition": zero.condition,
                "sha256": profile_sha256(zero),
                "runtime_sha256": profile_runtime_sha256(zero),
                "task": "insert_tubes",
            }
        }
        with self.assertRaisesRegex(ValueError, "profile runtime mismatch"):
            AsyncSimRuntimeBenchmarkExecutor.verify_server_profile(health_zero, task="insert_tubes", profile=delayed)

        with self.assertRaisesRegex(ValueError, "task"):
            AsyncSimRuntimeBenchmarkExecutor.verify_server_profile(health_zero, task="insert_key", profile=zero)

        health_sha_only = {"profile": {"name": zero.name, "sha256": profile_sha256(zero)}}
        with self.assertRaisesRegex(ValueError, "profile mismatch"):
            AsyncSimRuntimeBenchmarkExecutor.verify_server_profile(
                health_sha_only, task="insert_tubes", profile=delayed
            )

    def test_server_validates_profile_info(self) -> None:
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock())
        loop = SimulatorLoop(runtime)
        with self.assertRaises(TypeError):
            AsyncSimServer(loop, profile_info="not-a-mapping")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            AsyncSimServer(loop, profile_info={"sha256": "   "})

    async def test_websocket_health_exposes_server_profile_info(self) -> None:
        profile = _make_profile()
        info = {
            "name": profile.name,
            "condition": profile.condition,
            "sha256": profile_sha256(profile),
            "runtime_sha256": profile_runtime_sha256(profile),
            "task": "insert_tubes",
        }
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.01)
        loop = SimulatorLoop(runtime, tick_interval_s=0.002)
        loop.start()
        transport = WebSocketTransport(AsyncSimServer(loop, profile_info=info), port=0)
        await transport.start()
        try:
            async with AsyncSimClient(transport.uri) as client:
                health = await client.health()
                self.assertEqual(health["profile"], info)
                AsyncSimRuntimeBenchmarkExecutor.verify_server_profile(health, task="insert_tubes", profile=profile)
                with self.assertRaisesRegex(ValueError, "profile runtime mismatch"):
                    AsyncSimRuntimeBenchmarkExecutor.verify_server_profile(
                        health,
                        task="insert_tubes",
                        profile=_make_profile(apply_delay_ms=20.0),
                    )
        finally:
            await transport.close()
            loop.close()


if __name__ == "__main__":
    unittest.main()
