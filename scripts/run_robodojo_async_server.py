#!/usr/bin/env python3
"""启动持有 RoboDojo/Isaac 环境的长期 AsyncSim 服务进程。"""

from __future__ import annotations

import argparse
import faulthandler
import os
from pathlib import Path
import signal
import sys
import traceback

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROBODOJO_ROOT = PROJECT_ROOT / "RoboDojo"
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
for path in (PROJECT_ROOT, ROBODOJO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher  # noqa: E402


def _configure_control_imports(control_chain: str) -> None:
    if control_chain not in {"native_joint", "native_eef", "manimux_compat_eef"}:
        return
    policy_root = ROBODOJO_ROOT / "XPolicyLab"
    expected = policy_root / "client_server/ws/model_client.py"
    if not expected.is_file():
        raise FileNotFoundError(f"native EEF control requires the RoboDojo policy client: {expected}")
    if str(policy_root) in sys.path:
        sys.path.remove(str(policy_root))
    # Prefer this client over installed copies without shadowing RoboDojo utils.
    sys.path.insert(sys.path.index(str(ROBODOJO_ROOT)) + 1, str(policy_root))
    import client_server.ws.model_client as native_client
    if Path(native_client.__file__).resolve() != expected.resolve():
        raise RuntimeError("native EEF control resolved a different RoboDojo policy client")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the RoboDojo-backed AsyncSim server")
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--env-cfg", default="arx_x5")
    parser.add_argument("--profile", type=Path, default=PROJECT_ROOT / "async_config/profiles/manimux_zero_delay.yml")
    parser.add_argument("--eval-seed", type=int, default=0, help="RoboDojo Eval_Layout seed directory")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--tick-interval", type=float, default=0.0)
    parser.add_argument("--pause-when-idle", action="store_true",
                        help="Stop physics between complete native action chunks")
    parser.add_argument("--startup-timeout", type=float, default=900.0)
    parser.add_argument("--control-chain", choices=("joint", "native_joint", "native_eef", "manimux_compat_eef", "motor"), default="joint")
    parser.add_argument("--clutter-env-limit", type=int, default=1)
    parser.add_argument("--native-policy-port", type=int)
    parser.add_argument(
        "--recording-root", type=Path, default=PROJECT_ROOT / "async_eval_result",
        help="allow per-eval video output only beneath this directory",
    )
    AppLauncher.add_app_launcher_args(parser)
    return parser


def _serve(args: argparse.Namespace, simulation_app) -> None:
    from async_benchmark import build_robodojo_runtime, load_profile, profile_runtime_sha256, profile_sha256
    from async_server.robodojo import build_robodojo_config, create_async_robodojo_env, layout_seed_batch
    from async_server.runtime import SimulatorLoop
    from async_server.server import AsyncSimServer
    from async_server.transport import WebSocketTransport, WebSocketTransportThread

    profile = load_profile(args.profile)
    server_profile = {
        "name": profile.name,
        "condition": profile.condition,
        "sha256": profile_sha256(profile),
        "runtime_sha256": profile_runtime_sha256(profile),
        "task": args.task_name,
    }

    def runtime_factory():
        env = None
        try:
            config = build_robodojo_config(
                args.task_name,
                env_cfg_type=args.env_cfg,
                num_envs=args.num_envs,
                device_id=args.device_id,
                eval_seed=args.eval_seed,
            )
            if args.control_chain == "motor":
                for robot in config.robot.robots:
                    robot.need_planner = False
            native = args.control_chain in {"native_joint", "native_eef", "manimux_compat_eef"}
            if native and args.native_policy_port is None:
                raise ValueError("native EEF requires the real policy server port")
            env = create_async_robodojo_env(
                config, simulation_app,
                native_policy_port=args.native_policy_port if native else None,
            )
            bundle = build_robodojo_runtime(
                env, profile, seed_transform=layout_seed_batch,
                control_chain=args.control_chain,
            )
            return bundle.runtime
        except BaseException:
            traceback.print_exc()
            if env is not None:
                try:
                    env.close()
                except Exception:
                    traceback.print_exc()
            raise

    simulator = SimulatorLoop(
        runtime_factory,
        tick_interval_s=args.tick_interval,
        command_timeout_s=args.startup_timeout,
        pause_when_idle=args.pause_when_idle,
        rebuild_on_reset=True,
    )
    transport = WebSocketTransportThread(
        WebSocketTransport(
            AsyncSimServer(simulator, recording_root=args.recording_root, profile_info=server_profile),
            host=args.host, port=args.port,
            ping_timeout_s=max(20.0, args.startup_timeout),
        ),
        startup_timeout_s=args.startup_timeout,
    )

    def announce_ready() -> None:
        transport.start()
        print(
            f"[AsyncSim] ready uri={transport.uri} task={args.task_name} "
            f"profile={profile.name} profile_sha256={server_profile['sha256'][:12]} "
            f"eval_seed={args.eval_seed}",
            flush=True,
        )

    def request_stop(_signum, _frame):
        simulator.request_stop()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        # Isaac/Kit requires environment construction, reset, stepping, and close
        # on the process main thread. The WebSocket layer remains on its own
        # asyncio thread and submits commands through SimulatorLoop.call().
        simulator.run_forever(on_started=announce_ready)
    finally:
        try:
            transport.close(timeout_s=args.startup_timeout)
        finally:
            simulator.close(timeout_s=args.startup_timeout)


def main(argv: list[str] | None = None) -> int:
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    args = _parser().parse_args(argv)
    faulthandler.enable(all_threads=True)
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    if args.headless:
        args.kit_args = (getattr(args, "kit_args", "") +
                         " --/app/hangDetector/enabled=true"
                         " --/app/hangDetector/timeout=900"
                         " --/app/hangDetector/confirmationPrompt=false").strip()
    _configure_control_imports(args.control_chain)
    if args.device_id < 0:
        raise ValueError("--device-id must be non-negative")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
    if os.environ.get("ASYNCSIM_STARTUP_ROOT"):
        from qz_startup import isolate_kit
        isolate_kit(args)
    add_zero_delay_kit_args(args)
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    try:
        _serve(args, simulation_app)
    finally:
        simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
