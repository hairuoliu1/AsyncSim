# RoboDojo 异步基准运行指南

本项目把 RoboDojo/Isaac 仿真、AsyncSim WebSocket 服务、ManiMux 观测适配器和
XPolicyLab 策略服务拆成独立边界。Isaac 环境的创建、reset、physics step 和 close
都在仿真进程主线程执行；WebSocket 网络循环运行在独立线程；策略服务运行在另一进程。

## 后续实验基准任务集

2026-10-26 用户确认的基准任务集记录于
[robodojo_followup_baseline.json](../async_config/task_sets/robodojo_followup_baseline.json)，
共 27 个任务。以当天 16:22 的 OpenWAM 结果筛选同步总成功率大于 5% 的任务，
再额外排除 `pack_objects_into_box`。成功率使用各模式全部有效 eval，不取配对布局交集。
`make_toast` 和 `pour_liquid_into_cup` 虽然参考快照中的异步评测尚未完成，仍属于此任务集。
此名单用于后续实验的任务选择，不会自动修改或重启正在运行的实验。

## 环境与 assets

先确认宿主机能够访问 NVIDIA 驱动，再激活已经安装 Isaac Lab 与 RoboDojo 的环境：

```bash
nvidia-smi
source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate RoboDojo
python -c "import isaaclab; print(isaaclab.__file__)"
```

启动仿真只需要 assets，不需要下载训练或演示 data。RoboDojo 自带脚本会对
Hugging Face 仓库做 sparse checkout，并且只拉取 `Assets/**` 的 LFS 对象：

```bash
cd /home/ubuntu/AsyncSim
bash RoboDojo/scripts/init_assets.sh
du -shL RoboDojo/Assets
```

脚本验证 `Robots`、`Object`、`Material` 和 `Eval_Layout` 四个目录，并把
`RoboDojo/Assets` 链接到本地缓存。首次拉取需要为数十 GB 的 assets 预留空间。

AsyncSim 的 Python 依赖与测试环境由 `uv` 管理：

```bash
uv sync --group dev
```

## ManiMux canonical 路径

唯一的异步评测入口使用 ManiMux 独立 `AsyncSimRuntime`。
先在 ManiMux 环境准备已核验的实验 YAML：以
`manimux/manimux/configs/experiments/asyncsim/xpolicylab_joint_template.yaml`
为结构参考，填写实际 `run.task`、模型 endpoint、checkpoint 对应的
`policy.expected_backend` 和 joint action 合同。模板中的 task 是占位符，
不能直接用作真实评测；X5 双臂 canonical 组各为 6 个关节加 1 个归一化夹爪。

先启动与实验 YAML 匹配的 XPolicyLab joint checkpoint 服务，再启动 AsyncSim server：

```bash
python scripts/run_robodojo_async_server.py \
  --task-name insert_key --profile async_config/profiles/manimux_fixed_delay.yml \
  --eval-seed 0 --num-envs 1 --device-id 0 \
  --host 127.0.0.1 --port 18765 --headless --enable_cameras
```

最后运行评测：

```bash
python scripts/run_async_benchmark.py \
  --experiment /path/to/verified-x5-experiment.yaml \
  --asyncsim-url ws://127.0.0.1:18765 \
  --task insert_key --policy <model-name> --checkpoint <checkpoint-id> \
  --profile async_config/profiles/manimux_fixed_delay.yml \
  --seeds 0 --output async_eval_result
```

入口检查任务、所需 stream，并在启动评测前通过 `health` 校验服务端上报的 profile
运行时摘要与任务名是否一致（兼容不暴露 `profile` 字段的旧服务端）。每个 run 的 `_audit.json`、
`_async_metrics.json`、`_manimux_config.json` 和 `_manifest.json` 可关联
ManiMux request/plan、AsyncSim command ack 与 RoboDojo action count。
未终止的 episode 不会写成成功结果。通用模板仍只经过 fake policy 和真实 Isaac
短程保位验证；下文官方 Pi_05 配方已有真实 checkpoint 的 seed 0 任务结果。

## Xiaomi XR1：Hugging Face 新版 checkpoint

XR1 当前使用 Hugging Face 的 30 步 checkpoint 与 fork 原版模型和 RTC 实现，
旧版兼容代码已删除，模型侧四个文件已恢复到 fork HEAD。权重下载时已校验
SHA256；迁移时也验证了 1,135 个张量匹配。当前依赖原版 Flash Attention 2，
完整 GPU 前向和 rollout 尚未验证；回退前的 SDPA 验证记录保留为历史证据。
模型运行在自己的 uv 环境，仿真运行在原有 RoboDojo 环境。环境、版本和命令见
[XR1 部署与验证说明](XR1_ASYNCSIM_RUNBOOK.zh-CN.md)。

## 官方 Pi_05 checkpoint：ManiMux XPolicyLab 异步评测

RoboDojo 的 `Pi_05/deploy.yml` 默认使用 `RoboDojo-sim-arx_x5-joint-0/59999`
（本地下载目录）、训练配置 `pi05_base_aloha_full_sim_arx-x5_seed_0`、
`repo_id: arx_x5_sim`、`action_type: joint`；模型返回 50 步绝对关节目标。
官方 `arx_x5` 仿真 `dt=0.004`、`decimation=1`，任务 action 上限分别为
`insert_key: 300` 和 `match_and_pick_from_conveyor: 700`。官方 `deploy.py`
顺序执行完返回的 chunk 才请求下一个；这里仅将推理时序改为 ManiMux
`algorithm: manimux`、`inference_schedule: single_inflight`、
`refill_threshold_s: 0.08`，旧计划执行期间请求下一份 50 步 chunk，响应到达后
由 `ActionTimeline` 替换后续目标。两任务的英文指令直接读取同次 snapshot 的
`language.instruction`，不能用任务 ID 替代。

ManiMux 使用仿真时间推进动作 timeline；当前 Pi_05 实验的模型动作点间隔为
40 ms，目标控制周期为 40 ms（25 Hz），与 Isaac 的 4 ms 物理步长独立。
推理超时仍按真实 monotonic 时间计算；
Isaac 慢于实时运行时不会在墙钟中提前耗尽 chunk。官方同步评测会先把夹爪预测裁剪至
`[0, 1]`；ManiMux 的 RoboDojo joint 适配器在模型输出边界执行同样的裁剪。
任务自身保留 300/700 个实际动作上限；固定延迟可能合并未生效的命令，因此两实验
分别允许最多 600/1400 条命令提交。未达到任务终止状态仍拒绝写出有效结果。

**模型服务必须来自 `manimux/XPolicyLab`，不能启动 RoboDojo 的 XPolicyLab。**
`RoboDojo/XPolicyLab/policy/Pi_05/checkpoints` 仅作为只读 checkpoint 来源；
ManiMux 的示例 station 将其解析为绝对 `model_path` 和 `norm_stats_path`。
服务启动后的 `HELLO` 会报告实际加载的这两个路径和模型合同，ManiMux
在执行任何命令前检查 `policy.expected_backend`。示例 station 只适用于当前
AsyncSim/RoboDojo/ManiMux 并列的工作目录；其他部署应复制并调整自己的私有 station。

先在 `manimux/XPolicyLab/policy/Pi_05/openpi` 按锁文件安装模型环境，并
在该环境安装 `manimux/XPolicyLab`。以下命令均从 AsyncSim 仓库根目录执行，
`uv` 应在 `PATH`；模型服务和 benchmark 使用同一实验及 station：

```bash
cd manimux/XPolicyLab/policy/Pi_05/openpi
uv sync --frozen --group lerobot
uv pip install --python .venv/bin/python -e ../../..
cd ../../../../..

EXPERIMENT=manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_insert_key.yaml
LOCAL=manimux/manimux/configs/local/asyncsim_pi05.example.yaml
MODEL_PYTHON=manimux/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python
PYTHONPATH=manimux "$MODEL_PYTHON" -m manimux.servers.asyncsim_pi05 \
  --experiment "$EXPERIMENT" --local "$LOCAL" --check
XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=manimux "$MODEL_PYTHON" -m manimux.servers.asyncsim_pi05 \
  --experiment "$EXPERIMENT" --local "$LOCAL"
```

单卡同时运行 JAX 模型和 Isaac 时需要禁用 JAX 的默认显存预分配；本机 RTX 5090
在未禁用时曾因两进程争用显存导致 Isaac reset 失败。runner 的 RoboDojo Python 环境
还必须安装 ManiMux 的运行依赖（包括 `zarr`）；本机实际验证时以
`PYTHONPATH=/tmp/asynsim-test-deps:manimux` 使用隔离依赖目录，该目录仅是临时安装。

另开终端启动仿真（RoboDojo conda 环境），模型首个 chunk 到达前不提交
hold 命令，避免把任务上限消耗在推理等待；有计划时按 25 Hz 的名义控制周期
发送 canonical joint target。长推理间隙由 AsyncSim 保持最后目标，TTL 为 35 个仿真秒，
超过该窗口进入服务端安全保持；这不同于官方同步评测暂停物理时间的行为：

```bash
/home/jw/miniconda3/envs/RoboDojo/bin/python scripts/run_robodojo_async_server.py \
  --task-name insert_key --env-cfg arx_x5 \
  --profile async_config/profiles/manimux_pi05_zero_delay.yml \
  --eval-seed 0 --num-envs 1 --device-id 0 \
  --host 127.0.0.1 --port 18765 --tick-interval 0.004 --headless --enable_cameras
```

AsyncSim 服务默认只允许把录像写入本仓库的 `async_eval_result/`；使用其他
`--output` 根目录时，启动服务时显式传入 `--recording-root <输出根目录>`。
benchmark 在 reset 时绑定当前 run 目录，按 RoboDojo 的 `VideoStreamWriter`
从渲染后的相机观测录制三路视频，任务结束时生成
`episode_0000000_cam_{head,left_wrist,right_wrist}_{success,fail}.mp4`。
录像与 RoboDojo 官方同步评测的视频一样是 RGB 相机视角，但本路径继续使用
ManiMux 的异步推理和动作替换；已有无图像的审计产物不能补生成视频。

第三个终端执行 eval；固定延迟时将上述两处 profile 都替换成
`manimux_pi05_fixed_delay.yml`，切换任务时同步替换 experiment、`--task` 和
仿真服务的 `--task-name`，并重启配对的策略服务：

Pi_05 的该 fixed-delay profile 当前仅保留 20 ms 命令应用延迟，所有观测流
的模拟传输延迟为 0；通用 `fixed_delay.yml` 仍保留原有观测延迟。此前报告中的
固定延迟运行使用的是旧参数，不与新配置混为同一次实验。

```bash
PYTHONPATH=/tmp/asynsim-test-deps:manimux /home/jw/miniconda3/envs/RoboDojo/bin/python scripts/run_async_benchmark.py \
  --experiment "$EXPERIMENT" --local "$LOCAL" \
  --task insert_key --policy Pi_05 \
  --checkpoint RoboDojo-sim-arx_x5-joint-0/59999 \
  --profile async_config/profiles/manimux_pi05_zero_delay.yml \
  --seeds 0 --output async_eval_result/pi05
```

核验 `_audit.json` 的 `inference_submitted`、`command_ack`、
`plan_committed` 顺序：同一个在途推理窗口里，应继续见到旧 `plan_id` 的命令，
新响应提交后见到新 `plan_id` 的命令。`issued_sim_ts` 是命令发送时的仿真时间；
有注入延迟时，`apply_after_sim_ts` 是发送值，不是实际应用时刻。只在
`_result.json` 完整写出且 episode 终止后统计任务成功率。

运行 `python scripts/verify_async_overlap.py <run-dir>/_audit.json` 可机械检查
上述重叠与替换证据；没有旧计划在推理窗口中的 command ack 或没有新计划
的 command ack 时返回非零状态。该检查证明命令提交顺序，不证明物理应用
时刻或任务成功。

本机四组 seed 0 真实结果及证据见 `docs/PI05_EVAL_REPORT.zh-CN.md`；只有输送带
fixed-delay 的任务 `success_rate` 为 1.0，其余三组为 0.0。单 seed 与无同步基线
不能用于推断总体成功率或异步惩罚。

RTC 对照实验使用
`manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_match_and_pick_from_conveyor_rtc.yaml`，
模型服务和 benchmark 均将 `EXPERIMENT` 设为此文件，仿真服务仍用相同任务和
`manimux_pi05_fixed_delay.yml` profile。该配置保留 25 Hz 控制与 40 ms 模型
动作间隔，`chunk_policy_steps: 12` 对应 RTC 的最小执行步数；模型能力握手必须
包含 `rtc`。输出目录与默认策略分开，例如
`--output async_eval_result/pi05_rtc_25hz_fixed_delay`。本机 seed 0 的实际结果
和三路录像见 `docs/PI05_EVAL_REPORT.zh-CN.md`。
插钥匙的 RTC 对照改用同目录的 `robodojo_pi05_insert_key_rtc.yaml`，
default 使用 `robodojo_pi05_insert_key.yaml`；两轮分别写入独立 `--output`
目录，且共用 `insert_key` 任务的仿真服务和相同 profile。对应的 seed 0
结果和六路视频位置同样见 `docs/PI05_EVAL_REPORT.zh-CN.md`。

## Profile 与时间语义

可直接使用三组配置：

- `async_config/profiles/manimux_zero_delay.yml`：canonical joint state 与 RGB 零注入延迟。
- `async_config/profiles/manimux_fixed_delay.yml`：canonical joint state 3 ms、头部 RGB
  80 ms、腕部 RGB 100 ms、command 应用附加 20 ms。
- `async_config/profiles/jitter_drop.yml`：canonical joint state 3 ms 与 1 ms 抖动，
  RGB 流在固定延迟上增加逐帧抖动和 2% 丢帧。

带延迟的数据包先进入在途队列，只有 `available_ts <= sim_ts` 时才进入可见环形缓冲区。
因此未来帧不会挤掉消费者当前可读的最后一帧。不同采样率、buffer 大小、overflow
策略及 action timeline 的 hold/拼接由 ManiMux 决定。AsyncSim profile 的
`commands.apply_delay_ms` 只控制应用延迟；每条 command 的过期时间由 ManiMux 提供。

## 同步基线、汇总与回放

原始 RoboDojo 同步评测路径保持不变。评测完成后，把它的 `_result.json` 导入同一结果
根目录，并使用与异步运行相同的 task、seed、policy 和 checkpoint：

```bash
.venv/bin/python scripts/import_robodojo_result.py \
  --input /path/to/robodojo/run/_result.json \
  --task insert_key --seed 0 --policy demo_policy --checkpoint demo \
  --output async_eval_result
```

导入不会重新运行仿真器。若已测得同步 episode time、action count、policy inference
time 或 real-time factor，可通过对应的可选参数一并保存。

汇总一个或多个结果根目录：

```bash
.venv/bin/python scripts/summarize_async_benchmark.py \
  async_eval_result --output async_eval_result/comparison.json
```

汇总按 task、policy、checkpoint、condition 和 seed 配对。`async_penalty` 使用
`(score_sync - score_async) / max(score_sync, epsilon)`；缺少相同 seed 的同步基线时该值
为 `null`。

校验 packet 索引与 ManiMux 选帧审计是否一致：

```bash
.venv/bin/python scripts/replay_async_run.py async_eval_result/<run-id>
```

每次运行保存 `_result.json`、`_async_metrics.json`、`_profile.yml`、`_manifest.json`、
`_audit.json` 和可选的 `packets/index.jsonl`。`drop_rate` 只表示 profile 注入丢包；
`overflow_dropped` 表示有限历史缓冲区淘汰；`total_discard_rate` 同时包含两者。选帧 age、
fallback 来源和 command latency 都按仿真时间记录。ManiMux command ack 未携带
仿真时间戳时，回放只生成 packet 事件，不推测命令实际应用时间。
