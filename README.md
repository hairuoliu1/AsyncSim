# AsyncSim

当前主线恢复为单环境实验使用的 `stage_rebuilt_kitfix_20261029_v1` 源码：包含逐 episode 重建 stage 的 reset 修复及 Kit 扩展启动修复。Pi05 使用原生 joint 动作，OpenWAM 使用原生 EEF 动作，由 RoboDojo 执行插值和必要的 IK。三个消融入口、依赖版本和验证范围见[单环境实验快照](docs/SINGLE_ENV_EXPERIMENT_SNAPSHOT.md)。

AsyncSim 是基于 RoboDojo 的机器人策略异步评测框架。它将仿真推进与策略调用解耦，为不同传感器流配置独立的采样频率、延迟、抖动和丢帧，并通过 ManiMux 调度策略推理与动作执行。

项目关注的问题是：在相同任务、场景种子和模型 checkpoint 下，同步评测、零注入延迟异步评测和带延迟异步评测的表现有什么差异？

## 核心能力

- **持续仿真**：仿真服务独立运行，策略推理期间仍推进物理状态。
- **多模态异步流**：相机、关节状态等流分别采样、延迟和缓存，只向策略暴露已可用的数据。
- **命令应用与保持**：支持命令应用延迟、过期检查和目标保持；模型动作在 ManiMux 中转换为 canonical joint 命令。
- **异步推理与动作交接**：由 ManiMux 管理推理请求、动作 chunk 和 timeline，包括已有 Pi_05 RTC 实验配置。
- **可审计评测**：保存有效配置、选帧与推理审计、命令指标、任务结果和可选录像，支持导入同步基线并配对汇总。

## 系统架构

```text
RoboDojo / Isaac Sim <-> AsyncSim Server <-> ManiMux Runtime <-> Policy Backend
                        physics / streams    inference /       model loading /
                        command application  action timeline   model inference
```

| 组件 | 职责 |
| --- | --- |
| RoboDojo / Isaac Sim | 任务、场景、机器人、物理仿真、原始观测和任务成功判定 |
| AsyncSim | 持续推进仿真、异步流可见性、延迟注入、命令应用与指标记录 |
| ManiMux | episode 生命周期、观测选择、推理调度、模型适配和动作交接 |
| Policy Backend / XPolicyLab | 模型加载、预处理、模型内部历史和推理 |

Isaac 对象的创建、reset、物理推进和关闭由仿真主线程执行；网络循环和模型调用不直接并发修改场景。AsyncSim 核心不加载模型，也不实现模型专属的历史或动作解码。

## 获取项目与轻量测试

需要 Python 3.11 或更高版本和 [uv](https://docs.astral.sh/uv/)。与 ManiMux 联用时，当前 Python 版本范围为 3.11 至 3.12。仓库包含 SSH 地址的子模块，需要相应仓库访问权限。

```bash
git clone --recurse-submodules git@github.com:SII-LiuLab/AsyncSim.git
cd AsyncSim
uv sync --group dev
.venv/bin/python -m unittest \
  tests.test_async_runtime tests.test_async_server tests.test_canonical_protocol
```

已有 checkout 可用 `git submodule update --init --recursive` 补齐子模块。这组测试覆盖异步 runtime、客户端/服务端通信和 canonical 命令协议，不需要 Isaac、GPU、任务 assets 或模型 checkpoint；它不代表真实模型和任务已验证。

## Pi_05 真实仿真快速开始

以下命令均在 AsyncSim 仓库根目录执行。模型、仿真和 benchmark 控制端使用独立环境，不要用系统 Python 代替对应解释器。

### 1. 准备仿真与模型

运行前需要：

- 能正常运行 RoboDojo / Isaac Lab / Isaac Sim 的 NVIDIA GPU 环境；具体安装要求见 [RoboDojo 文档](RoboDojo/README.md)。
- RoboDojo 任务 assets，可运行 `bash RoboDojo/scripts/init_assets.sh` 获取；首次下载需要为数十 GB 资产预留空间，不需要训练或演示数据集。
- Pi_05 的 `RoboDojo-sim-arx_x5-joint-0/59999` checkpoint 及对应归一化资产；本仓库不包含权重。
- 可用的本地端口 `18765`（仿真）和 `18766`（模型）。

模型环境沿用所选 backend 的锁文件：

```bash
ROOT="$PWD"
cd "$ROOT/manimux/XPolicyLab/policy/Pi_05/openpi"
uv sync --frozen --group lerobot
uv pip install --python .venv/bin/python -e ../../..
cd "$ROOT"
```

模型服务来自 `manimux/XPolicyLab`，不是 `RoboDojo/XPolicyLab`。后者的 checkpoint 目录仅作为只读权重来源。[本地路径示例](manimux/manimux/configs/local/asyncsim_pi05.example.yaml) 按当前仓库布局解析权重路径；不同布局需要调整 station，并同步传给模型服务和 benchmark。完整要求见 [基准运行指南](docs/ASYNC_BENCHMARK.md)。

### 2. 准备 benchmark 控制端

把 `ROBODOJO_PYTHON` 替换为已经安装 RoboDojo / Isaac 的 Python 路径。安装脚本为控制端创建环境并安装 ManiMux 与通信依赖，不会把模型安装进仿真环境。

```bash
export ROBODOJO_PYTHON=/path/to/robodojo/env/bin/python
export RUNNER_VENV="$PWD/.venv"
bash scripts/setup_pi05_eval_env.sh
export RUNNER_PYTHON="$RUNNER_VENV/bin/python"
```

这里复用根目录 `.venv` 作为控制端；随后再次执行 `uv sync` 可能移除额外安装的 ManiMux 依赖，需要重跑上述安装脚本。

### 3. 运行一个完整 episode

```bash
SEED=0 bash scripts/run_pi05_insert_tubes_zero_delay.sh
```

脚本检查有效配置和模型资产，依次启动模型、仿真服务与 benchmark，结束时关闭本次启动的服务。默认保存到 `async_eval_result/pi05_insert_tubes_zero_delay_<时间戳>/`，包括日志、审计和三路相机录像；端口被占用时直接报错，不停止已有服务。

该例使用 Pi_05 RTC、`insert_tubes` 任务和零注入延迟 profile，控制与相机频率为 25 Hz、模型动作间隔为 40 ms、物理步长为 4 ms。`SEED` 是 `eval-seed=0` 数据集中的 layout 编号，不是任意场景生成种子。

分终端启动、配置细节、100 次评测与断点续跑见 [Pi_05 RTC 插管运行说明](docs/PI05_INSERT_TUBES_ZERO_DELAY.zh-CN.md)。其他任务及 default/RTC 对照见 [基准运行指南](docs/ASYNC_BENCHMARK.md) 和 [实验配置目录](manimux/manimux/configs/experiments/asyncsim)。

## 异步配置与时间语义

profile 位于 `async_config/profiles/`，可通过 `extends` 继承并覆盖字段。例如，在该目录新增一个基于 Pi_05 零延迟配置的相机延迟实验：

```yaml
extends: manimux_pi05_zero_delay.yml
name: pi05_camera_delay
streams:
  camera.cam_head.rgb:
    rate_hz: 25.0
    latency_ms: 80.0
    jitter_ms: 10.0
    drop_prob: 0.02
    buffer_size: 4
    overflow: drop_old
commands:
  apply_delay_ms: 20.0
```

| 已有 profile | 注入条件 |
| --- | --- |
| `manimux_pi05_zero_delay.yml` | Pi_05 所需观测流和命令的注入延迟、抖动、随机丢帧均为 0 |
| `manimux_pi05_fixed_delay.yml` | 观测注入延迟为 0，仅增加 20 ms 命令应用延迟 |
| `manimux_fixed_delay.yml` | 关节状态 3 ms、头部 RGB 80 ms、腕部 RGB 100 ms、命令应用 20 ms |
| `jitter_drop.yml` | 在固定延迟上增加观测抖动与 RGB 随机丢帧；需核对实际模型所需 stream |

服务端与 benchmark 必须使用同一 profile；服务端现通过 `health` 响应上报 profile 摘要与任务名，benchmark 控制端启动前会校验运行时摘要一致，避免仅修改单侧配置。历史报告中的同名 profile 可能使用不同参数，比较时应核对保存的有效配置。

- `capture_ts`：观测采集的仿真时间。
- `available_ts`：观测经过注入延迟后可读的仿真时间；仅当 `available_ts <= sim_ts` 时进入可见缓存。
- `sim_ts`：用于仿真事件、动作 timeline 和帧龄计算的仿真时间。
- 墙钟时间：用于真实运行耗时和推理超时，不应代替仿真时间推断命令应用顺序。

**零注入延迟不等于同步基线，也不等于实际耗时为零。** 模型计算、网络传输、采样周期和调度等待仍然存在，仿真不会因策略推理而暂停。profile 的 `drop_prob` 表示随机注入丢帧；环形缓存淘汰计入 `overflow_dropped`，不能混为同一指标。

## 结果与分析

每个 run 写入独立目录，常见产物如下：

| 文件 | 内容 |
| --- | --- |
| `_result.json` | RoboDojo 任务结果与评测元数据；只对完整终止的 episode 统计结果 |
| `_async_metrics.json` | 观测帧龄、丢帧、缓存和命令应用等指标 |
| `_audit.json` | ManiMux 观测选择、推理请求、计划提交和命令确认事件 |
| `_profile.yml` / `_manimux_config.json` | 本次运行的有效异步配置与 ManiMux 配置 |
| `_manifest.json` | 任务、seed、模型、版本等运行身份信息 |
| `packets/index.jsonl` | 可选 packet 索引，用于选帧审计与回放校验 |
| `episode_0000000_cam_*.mp4` | 开启录制时保存的头部与双腕相机视频 |

汇总结果，以及检查某次运行是否在新推理期间继续提交旧计划命令：

```bash
.venv/bin/python scripts/summarize_async_benchmark.py \
  async_eval_result --output async_eval_result/comparison.json

RUN_DIR=/path/to/run-directory
.venv/bin/python scripts/verify_async_overlap.py "$RUN_DIR/_audit.json"
.venv/bin/python scripts/replay_async_run.py "$RUN_DIR"
```

重叠检查证明命令提交顺序，不证明命令物理应用时刻或任务成功。回放用于 packet 与选帧审计校验，不是重新执行物理仿真。

同步基线由原始 RoboDojo 评测路径单独运行，再导入结果；导入不会重新启动仿真：

```bash
.venv/bin/python scripts/import_robodojo_result.py \
  --input /path/to/robodojo/run/_result.json \
  --task insert_tubes --seed 0 --policy Pi_05 \
  --checkpoint RoboDojo-sim-arx_x5-joint-0/59999 \
  --output async_eval_result
```

对比必须匹配 task、layout seed、policy 和 checkpoint，并核对任务配置及控制语义。`async_penalty = (score_sync - score_async) / max(score_sync, epsilon)`；缺少匹配的同步基线时为 `null`。`score` 与 `success_rate` 是不同字段，不能相互替代。

## 验证状态与限制

以下状态基于截至 2026-10-09 的仓库记录，不表示所有模型、任务或硬件均已验证：

| 路径 | 当前验证范围 |
| --- | --- |
| AsyncSim 核心 | 有 runtime、协议、通信、记录与评测相关自动化测试 |
| 通用 joint 接入模板 | 有 fake policy 联调和真实 Isaac 短程保位记录，不代表任意 checkpoint 可直接评测 |
| Pi_05 / RTC | 有真实 checkpoint 的完整仿真记录；最新 `insert_tubes` seed 0 零延迟 episode 正常结束，但任务失败（`success_rate=0`、`score=20`） |
| Xiaomi XR1 | 已记录新版 checkpoint 校验和参数匹配；当前原版 Flash Attention 2 路径的完整 GPU forward 与 rollout 尚未验证 |

单 seed、少量完整 episode 或缺少同步基线，均不足以推断总体成功率或异步性能损失。推理与动作执行重叠的证据也不等于策略性能改善。真实结果及证据见下方文档，权重、录像和本地评测产物不随仓库提交。

## 目录与文档

```text
async_runtime/     时钟、采样调度、延迟、缓存与命令生命周期
async_server/      独立仿真服务、RoboDojo 适配与录制
async_client/      AsyncSim 客户端
async_benchmark/   评测编排、结果导入、汇总与回放
async_config/      默认配置与异步 profiles
scripts/           启动、评测和验证入口
tests/             自动化测试
docs/              运行说明与验证报告
RoboDojo/          仿真框架子模块
manimux/           策略运行时及模型接入子模块
```

- [异步基准运行指南](docs/ASYNC_BENCHMARK.md)
- [Pi_05 真实评测报告](docs/PI05_EVAL_REPORT.zh-CN.md)
- [Pi_05 RTC 插管零延迟运行与验证](docs/PI05_INSERT_TUBES_ZERO_DELAY.zh-CN.md)
- [Xiaomi XR1 部署与验证](docs/XR1_ASYNCSIM_RUNBOOK.zh-CN.md)
- [ARX X5 运动学验证](docs/ARX_X5_KINEMATICS_REPORT.zh-CN.md)
- [开发约束与模型适配边界](AGENT.md)

新增模型优先复用 ManiMux 的 adapter、客户端与配置扩展点，不为模型接入修改 RoboDojo 任务成功条件或上游模型算法。开发边界以 `AGENT.md` 为准，历史实施计划不代表当前已完成功能。
