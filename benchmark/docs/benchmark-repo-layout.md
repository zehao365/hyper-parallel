# 开源模型训练竞争力测评仓库：目录结构设计

> 文档状态：设计稿，可直接作为仓库骨架落地。
> 对齐基线：hyper-parallel `de5552ae`（2026-12-07，main 分支）。
> 数据口径：本文只描述目录、配置与流程，**不包含任何实测性能数字**；所有结果字段统一标记为 `TBD（待实测）`，实测数据必须来自可复现的运行记录。

## 1. 目的与范围

本设计定义一套配置驱动的测评体系，用于在**相同模型、相同并行策略、相同超参与数据**下，对比以下方案的训练性能（步时、吞吐、MFU、Loss 偏差）：

1. 竞品框架原生方案；
2. HyperParallel 全栈方案；
3. 竞品框架 + HyperParallel 组件替换方案；
4. HyperParallel 内部组件消融（作为差异归因，不作为对外结论的主表）。

覆盖模型 × 框架 × 并行策略 × 硬件四个维度，并支持批量执行、原始记录留存、结果索引与对比报告生成。

不在范围：

- 不修改被测框架源码（含 hyper-parallel）。评测仓只做启动、采集、解析、聚合与报告。
- 不产出未经实测的数字；报告中允许出现 `TBD（待实测）` 占位，不允许出现估算值冒充实测值。
- 不做跨硬件代际外推、不做未登记拓扑的性能承诺。

## 2. 设计原则

| 原则 | 具体要求 |
| --- | --- |
| 单一事实来源 | campaign 配置 → 实验展开 → run 单元 → 报告，全部由同一份规范化 spec 派生；报告只读索引，不手填数字 |
| 输入不可变 | `runs/<run_id>/` 写入后不修改；任何配置修正都产生新的 run，旧 run 保留并标记 `superseded` |
| 环境隔离 | 每个框架独立 venv 或容器镜像；hyper-parallel 的 extras 七选一，禁止与其他框架的 torch 版本混装 |
| 能力矩阵显式化 | 框架不支持的能力标记 `unsupported`，不做近似替代；`unknown` 必须先跑 gate，不允许静默跳过 |
| 少改代码扩展 | 新增模型只改配置；新增框架只加一个 Runner + 一个日志解析器；组件替换通过 `components` 声明 |
| 原始与聚合分离 | 原始 per-step 记录不重算覆盖；聚合结果、图表、报告均可由原始记录重新生成 |
| 可复现 | 每个 run 固化配方、CLI 覆盖、解析后配置、环境快照与代码版本，并计算 `spec_hash` |

## 3. 与 hyper-parallel 的对齐

### 3.1 训练入口

hyper-parallel 的语言模型训练入口为 [scripts/train_lm.py](file:///workspace/hyper-parallel-vsx3icjp/scripts/train_lm.py)，行为是：

```text
python -m scripts.train_lm <recipe.yaml> [--dotted.field=value ...]
```

内部依次执行 `parse_training_args()` → `start_codegen_sidecar()` → `TextTrainer(config).train()`。
多卡启动遵循仓库示例脚本的形态（见 [launch_1node_8dies.sh](file:///workspace/hyper-parallel-vsx3icjp/examples/qwen3_8/launch_1node_8dies.sh)）：

```bash
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1800}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-1800}
torchrun --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
  --module scripts.train_lm <recipe.yaml> "$@"
```

评测仓的 hyper-parallel Runner 必须复用这套入口与这些环境变量，并把实际取值写入环境快照（`HCCL_*` 会显著影响故障恢复与集合通信行为，属于可比性条件）。

### 3.2 配方与字段映射

现有配方位于 `hyper_parallel/models/<model>/recipes/*.yaml`（例如 `qwen3_8`、`qwen3_6_moe`、`qwen3_moe`、`deepseek_v32`、`kimi_k26`），示例配方位于 `examples/training_demo/`。评测仓不复制这些配方作为长期事实来源，而是：

- 选一份仓库配方作为 `base_recipe`，按字节存档到 run 目录；
- 通过 CLI 覆盖（`--training.global_batch_size=...`）或在评测仓内维护 `overlay.yaml` 施加统一口径；
- 在 `configs/baselines/` 冻结“参赛配方快照”，并记录其来源 commit 与文件哈希。

canonical 实验字段与 hyper-parallel YAML 的映射如下（字段名以 `TrainerConfig` 为准）：

| canonical 字段 | hyper-parallel YAML 路径 | 说明 |
| --- | --- | --- |
| `model.weights` | `model.pretrained_model_name_or_path` | 统一使用同一份本地 HF 权重，`local_files_only: true` |
| `model.dtype` | `model.torch_dtype`、`model_init_dtype` | 性能口径统一 bf16 |
| `train.steps` | `training.train_iters` | 与 `epochs/max_steps` 互斥，测评统一用 `train_iters` |
| `train.global_batch_size` | `training.global_batch_size` | 全局 batch 固定，梯度累积由框架自行换算 |
| `train.micro_batch_size` | `training.micro_batch_size` | 每卡 micro batch 固定 |
| `train.seed` | `training.seed` | 性能 run 与 loss run 取值不同，见测评计划 |
| `train.determinism` | `training.enable_full_determinism` | 为真时 trainer 会设置 `HCCL_DETERMINISTIC=true` |
| `train.backend` | `training.backend` | NPU 用 `hccl`，GPU 用 `nccl` |
| `train.logging_steps` | `training.logging_steps` | 采集通道依赖逐步输出时设为 1 |
| `train.log_tflops` | `training.log_tflops` | 仅在 `qwen3_moe` 模型族生效，见 3.4 |
| `parallel.dp_shard` | `fsdp_config.dp_shard_size` | FSDP2 分片度 |
| `parallel.edp_shard` | `fsdp_config.edp_shard_size` | HSDP 复制度 |
| `parallel.tp/cp/ep/pp` | `accelerator.tp_size/cp_size/ep_size/pp_size` | 逻辑并行度必须与竞品一一对应 |
| `parallel.sequence_parallel` | `accelerator.sequence_parallel` | 与 TP 联合使用 |
| `precision.param/reduce` | `fsdp_config.mix_precision.param_dtype/reduce_dtype` | 统一 bf16 参数、fp32 规约 |
| `optimizer.*` | `optimizer`、`lr_scheduler` | 学习率、weight decay、warmup、clip 全部固定 |
| `data.*` | `dataset`、`dataloader`、`training.loss_aggregation` | 数据路径、packing、seq len、loss 聚合方式固定 |
| `components.*` | `ops`、`plan_overrides`、`activation_checkpoint`、`hyper_offload`、`compile` | 组件替换与消融的唯一入口 |
| `checkpoint.*` | `checkpoint` | 性能测量窗口内必须 `save_ckpt: false` |
| `profiler.*` | `profiler`、`memory` | 测量 run 全关；诊断 run 单独开 |

### 3.3 启动等价性要求

hyper-parallel Runner 生成的启动命令必须与仓库示例语义一致，只允许三类差异：配方路径、CLI 覆盖、`ASCEND_RT_VISIBLE_DEVICES` 等设备切片。任何额外 monkey patch 都必须记录在 `env.json` 的 `launch.patches` 中，否则该 run 标记为 `invalid`。

首选做法是使用**评测侧启动器 + 只读回调**：启动器逐步复刻 `scripts/train_lm.py`（含 `parse_training_args`、`start_codegen_sidecar`、`TextTrainer`），只在回调列表末尾追加不改变训练语义的 JSONL sink；该路径需在报告中声明“入口等价、仅追加只读回调”。如果连启动器也不允许，则退回日志解析通道，并标记 `snapshot_quality: log`。若为了指标落盘必须子类化 `TextTrainer`，同样按上述“入口等价”要求记录。

### 3.4 指标来源

hyper-parallel 每步由 `EnvironMeterCallback` 产出一份共享字典，`LoggingCallback` 在 rank0 输出，`TqdmCallback` 在非 TTY 下每步输出一行。可直接引用的键：

| 指标键 | 含义 | 备注 |
| --- | --- | --- |
| `training/total_loss` | 全局 token 加权 loss | 已跨 DP+CP 归约 |
| `training/grad_norm` | 裁剪前梯度范数 | |
| `training/lr` | 当前学习率 | |
| `performance/step_time` | 全局步时（秒） | PP 场景取各 stage 最大值；起止边界见测评计划 |
| `performance/tokens_per_second` | 全局 token 吞吐 | 等于 step tokens / step time |
| `performance/tflops_per_device` | 每设备 TFLOP/s | 仅当 `log_tflops: true` 且模型族为 `qwen3_moe` 时产出 |
| `data/step_tokens`、`data/consumed_tokens` | 本步/累计 token 数 | 用于校验各方案每步 token 数一致 |
| `data/step_samples`、`data/consumed_samples` | 本步/累计样本数 | |
| `memory/device_max_allocated_gb`、`memory/device_max_reserved_gb` | 显存峰值 | CPU/模拟运行时为空 |

关键约束：`performance/tflops_per_device` 的 FLOPs 估算只覆盖 `qwen3_moe` 模型族（见 [flops.py](file:///workspace/hyper-parallel-vsx3icjp/hyper_parallel/trainer/runtime/flops.py)）。因此 MFU 不能依赖框架自报，必须由评测仓用与框架无关的 FLOPs 公式统一计算；框架自报值只作为交叉校验。

### 3.5 配置快照：现状与接入方式

现状（必须如实记录，不能假设框架会落盘配置）：

- `TrainerConfig.to_dict()` 可序列化解析后的完整配置；
- rank0 会把解析后的配置打印到日志，但**不落盘**；
- `save_configs()` 当前为空实现（`del config, output_dir`），不会在 checkpoint 目录写配置；
- `model_integration.mode: build/runtime` 会在 `HYPER_PARALLEL_MODEL_INTEGRATION_OUTPUT_DIR`（默认 `<checkpoint_dir>/model_integration`）下写入 `trainer_config.resolved.json` 与 `environment.json`，可作为框架原生快照通道，但它同时会执行模型集成校验，属于额外开销与额外路径。

因此评测仓采用三级快照策略：

| 级别 | 通道 | 内容 | 用途 |
| --- | --- | --- | --- |
| A（主） | 评测侧只读回调 / 启动器 | `TrainerConfig.to_dict()` 原始 JSON | 精确记录 CLI 覆盖后的最终配置 |
| B（兜底） | 解析 rank0 日志中的 `Trainer config:` JSON 块 | 同上，但可能被日志级别或截断影响 | 仅在 A 不可用时使用，并标记 `snapshot_quality: log` |
| C（交叉校验） | `model_integration` 证据目录 | `trainer_config.resolved.json`、`environment.json` | 抽样校验 A 的完整性 |

无论走哪条通道，run 目录都必须同时保存**输入侧**（原始配方字节、CLI 覆盖列表、overlay）与**解析侧**（resolved JSON），两者哈希合成 `spec_hash`。

## 4. 落地方式：独立仓库 vs hyper-parallel 子目录

| 维度 | 独立仓库（推荐） | 作为 hyper-parallel 子目录 |
| --- | --- | --- |
| 依赖隔离 | 每个框架独立环境/镜像，天然支持竞品依赖 | 与主仓 extras 冲突，torch 版本互斥难处理 |
| CI 与门禁 | 自有 CI，不受主仓 PR 门禁、pylint、文档中英双语约束 | 继承主仓全部门禁，测评脚本与数据会拖慢 PR |
| 版本锚定 | 显式 pin `hyper_parallel` 的 commit/tag，可对比多版本 | 只能跟随工作区代码，难以同时测多版本 |
| 数据体积 | runs/ 可放对象存储，仓库保持轻量 | 大文件与主仓历史混杂，review 噪声大 |
| 报告发布 | 可独立发版、独立权限 | 与主仓 release 节奏耦合 |
| 维护成本 | 需自己维护骨架与镜像 | 可直接复用 tests/common 的启动与端口工具 |
| 改动被测代码的风险 | 低（只读依赖） | 中（容易顺手改到被测代码） |
| 评审与合规 | 测评结论与实现分离，易审计 | 结论与主仓代码同仓，存在利益冲突观感 |

推荐：**独立仓库 `hyperparallel-benchmark`**，通过 `uv`/`pip` 将 `hyper-parallel` 作为可安装依赖并锁定 commit；本地开发时允许 `--find-links`/editable 指向工作区，但必须在 `env.json` 记录实际导入路径（对齐主仓 AGENTS.md 的“editable 必须指向本树”要求）。

主仓内只保留一个极薄的指引（例如 `benchmarks/README.md` 指向独立仓库），不承载实验数据与竞品代码。本文档所在的 `benchmark/docs/` 是交付暂存骨架，正式实施时整体迁出为独立仓库，迁移时保持目录结构不变。

## 5. 目录结构

```text
hyperparallel-benchmark/
├── README.md                     # 快速开始、环境要求、结论导航
├── pyproject.toml                # 评测工具自身依赖（不安装被测框架运行时）
├── Makefile                      # doctor / plan / run / collect / report 快捷入口
├── configs/
│   ├── campaign/
│   │   └── 2026q1_first_batch.yaml     # 一次测评活动的矩阵与口径
│   ├── models/
│   │   ├── qwen3_8b.yaml               # 结构参数：层数/隐藏维/头数/vocab/MoE
│   │   └── qwen3_30b_a3b.yaml
│   ├── frameworks/
│   │   ├── hyperparallel.yaml          # 入口、环境变量、配方映射、采集通道
│   │   ├── megatron_lm.yaml
│   │   ├── deepspeed.yaml
│   │   └── torchtitan.yaml
│   ├── hardware/
│   │   ├── ascend_a2_8.yaml            # 设备数、显存、互联、峰值算力及来源
│   │   └── gpu_h100_8.yaml
│   ├── strategies/
│   │   ├── fsdp2_dp8.yaml              # canonical 逻辑并行度
│   │   └── fsdp2_cp2_dp4.yaml
│   ├── capability_matrix.yaml          # 框架 × 模型 × 策略 × 平台 → 支持状态
│   └── baselines/                      # 冻结的输入侧配方快照（非结果）
├── bench/
│   ├── cli.py                          # doctor/plan/run/collect/report/verify/export
│   ├── spec.py                         # canonical spec、校验、spec_hash
│   ├── matrix.py                       # 矩阵展开与能力门控
│   ├── scheduler/
│   │   ├── local.py                    # 单机/多机本地调度
│   │   ├── device_pool.py              # 设备槽位与端口分配
│   │   └── slurm.py                    # 可选，后续接入
│   ├── runners/
│   │   ├── base.py                     # Runner 抽象
│   │   ├── hyperparallel.py
│   │   ├── megatron_lm.py
│   │   ├── deepspeed.py
│   │   └── torchtitan.py
│   ├── integrations/
│   │   ├── hp_trainer.py               # 评测侧启动器（入口等价）
│   │   ├── hp_metrics_sink.py          # 只读 per-step JSONL 回调
│   │   └── log_parsers/                # 各框架日志解析器 + golden 样例
│   ├── snapshot.py                     # 配置/环境/依赖/数据/权重快照
│   ├── metrics/
│   │   ├── schema.py                   # canonical JSONL 字段与校验
│   │   ├── flops.py                    # 框架无关 FLOPs
│   │   ├── aggregate.py                # warmup 裁剪、统计量、置信区间
│   │   └── loss.py                     # loss 曲线对齐与偏差
│   ├── store/
│   │   ├── layout.py                   # run 目录命名与写入
│   │   ├── index.py                    # SQLite/Parquet 索引
│   │   └── retention.py                # 清理与归档
│   └── report/
│       ├── render.py                   # Markdown/HTML 渲染
│       ├── tables.py
│       ├── plots.py
│       └── templates/
├── envs/
│   ├── hyperparallel/                  # 锁定依赖、镜像 digest、CANN 组合
│   └── megatron_lm/
├── scripts/                            # 薄启动壳，复刻各框架官方启动方式
├── vendor/                             # 外部框架只读检出（submodule/外部路径），不复制源码
├── runs/                               # 原始运行记录（不入 git）
├── results/                            # 聚合结果、图表、报告（可入 git 或制品库）
└── tests/
    ├── test_spec.py
    ├── test_matrix.py
    ├── test_parsers.py
    ├── test_aggregate.py
    └── fixtures/logs/                  # 各框架脱敏日志样例
```

目录职责边界：

- `configs/` 只放**输入**，任何实测结果不得写入；
- `bench/` 只放**逻辑**，不内置任何模型专用魔法常量；
- `runs/` 只放**原始**，写入后只读；
- `results/` 只放**派生**，可整目录删除后由 `runs/` 重建；
- `vendor/` 只读，禁止在评测流程中修改第三方框架源码。

## 6. 实验矩阵配置

### 6.1 canonical spec

单个 run 由以下字段唯一确定：

```yaml
schema_version: 1
run:
  campaign: 2026q1_first_batch
  scheme: hyperparallel_full          # framework_baseline | hyperparallel_full | competitor_plus_hp_component | hp_component_ablation
  model: qwen3_8b
  framework: hyperparallel
  strategy: fsdp2_dp8
  hardware: ascend_a2_8
  devices: 8
  seed: 42
  repeat: 1
  components: []                      # 组件替换/消融时非空
train:
  steps: 120
  global_batch_size: 32
  micro_batch_size: 1
  seq_len: 4096
  determinism: false
measurement:
  warmup_steps: 20
  measure_steps: 100
```

规则：

- 逻辑并行度写在 `strategy` 中（`dp/tp/pp/cp/ep`），框架私有字段不允许进入 canonical spec；
- `components` 只能引用已登记组件（见 11.3），未登记直接校验失败；
- `spec_hash = sha256(canonical_json(spec) + 输入配方字节 + CLI 覆盖列表)`，取前 12 位进入 `run_id`。

### 6.2 campaign 配置

```yaml
schema_version: 1
campaign: 2026q1_first_batch
hardware: ascend_a2_8
models: [qwen3_8b, qwen3_30b_a3b]
frameworks: [hyperparallel, megatron_lm, deepspeed, torchtitan]
strategies: [fsdp2_dp8, fsdp2_cp2_dp4]
schemes:
  - hyperparallel_full
  - framework_baseline
  - competitor_plus_hp_component   # 仅展开 capability_matrix=supported 的单元
measurement:
  warmup_steps: 20
  measure_steps: 100
  repeats: 3
  seeds: [42]
  max_repeat_cv: 0.05
gates:
  require_snapshot: true
  require_step_token_match: true
  require_loss_reference: true
report:
  baseline: hyperparallel_full
  tables: [step_time, throughput, mfu, loss_deviation, memory]
```

### 6.3 能力矩阵

能力矩阵是“公平性”的闸门：不可运行的组合必须显式记录，而不是从结果里静默消失。

```yaml
schema_version: 1
cells:
  - platform: ascend_a2_8
    framework: hyperparallel
    model: qwen3_8b
    strategy: fsdp2_dp8
    status: supported
    evidence: "hyper_parallel/models/qwen3_8/recipes/train_online.yaml"
  - platform: ascend_a2_8
    framework: deepspeed
    model: qwen3_8b
    strategy: fsdp2_dp8
    status: unknown
    evidence: "待 P0 环境验证：NPU 支持与 torch 版本矩阵"
```

`status` 取值：`supported` / `unsupported` / `unknown`。`unknown` 不允许直接进入正式矩阵，必须先由 `bench doctor` 生成验证 run，人工确认后升级为 `supported` 或 `unsupported`，并把 confirmation 写回矩阵（含日期与验证 run_id）。

### 6.4 run_id 与矩阵规模

```text
run_id = {model}__{framework}__{strategy}__{hardware}__s{seed}__r{repeat}__{spec_hash8}
```

矩阵规模按 `models × frameworks × strategies × schemes × repeats` 计算，实际 run 数还要加上：能力验证 run、诊断 profile run、失败重跑 run。`bench plan` 必须打印“计划 run 数 / 门控剔除数 / 预计设备卡时”，卡时只作为调度参考，不作为性能结论。

## 7. 任务编排与批量执行

### 7.1 命令面

| 命令 | 作用 | 是否依赖加速器 |
| --- | --- | --- |
| `bench doctor` | 环境、依赖、设备、集合通信、数据与权重自检 | 是（可 `--static` 降级） |
| `bench plan` | 展开 campaign，应用能力矩阵门控，生成 run 计划 | 否 |
| `bench run` | 按计划执行，设备隔离、重试、超时、状态落盘 | 是 |
| `bench collect` | 解析原始记录，裁剪 warmup，聚合统计，写入索引 | 否 |
| `bench report` | 由索引生成表格、图表与报告 | 否 |
| `bench verify` | 校验单个 run 的完整性与可比性 | 否 |
| `bench export` | 导出报告包（Markdown/HTML/CSV/图） | 否 |

### 7.2 调度与设备隔离

- **设备槽位**：一个节点划分为若干 slot（8 卡节点默认 1 个 slot = 8 卡），同一 slot 同时只允许一个 run；通过 `ASCEND_RT_VISIBLE_DEVICES`（NPU）或 `CUDA_VISIBLE_DEVICES`（GPU）注入，不允许框架自行枚举全卡。
- **端口**：每个 run 动态分配 `MASTER_PORT` 与 `rdzv_endpoint`，启动前探测占用；可复用 `tests/common/port_utils` 的思路，但在独立仓库内自实现，避免依赖被测仓库测试代码。
- **并发**：`--workers` 控制并行 run 数，上限由 slot 数决定；同一节点的多个 run 会互相干扰频率与带宽，正式测量建议 `workers=1`，仅 smoke/门控 run 允许并发。
- **超时与重试**：区分基础设施失败（端口占用、节点掉卡、HCCL 建链超时）与训练失败（OOM、NaN、断言）。前者允许重试并保留首次日志；后者不自动重试，直接标记 `failed` 并进入报告异常章节。
- **顺序**：同一 campaign 内按 scheme 交错执行（A/B/A/B），减少机器热漂移对单一方案的系统性偏好；执行顺序写入 `meta.json`。

### 7.3 启动前自检（preflight）

| 检查项 | 判定 | 失败处理 |
| --- | --- | --- |
| `torch` / `torch_npu` / `torchvision` 版本与 extras 记录一致 | 完全一致 | 拒绝运行 |
| `hyper_parallel` 导入路径指向预期 commit | `env.json` 记录并比对 | 不一致则标记 `invalid` |
| 设备数 ≥ 计划卡数，`npu-smi info`（或 `nvidia-smi`）健康 | 全部健康 | 换 slot 或终止 |
| 2 rank all_reduce smoke | 成功且数值正确 | 拒绝运行 |
| 数据集、tokenizer、权重可读且哈希匹配 | 哈希一致 | 拒绝运行 |
| 端口可用、无残留进程 | 通过 | 清理后重试 |
| 磁盘余量 ≥ 单 run 预估产物 × 2 | 通过 | 拒绝运行 |
| 时钟/功耗模式记录 | 已记录 | 警告并继续 |

### 7.4 dry-run 与无卡环境

`bench plan --dry-run` 与 `bench run --dry-run` 只生成启动命令、校验 spec 与能力矩阵，不导入 torch、不接触设备，可在无卡沙箱执行。需要解析 hyper-parallel 配置（`parse_training_args`）的深度校验必须显式开启 `--resolve-config`，因为它会导入 torch 与 transformers；在无 torch 环境应跳过并明确输出“未执行深度校验”。

## 8. 指标采集与原始记录

### 8.1 三条采集通道

| 通道 | 适用 | 实现 | 优缺点 |
| --- | --- | --- | --- |
| A. 框架日志解析 | 所有框架兜底 | 正则/结构化解析 rank0 日志 | 零侵入；格式漂移风险高，精度受格式化限制 |
| B. 评测侧只读回调 | hyper-parallel 首选 | 子类化 trainer 后追加 sink，逐 step 写 JSONL | 字段完整、精度高；需维护入口等价性 |
| C. 框架原生导出 | 有 profiling/trace 的框架 | profiler、memory snapshot、wandb 本地导出 | 适合诊断；开销大，不作为主口径 |

hyper-parallel 的日志通道细节：`LoggingCallback` 在 `logging_steps` 命中时输出 `step=... epoch=... key=value ...`，非 TTY 下 `TqdmCallback` 每步向 stderr 输出一行进度与 postfix。两种行格式不同，解析器必须同时支持，并用 `tests/fixtures/logs/` 的 golden 样例做回归。

通道 B 的最小实现形态（示意，落地时补全异常处理与字段校验）：

```python
from hyper_parallel.trainer.text_trainer import TextTrainer


class BenchTextTrainer(TextTrainer):
    """Trainer subclass that only appends a read-only JSONL sink."""

    def _init_callbacks(self):
        super()._init_callbacks()
        self._callbacks.append(JsonlStepSink(self))
```

```python
class JsonlStepSink:
    """Write per-step metrics without touching training math."""

    def on_step_end(self, state, loss=None, loss_dict=None, grad_norm=None, **kwargs):
        if getattr(self.trainer, "global_rank", 0) != 0:
            return
        record = {"step": state.global_step, **{
            key: _to_float(value)
            for key, value in getattr(self.trainer, "step_env_metrics", {}).items()
        }}
        self._write(record)
```

约束：sink 只读 `step_env_metrics`，不得修改 loss、梯度、随机数或通信；写入失败不得中断训练（失败计数写入 `meta.json` 并在 collect 阶段报错）。

### 8.2 canonical per-step 记录

统一写入 `runs/<run_id>/metrics/steps.jsonl`，一行一个 optimizer step：

| 字段 | 类型 | 来源 | 说明 |
| --- | --- | --- | --- |
| `schema_version` | int | 常量 | 当前为 1 |
| `run_id` | str | spec | |
| `step` | int | 框架 | 1-based |
| `phase` | str | 采集侧 | `warmup` / `measure`，由 step 区间推导 |
| `step_time_s` | float/null | 框架 | 缺失为 null |
| `tokens` / `samples` | int/null | 框架 | 本步全局 token/样本数 |
| `loss` | float/null | 框架 | 全局 loss |
| `loss_terms` | object | 框架 | 如 `router_aux_loss` |
| `grad_norm` / `lr` | float/null | 框架 | |
| `tokens_per_s` | float/null | 框架或评测侧重算 | 重算时必须记录来源 |
| `tflops_per_device` | float/null | 评测侧 | 统一 FLOPs 公式 |
| `mem_alloc_gb` / `mem_reserved_gb` | float/null | 框架 | |
| `timestamp_unix` | float | 采集侧 | 写入时间，用于检测卡顿 |

校验规则（collect 阶段强制）：`step` 单调递增且无空洞；`tokens > 0`；`loss` 有限；同一 campaign 内相同 `(model, strategy, global_batch_size, seq_len)` 的 `tokens` 序列必须一致，否则该组对比标记为 `not_comparable`。

### 8.3 原始记录清单

每个 run 目录必须包含以下内容，缺一项即 `invalid`：

- 原始配方（字节级）与 CLI 覆盖列表；
- overlay 配置与 `spec.json`；
- 解析后配置 `resolved_config.json`；
- 环境快照 `env.json`（CANN/driver、torch/torch-npu、HCCL 环境变量、容器镜像 digest、主机名、设备列表、时钟/功耗模式）；
- `pip_freeze.txt` 与 `git_commits.json`（评测仓、被测框架、vendor 框架）；
- 完整 rank 日志（至少 rank0，失败 run 保留全部 rank）；
- `metrics/steps.jsonl` 与 `metrics/summary.json`；
- `meta.json`（状态、退出码、起止时间、重试次数、失败原因）。

## 9. 结果存储与索引

### 9.1 run 目录布局

```text
runs/<run_id>/
├── meta.json
├── spec/
│   ├── spec.json
│   ├── recipe.yaml
│   ├── overlay.yaml
│   ├── cli_overrides.txt
│   └── resolved_config.json
├── env/
│   ├── env.json
│   ├── pip_freeze.txt
│   ├── git_commits.json
│   └── hardware.json
├── logs/
│   ├── launch.log
│   ├── rank0.log
│   └── rank<N>.log
├── metrics/
│   ├── steps.jsonl
│   └── summary.json
└── artifacts/
    ├── profile/
    └── memory_snapshot/
```

### 9.2 索引

索引只存“可查询的摘要”，不复制原始记录。推荐 SQLite（单机）/ Parquet（批量分析）双写：

```sql
CREATE TABLE runs (
  run_id           TEXT PRIMARY KEY,
  campaign         TEXT NOT NULL,
  scheme           TEXT NOT NULL,
  model            TEXT NOT NULL,
  framework        TEXT NOT NULL,
  framework_commit TEXT,
  strategy         TEXT NOT NULL,
  hardware         TEXT NOT NULL,
  devices          INTEGER NOT NULL,
  seed             INTEGER,
  repeat           INTEGER,
  status           TEXT NOT NULL,   -- planned|running|ok|failed|invalid|unsupported|superseded
  spec_hash        TEXT NOT NULL,
  snapshot_quality TEXT,            -- resolved|log|missing
  started_at       TEXT,
  finished_at      TEXT,
  step_time_median_s REAL,
  tokens_per_s     REAL,
  mfu              REAL,
  loss_final       REAL,
  loss_dev_max     REAL,
  memory_peak_gb   REAL,
  fail_reason      TEXT
);
```

`status` 是报告的第一道过滤：`ok` 进入主表，`failed/invalid` 进入异常章节，`unsupported` 进入能力矩阵说明，`superseded` 保留可追溯但不参与对比。

### 9.3 生命周期

- `runs/` 保留完整原始记录，长期归档到对象存储；本地只保留最近一次 campaign。
- `results/` 可随时由 `runs/` 重建；报告中的每个数字都必须能回溯到 `run_id`。
- 清理策略按 campaign 粒度整目录删除，禁止逐文件删除造成索引与原始不一致。

## 10. 对比报告生成

生成链路固定为：`index.db → tables → figures → report.md/html`，禁止手工改报告数字。模板中的结果字段默认填充 `TBD（待实测）`，collect 成功后才替换。

报告结构：

1. **结论摘要**：每条结论必须带对比对象、`run_id`、置信区间与适用条件；
2. **测试环境与口径**：硬件、CANN/torch-npu、集合通信、测量窗口、warmup/重复次数；
3. **主结果表**：步时、tokens/s、TFLOP/s/device、MFU、显存峰值；
4. **Loss 一致性**：曲线叠加、偏差分布、容差判定；
5. **扩展性**：设备数-吞吐曲线与并行策略对比；
6. **组件替换与消融**：逐组件贡献与等价性检查结论；
7. **异常与失败 run**：失败原因分类与影响；
8. **限制与待实测**：未覆盖矩阵、`unknown` 单元、沙箱无法执行的项；
9. **附录**：run 清单、`spec_hash`、复现命令、数据与权重版本。

图表至少包含：吞吐柱状图（带误差棒）、步时分布箱线图、扩展性折线图、loss 曲线叠加图、loss 偏差直方图、显存峰值对比图。每张图必须标注 `run_id` 集合与统计窗口。

## 11. 可扩展接入

### 11.1 新增模型

只改配置，不改代码，前提是该框架已支持该模型结构：

1. 新增 `configs/models/<model>.yaml`：层数、隐藏维、头数、KV 头数、vocab、MoE 参数、seq len 候选；
2. 在每个目标框架下提供配方或转换规则（`configs/frameworks/*.yaml` 中的 `recipe_map`）；
3. 在 `capability_matrix.yaml` 登记每个组合的支持状态与证据；
4. 准备固定权重与数据集，记录哈希；
5. 跑一个 2-step smoke，确认 loss 有限、每步 token 数一致。

若某框架需要改代码才能支持新模型，则该项在矩阵中标记 `unsupported`，并在报告中说明原因，不在评测仓内为单一框架写模型适配。

### 11.2 新增框架

实现一个 Runner 与一个日志解析器：

```python
class Runner:
    """Framework adapter contract."""

    def probe(self) -> dict:
        """Return capability evidence for the matrix."""

    def render(self, spec) -> list[str]:
        """Return the launch command and environment."""

    def read_metrics(self, run_dir) -> list[dict]:
        """Return canonical per-step records."""

    def read_resolved_config(self, run_dir) -> dict | None:
        """Return the framework's resolved config, or None."""
```

注册方式采用显式字典（`runners/__init__.py`）或 entry point，禁止隐式扫描；新增框架的改动范围应控制在“1 个 Runner + 1 个 parser + 1 个 envs 目录 + 矩阵条目”。

### 11.3 组件替换

`components` 条目形如：

```yaml
components:
  - name: gated_delta_net
    target: "*.linear_attn"
    impl: hyper_parallel.components.modules.GatedDeltaNet
    params: {backend: triton, conv_backend: triton}
```

适配规则：

- hyper-parallel 侧映射到 `plan_overrides` / `ops` / `activation_checkpoint` / `hyper_offload` / `compile` 等既有入口；
- 竞品侧只能映射到该框架公开的插件点；没有插件点时标记 `unsupported`，不允许改竞品源码；
- 组件实验必须单独成 scheme（`competitor_plus_hp_component` 或 `hp_component_ablation`），不得混入框架基线；
- 每个组件实验都要做**等价性检查**：同模型、同数据、同 seed 下 loss 偏差在容差内，否则结论标注“非等价替换”，只能用于性能上限参考。

### 11.4 契约测试

- spec 校验与 `spec_hash` 稳定性测试；
- 矩阵展开与门控测试（含 `unknown` 拒绝进入正式计划）；
- 各框架日志解析器的 golden 样例测试；
- fake Runner 的端到端测试（plan → 假 run → collect → report），确保无卡环境也能验证全链路；
- 聚合统计测试（warmup 裁剪、CV 判定、bootstrap 区间）。

## 12. 验收标准

1. 在无加速器环境，`bench plan --dry-run`、`bench collect --demo`、`bench report --demo` 可完整跑通，报告只含 `TBD（待实测）`；
2. 每个 `ok` run 都具备第 8.3 节全部原始记录，`bench verify` 通过；
3. 任何报告数字都能由 `runs/` 重建，且能反查 `run_id` 与 `spec_hash`；
4. 新增一个模型只产生配置文件改动；新增一个框架只产生 1 个 Runner + 1 个 parser + 1 个 envs 目录；
5. 能力矩阵中不存在“未说明原因的缺失单元”；
6. 首次实测 campaign 完成后，主表、扩展性图、loss 一致性图、异常清单四类产出齐全（数据待实测后填充）。

## 13. 附录：与 hyper-parallel 的协作边界

- 评测仓只读依赖 hyper-parallel，锁定 commit；如需在框架内增加机器可读指标落盘，走上游 RFC，不在评测仓内改上游代码。
- 记录 `hyper_parallel.__file__` 实际路径，避免 editable 指向旧 worktree 导致“测的不是这份代码”。
- 设备栈 extras 必须七选一（`gpu` 或 `torch-npu-2.9` 至 `torch-npu-2.14`），禁止叠加；容器镜像 digest 写入 `env.json`。
- 数据集与模型权重遵循各自许可证；报告只引用版本与哈希，不重分发权重。
