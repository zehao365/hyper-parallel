# 开源模型训练竞争力测评计划

> 文档状态：计划稿，配套《[测评仓库目录结构设计](benchmark-repo-layout.md)》。
> 对齐基线：hyper-parallel `de5552ae`（2026-12-07，main 分支）。
> 数据声明：当前执行环境无 torch、无 torch-npu、无 NPU/GPU，**无法执行真实多卡训练**。本文所有性能与 Loss 结果均为 `TBD（待实测）`，实测数据只能来自具备 CANN + torch-npu + HCCL 的昇腾环境，或具备 CUDA + NCCL 的 GPU 环境，并保留完整运行记录。

## 1. 目标与待回答问题

本计划要回答五个问题，每个问题都必须由可复现的 run 支撑：

| 编号 | 问题 | 判定依据 |
| --- | --- | --- |
| Q1 | 相同模型、相同逻辑并行策略、相同超参与数据下，HyperParallel 相对竞品框架的步时与吞吐差异是多少？ | 步时中位数、tokens/s、TFLOP/s/device、MFU，附置信区间 |
| Q2 | 差异来自哪些组件（FSDP 分片、通信融合、激活重算、offload、图编译、算子替换）？ | 组件消融与替换实验 |
| Q3 | 随设备数增加，吞吐是否近线性扩展？瓶颈出现在哪个并行维度？ | 8 → 16 → 32 卡的扩展性曲线 |
| Q4 | 各方案训练出的 Loss 是否一致？偏差是否在噪声底内？ | 同 step 的 loss 曲线偏差、最终 loss 偏差 |
| Q5 | 竞品 + HyperParallel 组件替换是否带来可测增益，且不破坏数值等价性？ | 替换 scheme 对比 + 等价性检查 |

明确不做：

- 不对未实测的配置给出性能结论；
- 不做跨硬件代际、跨集群规模的外推；
- 不把不同超参、不同 batch、不同数据顺序的结果放在同一主表比较；
- 不为了结论好看而剔除失败 run 或只报最优重复。

## 2. 方案定义

| scheme | 定义 | 典型配置 | 在报告中的角色 |
| --- | --- | --- | --- |
| `framework_baseline` | 竞品框架原生能力 + 原生并行实现 | Megatron-LM / DeepSpeed / torchtitan 原生 FSDP、TP、PP | 对照基线 |
| `hyperparallel_full` | HyperParallel 全栈，使用仓库配方与入口 | `scripts/train_lm.py` + `hyper_parallel/models/*/recipes/*.yaml` | 主对比对象，默认基准 |
| `competitor_plus_hp_component` | 竞品框架 + 指定 HyperParallel 组件 | 仅限竞品提供公开插件点、且能力矩阵确认 `supported` 的组合 | 组件价值验证 |
| `hp_component_ablation` | HyperParallel 全栈逐项关闭/替换组件 | 关闭通信融合、关闭激活重算、改 FSDP→HSDP、关图编译等 | 差异归因，不单独对外下结论 |

约束：

- 每个 scheme 必须声明 `components` 列表；空列表表示无替换。
- `competitor_plus_hp_component` 若竞品无公开插件点，直接标记 `unsupported`，不允许修改竞品源码或注入私有 hook 后仍称“竞品原生”。
- 组件替换必须先通过等价性检查（见 8.3），否则只能作为“非等价性能上限参考”，不得与基线同表比较。

## 3. 统一可复现的基线口径

### 3.1 固定项

| 类别 | 固定内容 | hyper-parallel 对应配置 |
| --- | --- | --- |
| 模型 | 同一份 HF 权重、同一 revision、同一结构参数 | `model.pretrained_model_name_or_path`、`local_files_only: true` |
| 精度 | 参数 bf16，梯度规约 fp32，输出 bf16 | `model.torch_dtype`、`fsdp_config.mix_precision` |
| 数据 | 同一份打包数据、同一 tokenizer、同一 seq len、同一 packing 策略、固定数据顺序 | `dataset`、`dataloader`、`data_config.max_seq_len` |
| Batch | 相同 global batch size、相同 micro batch size | `training.global_batch_size`、`training.micro_batch_size` |
| 优化器 | 相同优化器、学习率、weight decay、betas、eps、clip、warmup、调度曲线 | `optimizer`、`lr_scheduler`、`training.max_grad_norm` |
| 并行 | 相同逻辑并行度（dp/tp/pp/cp/ep）与相同设备数 | `accelerator.*`、`fsdp_config.dp_shard_size/edp_shard_size` |
| Loss | 相同 loss 聚合方式与 label 处理 | `training.loss_aggregation`、`dataset.labels_are_shifted` |
| 随机性 | 性能 run 固定 seed、关闭 dropout；loss run 另行约定 | `training.seed` |
| 运行时 | 相同集合通信后端、相同关键环境变量 | `training.backend`、`HCCL_*` / `NCCL_*` |

### 3.2 测量窗口与步边界

**步边界（canonical）**：从本 step 的全部 micro-batch 取齐之后开始计时，到优化器更新结束为止；不包含数据预取、日志输出、checkpoint 保存、eval、profiler 开销。

hyper-parallel 的实现满足该边界：训练循环先 `next(data_iterator)` 取 micro-batch，再触发 `on_step_begin`，`EnvironMeterCallback` 在 `on_step_end` 用 `perf_counter` 计算步时并跨 PP stage 取最大值。竞品框架若把数据加载计入 step time，必须在解析器中单独记录“框架原生步时”，并尽量补充一个统一边界的端到端时间；无法对齐时，在报告中标注 `step_boundary_mismatch`，该组对比降级为参考值。

窗口设置：

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| `warmup_steps` | 20（可配置，必须 ≥ 覆盖首次图编译/缓存构建的步数） | 不计入统计；若首步编译耗时明显，按实际观测调大并记录 |
| `measure_steps` | 100 | 连续测量，不允许跳过中间步 |
| `train_iters` | `warmup_steps + measure_steps` | 通过 `training.train_iters` 设置 |
| 测量窗口内关闭 | eval、checkpoint 保存、profiler、wandb、内存快照、GC 周期回收 | `eval_iters: 0`、`checkpoint.save_ckpt: false`、`profiler.enable: false`、`training.gc_steps: 0` |
| 日志 | `logging_steps: 1` | 仅 rank0 输出，开销在步时窗口之外 |

### 3.3 重复次数与统计量

| 项目 | 规则 |
| --- | --- |
| 重复 | 每个 run 单元独立进程重复 3 次（`repeat=1..3`），不复用进程状态 |
| seed | 性能 run 固定 `seed=42`；loss 一致性另跑 `seed ∈ {42,43,44}`，评估数据顺序与框架内随机性（如 MoE 路由）对 loss 的影响 |
| 统计量 | 步时与吞吐报告 mean、median、p90、std、CV；主表用 median，附 95% bootstrap 置信区间 |
| 稳定性门槛 | 单 run 内 CV > 5% 或跨重复 CV > 5% 时标记 `unstable`，需排查后重跑；阈值可由 campaign 覆盖并记录 |
| 异常值 | 不手工剔除；用 p90/p99 展示长尾，异常步通过时间戳与日志定位 |
| 失败处理 | 基础设施失败允许重试并保留首次记录；OOM/NaN/断言失败不自动重试，计入异常章节 |

### 3.4 环境信息快照

每个 run 必须落盘以下内容（缺失即 `invalid`）：

| 类别 | 字段 |
| --- | --- |
| 硬件 | 设备型号、单卡显存、卡数、节点数、互联拓扑、NUMA、主机 CPU/内存 |
| 软件 | OS、glibc、Python、CANN/driver/firmware、torch、torchvision、torch-npu、transformers、hyper-parallel commit、竞品 commit |
| 运行 | 容器镜像 digest、`ASCEND_RT_VISIBLE_DEVICES`/`CUDA_VISIBLE_DEVICES`、`HCCL_*`/`NCCL_*` 全量、`PYTORCH_NPU_ALLOC_CONF`、启动命令 |
| 设备状态 | 运行前后时钟/功耗模式、`npu-smi info` 或 `nvidia-smi` 摘要、温度 |
| 数据与权重 | 权重路径与哈希、数据集路径与哈希、tokenizer 哈希、seq len、packing 策略 |
| 配置 | 原始配方字节、CLI 覆盖列表、解析后配置 JSON、`spec_hash` |

### 3.5 配置快照方式（对齐 hyper-parallel）

- **不依赖** `save_configs()`：该函数当前为空实现，不会写任何文件；
- rank0 日志会打印解析后的 `TrainerConfig`，可作为兜底，但存在截断与日志级别风险；
- 主通道使用评测侧只读回调，在 trainer 初始化后取 `config.to_dict()` 写入 `resolved_config.json`；
- 交叉校验可选用 `model_integration.mode: build` + `HYPER_PARALLEL_MODEL_INTEGRATION_OUTPUT_DIR`，读取框架原生写出的 `trainer_config.resolved.json` 与 `environment.json`，但该模式会执行额外模型集成校验，测量 run 中不作为默认开启项。

### 3.6 数据与权重冻结

- 权重：固定本地路径，记录 `config.json`、`*.safetensors` 索引与整体哈希，运行时 `local_files_only: true`，禁止在线下载；
- 数据：固定打包后的 Arrow 数据集，记录分片哈希、样本数、token 总数、seq len 分布；
- tokenizer：记录词表文件哈希；
- packing/重排：`dataloader.load_balance.repack_sequences` 等开关在 campaign 内固定，不允许不同 scheme 使用不同 packing；
- 每个 run 记录 `data/step_tokens` 序列，作为“同数据”的硬校验。

## 4. 公平对比约束

1. **同模型**：同一份权重、同一结构参数、同一精度；禁止一侧用 bf16、另一侧用 fp16 或 fp8 而不声明。
2. **同并行策略**：要求逻辑并行度一致（DP/TP/PP/CP/EP 度数相同、设备总数相同、拓扑相同）。框架内部实现不同是允许的，但不得用“竞品 DP8 对比 HyperParallel DP4+CP2”这类不同拓扑。
3. **同超参与数据**：global batch、micro batch、seq len、学习率、warmup、clip、数据顺序全部一致；每步 token 数必须一致，否则该组标记 `not_comparable`。
4. **默认配置 vs 调优配置**：两者都是合法方案，但必须作为不同 scheme 分开报告，并标注调优来源与调优预算；禁止用 HyperParallel 调优配置对比竞品默认配置后直接下结论。
5. **功能开关对齐**：激活重算、offload、图编译、通信融合、HSDP 复制度必须逐项对齐；若某一侧不支持，该单元按 `unsupported` 处理，或降级为组件实验并显式标注。
6. **确定性口径**：性能 run 统一关闭 `enable_full_determinism`（固定 seed 即可），避免 `HCCL_DETERMINISTIC` 带来的额外开销只作用于部分方案；loss 一致性 run 在有条件的框架上开启确定性，并记录该差异。
7. **设备一致性**：同一 campaign 使用同一批节点；测量期间不与其他任务共享设备；避免跨节点异构混跑。
8. **顺序与热漂移**：同一模型/策略下的各 scheme 交错执行，记录执行顺序；若观察到频率或温度系统性漂移，按节点分组重跑。
9. **N/A 规则**：不支持的能力不估算、不替代，写入能力矩阵与报告附录；主表只统计真实执行成功的单元。
10. **全量报告**：失败 run、被替换 run、异常值都要出现在报告中，禁止只报最优结果。

## 5. 指标定义与采集方式

| 指标 | 定义 / 公式 | 单位 | 采集方式 | 备注 |
| --- | --- | --- | --- | --- |
| 步时 `step_time` | 单个 optimizer step 的墙钟时间（边界见 3.2） | s | 框架指标或评测侧计时 | PP 场景取各 stage 最大值；报告 median/p90 |
| 吞吐 `tokens/s` | 全局 token 数（以 `data/step_tokens` 为准） / step_time | token/s | 框架指标，缺失时用 step tokens / step_time 重算 | 重算需标注来源 |
| 样本吞吐 `samples/s` | 全局样本数 / step_time | sample/s | 同上 | 作为辅助指标 |
| 单卡算力 `TFLOP/s/device` | 模型 FLOPs / step_time / 设备数 | TFLOP/s | 评测仓统一 FLOPs 公式 | hyper-parallel 仅在 `qwen3_moe` 且 `log_tflops: true` 时自报，故统一由评测侧计算 |
| MFU | `TFLOP/s/device ÷ 设备峰值 TFLOP/s` | % | 评测侧计算 | 峰值必须来自 `hardware.yaml` 并注明来源（厂商规格/实测标定） |
| Loss | 全局 token 加权 loss | — | 框架指标 | 已跨 DP+CP 归约 |
| Loss 偏差 | 同步数候选 loss 与参照 loss 之差 | — | 评测侧对齐计算 | 见 5.1 |
| 梯度范数 | 裁剪前 grad norm | — | 框架指标 | 用于判断训练是否异常 |
| 学习率 | 当前 lr | — | 框架指标 | 校验调度一致性 |
| 显存峰值 | max allocated / reserved | GiB | 框架指标 | 记录每卡最大值 |
| 稳定性 | 步时 CV、p99/p50 | — | 评测侧聚合 | 判定 run 是否可用 |

### 5.1 Loss 偏差定义

对测量窗口内可对齐的 step `i`：

```text
Δ_i = loss_candidate(i) - loss_reference(i)
max_abs_dev = max_i |Δ_i|
mean_abs_dev = mean_i |Δ_i|
final_dev = loss_candidate(N) - loss_reference(N)
final_rel_dev = final_dev / loss_reference(N)
```

对齐前提：

- 同一 step 对应同一批数据、同一 token 数；若 token 数不一致，先按 token 数对齐，无法对齐则判定为不可比；
- 参照优先取 `hyperparallel_full` 同策略 run；同时报告同框架 3 次重复之间的偏差，作为**噪声底**；
- 容差 = `max(3 × 噪声底, 预设阈值)`，预设阈值在 P0 阶段根据噪声底标定后冻结，写入 campaign 配置；在标定完成前，所有 loss 判定为 `TBD（待实测）`；
- 若候选与参照的初始化、数据顺序、loss 聚合方式任一不同，必须显式标注，不得直接用容差判定“一致性通过”。

### 5.2 MFU 口径

```text
MFU = model_FLOPs_per_step / (step_time × device_count × device_peak_FLOPs)
```

- `model_FLOPs` 只计前向与反向的模型计算，不含通信、优化器、归一化、RoPE、dropout；
- 激活重算会带来额外计算但不增加模型 FLOPs，因此重算方案需同时报告“重算放大系数”和“含重算的有效算力”，避免把重算开销误读为 MFU 下降；
- 注意力项按真实序列长度平方累计，packed 数据按各段长度分别计算；
- 设备峰值必须与运行频率档位对应；若运行中降频，记录并按实际频率折算或在报告中声明未折算。

## 6. 首批实验范围与分阶段计划

### 6.1 候选模型与框架

| 维度 | 首批候选 | 说明 |
| --- | --- | --- |
| 模型 | Qwen3 系列 dense（约 8B 级）、Qwen3-MoE 系列（约 30B-A3B 级） | 仓库已有 `qwen3_8`、`qwen3_moe`、`qwen3_6_moe` 配方与适配；具体权重路径与结构参数以实测环境为准 |
| 框架 | HyperParallel、Megatron-LM（昇腾侧对应实现待确认）、DeepSpeed、torchtitan/FSDP2 | 竞品在目标平台的可用版本必须先经 P0 门控确认，未确认前标记 `unknown` |
| 并行策略 | FSDP2 DP8；FSDP2 + CP2；TP2 + FSDP2 DP4；HSDP（dp_shard4 + edp2） | 以 8 卡单机为起点，PP/EP 放到 P2 |
| 硬件 | 昇腾 A2/A3 级 8 卡节点（以 `hardware.yaml` 登记为准）；GPU 8 卡节点 | 需 CANN + torch-npu + HCCL 或 CUDA + NCCL |

### 6.2 阶段划分

| 阶段 | 目标 | 范围 | 入口 | 退出条件 | 依赖 |
| --- | --- | --- | --- | --- | --- |
| P0 通路验证 | 打通“启动 → 采集 → 解析 → 聚合 → 报告”全链路 | 1 个模型 × 1 个策略 × HyperParallel + 1 个竞品，各 2~5 step | `bench doctor` → `bench plan` → `bench run` → `bench collect` → `bench report` | 至少 1 个 `ok` run 具备全部原始记录；日志解析器通过 golden 测试；报告可渲染（含 `TBD`） | 真实加速器环境、权重与数据就绪 |
| P1 单机主对比 | 产出首批主结果表 | 2 模型 × 4 框架 × 2 策略 × 3 重复 | `bench run --campaign 2026q1_first_batch` | 主表单元全部 `ok` 或 `unsupported`（附证据），无 `unknown` 遗留 | P0 完成；竞品环境镜像就绪 |
| P2 扩展性与并行维度 | 评估 8→16→32 卡扩展性与 TP/PP/EP | 1~2 模型 × 选定框架 × 多机拓扑 | 扩展 campaign | 扩展性曲线可生成；瓶颈维度有定位说明 | P1 完成；多机 HCCL 稳定 |
| P3 组件替换与消融 | 归因性能差异，验证组件价值 | 激活重算、offload、通信融合、图编译、HSDP、算子替换 | 组件 campaign | 每个组件有独立 run 与等价性结论 | P1/P2 完成；竞品插件点确认 |
| P4 GPU 平台复核与定稿 | 跨平台验证结论稳健性 | 同 P1 子集 | GPU campaign | 两平台结论差异有解释 | GPU 环境 |
| P5 报告发布 | 对外报告与复现包 | 全部 `ok` run | `bench export` | 报告含结论、限制、复现命令与 run 清单 | P1~P4 |

### 6.3 首批矩阵（计划，非结果）

| 模型 | 框架 | FSDP2 DP8 | FSDP2 + CP2 | 重复 | 计划 run 数 |
| --- | --- | --- | --- | --- | --- |
| Qwen3 dense ~8B | HyperParallel | 计划 | 计划 | 3 | 6 |
| Qwen3 dense ~8B | 竞品 A | 计划 | 计划 | 3 | 6 |
| Qwen3 dense ~8B | 竞品 B | 计划 | 待门控 | 3 | 3~6 |
| Qwen3 dense ~8B | 竞品 C | 计划 | 待门控 | 3 | 3~6 |
| Qwen3-MoE ~30B-A3B | HyperParallel | 计划 | 计划 | 3 | 6 |
| Qwen3-MoE ~30B-A3B | 竞品 A | 计划 | 待门控 | 3 | 3~6 |
| Qwen3-MoE ~30B-A3B | 竞品 B | 待门控 | 待门控 | 3 | 0~6 |
| Qwen3-MoE ~30B-A3B | 竞品 C | 待门控 | 待门控 | 3 | 0~6 |

说明：所有单元格当前均为“计划”或“待门控”，没有任何实测结果；实际 run 数由 `bench plan` 按能力矩阵展开，失败重跑与诊断 profile 另计。

## 7. 执行流程（SOP）

1. **环境准备**：按目标平台选择 hyper-parallel extras（`gpu` 或 `torch-npu-2.9` 至 `torch-npu-2.14`，七选一，不可叠加）；激活 CANN；每个竞品使用独立镜像；记录镜像 digest。
2. **静态校验（可在无卡环境执行）**：`bench plan --dry-run` 校验 spec、能力矩阵与命令生成；无 torch 环境不执行配置解析。
3. **门控验证**：`bench doctor` 完成设备、集合通信、数据与权重自检；对 `unknown` 单元各跑一个 2-step 验证 run，人工确认后更新能力矩阵。
4. **正式执行**：按 campaign 运行，单 slot 单 run，交错顺序，保留全部日志与快照。
5. **聚合**：`bench collect` 裁剪 warmup、计算统计量、校验 token 序列与 loss 有限性、写入索引；不稳定的 run 标记 `unstable`。
6. **偏差计算**：由 `bench collect` 统一计算 loss 偏差与噪声底，禁止在不同脚本里各算一套。
7. **报告**：`bench report` 生成 Markdown/HTML 与图表；结论段落只允许引用索引中的 `run_id`。
8. **归档**：导出 manifest（run 清单、`spec_hash`、依赖版本、复现命令），原始记录转对象存储。

示例命令（hyper-parallel 侧，参数以实际 campaign 为准）：

```bash
# 与仓库入口等价的启动形态
torchrun --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
  --module scripts.train_lm "${RECIPE}" \
  --training.train_iters=120 \
  --training.global_batch_size=32 \
  --training.micro_batch_size=1 \
  --training.logging_steps=1 \
  --training.log_tflops=false \
  --checkpoint.save_ckpt=false \
  --profiler.enable=false
```

> `log_tflops` 仅在 `qwen3_moe` 模型族下能产出 `performance/tflops_per_device`；其他模型必须由评测侧统一计算 FLOPs，不能因为框架未自报就留空。

## 8. 结果判定与报告结构

### 8.1 判定规则

| 维度 | 判定 | 规则 |
| --- | --- | --- |
| 性能 | 优于 / 持平 / 劣于 | 以步时或吞吐的比值判定；比值 95% 置信区间不含 1.0 且相对差异超过噪声底，才可称“优于/劣于”，否则“持平” |
| Loss | 一致 / 有偏 / 不可比 | 偏差 ≤ 容差为“一致”；> 容差为“有偏”；token 序列或初始化不一致为“不可比” |
| 稳定性 | 稳定 / 不稳定 | 单 run 与跨重复 CV ≤ 5% 且无长尾异常为“稳定” |
| 完整性 | 有效 / 无效 | 原始记录齐全、快照质量非 `missing`、无入口补丁未记录，才为“有效” |
| 覆盖 | 已覆盖 / 不支持 / 待验证 | 对应能力矩阵 `supported / unsupported / unknown` |

硬性要求：

- 没有置信区间的“更快”结论不允许写入摘要；
- 不同 batch、不同 seq len、不同并行拓扑的结果不得同表比较；
- 失败 run 不得从分母中消失，必须出现在异常章节；
- 未实测项统一写 `TBD（待实测）`，并注明所需环境。

### 8.2 报告结构

```text
1. 摘要
   1.1 结论清单（每条含 run_id、对比对象、置信区间、适用条件）
   1.2 关键限制
2. 测试环境与口径
   2.1 硬件与拓扑
   2.2 软件栈与镜像
   2.3 测量窗口、warmup、重复次数、统计量
   2.4 配置快照与数据/权重版本
3. 主结果
   3.1 步时与吞吐表
   3.2 MFU 与单卡算力表
   3.3 显存峰值表
4. Loss 一致性
   4.1 曲线叠加
   4.2 偏差分布与噪声底
   4.3 判定结果
5. 扩展性
   5.1 设备数-吞吐曲线
   5.2 并行策略对比
6. 组件替换与消融
   6.1 组件贡献
   6.2 等价性检查
7. 异常与失败
8. 限制与待实测
9. 附录
   9.1 run 清单与 spec_hash
   9.2 复现命令
   9.3 能力矩阵快照
```

主表字段固定为：`model | framework | scheme | strategy | devices | step_time_median_s | tokens_per_s | tflops_per_device | mfu | loss_final | loss_dev_max | status`。在实测前，所有数值单元格为 `TBD（待实测）`。

### 8.3 组件替换等价性检查

组件替换（`competitor_plus_hp_component`、`hp_component_ablation`）必须先通过等价性检查，才允许把性能差异归因给该组件：

| 检查项 | 通过条件 |
| --- | --- |
| 数据与步对齐 | 每步 token 数与参照完全一致，step 序列可一一对应 |
| Loss 偏差 | `max_abs_dev` 与 `final_rel_dev` 在容差内（容差定义见 5.1） |
| 梯度健康 | 无 NaN/Inf，grad norm 量级与参照一致，无系统性放大或消失 |
| 运行完整 | 无 OOM、无重试、无未记录的入口补丁 |

判定结果：

- **等价**：可以进入主表并参与“组件增益”结论；
- **非等价**：只能作为性能上限参考，报告中单列，并说明偏差方向与可能原因；
- **不可判定**：数据未对齐或容差尚未标定，统一标记 `TBD（待实测）`。

检查记录写入 `components.yaml` 与报告第 6.2 节，并附 `run_id`。

## 9. 风险与硬件依赖

| 风险 | 触发条件 | 影响 | 缓解 | 当前状态 |
| --- | --- | --- | --- | --- |
| 无真实加速器 | 当前沙箱无 torch/torch-npu/GPU/NPU | 无法执行任何训练与测量 | 仅交付脚本、配置与计划；实测迁移到目标集群 | 已确认，全部结果待实测 |
| 竞品平台支持缺口 | 竞品在昇腾缺少官方支持或版本不匹配 | 部分矩阵单元无法对比 | 能力矩阵标记 `unsupported`；优先选择有官方 NPU 支持的竞品与版本 | 待 P0 验证 |
| torch 版本互斥 | hyper-parallel extras 固定 torch 版本，竞品要求不同 | 同一环境无法并存 | 每框架独立镜像/venv；记录 digest | 设计已隔离 |
| 集合通信差异 | HCCL/NCCL 版本、超时、确定性开关不同 | 步时与稳定性不可比 | 固定 `HCCL_*`；性能 run 统一关闭确定性；记录全部环境变量 | 待实测 |
| 频率/功耗漂移 | 长时间运行降频、机房温度变化 | 吞吐虚高或虚低 | 交错执行、记录时钟与温度、必要时按频率折算 | 待实测 |
| 数据加载瓶颈 | 存储带宽不足、packing 不一致 | 步时被 IO 主导，掩盖计算差异 | 固定本地数据、预热缓存、校验每步 token 数 | 待实测 |
| 模型支持差异 | 某框架不支持目标模型结构或 MoE 路由 | 单元缺失 | 允许标记 `unsupported`；不为单框架写私有适配 | 待 P0/P1 验证 |
| 日志格式漂移 | 框架升级改变输出格式 | 解析失败或指标缺失 | golden 日志回归测试；解析失败即 `invalid`，不猜值 | 设计已覆盖 |
| 自报 FLOPs 覆盖不足 | `log_tflops` 仅支持 `qwen3_moe` | MFU 缺项 | 评测侧统一 FLOPs 计算并交叉校验 | 已确认 |
| 数值不一致 | 初始化、数据顺序、loss 聚合不同 | Loss 偏差结论无效 | 固定权重与数据顺序；先测噪声底再定容差 | 待实测 |
| 长跑稳定性 | 多机 HCCL 建链超时、掉卡 | run 失败 | 超时重试、失败保留日志、区分基础设施与训练失败 | 待实测 |
| 报告口径漂移 | 不同人手工改表 | 结论不可追溯 | 报告只由索引生成；数字必须带 run_id | 设计已约束 |

硬件与依赖清单：

- **昇腾**：CANN（含 driver/firmware）、`torch-npu`（与 extras 对应）、HCCL；8 卡起的单机节点，P2 需要多机与高速互联；`npu-smi` 可用。
- **GPU**：CUDA、NCCL、`torch==2.9.1`（`gpu` extra）；8 卡单机。
- **存储**：本地或高带宽共享存储存放打包数据与权重；`runs/` 产物需要可写空间与归档位置。
- **网络**：多机实验需要可用的 RDZV 端点与集合通信网络；跨节点端口需放通。
- **权限**：设备访问权限、容器运行权限、对象存储写入权限。

## 10. 交付物与待实测清单

| 交付物 | 状态 | 说明 |
| --- | --- | --- |
| 测评仓库目录设计 | 已完成 | 见[目录结构设计](benchmark-repo-layout.md) |
| 测评计划（本文） | 已完成 | 口径、矩阵、SOP、判定与风险 |
| 实验矩阵配置 | 待落地 | campaign / models / frameworks / strategies / capability_matrix |
| 编排与采集脚本 | 待落地 | CLI、Runner、parser、collector、report |
| 环境镜像说明 | 待落地 | 每框架一份锁定依赖与 digest |
| 首批实测数据 | 待实测 | 需 CANN + torch-npu + HCCL 昇腾环境或 CUDA + NCCL GPU 环境 |
| 首批对比报告 | 待实测 | 依赖上两项 |

待实测项（全部标记 `TBD（待实测）`）：

1. 各框架在目标平台的可用版本与能力矩阵确认；
2. 单机 8 卡主表的步时、tokens/s、TFLOP/s/device、MFU、显存峰值；
3. 同配置下的 Loss 噪声底与容差标定；
4. 跨框架 Loss 偏差与一致性判定；
5. 8→16→32 卡扩展性曲线；
6. 组件替换与消融的增益与等价性结论；
7. GPU 平台复核结果。

在上述数据产生前，任何对外表述都只能描述方法与计划，不得给出性能数字或“更快/更省”的结论。
