# 知识闭环实验编排指南（`insrc experiment`）

## 概述

`python -m insrc experiment`（等价入口 `scripts/experiment.py`）用于大规模视觉问答数据集的自动分片与知识闭环对比实验，覆盖**数据准备（`prepare`）→ 训练与知识构建（`train`）→ 评估与独立判分（`evaluate` / `evaluate-scored` / `score`）→ 可复算报告（`report`）**全流程。

---

## 离线算术夹具快速体验（无需 API Key）

本目录随附了一组本地离线算术流程夹具（**仅用于验证 CLI 编排与存储恢复链路，不构成 TIR-Bench 样本或性能证据**）：

- [experiment.fixture.source.json](experiment.fixture.source.json)：2 条训练样本与 1 条评估样本。
- [experiment.fixture.training.json](experiment.fixture.training.json) / [experiment.fixture.evaluation.json](experiment.fixture.evaluation.json)：对应训练与评估集的选择清单。
- [experiment.fixture.example.toml](experiment.fixture.example.toml) / [experiment.retry.fixture.toml](experiment.retry.fixture.toml)：离线 `workflow` 夹具配置（后者开启了学习阶段有界重试 `[learning_retry]`）。
- [experiment.judge.toml](experiment.judge.toml)：离线逐字等价判分器配置。

在项目根目录执行以下命令即可完整跑通离线训练、评估、判分与报告重算：

```powershell
# 1. 准备分片数据（训练与评估使用各自输出目录）
.\.venv\Scripts\python.exe -m insrc experiment prepare --source configs/benchmarks/experiment.fixture.source.json --image-root configs/benchmarks --selection configs/benchmarks/experiment.fixture.training.json --output .tmp/experiment-example/train
.\.venv\Scripts\python.exe -m insrc experiment prepare --source configs/benchmarks/experiment.fixture.source.json --image-root configs/benchmarks --selection configs/benchmarks/experiment.fixture.evaluation.json --output .tmp/experiment-example/evaluation

# 2. 训练（提取并维护 Experience / Global Skill）与基础评估
.\.venv\Scripts\python.exe -m insrc experiment train --prepared .tmp/experiment-example/train/shards/0000 --prepared .tmp/experiment-example/evaluation/shards/0000 --config configs/benchmarks/experiment.fixture.example.toml --store .tmp/experiment-example/store --export .tmp/experiment-example/reports
.\.venv\Scripts\python.exe -m insrc experiment evaluate --prepared .tmp/experiment-example/train/shards/0000 --prepared .tmp/experiment-example/evaluation/shards/0000 --config configs/benchmarks/experiment.fixture.example.toml --store .tmp/experiment-example/store --export .tmp/experiment-example/reports --resume

# 3. 固定知识版本（Epoch）判分与离线报告重算
$experimentArgs = @('--prepared', '.tmp/experiment-example/train/shards/0000', '--prepared', '.tmp/experiment-example/evaluation/shards/0000', '--config', 'configs/benchmarks/experiment.fixture.example.toml', '--store', '.tmp/experiment-example/store', '--judge-config', 'configs/benchmarks/experiment.judge.toml', '--export', '.tmp/experiment-example/reports', '--resume')
.\.venv\Scripts\python.exe -m insrc experiment evaluate-scored @experimentArgs
.\.venv\Scripts\python.exe -m insrc experiment score @experimentArgs
.\.venv\Scripts\python.exe -m insrc experiment report @experimentArgs
```

如需体验学习阶段重试配置，可换用**新的 `--store` 目录**并将 `--config` 替换为 `configs/benchmarks/experiment.retry.fixture.toml` 后重跑上述 `train` → `evaluate-scored` → `report` 流程。

---

## 真实数据集与推荐配置

- **数据清单与自动分片**：使用 `insrc.experiment-selection/v1` 选择清单时，单清单上限为 **4,096** 样本（JSON 上限 1 MiB）；`prepare` 会自动将其切分为每片最多 **64** 样本、**256** rollout 的不可变分片，保持原图字节与摘要固定，且保证训练分片排在评估分片之前、所有分片内样本 ID 全局唯一。
- **推荐配置组合**：真实多模态知识闭环实验建议复制 [workflow.c6.example.toml](../workflow.c6.example.toml)（或 [workflow.knowledge-loop.example.toml](../workflow.knowledge-loop.example.toml)）、[tir-bench.actor-recovery.example.toml](tir-bench.actor-recovery.example.toml) 与独立测试 Judge 模板 [tir-bench.judge.example.toml](tir-bench.judge.example.toml) 到 `configs/local/` 后填写运行（勿使用已启用过的旧实验目录混合不同配置）。

---

## 运行、恢复与评分要点

### 1. 断点续跑、工具恢复与重采样

- **校验模式**：各子命令均支持 `--dry-run` 仅检查输入与配置（不写运行库、不发起模型调用）。
- **断点续跑与工具恢复**：续跑同一实验时需保持 `--prepared` 顺序、配置与政策参数完全一致，并传入 `--resume`；若工具调用因超时/中断处于状态未知，使用 `--recover` 按停止收据恢复语义推进。
- **失败批次显式重采样**：对于尚未进入知识学习的失败 rollout 批，可通过 `resample --resume --batch-index N --from-attempt N --reason "..."` 显式补充新 attempt，原 attempt 与历史报告完整保留、不被覆盖。
- **部分完成策略（`--partial-policy`）**：默认为 `stop`（要求整批全部完成）；可显式启用 `--partial-policy accept-terminal-partial/v1`，在整批终结后仅将本轮拥有最终答案提交的轨迹纳入学习（执行失败轨迹仍保留用于诊断，不按答案正误作弊筛选）。

### 2. 固定 Epoch 判分与防篡改报告

- `evaluate-scored`、`score` 与 `report` 严格冻结目标知识 Epoch 后才执行推理/评分，且均**禁止触发新的经验提取、维护或 Skill 发布**：
  - `evaluate-scored`：校验该 Epoch 知识绑定后完成测试集推理与语义判分；
  - `score`：仅对已有答案评分（未完成槽位保留为 `missing`）；
  - `report`：不调用模型，仅基于持久化收据离线重新计算统计指标与账本审计（支持通过新 `--scoring-name` 使用其他测试 Judge 重评，默认 campaign 名为 `primary`）。
- 报告同时输出基于已判分样本的 `scored_accuracy`，以及将未完成/缺失判分槽位记零贡献并纳入分母的 `full_request_zero_accuracy`（及前缀口径 `complete_scored_prefix` / `full_request_zero_prefix`），并完整汇总从 manifest 起点起的模型调用与 token 账本明细。

### 3. 学习阶段有限重试与未知调用授权

- 在配置中启用 `[learning_retry]` 后，知识积累/维护/阅读阶段的瞬态 HTTP 错误及有限结构格式异常可在各自原预算内自动重试；认证失败、语义门禁拒绝以及**可能已发送但结果未知**的请求不会自动盲目重发。
- 若因进程中断产生仍剩余预算的学习期未知调用，系统会在 workflow 状态中列出其 `kind`、`logical_operation_id` 与 `parent_attempt_id`。操作者在外部确认旧请求已彻底停止并认可潜在费用后，可通过如下请求文件调用 `insrc workflow --config ... --request ... --store ...` 进行授权放行，再以 `--resume` 继续实验：

```json
{
  "schema_version": "insrc.workflow-request/v1",
  "operation_id": "11111111-1111-4111-8111-111111111111",
  "action": "authorize-learning-retry",
  "kind": "generation",
  "logical_operation_id": "22222222-2222-4222-8222-222222222222",
  "parent_attempt_id": "33333333-3333-4333-8333-333333333333",
  "reason": "Confirmed previous request stopped; authorize retry within remaining budget."
}
```
