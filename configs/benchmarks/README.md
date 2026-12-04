# 固定 Benchmark 评测入口（Tool-only）

## 概述

`scripts/benchmark.py` 提供单轮视觉问答任务的固定工具评测入口。该入口采用 **Tool-only** 模式：只调用配置好的真实模型、隔离 Python 工具服务与独立语义 Judge，**不读取、也不修改知识库**，也不会将参考答案放入 Actor 的模型输入。

如需运行包含知识积累、维护与经验检索注入的完整对比实验，请使用 [experiment.README.md](experiment.README.md) 中的 `insrc experiment` 编排入口。

---

## 最小 TIR-Bench Smoke 数据准备

仓库内的 [tir-bench-smoke.selection.json](tir-bench-smoke.selection.json) 固定了一组最小可核查 smoke 清单（取自作者发布的 [DjangoJungle/TIR-Bench](https://huggingface.co/datasets/DjangoJungle/TIR-Bench) `val_shuffled.json` 中 `maze` 与 `contrast` 子集首条：`maze_1112` 与 `contrast_603`，仅作链路与隔离工具烟雾验证，不作为论文复现或 held-out 成绩）。

- **数据许可边界**：原始 [Agents-X/TIR-Bench](https://huggingface.co/datasets/Agents-X/TIR-Bench)（核查 revision `ae9976e81e86c4797fd0d28f9119393b37d9d006`）标注 Apache-2.0；项目自身仅入库选择清单与 SHA-256 哈希摘要，原始数据与输出均保存在 `.gitignore` 忽略目录中。

从项目根目录执行以下 PowerShell 命令即可仅拉取这两条样本与对应原图并冻结生成输入（无需模型 API Key）：

```powershell
$revision = '48c9845db694537a52945f07ff5793dad1c9e929'
$raw = "data/raw/tir-bench/$revision"
$url = "https://huggingface.co/datasets/DjangoJungle/TIR-Bench/resolve/$revision"
New-Item -ItemType Directory -Force "$raw/TIR-Bench/data/maze", "$raw/TIR-Bench/data/contrast"
Invoke-WebRequest "$url/val_shuffled.json" -OutFile "$raw/val_shuffled.json"
Invoke-WebRequest "$url/data/maze/61.png" -OutFile "$raw/TIR-Bench/data/maze/61.png"
Invoke-WebRequest "$url/data/contrast/39_low.png" -OutFile "$raw/TIR-Bench/data/contrast/39_low.png"
.\.venv\Scripts\python.exe scripts/benchmark.py prepare --source "$raw/val_shuffled.json" --image-root $raw --selection configs/benchmarks/tir-bench-smoke.selection.json --output data/benchmarks/tir-bench-smoke-v1
```

`prepare` 支持 `--dry-run` 仅作输入与哈希校验；正式生成会写入不可变的 `selection.json`、原图字节、`job.json` 与 `benchmark.json`，同内容可幂等重放，不同内容覆盖同一输出目录会被拒绝。

---

## Actor / Judge 模板选择与运行

本目录提供了不同交互与容错策略的 Actor 模板，以及对应的独立 Judge 模板：

| 模板文件 | Profile / 角色 | 适用说明 |
| --- | --- | --- |
| [tir-bench.actor-recovery.example.toml](tir-bench.actor-recovery.example.toml) | `xskill-tir/v3` | **推荐**：包含正面 `code_interpreter` 提示示范、有界 HTTP 瞬态重试，以及针对已确认空响应（最多 1 次）与格式/工具名异常提案（最多 4 次）的有界纠错。 |
| [tir-bench.resilient.example.toml](tir-bench.resilient.example.toml) | `xskill-tir/v2` | 正面 `code_interpreter` 示范 + 有界 HTTP 瞬态重试 + 最多 2 次提案纠错。 |
| [tir-bench.aligned.example.toml](tir-bench.aligned.example.toml) | `xskill-tir/v1` | 早期 TIR-Bench 对齐基线配置（单步最多 1 次工具调用、`parallel_tool_calls = false`）。 |
| [tir-bench.actor.example.toml](tir-bench.actor.example.toml) | 默认基础模板 | 基础 TIR-Bench Actor 示例配置。 |
| [tir-bench.judge.example.toml](tir-bench.judge.example.toml) | Judge | 独立二值语义 Judge 配置示例。 |

### 运行步骤

1. 将选定的 Actor 与 Judge 模板复制到被忽略的 `configs/local/benchmarks/` 目录并填写实际的 `base_url`、`model` 与 `deployment_id`，API 密钥通过环境变量（如 `INSRC_MODEL_API_KEY`、`INSRC_TOOLS_API_KEY`、`INSRC_JUDGE_API_KEY`）传入。
2. 按照 [deploy/python-tools/README.md](../../deploy/python-tools/README.md) 部署并验收隔离的 Docker Python 工具服务后，再在本地配置中将 `sandbox_attested` 设为 `true`（搭配工具超时建议选用带 `confirmed-reset/v1` 的工具服务部署，并为工具 client timeout 预留至少比服务端执行时间多 30 秒的清理余量）。
3. 先用 `--dry-run` 校验输入、模型与 Judge 配置（不连接外部服务、不创建 store），就绪后移除 `--dry-run` 正式执行：

```powershell
# 预检
.\.venv\Scripts\python.exe scripts/benchmark.py run --prepared data/benchmarks/tir-bench-smoke-v1 --config configs/local/benchmarks/actor.toml --judge-config configs/local/benchmarks/judge.toml --store runs/tir-bench-smoke-v1 --workers 1 --export outputs/tir-bench-smoke-v1 --dry-run

# 正式运行（确认工具服务与凭据就绪后去掉 --dry-run）
.\.venv\Scripts\python.exe scripts/benchmark.py run --prepared data/benchmarks/tir-bench-smoke-v1 --config configs/local/benchmarks/actor.toml --judge-config configs/local/benchmarks/judge.toml --store runs/tir-bench-smoke-v1 --workers 1 --export outputs/tir-bench-smoke-v1
```

同参数重复运行会自动复用已完成记录；任务中断后按 `--resume` / `--recover` 恢复语义继续（对网络超时或结果未知的 Python 工具执行，不会未经停止确认就直接重发）。

---

## 评测口径与规模限制

- **任务与工具范围**：仅支持单轮文本 + 静态图片问答；TIR 任务强制要求配置真实 `code_interpreter` 工具，不用算术 stub 替代；`<image>` 占位符经一致性校验后按原图顺序随文本送入模型（模型端派生遵循静态图像像素预算）。
- **推理参数与预算边界**：默认模板采用 `temperature = 0.6`、`top_p = 1.0`、`max_steps = 20`、`max_output_tokens = 8192`（Aligned/Resilient/Recovery 模板限制每步最多 1 次工具调用）；单次输出上限不等价于累计总 token 上限。
- **吞吐规模与评分**：单个固定 job 最多 **64** 样本、每题最多 **8** rollout、总计 **256** rollout；超过该规模请通过 [experiment.README.md](experiment.README.md) 进行分片编排。独立二值语义 Judge 提示词与 [TIR 原生评分器](https://github.com/agents-x-project/TIR-Bench) 并不等价。
- **真实对照实验细节**：200 题 × 4 rollout 对齐实验的切分方式、指标明细与缺陷排查闭环见 [TIR-Bench 对齐实验报告](../../docs/experiments/TIR_BENCH_ALIGNMENT.md)。
