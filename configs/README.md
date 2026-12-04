# 配置目录说明

## 配置原则与安全边界

- 工程与质量工具配置集中在根目录的 [pyproject.toml](../pyproject.toml)。
- 本目录及 `configs/benchmarks/` 仅保存**脱敏示例模板**与**离线流程夹具**，不含真实 API 密钥、私密 URL 或本地机器路径。
- 实际运行前请将示例配置复制到被 `.gitignore` 忽略的 `configs/local/` 目录后再作修改；所有真实 API 密钥（如 `INSRC_MODEL_API_KEY`、`INSRC_KNOWLEDGE_API_KEY`、`INSRC_EMBEDDING_API_KEY`、`INSRC_TOOLS_API_KEY`、`INSRC_JUDGE_API_KEY`）**仅通过环境变量提供**，严禁写入配置文件或提交至 Git。

---

## 常用模板索引

| 类别 | 文件 | 用途说明 |
| --- | --- | --- |
| **推荐知识闭环配置** | [workflow.c6.example.toml](workflow.c6.example.toml) | **推荐**的完整多模态知识闭环配置模板（含结构化 JSON、`multimodal/v4` 改写、语义保真门禁与 `content-context/v1` Caption 缓存等）。 |
| | [adapter.example.toml](adapter.example.toml) | 基础 Actor 模型与外部隔离工具服务连接模板。 |
| | [training-judge.example.toml](training-judge.example.toml) | 训练期评估（`assess-training`）使用的独立 Judge 配置模板。 |
| | [judge.example.toml](judge.example.toml) | 测试/批量评估使用的独立 Judge 配置模板。 |
| **离线演示与夹具** | [workflow.fixture.toml](workflow.fixture.toml) | 离线确定性 `workflow` 夹具配置（无需模型 API Key）。 |
| | [workflow.c6.fixture.toml](workflow.c6.fixture.toml) | 离线验证最新知识闭环策略的确定性夹具配置。 |
| | [workflow.infer.example.json](workflow.infer.example.json) | `insrc workflow` 单条推理请求示例输入。 |
| | [job.example.json](job.example.json) | 批量推理任务清单元示例。 |
| **历史兼容模板** | [workflow.openai.example.toml](workflow.openai.example.toml) | 基础 OpenAI 兼容端点 `workflow` 模板。 |
| | [workflow.knowledge-loop.example.toml](workflow.knowledge-loop.example.toml) | 早期知识闭环实验配置模板（保留供对照兼容）。 |
| | `workflow.c5-*.example.toml` / `*.fixture.toml` | 历次迭代验证与回归对照配置；新建真实实验建议直接基于 `workflow.c6.example.toml` 调整。 |

---

## 并发调度与延伸指引

- **有界并发参数**：`insrc batch` 与离线演示 `insrc batch-demo` 均通过 CLI 显式指定并发参数并绑定至任务 manifest，例如：
  `batch-demo --store .\runs\parallel --workers 8 --foreground-slots 0 --queue-capacity 16`
  在多 worker 模式下默认预留 1 个前台槽位；若执行纯批量 8 路并发，需显式设置 `--foreground-slots 0`。中断恢复（`--resume`）时必须保持原有的并发参数不变。
- **延伸文档**：
  - 单轮工具基线评测入口与 TIR-Bench 模板选择见 [benchmarks/README.md](benchmarks/README.md)；
  - 大规模分片与知识闭环实验编排见 [benchmarks/experiment.README.md](benchmarks/experiment.README.md)；
  - Docker 非 root Python 工具服务（`code_interpreter` 与 `zoom`）构建与独立验收见 [deploy/python-tools/README.md](../deploy/python-tools/README.md)。
