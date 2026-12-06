[English](README.md) | **简体中文**

# INSRC — 面向复杂视觉问答的交互式神经符号推理纠正框架

**INSRC**（*Interactive Neuro-Symbolic Reasoning Correction*）是一个面向单用户复杂视觉问答（VQA）与工具增强多模态推理的可追溯、非参数持续学习工程框架。

本项目以 [XSkill](https://github.com/XSkill-Agent/XSkill) 的 *training-free* 持续学习闭环（`trajectory → Experience / Skill → 后续推理复用`）为方法论参照，从零独立构建了一套**无上游代码依赖、支持崩溃恢复与三库隔离、具备严格知识版本化与预算审计**的多模态 Agent 基座，并在此基础上完成了**人机交互纠正协议**与**受限神经符号层**的完整形式化与架构设计。

---

## What it is for & Idea

近年来，Agent 与多模态推理领域出现了几条彼此呼应的热门研究脉络：**世界模型（World Models）**试图培养模型或智能体对物理直觉的真正理解；**Agent Memory** 方向持续探索如何在运行过程中不断精简、沉淀知识库；**Skill Evolution** 方向则尝试从智能体的实际执行轨迹中自动提取更加通用、简洁的 Skill。

与此同时，**符号方法（Symbolic Methods）**长期以来被视为一种可能的“慢系统（System 2）”代表——形式化的符号体系本身就是一种高度简洁、精准的表达语言。在当前的 Skill Evolution 范式中，Skill 的提取、改写与检索使用几乎完全由自然语言驱动的 Agent 自主负责，往往存在**可解释性较弱、错误归因困难、难以精准定位故障环节**的问题；而符号化的规则与结构约束，恰恰能够从机制上弥补这一短板。

由此产生了一个很朴素的设想：**在 LLM 能力快速演进的今天，如果我们让模型直接书写符号语言，而不只是自然语言，会发生什么？** 传统符号系统之所以常被批评为“笨重、死板”（在许多场景下的确如此），很大程度上源自人工设计固定本体、手工编写规则的高昂成本。如果我们改由 LLM 直接承担局部谓词编写、模板填充与语义验证的任务，情况会如何变化？更进一步：

- 当下的 LLM 究竟已经具备了多少**符号**——乃至更一般的**形式化规律（formal regularities）**——的先验能力？
- 我们能否通过让系统在真实任务上**持续运行 rollout、积累并对照轨迹证据**，来逐步归纳并实证回答这一问题？

围绕这一想法，本仓库先交出了一个可脱离原研究团队代码、离线可复现、可严格记账与恢复的工程实验底座（Phase 2），并给出了配套的人机交互纠正协议与受限神经符号协同方案（Phase 3–6）。**如果你也对“LLM + 形式化符号表达 + 持续 rollout 归纳”或其中任一工程问题感兴趣，非常欢迎通过 GitHub Issues / Discussions 与我交流想法，或者共同完善与推进本项目的后续实验与代码实现！**

---

## 当前发布状态与范围边界

为了严格遵守“代码实证与文档声明一致”的工程准则，本发行版清晰区分**已完整落地并验证的代码基座**与**已完成形式化设计、待预算就绪后验证发布的扩展层**：

| 阶段与模块 | 当前状态 | 说明 |
| --- | --- | --- |
| **Phase 2：纯自然语言多模态闭环基座**（2.1–2.13 与 C1–C6） | **✅ 已实现并随本仓库发布** | 涵盖推理动作提议/提交/观察事件链、SQLite + Artifact 耐久存储与恢复、Docker 非 root Python 沙箱、OpenAI 兼容多模态适配、有界并发评估与独立 Judge、不可变 `ExperienceRevision` / `SkillRevision` / `KnowledgeSnapshot`、三路知识维护、可审计 Caption 缓存（`content-context/v1`）、`usage/v3` 用量审计及离线可复现 `baseline v1/v2`。共 **114** 个源码模块；同版产品源码在 2026-12-05 修复验收中通过 **2,266** 项离线测试。见[恢复修复与验证边界](docs/releases/2026-12-06-recovery-fixes.md)。 |
| **Phase 3：人机交互纠正层**（动作间 `Correction Point` 与前端界面） | **📐 架构与事件前置已就绪，UI 暂未发布** | 已完成动作提议与执行解耦（`ActionProposal → ActionCommitted`）、只追加不可变事件链及交互状态机设计，待后续接入 `HumanControllableController` 与本地 Web 前端。 |
| **Phase 4–6：神经符号侧车与 C-lite 验证层**（Metagol 风格二阶模板 + 局部自然语言谓词 + 延迟验证） | **📐 已完成形式化与架构设计，代码暂未发布** | **暂未发布说明**：按照本项目的可证伪评测准则，符号层的局部谓词派生、C-lite 延迟语义验证及配对消融需要在真实前沿多模态大模型（MLLM）上开展多轮受控对比实验。由于前期基座闭环验收与 TIR-Bench 1,600 次 rollout 对齐实验已消耗较多商用 API 费用，当前暂不具备支撑符号层完整实证评测的 API 预算余额，因此本版本暂不发布未经过充分真实模型消融验证的符号层代码，仅在本仓库公开其完整技术方案与 Phase 2 前置工程契约。 |

---

## 系统架构与已实现核心能力（Phase 2）

### 1. 运行与知识闭环总览

```mermaid
flowchart TB
    IN["任务输入 (文本 / 静态多图)"] --> SNAP["冻结 KnowledgeSnapshot (已发布 Experience + 全局 Skill)"]
    SNAP --> READ["Reading 管线: Embedding 检索 / 多模态分解与改写 / Skill 适配"]
    READ --> PROP["Actor 模型响应 (ActionProposal)"]
    PROP --> CTRL["AutoController 整批预检与原子提交 (ActionCommitted)"]
    CTRL --> TOOL["隔离沙箱工具执行 (code_interpreter / zoom) 或终态答案提交"]
    TOOL --> OBS["Observation 与内容寻址 Artifact 持久化 (RuntimeStore)"]
    OBS -->|"多步工具循环"| PROP
    OBS -->|"训练期评估与积累"| ACC["assess-training -> summary / critique -> Experience Candidate & SOP"]
    ACC --> MAINT["三路维护 (增量 / 全库 reduce / 全库 refine) + G3 语义保真门禁"]
    MAINT --> PUB["CAS 事务发布 (KnowledgeStore / LearningStore)"]
    PUB -->|"下一次任务读取"| SNAP
```

### 2. 核心工程模块（`src/insrc/`）

| 包路径 | 核心职责与设计边界 |
| --- | --- |
| `domain/` | 领域身份、不可变 `RolloutEvent` / `ActionProposal` / `ModelPrepared` 契约、事件重放投影（`ActionNodeView`）与确定性哈希/编解码（零 I/O、零外部依赖） |
| `durable/` | 基于 SQLite（`DELETE` + `EXTRA`）与内容寻址文件存储的只追加事件日志、命令收据（receipt）、崩溃恢复对账与动作级 `ProposalFeedback` / `EmptyResponseFeedback` |
| `adapters/` | 供应商无关的 `ModelGateway` / `ToolGateway` / `JudgeGateway`、OpenAI 兼容 HTTP 客户端（`json_object`、瞬态有限重试、公开 usage 审计）、静态图像预算与像素派生（`min_pixels=40,000`、`max_pixels=2,000,000`） |
| `tool_server/` | 独立于宿主的 WSL2/Docker 非 root Python 工具服务（支持 `code_interpreter` 与 `zoom` 持久化独立会话、`confirmed-reset/v1` 容器清理确认、禁网与只读根文件系统约束） |
| `knowledge/` | 不可变 `ExperienceRevision`、`parent_revision_ids` 谱系、正交 `publication_state` 状态机、CAS/回滚提交、历史 `KnowledgeSnapshot` 及 XSkill 字典兼容导入导出 |
| `learning/` | 轨迹总结与跨 rollout critique、`RolloutReference`（H1）、单任务 SOP 提取与全局 `SkillRevision`、多模态 `ReadingPolicyV4` 与 `rewrite-contract/v2`（H4）、`MaintenancePolicyV4` 三路维护与 `_closure` 硬防护、G3 `semantic-maintenance/v1` 门禁、opt-in `content-context/v1` 可审计 Caption 缓存 |
| `evaluation/` | 版本化批任务清单、单线程/有界并发调度池（`BoundedPool`，多 worker 默认预留前台槽位）、独立语义 Judge 与防重评分导出 |
| `experiments/` | 分片实验清单（`insrc experiment`）、epoch 固定、训练判分、显式重采样（`resample`）与 `experiment-observed-usage/v3` 账本审计 |
| `workflow/` & `cli.py` | 统一公开工作流引擎（`infer` / `accumulate` / `maintain` / `publish-skill` / `snapshot` / `assess-training` / `authorize-learning-retry`）及 `insrc` CLI 与离线 `baseline v1/v2` |

---

## 符号层与交互层技术设计（Phase 3–6 规划路线）

INSRC 的符号层与交互层已完成完整的形式化与工程架构设计，**不采用高成本权重重训练（如在线 GRPO）或封闭式固定谓词本体**，而是围绕 *training-free* 范式构建可关闭、可证伪的神经符号协同架构：

```mermaid
flowchart LR
    EXP["已冻结自然语言 ExperienceRevision (Phase 2 已实现)"] -->|"异步 / 可跳过派生 (Stage 4)"| IR["Symbolic Sidecar: 局部 PredicateDefinition + Metagol 风格二阶模板实例"]
    IR -->|"增量 & 全库有界候选对 (Stage 5 C-lite)"| CMP["局部结构对齐与冲突初筛"]
    CMP -->|"反事实 VOI 门禁按需触发"| EVID["来源隔离历史 EvidenceCase (Anchor / Rolling)"]
    EVID -->|"局部绑定 + 轻量 LLM 语义判断 (T/F/U)"| EVAL["确定性模板 RuleEvaluation (不执行自由 Prolog)"]
    EVAL -->|"结构/反例冲突否决错误 Merge"| GATE["保守 Consolidation 决策 (MERGE / KEEP / CONFLICT / DEFER)"]
    GATE -->|"独立证据晋升 stable 规则"| RUN["运行期惰性求值与可追溯解释 (Stage 6)"]
```

### 如何分阶段完成符号层与交互层

1. **阶段 4 — 受限符号 IR 与 Metagol 风格二阶模板（`SymbolicExperienceIR`）**：
   - **混合形态（二阶模板骨架 + 自然语言 Soft Predicates）**：系统预定义 7–10 条受限二阶逻辑模板骨架（借鉴 Metagol，如 `MR-chain`、`MR-precon` 及带否定约束的形式），而谓词槽位不由全局固定词表预先穷举，而是由 `MLLM_kb` 在异步 `post-accumulation` 侧车（Sidecar）中针对精确 `ExperienceRevision` 当场命名自然语言谓词短语（`PredicateDefinition`）并填充受限 AST。
   - **正交双生命周期与安全编译**：自然语言经验的 `publication_state`（已于 Phase 2 实现）与单条规则 `rule_revision_id` 的 `validation_state`（`provisional` / `stable` / `conflicted` / `superseded` / `deprecated`）完全正交；任意模型输出仅经受限 AST 的元数、粗类型与变量连接静态检查，**严禁直接执行模型生成的任意代码或自由 Prolog**。sidecar 派生失败不阻塞、不改写自然语言文本通道。
2. **阶段 5 — C-lite 延迟符号验证与保守知识维护**：
   - **来源隔离与反事实 VOI 门禁**：新产生的局部谓词不在同源 rollout 上自我认证；只有当增量合并或全库 `reduce`/`refine` 的候选对可能改变维护决策时，才经 VOI（Value-of-Information）门禁在来源隔离的独立历史 `EvidenceCase` 上执行 `BindingContext` 绑定、三值 `PredicateJudgment`（True / False / Unknown）与确定性模板 `RuleEvaluation`。
   - **保守否决策略**：明确的结构不兼容或独立历史反例冲突可阻止自动 `MERGE`，证据不足则返回 `DEFER`；全库整理不得绕过相同的维护否决门禁。
3. **阶段 6 & 阶段 3 — 运行期受控求值、忠实解释与动作间交互纠正**：
   - **惰性验证与三类严格解释**：运行期仅对当前冻结 `KnowledgeSnapshot` 中所属经验 `published` 且规则自身为 `stable` 的条目执行惰性匹配（`verify`），严格区分**知识来源解释**（数据库 `parent_revision_ids` 与 `source_event_refs` 确定性追溯）、**当前适用性解释**（`PredicateJudgment` 与 `RuleEvaluation`）与**事实曝光记录**（`retrieved`/`exposed` 不混称为因果）。
   - **动作间纠正（`Correction Point`）**：在阶段 3 中，仅需将已解耦的 `AutoController` 替换为 `HumanControllableController`，即可利用现有只追加事件链在相邻动作间暂停并记录 `InterventionRecorded`（保留原始 `ActionProposal` 供跨 rollout 强对比学习），并严格隔离 `autonomous` 与 `assisted` 评测指标。
4. **Phase 2 已为其落地的工程基石**：
   - 动作生命周期解耦（`ActionProposed` → `ActionCommitted` → `ToolExecutionStarted` → `ObservationRecorded`）；
   - 不可变 `ExperienceRevision`、不可变 `parent_revision_ids` 谱系与 `Experience` 字典对未实现符号字段的显式防护（`src/insrc/learning/experience.py`）；
   - 内容寻址冻结 `KnowledgeSnapshot` 与 `CAS` 事务状态转移；
   - 独立隔离的三库存储（`RuntimeStore` / `KnowledgeStore` / `LearningStore`）与全端口边界。

---

## 快速开始（离线可复现，无需 API Key）

### 环境要求

- Python **3.11.x**（测试与验证基线：Windows / Python 3.11.15）
- Git 与 [uv](https://docs.astral.sh/uv/) **`0.12.15`**

### 安装与一键离线体验

```powershell
# 1. 使用锁定依赖安装开发环境与 insrc CLI
uv sync --locked

# 2. 验证安装版本与最小确定性工具闭环（sum(20, 22) -> 42）
.\.venv\Scripts\insrc.exe --version
.\.venv\Scripts\insrc.exe fake-demo --events

# 3. 持久化运行与幂等重放演示（第二次运行零工具调用）
.\.venv\Scripts\insrc.exe durable-demo --store .\runs\durable-demo --events

# 4. 运行 Phase 2 冻结的离线全链路基线（v1 与 C6 v2）
.\.venv\Scripts\insrc.exe baseline --store .\runs\baseline-v1
.\.venv\Scripts\insrc.exe baseline --version v2 --store .\runs\baseline-v2

# 5. 其他子系统离线演示
.\.venv\Scripts\insrc.exe batch-demo --store .\runs\batch-demo --export .\runs\batch-demo-report.json
.\.venv\Scripts\insrc.exe knowledge-demo --store .\runs\knowledge-demo
.\.venv\Scripts\insrc.exe learning-demo --store .\runs\learning-demo
.\.venv\Scripts\insrc.exe accumulation-demo --store .\runs\accumulation-demo
.\.venv\Scripts\insrc.exe maintenance-demo --store .\runs\maintenance-demo
```

### 运行完整工程质量门禁

```powershell
# 依次执行：uv.lock 校验 -> Ruff 格式 -> Ruff lint -> mypy strict -> pytest 全量测试 -> 仓库卫生与离线秘密扫描
.\.venv\Scripts\uv.exe run --locked --offline python scripts/check.py
```

### 连接真实模型与隔离 Python 工具服务

- 通用单任务 / 知识闭环 CLI 配置与使用见 [configs/README.md](configs/README.md) 与推荐模板 [configs/workflow.c6.example.toml](configs/workflow.c6.example.toml)（API 密钥仅通过环境变量传入，绝不写入配置或仓库）；
- 批实验编排（`insrc experiment`）见 [configs/benchmarks/experiment.README.md](configs/benchmarks/experiment.README.md)；
- WSL2 / Docker 非 root Python 工具服务部署与独立验收（`code_interpreter` 与 `zoom`）见 [deploy/python-tools/README.md](deploy/python-tools/README.md) 与 [configs/benchmarks/README.md](configs/benchmarks/README.md)。

---

## 验证与实测数据摘要

### 1. 工程质量、打包与资源基准（离线可复算）

- **2026-12-05 全量质量门禁（`scripts/check.py`）**：同版产品源码的工程验收通过 `uv.lock` 检查、Ruff format（263 文件）与 lint、`mypy --strict`（262 文件零错误）、`pytest`（**2,266 passed, 1 skipped**，唯一跳过项为 Windows 非必需 symlink 权限测试）、离线 `detect-secrets` 与路径卫生检查。该结果属于源码修复验收，与当前整理后发布树的验证分开记录，见[发布说明](docs/releases/2026-12-06-recovery-fixes.md)。
- **2026-12-05 独立安装终验**：同版产品源码的非 editable `wheel` 与重建 `sdist` 安装环境各通过 **176 项测试**；测试在没有 `src` 的复制目录执行，覆盖 baseline v1/v2、CLI、恢复、历史 fixture 与规模脚本。这些离线基线不验证 API 凭据或真实 Docker 服务。
- **历史 C6 内存与磁盘测量**（本次修复验收未重复该组测量）：
  - `insrc baseline --version v2` 全流程首跑耗时 `45.705 s`（同库重放 `23.429 s`、0 新调用），Process Peak RSS **`79,650,816 B`（约 76.0 MiB）**，全库磁盘 `3,578,416 B`；
  - 合成规模 `10 → 50 → 100` 活跃经验条目完整 `maintain(batch_end)` 耗时 `0.57 → 2.51 → 4.63 s`；真实实验库副本 Peak RSS `93.5–114.5 MiB`（`LearningStore` journal 占 `512 MiB` 上限的 `2%`）。这些测量未验证推荐软目标 `target_count = 32` 的收敛性。
- **Caption 缓存收益定量核查（`content-context/v1`）**：对真实实验库日志的只读审计表明，跨工具步与跨轨迹的重复 `caption` 调用占全量 `caption` 调用的 **`51.95%`（40/77）–`69.14%`（56/81）**、占 `caption` tokens 的 **`66.66%`–`68.18%`**；启用可审计 `content-context/v1` 缓存及 `generation-cache-use` 双向溯源后，离线探针将 5 次图像引用降为 2 次 HTTP / 3 次缓存命中。本次恢复修复允许原逻辑任务在显式授权后重试；其他任务仍不能重发未决或未知结果的工作。

### 2. TIR-Bench × XSkill 对齐实验与修复闭环

在 TIR-Bench 五类子集（自有固定切分 `100 train / 200 test`，`gemini-2.5-pro`，仅启用隔离 `code_interpreter`，每题 `N = 4` rollouts）上的首次全量对照结果如下（详细分类别统计、独立复核边界与缺陷定位见 [docs/experiments/TIR_BENCH_ALIGNMENT.md](docs/experiments/TIR_BENCH_ALIGNMENT.md)）：

| 实验条件 | Average@4 | Pass@4 | EM@4（辅助） | 说明 |
| --- | ---: | ---: | ---: | --- |
| **INSRC 条件 A（Tool-only 基线）** | **18.38** | **37.00** | 15.00 | 无知识检索与注入（147 / 800 rollouts 判对） |
| **INSRC 条件 B（纯自然语言知识闭环）** | **22.00** | **42.50** | 18.12 | 83 条已发布 Experience + 全局 Skill 注入（176 / 800 rollouts 判对） |
| **知识闭环净增益 `Δ(B − A)`** | **+3.62** | **+5.50** | **+3.12** | 同测试集配对；同时使 `tool_not_allowed` 失败率由 23.5% 降至 15.2%（−35%） |

实验后的逐事件日志审计定位了提示词、重试、H4 解析与图像输入、H3 维护中的工程缺陷，C1–C6 已实施相应改动。历史 C5 v4 真实小批重验覆盖了跨批 `modify_parent`、跨域拒绝、低相似度过滤与改写等特定知识闭环场景；该轮记录的**模型工具尝试为 0**，工具服务仅有独立连通探测。`0.35` 阈值与提示词约束均不保证领域相关或完全防泄题。[2026-12-05 恢复修复](docs/releases/2026-12-06-recovery-fixes.md)补充的是离线回归证据，未新增真实模型效果结论。修复后的全量 200 题复跑与符号层消融仍待开展。

---

## 仓库结构与指南索引

```text
.
├── LICENSE                         # MIT 开源许可证 (Copyright (c) 2026 Liangxu Wei)
├── NOTICE                          # 上游 XSkill MIT 归属与第三方条款说明
├── README.md                       # 英文主说明文档
├── README.zh-CN.md                 # 简体中文说明文档（本文件）
├── pyproject.toml                  # 项目元数据、依赖与 Ruff / Mypy / Pytest 配置
├── uv.lock                         # 锁定依赖版本与校验哈希
├── configs/                        # 脱敏公开配置模板、基准清单与离线 fixture
├── deploy/python-tools/            # Docker 非 root Python 工具服务构建与部署说明
├── docs/
│   └── experiments/                # 真实实验报告（TIR-Bench 对齐实验总结）
├── scripts/                        # 质量门禁 (check.py)、卫生扫描、基准与验证脚本
├── src/insrc/                      # INSRC 产品源码（114 个 Python 模块）
└── tests/                          # 离线单元、崩溃注入、契约与打包集成测试（134 个测试模块）
```

### 文档与配置指南导航

| 文档 | 内容 |
| --- | --- |
| [docs/experiments/TIR_BENCH_ALIGNMENT.md](docs/experiments/TIR_BENCH_ALIGNMENT.md) | TIR-Bench 200 题 × 4 rollout 对齐实验数据、独立复核边界与 C1–C6 修复闭环 |
| [configs/README.md](configs/README.md) | 公共配置模板索引、离线夹具、密钥安全边界与并发参数说明 |
| [configs/benchmarks/README.md](configs/benchmarks/README.md) | 固定 Tool-only 评测入口（`scripts/benchmark.py`）、Smoke 数据准备与 Actor 模板选择 |
| [configs/benchmarks/experiment.README.md](configs/benchmarks/experiment.README.md) | 大规模分片与知识闭环实验编排（`insrc experiment`）、断点恢复与固定 Epoch 判分 |
| [deploy/python-tools/README.md](deploy/python-tools/README.md) | WSL2 / Docker 非 root Python 工具服务（`code_interpreter` 与 `zoom`）构建与独立验收 |
| [LICENSE](LICENSE) & [NOTICE](NOTICE) | MIT 开源许可证（`Copyright (c) 2026 Liangxu Wei`）与上游 XSkill MIT 归属记录 |

---

## 开源许可与致谢

- 本仓库自有源码与文档采用 **MIT License** 开源，详见 [LICENSE](LICENSE)（`Copyright (c) 2026 Liangxu Wei`）。
- 本项目在系统设计与非参数持续学习闭环组织上参照了开源项目 [XSkill](https://github.com/XSkill-Agent/XSkill)（MIT License），其来源记录与复用边界保留于 [NOTICE](NOTICE)；所有产品代码、持久化存储与提示词均为独立实现。
- 第三方依赖库（HTTPX、Pillow 等）、评测基准数据集（如 TIR-Bench）及商业模型接口服务各自遵循其原始许可与使用条款。
