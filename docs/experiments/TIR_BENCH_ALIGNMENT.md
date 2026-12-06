# TIR-Bench × XSkill 对齐实验报告（Phase 2 收尾实证）

本报告记录 INSRC Phase 2 纯自然语言知识闭环在 TIR-Bench 上的首次全量对照实验（200 题 × 4 rollout，共 1,600 条评估请求）、随后基于事件与存储日志开展的复核，以及 Phase 2 收尾（C1–C6）的工程修复与有限真实小批验证。2026-12-05 的后续恢复修复采用离线验收，未新增真实模型实验；见[发布说明](../releases/2026-12-06-recovery-fixes.md)。

---

## 1. 实验设置与样本切分

### 1.1 数据来源与固定切分

- **原始数据**：[DjangoJungle/TIR-Bench](https://huggingface.co/datasets/DjangoJungle/TIR-Bench) 作者镜像（revision `48c9845db694537a52945f07ff5793dad1c9e929`，`val_shuffled.json` 共 1,215 条）。
- **类别过滤**：按 XSkill 论文设置筛选 `refcoco`（120）、`maze`（120）、`instrument`（80）、`ocr`（60）、`contrast`（50）五个子集，共 430 条。
- **切分方法**：对源序 430 条执行 `random.Random(42).shuffle`，取前 100 条为训练集（`train`）、次 200 条为测试集（`test`），其余 130 条保留未用。
- **与 XSkill 论文的切分对照声明**：XSkill 论文（Table 6/7）说明使用 seed 42 切分 `100 train / 200 test`，但未公开发布精确样本 ID 清单与切分脚本。经对比多种标准库与 NumPy 排序及采样组合，均未能精确复现论文公布的各类别数量分布，因此本实验采用上述自有固定切分。两组对比条件如下：
  - 本切分类别分布：`train` 35/25/14/13/13，`test` 57/55/38/27/23；
  - 论文公布分布：`train` 27/27/22/15/9，`test` 60/51/39/28/22。
  - **可比性边界**：与 XSkill 论文绝对分数的对比受**测试集样本身份差异**影响；但本实验内部的**条件 A vs 条件 B** 在完全相同的 200 道测试题上执行，知识增益 `Δ(B − A)` 为严格同题对照。

### 1.2 模型、工具与两条对照条件

| 维度 | 配置细节 |
| --- | --- |
| 执行模型与判分模型 | `gemini-2.5-pro`（OpenAI 兼容接口）；Actor：`T = 0.6, top_p = 1.0, max_steps = 20, max_output_tokens = 8192`；Judge：`T = 0.0`（`answer-equivalence/v1`） |
| 沙箱工具 | 仅启用 Docker 隔离 `code_interpreter`（`per_tool` 会话），每轮最多 1 次工具调用（`xskill-tir/v1`） |
| 采样与指标 | 每题 `N = 4` 次独立 rollout；报告 `Average@4`、`Pass@4` 与精确匹配辅助指标 `EM@4` |
| **条件 A（Tool-only 基线）** | `reading.mode = "none"`，不检索、不注入任何 Experience 或 Skill（200 × 4 = 800 rollouts） |
| **条件 B（知识闭环注入）** | 100 条训练题 × 4 rollouts → 分 13 批执行 `accumulate` → `maintain`（`incremental + reduce`，`top_k = 10, θ = 0.70`，关闭 `refine`）→ `publish-skill` → 最终形成 **83 条已发布 Experience** 与 **7,946 字符全局 Skill**；测试阶段（200 × 4 = 800 rollouts）以 `reading.mode = "adapt"`（`decompose = true`, `rewrite = true`, `top_k = 3`, `min_similarity = 0.0`）注入检索知识 |
| **图像源适配说明** | 原始 292 张去重图片中有 10 张超出 INSRC 默认入库上限（`16 MP / 8 MiB`）；实验脚本在不改产品源码的前提下保存原图并在原路径生成 `≤14 MP / ≤7.5 MiB` 副本，随后仍按统一配方 `≤2 MP` 送入模型 |

---

## 2. 定量实验结果（200 测试样本 × 4 Rollouts）

### 2.1 总览指标

| 条件 / 参考基线 | Average@4 | Pass@4 | EM@4（精确匹配辅助） | 判对 Rollouts / 至少一题命中样本 |
| --- | ---: | ---: | ---: | --- |
| **INSRC 条件 A（Tool-only 基线）** | **18.38** | **37.00** | 15.00 | 147 / 800 rollouts，74 / 200 samples |
| **INSRC 条件 B（知识闭环注入）** | **22.00** | **42.50** | 18.12 | 176 / 800 rollouts，85 / 200 samples |
| **知识闭环净增益 `Δ(B − A)`** | **+3.62**（精确 `3.625`） | **+5.50** | **+3.12** | +29 rollouts，+11 samples |
| XSkill 论文 *w/ Tools*（Gemini-2.5-Pro，非同切分参考） | 28.38 | 54.00 | — | — |
| XSkill 论文 *XSkill*（Gemini-2.5-Pro，非同切分参考） | 33.12 | 58.00 | — | — |

### 2.2 各类别明细

| 类别（测试题数） | A Avg@4 | A Pass@4 | B Avg@4 | B Pass@4 | `Δ Avg@4 (B − A)` | `Δ Pass@4 (B − A)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `refcoco` (57) | 17.98 | 49.12 | 26.32 | 57.89 | **+8.34** | **+8.77** |
| `maze` (55) | 7.27 | 16.36 | 15.45 | 29.09 | **+8.18** | **+12.73** |
| `instrument` (38) | 13.16 | 26.32 | 17.76 | 28.95 | **+4.60** | **+2.63** |
| `ocr` (27) | 30.56 | 44.44 | 25.00 | 48.15 | −5.56 | +3.71 |
| `contrast` (23) | 40.22 | 65.22 | 30.43 | 52.17 | −9.79 | −13.05 |

> **分类别结果解读边界**：在 `refcoco`、`maze`、`instrument` 上，条件 B 的观测分数高于 A；这里不声称统计显著性。而在 `ocr`（B 完成 rollout 98 > A 85，但判对数 27 < A 33）与 `contrast`（B 完成 67 < A 76，判对 28 < A 37）上出现回落。独立复核指出，在未完成受控消融前，不能简单将其全部归结为“幸存者偏差”，知识负迁移、随机波动与失败组成差异均保留为可能原因。

---

## 3. 覆盖率、失败拆解与方法论边界

按照实验判分规则，无完成答案或缺失报告的 rollout 在最终指标中记为 `0`，因此需严格区分**实际触发语义 Judge 的次数**与**总计分记录数**：

| 统计项 | 条件 A（Tool-only） | 条件 B（知识闭环） |
| --- | ---: | ---: |
| 期望总计分记录 | 800 | 800 |
| 实际完成推理并经 Judge 语义判分（`completed`） | 546 | 612 |
| 失败/未提交答案按规则置零（`unanswered`） | 246 | 180 |
| 缺失报告按规则置零（`missing_report`） | 8 | 8 |
| 报告终态 `failed` / `recovery_blocked` | 238 / 8 | 172 / 8 |
| 失败明细：`tool_not_allowed` | **186** | **120** |
| 失败明细：`model_error` | 37 | 19 |
| 失败明细：`invalid_response` | 13 | 21 |
| 失败明细：`timeout` | 2 | 12 |

### 观察与严谨复核边界

1. **知识注入与工具协议失败的关联**：在两条件均受 `tool_not_allowed` 严重拖累的情况下，条件 B 的该类失败率从条件 A 的 **23.5%（186/792）** 降至 **15.2%（120/792）**（相对下降约 **35%**）。事件库审计发现所注入的 Skill 包含 `code_interpreter` 正面工作流示范；它可能帮助模型选择工具，但现有对照未单独识别该段内容的因果作用。
2. **禁止误用条件准确率与非受控插补**：1,600 条总记录中实际语义判分为 1,158 条，其余 442 条按规则置零。完成样本内的条件正确率（A `147/546 ≈ 26.92%`、B `176/612 ≈ 28.76%`）受完成筛选偏差影响，不能当作真实无偏能力上界，也不能在未进行配对消融前将差距精确归因或承诺某项单点改动可回收固定百分点。
3. **关于 `google:python_interpreter` 与接口差异的客观界定**：事件记录表明大量 `tool_not_allowed` 源于模型连续提案未声明的 `google:python_interpreter`。初期 `xskill-tir/v1` 提示词中曾点名禁止 `google:python_interpreter` 与 `default_api`（可能构成负向暗示），同时上游 XSkill 仓库代码实际也采用可配置 OpenAI 兼容请求体（不能仅凭仓库源码推断论文必然使用官方原生 API）。因此提示词、API 协议适配与错误恢复均列为必须通过受控对照验证的工程改进项。

---

## 4. 暴露的工程缺陷与 Phase 2 收尾修复（C1–C6）

本次全量实验暴露的瓶颈并非空泛猜测，而是通过只读重放 SQLite journal 与生成产物逐条精确定位，并已在 Phase 2 收尾（C1–C6）完成代码修复与验证：

| 诊断通道 | 原实验暴露的具体根因（经只读日志审计确认） | Phase 2 收尾（C1–C6）落地的工程修复 |
| --- | --- | --- |
| **Actor 提示与恢复** | `xskill-tir/v1` 含禁止性负向工具名；单次传输错误直接终止 rollout；工具超时导致 `recovery_blocked` 整条 run 冻结 | 上线 `xskill-tir/v2` / `v3`（正面示范 `code_interpreter`，移除禁用工具名）；为 Actor/Judge 增加有界瞬态 HTTP 重试与 `known_empty_stop` 恢复；工具服务上线 `confirmed-reset/v1`（确认删除容器后写失败收据并允许模型在下一轮重建会话）；支持 `accept-terminal-partial/v1` 终态部分轨迹学习 |
| **H1 训练期反馈** | 仅向 `accumulate` 传入 sample 级参考答案文本，缺少逐 rollout 的成败判定、解释与因果绑定 | 新增独立 `assess-training` 入口与 `rollout-reference/v4`、`experience-reference/v2`，将逐 rollout `correct / incorrect / unknown` 判定与参考来源安全穿透至 `summary` / `critique` / `extract` |
| **H4 读取与防泄题** | **792/792** 次 `decompose` 与 **729/762** 次 `rewrite` 回退，其中 **748** 份分解与 **693** 份改写为合法 JSON 正文被 Markdown 代码围栏拦截；且分解未传原图；后续跨批还出现低相似度误命中与改写算式泄题 | 上线 `multimodal/v4`（`ReadingPolicyV4`）与 `rewrite-contract/v2`：原图直入分解/改写/适配，接受唯一完整 JSON 围栏并保持严格 ID 校验；推荐 `min_similarity = 0.35` 过滤部分低相似命中，并通过提示词要求无关领域返回 `{}`、不读图算值或泄题。这些提示词约束不是程序硬保证，阈值也不能保证领域相关 |
| **H2 / H3 知识维护** | `final_batch` 固定为 `true` 导致每批强制触发 Skill 整理；255 个维护单元中 **149** 个提出 `merge` 却因 `TextGatePolicy` 逐行精确匹配被 `deferred`（`0` 次实际 `merge`）；多批 `modify` 存在同 ID 死锁与 `_closure` 静默覆盖祖先风险 | 支持请求级 `final_batch` 标记；引入 `SemanticMaintenanceGate`（`semantic-maintenance/v1`）与 `policy-aware/v4` 保真红线，修复跨批 `modify_parent` 谱系定向审查及 `_closure` 未审查祖先硬拒绝；C6 推荐软目标为 `target_count = 32` 与 `refine_min_entries = 10`，尚未验证向目标 32 的收敛性 |
| **基础设施与 Caption 成本** | `LearningStore` 默认 `10,000` 条上限被 800 题击穿；`caption` 缓存命中双重占用局部预算；实库复用审计发现 **51.95%–69.14%** 的 `caption` 调用（`66.66%–68.18%` caption tokens）跨步/跨轨迹重复 | 扩展 `LearningStore` 资源上限至 `200,000` 条 / `512 MiB` journal / `1 GiB` DB；分离物理尝试与缓存计数；在 C6 上线 opt-in 可审计 Caption 缓存 `content-context/v1` 与双向 `generation-cache-use` 溯源校验 |

### 修复后的真实小批重验与当前评测边界

- **真实小批闭环重验（C5 v4）**：在 `configs/workflow.c5-v4.example.toml` 策略下执行新身份极简真实小批重验（`gemini-2.5-pro` + `text-embedding-3-small`，共 **34 次模型/embedding HTTP 尝试 / 111,529 已知 tokens / 0 非 200 / 0 未知用量**）。该批特定样本通过了跨批 `modify_parent` 演进、跨域劫持 `reject`、`_closure` 防护、低相似拦截与改写检查；不能据此保证所有输入均正确或不泄题。3 条 runtime 记录的**模型工具尝试为 0**；另有工具服务返回 HTTP 401 的连通探测，不能视为模型执行了 Docker 工具。
- **资源与成本结论的限制**：历史合成规模测量采用 `target_count = None`、相似度阈值 `0.99`，维护前后条目数为 `10→11 / 50→51 / 100→101`，未验证 `target_count = 32` 的压缩收敛。历史跨规模实验总 token 支出的下降（包括曾引用的 `94.21%`）也不是同任务、同样本条件下的效率增益。
- **未重跑全量 200 题的原因与边界声明**：受限于后续研究预算与商业模型 API 余额，修复 C1–C6 后的全量 200 题 TIR-Bench 重跑、XSkill 其余基准（VisualToolBench / MMSearch-Plus / AgentVista / MMBrowseComp）以及 Phase 4–6 符号层配对消融均尚未开展。本文档所有数据均严格区分“已实测全量基线”“小批重验闭环”与“离线基准”。

---

## 5. 相关文档与复现入口

- 公共配置与基准说明：[configs/benchmarks/README.md](../../configs/benchmarks/README.md)、[configs/benchmarks/experiment.README.md](../../configs/benchmarks/experiment.README.md)
- C6 推荐生产模板：[configs/workflow.c6.example.toml](../../configs/workflow.c6.example.toml)
- 沙箱工具服务部署：[deploy/python-tools/README.md](../../deploy/python-tools/README.md)
- 恢复修复与验收边界：[2026-12-06 发布说明](../releases/2026-12-06-recovery-fixes.md)
