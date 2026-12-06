**English** | [简体中文](README.zh-CN.md)

# INSRC — Interactive Neuro-Symbolic Reasoning Correction for Complex Visual Question Answering

**INSRC** (*Interactive Neuro-Symbolic Reasoning Correction*) is a traceable, non-parametric continual learning framework built for single-user complex visual question answering (VQA) and tool-augmented multimodal reasoning.

Drawing methodological inspiration from [XSkill](https://github.com/XSkill-Agent/XSkill)'s *training-free* continual learning loop (`trajectory → Experience / Skill → downstream inference reuse`), INSRC builds a multimodal agent foundation from scratch—with **zero upstream runtime dependencies, crash recovery across three isolated stores, strict knowledge versioning, and token/cost accounting**—together with a complete formal specification and architecture for **human-in-the-loop reasoning correction** and a **restricted neuro-symbolic layer**.

---

## What it is for & Idea

Recent years have seen several converging threads in agent and multimodal reasoning research: **World Models** aim to cultivate genuine physical intuition in models and agents; **Agent Memory** continuously explores how to compact and distill an agent's runtime knowledge base; and **Skill Evolution** attempts to extract more general, concise skills from agent execution trajectories.

Meanwhile, **symbolic methods** have long been viewed as a candidate representation for slow System-2 reasoning—formal symbols are themselves a remarkably concise and precise representation language. Yet in current Skill Evolution pipelines, extracting, rewriting, and applying skills are driven almost entirely by natural-language agents, which suffers from **low explainability and an inability to localize errors precisely**. Symbolic structure and formal constraints are well positioned to fill this gap.

This motivates a straightforward research question: **given how rapidly LLM capabilities are advancing today, what happens if we let LLMs write symbolic language directly rather than relying solely on natural language?** Symbolic methods have traditionally been regarded as heavy and rigid—and often rightly so—largely because hand-crafting fixed ontologies and rules is brittle and expensive. What if we instead delegate predicate authoring and verification directly to the LLM? More specifically:

- How much prior knowledge of **symbols**—or more fundamentally, **formal regularities**—do modern LLMs already possess?
- Can we induce grounded, empirical answers to that question by letting the system continuously run **rollouts** and test extracted formal structures against isolated historical evidence?

To study those questions cleanly without conflating experimental findings with infrastructure noise, this repository provides the independently verified, offline-reproducible Phase 2 engineering foundation alongside the design of the interactive and restricted neuro-symbolic layers (Phases 3–6). **If you are interested in exploring "LLM + formal symbolic expression + continuous rollout induction" or any of the underlying engineering problems, please feel free to open a GitHub Issue or Discussion to exchange ideas, or contribute to push the project further!**

---

## Release Status & Scope Boundaries

To strictly adhere to code-backed documentation, this release cleanly distinguishes what is **implemented, tested, and included in code** from layers that are **formally specified and awaiting real-model ablation budget**:

| Phase & Module | Status | Details |
| --- | --- | --- |
| **Phase 2: Pure-NL Multimodal Loop Foundation** (2.1–2.13 & C1–C6) | **✅ Implemented & Included** | Covers action proposal/commit/observation event chains, SQLite + Artifact durable persistence & recovery, Docker non-root Python sandbox, OpenAI-compatible multimodal adapters, bounded concurrent evaluation & independent Judge, immutable `ExperienceRevision` / `SkillRevision` / `KnowledgeSnapshot`, three-way knowledge maintenance, auditable caption cache (`content-context/v1`), `usage/v3` accounting, and offline reproducible `baseline v1/v2`. Comprises **114** source modules; the matching product source passed **2,266** offline tests in the 2026-12-05 repair acceptance. See [recovery fixes and verification scope](docs/releases/2026-12-06-recovery-fixes.md). |
| **Phase 3: Human-in-the-Loop Correction Layer** (Inter-action `Correction Point` & Web UI) | **📐 Architecture & Event Prerequisites Ready; UI Unreleased** | Decoupled `ActionProposal → ActionCommitted`, append-only immutable event chains, and interaction state-machine contracts are designed and supported by the event model; `HumanControllableController` and the local Web frontend are deferred for future integration. |
| **Phases 4–6: Neuro-Symbolic Sidecar & C-lite Verification Layer** (Metagol-style second-order templates + local NL predicates + deferred verification) | **📐 Formally Specified & Architected; Code Unreleased** | **Why Unreleased**: Under INSRC's falsifiable evaluation policy, local predicate derivation, C-lite deferred semantic verification, and paired ablations must be rigorously evaluated on frontier multimodal LLMs across controlled multi-round runs. Prior real-model closeout acceptance runs and the 1,600-rollout TIR-Bench alignment study consumed substantial commercial API budget, leaving insufficient remaining balance to run full symbolic-layer ablations at this time. Accordingly, this release withholds unvalidated symbolic-layer code and publishes the complete technical specification alongside its Phase 2 engineering foundations. |

---

## System Architecture & Implemented Capabilities (Phase 2)

### 1. Runtime & Knowledge Loop Overview

```mermaid
flowchart TB
    IN["Task Input (Text / Static Multi-Image)"] --> SNAP["Frozen KnowledgeSnapshot (Published Experiences + Global Skill)"]
    SNAP --> READ["Reading Pipeline: Embedding Retrieval / Multimodal Decomposition & Rewrite / Skill Adaptation"]
    READ --> PROP["Actor Model Response (ActionProposal)"]
    PROP --> CTRL["AutoController Batch Preflight & Atomic Commit (ActionCommitted)"]
    CTRL --> TOOL["Isolated Sandbox Execution (code_interpreter / zoom) or Final Answer Commit"]
    TOOL --> OBS["Observation & Content-Addressed Artifact Persistence (RuntimeStore)"]
    OBS -->|"Multi-step Tool Loop"| PROP
    OBS -->|"Training Evaluation & Accumulation"| ACC["assess-training -> summary / critique -> Experience Candidate & SOP"]
    ACC --> MAINT["Three-Way Maintenance (Incremental / Reduce / Refine) + G3 Fidelity Gate"]
    MAINT --> PUB["CAS Transactional Publication (KnowledgeStore / LearningStore)"]
    PUB -->|"Read on Next Task"| SNAP
```

### 2. Core Engineering Packages (`src/insrc/`)

| Package | Core Responsibilities & Design Boundaries |
| --- | --- |
| `domain/` | Domain identities, immutable `RolloutEvent` / `ActionProposal` / `ModelPrepared` contracts, event-replay projections (`ActionNodeView`), and deterministic hashing/codecs (zero I/O, zero external dependencies). |
| `durable/` | Append-only event log on SQLite (`DELETE` + `EXTRA`) with content-addressed file storage, command receipts, crash-recovery reconciliation, and action-level `ProposalFeedback` / `EmptyResponseFeedback`. |
| `adapters/` | Vendor-agnostic `ModelGateway` / `ToolGateway` / `JudgeGateway`, OpenAI-compatible HTTP client (`json_object`, bounded transient retries, explicit usage ledger), and static image budgets (`min_pixels=40,000`, `max_pixels=2,000,000`). |
| `tool_server/` | Host-isolated WSL2/Docker non-root Python tool service supporting persistent independent `code_interpreter` and `zoom` sessions, `confirmed-reset/v1` teardown checks, network isolation, and read-only root filesystem constraints. |
| `knowledge/` | Immutable `ExperienceRevision`, `parent_revision_ids` lineage, orthogonal `publication_state` FSM, CAS/rollback commits, historical `KnowledgeSnapshot`s, and XSkill-compatible dict import/export. |
| `learning/` | Trajectory summaries & cross-rollout critiques, `RolloutReference` (H1), single-task SOP extraction & global `SkillRevision`, multimodal `ReadingPolicyV4` & `rewrite-contract/v2` (H4), `MaintenancePolicyV4` three-way maintenance with `_closure` hard guards, G3 `semantic-maintenance/v1` gate, and opt-in auditable `content-context/v1` caption cache. |
| `evaluation/` | Versioned batch manifests, single-threaded & bounded-concurrency pools (`BoundedPool`, reserving foreground slots in multi-worker mode), independent semantic Judge, and duplicate-scoring prevention on export. |
| `experiments/` | Sharded experiment manifests (`insrc experiment`), pinned epochs, training grading, explicit `resample`, and `experiment-observed-usage/v3` accounting ledgers. |
| `workflow/` & `cli.py` | Unified public workflow engine (`infer` / `accumulate` / `maintain` / `publish-skill` / `snapshot` / `assess-training` / `authorize-learning-retry`), `insrc` CLI, and offline `baseline v1/v2`. |

---

## Neuro-Symbolic & Interactive Design (Phases 3–6 Roadmap)

INSRC's symbolic and interactive layers have been completely formalized and architected. Rather than relying on expensive parameter updates (e.g., online GRPO) or a closed hand-coded ontology, the architecture introduces a toggleable, falsifiable *training-free* neuro-symbolic pipeline:

```mermaid
flowchart LR
    EXP["Frozen NL ExperienceRevision (Implemented in Phase 2)"] -->|"Async / Skippable Derivation (Stage 4)"| IR["Symbolic Sidecar: Local PredicateDefinition + Metagol-Style 2nd-Order AST"]
    IR -->|"Bounded Incremental & Global Candidate Pairs (Stage 5 C-lite)"| CMP["Local Structural Alignment & Conflict Screening"]
    CMP -->|"Counterfactual VOI Gate Triggered On Demand"| EVID["Source-Isolated Historical EvidenceCase (Anchor / Rolling)"]
    EVID -->|"Local Binding + Lightweight 3-Valued Semantic Check (T/F/U)"| EVAL["Deterministic Template RuleEvaluation (No Free-Form Prolog Exec)"]
    EVAL -->|"Structural or Counterexample Conflict Vetoes Bad Merge"| GATE["Conservative Consolidation Decision (MERGE / KEEP / CONFLICT / DEFER)"]
    GATE -->|"Independent Evidence Promotes Stable Rules"| RUN["Runtime Lazy Verification & Traceable Explanation (Stage 6)"]
```

### Staged Realization Blueprint

1. **Stage 4 — Restricted Symbolic IR & Metagol-Style Second-Order Templates (`SymbolicExperienceIR`)**:
   - **Hybrid Form (Second-Order Template Skeletons + Natural-Language Soft Predicates)**: The framework predefines 7–10 restricted second-order logic template skeletons (inspired by Metagol, such as `MR-chain`, `MR-precon`, and negated variants). Rather than enumerating a closed global vocabulary beforehand, `MLLM_kb` authors task-local natural-language predicate phrases (`PredicateDefinition`) and populates restricted AST slots inside an asynchronous `post-accumulation` sidecar tied to an exact `ExperienceRevision`.
   - **Orthogonal Dual Lifecycles & Safe Static Checks**: Natural-language `publication_state` (already implemented in Phase 2) and per-rule `rule_revision_id` `validation_state` (`provisional` / `stable` / `conflicted` / `superseded` / `deprecated`) are strictly orthogonal. Model outputs pass static arity, coarse-type, and variable-connectivity validation; **arbitrary generated code or unrestricted Prolog execution is strictly forbidden**. Sidecar failures never block or mutate the natural-language channel.
2. **Stage 5 — C-lite Deferred Symbolic Verification & Conservative Maintenance**:
   - **Source Isolation & Counterfactual VOI Gate**: Newly derived local predicates never self-certify on their source rollout. Only when an incremental merge or global `reduce`/`refine` pair could alter a maintenance decision does the counterfactual VOI (Value-of-Information) gate trigger `BindingContext` instantiation, three-valued `PredicateJudgment` (True / False / Unknown), and deterministic template `RuleEvaluation` over source-isolated historical `EvidenceCase`s.
   - **Conservative Veto Policy**: Explicit structural incompatibility or independent historical counterexamples veto automatic `MERGE`, while insufficient evidence yields `DEFER`; global consolidation cannot bypass the same maintenance veto gate.
3. **Stage 6 & Stage 3 — Controlled Runtime Evaluation, Faithful Attribution & Inter-Action Correction**:
   - **Lazy Verification & Three-Way Explanation Separation**: At inference time, lazy matching (`verify`) runs only on entries where the parent experience is `published` in the frozen `KnowledgeSnapshot` and the rule itself is `stable`. Explanations strictly separate **knowledge-source provenance** (deterministic DB tracing via `parent_revision_ids` and `source_event_refs`), **current applicability** (`PredicateJudgment` & `RuleEvaluation`), and **factual exposure logs** (`retrieved`/`exposed`, never conflated with causality).
   - **Inter-Action Correction (`Correction Point`)**: In Stage 3, swapping the decoupled `AutoController` for `HumanControllableController` leverages the existing append-only event log to pause between adjacent actions and persist `InterventionRecorded` (retaining the rejected `ActionProposal` for strong cross-rollout learning) while strictly isolating `autonomous` vs. `assisted` metrics.
4. **Phase 2 Engineering Foundations Already in Place**:
   - Action lifecycle decoupling (`ActionProposed` → `ActionCommitted` → `ToolExecutionStarted` → `ObservationRecorded`);
   - Immutable `ExperienceRevision`, immutable `parent_revision_ids` lineage, and explicit `Experience` dictionary guards rejecting unimplemented symbolic fields (`src/insrc/learning/experience.py`);
   - Content-addressed frozen `KnowledgeSnapshot`s and `CAS` transactional state transitions;
   - Three isolated stores (`RuntimeStore` / `KnowledgeStore` / `LearningStore`) with strict port boundaries.

---

## Quick Start (Offline Reproducible, No API Key Required)

### Prerequisites

- Python **3.11.x** (tested verification baseline: Windows / Python 3.11.15)
- Git and [uv](https://docs.astral.sh/uv/) **`0.12.15`**

### Installation & Offline Demos

```powershell
# 1. Install dev environment and insrc CLI from locked dependencies
uv sync --locked

# 2. Check version and minimal deterministic tool loop (sum(20, 22) -> 42)
.\.venv\Scripts\insrc.exe --version
.\.venv\Scripts\insrc.exe fake-demo --events

# 3. Durable execution & idempotent replay demo (0 tool calls on second run)
.\.venv\Scripts\insrc.exe durable-demo --store .\runs\durable-demo --events

# 4. Run Phase 2 frozen end-to-end offline baselines (v1 and C6 v2)
.\.venv\Scripts\insrc.exe baseline --store .\runs\baseline-v1
.\.venv\Scripts\insrc.exe baseline --version v2 --store .\runs\baseline-v2

# 5. Subsystem offline demos
.\.venv\Scripts\insrc.exe batch-demo --store .\runs\batch-demo --export .\runs\batch-demo-report.json
.\.venv\Scripts\insrc.exe knowledge-demo --store .\runs\knowledge-demo
.\.venv\Scripts\insrc.exe learning-demo --store .\runs\learning-demo
.\.venv\Scripts\insrc.exe accumulation-demo --store .\runs\accumulation-demo
.\.venv\Scripts\insrc.exe maintenance-demo --store .\runs\maintenance-demo
```

### Full Engineering Quality Gate

```powershell
# Runs in order: uv.lock check -> Ruff format -> Ruff lint -> mypy strict -> full pytest -> repo hygiene & offline secret scan
.\.venv\Scripts\uv.exe run --locked --offline python scripts/check.py
```

### Connecting Real Models & Isolated Python Tool Service

- General CLI workflow and knowledge-loop configuration: see [configs/README.md](configs/README.md) and the recommended template [configs/workflow.c6.example.toml](configs/workflow.c6.example.toml) (API keys are supplied solely via environment variables and never stored in config files or git);
- Sharded experiment orchestration (`insrc experiment`): see [configs/benchmarks/experiment.README.md](configs/benchmarks/experiment.README.md);
- WSL2 / Docker non-root Python tool server setup and acceptance (`code_interpreter` & `zoom`): see [deploy/python-tools/README.md](deploy/python-tools/README.md) and [configs/benchmarks/README.md](configs/benchmarks/README.md).

---

## Verification & Empirical Results Summary

### 1. Code Quality, Packaging & Resource Benchmarks (Offline Reproducible)

- **2026-12-05 Full Quality Gate (`scripts/check.py`)**: The matching product source passed the engineering acceptance `uv.lock` check, Ruff format (263 files) and lint, `mypy --strict` (262 files, zero errors), `pytest` (**2,266 passed, 1 skipped**—the single skipped case is a non-essential Windows symlink privilege check), offline `detect-secrets`, and path hygiene checks. This is the source repair acceptance, distinct from verification of this curated release tree; see the [release notes](docs/releases/2026-12-06-recovery-fixes.md).
- **2026-12-05 Clean Installation Verification**: Non-editable `wheel` and rebuilt `sdist` installs of that product source each passed **176 tests** from a copied test directory without `src`, including baseline v1/v2, CLI, recovery, historical fixtures, and scale-script regressions. These offline baselines do not validate API credentials or a live Docker service.
- **Historical C6 Memory & Disk Measurements** (not repeated as part of the repair acceptance):
  - `insrc baseline --version v2` full first run completes in `45.705 s` (same-store replay `23.429 s`, 0 new calls) with Process Peak RSS **`79,650,816 B` (~76.0 MiB)** and total store disk usage `3,578,416 B`;
  - Synthetic scaling `10 → 50 → 100` active experiences for full `maintain(batch_end)` ran in `0.57 → 2.51 → 4.63 s`; real experiment store copies measured Peak RSS `93.5–114.5 MiB` (`LearningStore` journal at `2%` of the `512 MiB` ceiling). These measurements did not test convergence to the recommended soft target `target_count = 32`.
- **Caption Cache Audit (`content-context/v1`)**: Read-only audit of real experiment logs showed cross-step/cross-trajectory duplicate `caption` calls accounted for **`51.95%` (40/77) – `69.14%` (56/81)** of all `caption` invocations and **`66.66%`–`68.18%`** of `caption` tokens. Enabling the opt-in auditable `content-context/v1` cache with `generation-cache-use` provenance lowered 5 image references in offline probing to 2 HTTP calls and 3 cache hits. The recovery fix now permits an explicitly authorized retry of the original logical task; unrelated tasks remain blocked from resending pending/unknown work.

### 2. TIR-Bench × XSkill Alignment Study & Closeout Fixes

Initial paired evaluation across a five-category subset of TIR-Bench (custom fixed split `100 train / 200 test`, `gemini-2.5-pro`, isolated `code_interpreter` only, `N = 4` rollouts/question; full breakdown, independent review caveats, and bug localization in [docs/experiments/TIR_BENCH_ALIGNMENT.md](docs/experiments/TIR_BENCH_ALIGNMENT.md)):

| Condition | Average@4 | Pass@4 | EM@4 (Aux) | Notes |
| --- | ---: | ---: | ---: | --- |
| **INSRC Condition A (Tool-only Baseline)** | **18.38** | **37.00** | 15.00 | No knowledge retrieval or injection (147 / 800 rollouts correct) |
| **INSRC Condition B (Pure-NL Knowledge Loop)** | **22.00** | **42.50** | 18.12 | 83 published Experiences + global Skill injected (176 / 800 rollouts correct) |
| **Net Knowledge Gain `Δ(B − A)`** | **+3.62** | **+5.50** | **+3.12** | Paired on identical test split; `tool_not_allowed` failures dropped from 23.5% to 15.2% (−35%) |

Event-by-event post-experiment auditing identified engineering defects in prompting, retries, H4 parsing and image input, and H3 maintenance. C1–C6 implemented corresponding changes. Historical C5 v4 real-model mini-batch checks covered selected knowledge-loop cases, including cross-batch `modify_parent`, cross-domain rejection, low-similarity filtering, and rewriting; that run recorded **0 model tool attempts**, with only a separate tool-service connectivity probe. Neither the `0.35` threshold nor prompt instructions guarantee domain relevance or leakage prevention. The [2026-12-05 recovery fixes](docs/releases/2026-12-06-recovery-fixes.md) add offline regression coverage without new real-model results. A full 200-problem post-fix rerun and symbolic-layer ablations remain pending.

---

## Repository Layout & Guides Index

```text
.
├── LICENSE                         # MIT License (Copyright (c) 2026 Liangxu Wei)
├── NOTICE                          # Upstream XSkill MIT attribution & third-party notices
├── README.md                       # English documentation (this file)
├── README.zh-CN.md                 # Simplified Chinese documentation
├── pyproject.toml                  # Project metadata, dependencies, Ruff / Mypy / Pytest config
├── uv.lock                         # Locked dependency versions & hashes
├── configs/                        # Sanitized config templates, benchmark manifests & offline fixtures
├── deploy/python-tools/            # Docker non-root Python tool service build & deployment docs
├── docs/
│   └── experiments/                # Real experiment report (TIR-Bench alignment study)
├── scripts/                        # Quality gate (check.py), hygiene scan, benchmark & verification scripts
├── src/insrc/                      # INSRC source packages (114 Python modules)
└── tests/                          # Offline unit, crash-injection, contract & packaging tests (134 modules)
```

### Guides & Documentation Index

*(Note: The detailed user guides and experiment report below are currently authored in Simplified Chinese.)*

| Document | Scope |
| --- | --- |
| [docs/experiments/TIR_BENCH_ALIGNMENT.md](docs/experiments/TIR_BENCH_ALIGNMENT.md) | TIR-Bench 200-problem × 4-rollout alignment numbers, independent review caveats & C1–C6 fixes |
| [configs/README.md](configs/README.md) | Public configuration templates, offline fixtures, credential rules & concurrency flags |
| [configs/benchmarks/README.md](configs/benchmarks/README.md) | Fixed tool-only benchmark entry (`scripts/benchmark.py`), TIR-Bench smoke setup & actor profiles |
| [configs/benchmarks/experiment.README.md](configs/benchmarks/experiment.README.md) | Sharded knowledge-loop orchestration (`insrc experiment`), recovery & epoch scoring |
| [deploy/python-tools/README.md](deploy/python-tools/README.md) | WSL2 / Docker non-root Python tool server (`code_interpreter` & `zoom`) build & verification |
| [LICENSE](LICENSE) & [NOTICE](NOTICE) | MIT License (`Copyright (c) 2026 Liangxu Wei`) & upstream XSkill MIT attribution |

---

## License & Acknowledgements

- Original source code and documentation in this repository are released under the **MIT License** ([LICENSE](LICENSE), `Copyright (c) 2026 Liangxu Wei`).
- System design and non-parametric continual learning loop organization draw methodological inspiration from [XSkill](https://github.com/XSkill-Agent/XSkill) (MIT License); provenance records and reuse boundaries are documented in [NOTICE](NOTICE). All production code, durable storage, and prompts are independently implemented.
- Third-party libraries (HTTPX, Pillow, etc.), benchmark datasets (e.g., TIR-Bench), and external model API services remain subject to their respective licenses and terms of use.
