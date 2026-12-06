# Recovery and validation fixes — 2026-12-06

This release incorporates six fixes accepted on 2026-12-05. They address recovery, compatibility, error reporting, and offline validation; they do not add real-model evaluation results.

| Fix | Result |
| --- | --- |
| F1 — Caption cache recovery | An explicitly authorized retry can resume the original logical task after an unknown result. A historical unknown no longer blocks reuse after successful recovery. Other tasks cannot reuse that authorization; attempt and budget limits remain in force. |
| F2 — Historical maintenance recovery | New inputs record `incremental_profile = published-parent-frontier/v1`. Existing inputs keep their original bytes and saved unit/selection route, member order, and successful generations. Recovery covers interruption between storing and binding a unit and rejects conflicting inputs. |
| F3 — Valid candidate ancestry | Candidate traversal and capacity estimation stop at the current published parent, so a valid linear revision chain is not rejected for including an older candidate ancestor. Sibling conflicts remain subject to superseded/CAS checks. |
| F4 — HTTP error deadlines | A known non-200 status survives failure to read or close the optional diagnostic response. Diagnostic reading is bounded by 0.25 seconds and a quarter of the remaining deadline; cleanup is also bounded. External cancellation still propagates. |
| F5 — Baseline v2 correctness | The frozen baseline checks requested, completed, scored, and correct counts, missing/unanswered/unknown scores, and run status. A completed but wrong answer fails this baseline; general evaluation completion semantics are unchanged. |
| F6 — Current process RSS | Linux current RSS comes from `/proc/self/status`; unavailable measurements are `null`. Peak RSS remains separate. Windows Working Set behavior is unchanged. |

The update changes five product modules, adds four test files and synthetic historical fixtures, and extends two existing test files. It leaves dependencies, SQLite DDL, frozen prompts, model configuration, and baseline contracts/fixtures unchanged. The [maintenance fixture notes](../../tests/fixtures/maintenance-upgrade/README.md) describe provenance and limits; replay does not require old Git commits or source trees. The fixtures contain no real task data, credentials, or user databases.

For old unversioned V3 tasks without a saved selection or unit, identical request bytes cannot identify the original orchestration version. No model call has occurred at that point, so recovery uses the original V3 neighbor route. Saved route evidence takes precedence when present; the explicit profile removes this ambiguity for new tasks. Recovery does not reset deadlines, committed results, or retry authorization requirements.

## Verification provenance

- **2026-12-05 source repair acceptance:** the matching product source passed the full quality gate: **2,266 passed, 1 skipped**, Ruff formatting/lint, strict mypy, lock validation, and repository hygiene/secret checks. The skip was the optional Windows symlink privilege test.
- **2026-12-05 independent installation acceptance:** non-editable wheel and rebuilt sdist installations each passed **176 tests**, including baseline, CLI, recovery, historical fixtures, and scale-script coverage, from copied test directories without `src`.
- Those results describe the development source acceptance. Verification of the curated release tree is recorded separately below; its packaging metadata, licenses, and public documentation are deliberately retained.

### 2026-12-06 curated release verification

- The offline lock check, Ruff format check (**263 files**), Ruff lint, and strict mypy (**262 files**) passed.
- The curated release tree passed **176 offline regression tests** under an editable installation: 11 baseline v2 tests and 165 tests across the other 12 selected files. No real external API calls were made. This is a release-tree regression run, not a repeat of the 2026-12-05 independent wheel/sdist installation tests or the full 2,266-test suite.
- The 17 synchronized source, test, and fixture files match the accepted source bytes. The 39 protected public configuration, deployment, licensing, and lock files are unchanged; the packaging manifest only adds this release note.
- Wheel and sdist builds passed. The wheel includes `LICENSE` and `NOTICE`, and the five changed product modules match the source. The sdist includes all 17 synchronized files and this note, with no local configuration, runtime stores, or private stage documents.

## Evidence boundaries

- Offline baselines verify deterministic fixtures; they do not verify API credentials or a live Docker deployment.
- The recommended `min_similarity = 0.35` can filter some low-similarity retrievals. It cannot guarantee domain relevance. Prompt instructions to avoid irrelevant rewrites or answer leakage are model instructions, not deterministic enforcement.
- `target_count = 32` remains a recommended soft target with unverified convergence. Historical scale measurements used no target and do not establish compression to 32.
- Historical C5 v4 recorded **0 model tool attempts**. Its separate HTTP 401 service probe established connectivity, not model tool execution. Its selected knowledge-loop checks are not a full post-fix TIR-Bench rerun.
- A total token-spend difference between experiments of different sizes, including the historical `94.21%` figure, is not a controlled same-task efficiency gain. Existing paired TIR-Bench scores remain historical observations, not new results from these fixes.

See the [TIR-Bench report](../experiments/TIR_BENCH_ALIGNMENT.md) for the original evaluation and its limitations. Historical development evidence remains preserved separately; this public note does not redistribute private logs, runtime stores, or local configuration.
