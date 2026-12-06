# Interrupted maintenance fixtures

These synthetic SQLite journal dumps capture a successful generation immediately
before creation of `text-mutation-input`. No real model, credentials, benchmark
data or historical user store was used.

- `v1.json`, `v2.json`, `v3.json`: maintenance implementation from commit
  `0e0d547`, with the corresponding policy and its original neighborhood schedule.
- `v4.json`, `v3-lineage.json`: maintenance implementation from commit `44bf30a`,
  with the then unversioned lineage schedule and V4 or V3 policy respectively.

Only the maintenance module was loaded from the recorded commit; its supporting
modules and synthetic test Gateway/Embedding came from the review workspace.
Each file records that module's SHA-256, fixed wall clock, operation/scope IDs,
and complete bounded database dumps. Every model budget is one call. Recovery
must reuse that result without another model request and retain the exact old
maintenance input identity. Earlier crash windows use an unchanged journal prefix.
For an unversioned V3 job with no persisted route selection yet, recovery uses
the original V3 neighborhood schedule; no model execution has occurred at that
point. Once a lineage selection/unit exists it is authoritative. Newly created
jobs carry an explicit profile and no longer have this ambiguity.

The tests reconstruct these dumps in private temporary directories and require
neither Git nor the old source module at runtime. The original audit evidence is
kept separately and is never overwritten by these fixtures.
