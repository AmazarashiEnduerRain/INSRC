"""Command discovery for the engineering skeleton."""

import argparse
import asyncio
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from insrc import __version__
from insrc.demo import run_demo
from insrc.domain.codec import ContractError, require, to_data
from insrc.durable.demo import run_durable_demo
from insrc.durable.storage_support import StoreError


def main(argv: Sequence[str] | None = None) -> int:
    """Show package information or run the deterministic fake slice."""
    parser = argparse.ArgumentParser(
        prog="insrc",
        description="INSRC local runtime: durable text/image runs with explicit adapters.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")
    demo = commands.add_parser(
        "fake-demo", help="run deterministic sum(20,22) without network or credentials"
    )
    demo.add_argument(
        "--events", action="store_true", help="include the complete in-memory event sequence"
    )
    durable = commands.add_parser(
        "durable-demo", help="persist a synthetic sum run in an explicit local store"
    )
    durable.add_argument(
        "--store",
        type=Path,
        required=True,
        help="local runtime directory; uses bounded fake profile",
    )
    durable.add_argument(
        "--recover",
        action="store_true",
        help="explicitly attempt bounded reconciliation of unknown outcomes",
    )
    durable.add_argument(
        "--events", action="store_true", help="include the bounded demo event history"
    )
    run = commands.add_parser("run", help="run or resume using an explicit local adapter config")
    run.add_argument(
        "--config", type=Path, required=True, help="local TOML; credentials via env only"
    )
    run.add_argument(
        "--store", type=Path, required=True, help="local adapter-profile runtime store"
    )
    run.add_argument("--question", help="new text/visual question")
    run.add_argument(
        "--image", type=Path, action="append", default=[], help="input image; repeatable"
    )
    run.add_argument(
        "--resume", type=UUID, help="resume an existing run; do not resend question/images"
    )
    run.add_argument("--recover", action="store_true", help="explicit bounded tool reconciliation")
    batch = commands.add_parser("batch", help="evaluate a versioned input manifest")
    batch.add_argument("--manifest", type=Path, required=True)
    batch.add_argument("--config", type=Path, required=True, help="actor TOML configuration")
    batch.add_argument("--judge-config", type=Path, help="separate primary/fallback judge TOML")
    batch.add_argument("--store", type=Path, required=True)
    batch.add_argument("--resume", action="store_true", help="explicitly resume a cancelled job")
    batch.add_argument(
        "--recover", action="store_true", help="explicit bounded tool reconciliation"
    )
    batch.add_argument("--export", type=Path, help="immutable report including ground truth")
    batch_demo = commands.add_parser(
        "batch-demo", help="offline evaluation with exact-text baseline"
    )
    batch_demo.add_argument("--store", type=Path, required=True)
    batch_demo.add_argument("--resume", action="store_true")
    batch_demo.add_argument(
        "--export", type=Path, help="immutable report including fixture ground truth"
    )
    for batch_command in (batch, batch_demo):
        batch_command.add_argument(
            "--workers",
            type=int,
            help="explicit bounded concurrency; omitted uses serial scheduling",
        )
        batch_command.add_argument("--queue-capacity", type=int, default=16)
        batch_command.add_argument(
            "--foreground-slots",
            type=int,
            help="reserved foreground capacity; defaults to 1 with multiple workers, otherwise 0",
        )
        batch_command.add_argument(
            "--foreground-sample", action="append", default=[], help="foreground external task ID"
        )
    status = commands.add_parser("job-status", help="check canonical job state without model calls")
    status.add_argument("--store", type=Path, required=True)
    export = commands.add_parser("job-export", help="export a checked job; includes ground truth")
    export.add_argument("--store", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    knowledge_demo = commands.add_parser(
        "knowledge-demo", help="offline immutable knowledge lifecycle example"
    )
    knowledge_demo.add_argument("--store", type=Path, required=True)
    learning_demo = commands.add_parser(
        "learning-demo", help="offline trajectory, Skill and actor knowledge injection example"
    )
    learning_demo.add_argument("--store", type=Path, required=True)
    accumulation_demo = commands.add_parser(
        "accumulation-demo", help="offline multimodal accumulation into textual candidates"
    )
    accumulation_demo.add_argument("--store", type=Path, required=True)
    maintenance_demo = commands.add_parser(
        "maintenance-demo", help="offline four-arm Experience maintenance comparison"
    )
    maintenance_demo.add_argument("--store", type=Path, required=True)
    workflow = commands.add_parser(
        "workflow", help="execute a versioned inference or knowledge operation"
    )
    workflow.add_argument("--config", type=Path, required=True, help="explicit workflow TOML")
    workflow.add_argument("--request", type=Path, required=True, help="versioned operation JSON")
    workflow.add_argument("--store", type=Path, required=True)
    workflow.add_argument("--dry-run", action="store_true", help="validate without writes or calls")
    workflow.add_argument(
        "--resume", action="store_true", help="resume the same immutable operation"
    )
    workflow.add_argument(
        "--recover", action="store_true", help="bounded tool reconciliation during inference resume"
    )
    baseline = commands.add_parser("baseline", help="run a frozen offline stage 2 baseline")
    baseline.add_argument("--store", type=Path, required=True)
    baseline.add_argument(
        "--version",
        choices=("v1", "v2"),
        default="v1",
        dest="baseline_version",
        help="baseline contract version (default: v1)",
    )
    from insrc.experiments.cli import configure_parser as configure_experiment
    from insrc.experiments.cli import execute as execute_experiment

    configure_experiment(
        commands.add_parser("experiment", help="prepare and run knowledge experiments")
    )
    args = parser.parse_args(argv)
    if args.command == "experiment":
        return execute_experiment(args)
    if args.command in {"workflow", "baseline"}:
        from insrc.learning.embeddings import EmbeddingError
        from insrc.workflow.application import WorkflowResumeError

        try:
            if args.command == "workflow":
                from insrc.workflow.application import run_workflow

                workflow_result = asyncio.run(
                    run_workflow(
                        args.store,
                        args.config,
                        args.request,
                        dry_run=args.dry_run,
                        resume=args.resume,
                        recover=args.recover,
                    )
                )
            else:
                if args.baseline_version == "v2":
                    from insrc.baseline_v2 import run_baseline_v2

                    workflow_result = asyncio.run(run_baseline_v2(args.store))
                else:
                    from insrc.baseline import run_baseline

                    workflow_result = asyncio.run(run_baseline(args.store))
        except WorkflowResumeError as error:
            print(
                json.dumps(
                    {
                        "error": error.code,
                        "hint": (
                            "Use --resume with the same operation, inputs and configuration. "
                            "A completed result is immutable; a deliberate new attempt needs a new operation_id."
                            if error.code == "workflow_resume_required"
                            else "Restore the original inputs/configuration to resume, or create a new operation_id."
                        ),
                    }
                )
            )
            return 2
        except StoreError as error:
            print(json.dumps({"error": error.code}))
            return 2
        except EmbeddingError as error:
            print(json.dumps({"error": error.code}))
            return 2
        except (ContractError, OSError, sqlite3.DatabaseError):
            print(json.dumps({"error": "workflow_input_configuration_or_storage_invalid"}))
            return 2
        except KeyboardInterrupt:
            print(json.dumps({"error": "cancelled"}))
            return 130
        print(json.dumps(workflow_result, ensure_ascii=False, sort_keys=True))
        return 0 if workflow_result["status"] in {"completed", "dry_run"} else 2
    if args.command == "maintenance-demo":
        from insrc.learning.maintenance_demo import run_maintenance_demo

        try:
            maintenance_result = asyncio.run(run_maintenance_demo(args.store))
        except StoreError as error:
            print(json.dumps({"error": error.code}))
            return 2
        except (ContractError, OSError, sqlite3.DatabaseError):
            print(json.dumps({"error": "maintenance_input_or_storage_invalid"}))
            return 2
        print(json.dumps(maintenance_result, ensure_ascii=True, sort_keys=True))
        return 0
    if args.command == "accumulation-demo":
        from insrc.learning.accumulation_demo import run_accumulation_demo

        try:
            accumulation_result = asyncio.run(run_accumulation_demo(args.store))
        except StoreError as error:
            print(json.dumps({"error": error.code}))
            return 2
        except (ContractError, OSError, sqlite3.DatabaseError):
            print(json.dumps({"error": "accumulation_input_or_storage_invalid"}))
            return 2
        print(json.dumps(accumulation_result, ensure_ascii=True, sort_keys=True))
        return 0
    if args.command == "learning-demo":
        from insrc.learning.demo import run_learning_demo

        try:
            learning_result = asyncio.run(run_learning_demo(args.store))
        except StoreError as error:
            print(json.dumps({"error": error.code}))
            return 2
        except (ContractError, OSError, sqlite3.DatabaseError):
            print(json.dumps({"error": "learning_input_or_storage_invalid"}))
            return 2
        print(json.dumps(learning_result, ensure_ascii=True, sort_keys=True))
        return 0
    if args.command == "knowledge-demo":
        from insrc.knowledge.demo import run_knowledge_demo

        try:
            knowledge_result = run_knowledge_demo(args.store)
        except StoreError as error:
            print(json.dumps({"error": error.code}))
            return 2
        except (ContractError, OSError, sqlite3.DatabaseError):
            print(json.dumps({"error": "knowledge_input_or_storage_invalid"}))
            return 2
        print(json.dumps(knowledge_result, ensure_ascii=True, sort_keys=True))
        return 0
    if args.command in {"batch", "batch-demo", "job-status", "job-export"}:
        from insrc.evaluation.application import inspect_job, run_batch, run_batch_demo
        from insrc.evaluation.pool import PoolConfig

        try:
            schedule = None
            if args.command in {"batch", "batch-demo"}:
                require(
                    args.workers is not None
                    or (
                        args.queue_capacity == 16
                        and args.foreground_slots is None
                        and not args.foreground_sample
                    ),
                    "Scheduling options require explicit workers",
                )
                if args.workers is not None:
                    schedule = PoolConfig(
                        workers=args.workers,
                        queue_capacity=args.queue_capacity,
                        foreground_slots=(
                            args.foreground_slots
                            if args.foreground_slots is not None
                            else int(args.workers > 1)
                        ),
                    )
            if args.command == "batch":
                document = asyncio.run(
                    run_batch(
                        args.store,
                        args.manifest,
                        args.config,
                        args.judge_config,
                        resume=args.resume,
                        recover=args.recover,
                        output=args.export,
                        schedule=schedule,
                        foreground_sample_ids=tuple(args.foreground_sample),
                    )
                )
            elif args.command == "batch-demo":
                document = asyncio.run(
                    run_batch_demo(
                        args.store,
                        resume=args.resume,
                        output=args.export,
                        schedule=schedule,
                        foreground_sample_ids=tuple(args.foreground_sample),
                    )
                )
            else:
                document = inspect_job(
                    args.store, args.output if args.command == "job-export" else None
                )
        except (ContractError, OSError, sqlite3.DatabaseError):
            print(json.dumps({"error": "job_input_configuration_or_storage_invalid"}))
            return 2
        except StoreError as error:
            print(json.dumps({"error": error.code}))
            return 2
        except KeyboardInterrupt:
            print(json.dumps({"error": "cancelled"}))
            return 130
        print(json.dumps(document, ensure_ascii=False, sort_keys=True))
        return (
            0
            if document["status"] == "completed"
            else (130 if document["status"] == "cancelled" else 2)
        )
    if args.command == "run":
        from insrc.adapters.application import run_local

        try:
            document = asyncio.run(
                run_local(
                    args.store,
                    args.config,
                    question=args.question,
                    images=tuple(args.image),
                    resume=args.resume,
                    recover=args.recover,
                )
            )
        except (ContractError, OSError):
            print(json.dumps({"error": "adapter_input_or_configuration_invalid"}))
            return 2
        except StoreError as error:
            print(json.dumps({"error": error.code}))
            return 2
        except KeyboardInterrupt:
            print(json.dumps({"error": "cancelled"}))
            return 130
        print(json.dumps(document, ensure_ascii=False, sort_keys=True))
        return (
            0
            if document["status"] == "completed"
            else (3 if document["status"] == "recovery_blocked" else 2)
        )
    if args.command == "durable-demo":
        try:
            document = asyncio.run(
                run_durable_demo(args.store, recover=args.recover, events=args.events)
            )
        except StoreError as error:
            print(json.dumps({"error": error.code}))
            return 2
        print(json.dumps(document, ensure_ascii=False, sort_keys=True))
        return 3 if document["status"] == "recovery_blocked" else 0
    if args.command == "fake-demo":
        result, events = asyncio.run(run_demo())
        output: dict[str, object] = {"result": to_data(result)}
        if args.events:
            output["events"] = [to_data(event) for event in events]
        print(json.dumps(output, ensure_ascii=False, sort_keys=True))
        return 0
    parser.print_help()
    return 0
