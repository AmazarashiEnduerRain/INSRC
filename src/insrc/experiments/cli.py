"""Shared package and script entry point for bounded knowledge experiments."""

import argparse
import asyncio
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from insrc.domain.codec import ContractError, json_bytes
from insrc.durable.storage_support import StoreError
from insrc.experiments.application import run_experiment
from insrc.experiments.manifest import (
    TERMINAL_PARTIAL_POLICY,
    prepare_experiment_source,
    read_experiment_selection,
)
from insrc.learning.embeddings import EmbeddingError
from insrc.workflow.application import WorkflowResumeError


def configure_parser(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="experiment_command", required=True)
    prepare = commands.add_parser("prepare", help="freeze a large selection into bounded shards")
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--image-root", type=Path, required=True)
    prepare.add_argument("--selection", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--dry-run", action="store_true")
    for phase, help_text in (
        ("train", "run ordered rollout, assessment, learning and publication stages"),
        ("evaluate", "resume the trained experiment and infer evaluation samples"),
        ("resample", "record an explicit new attempt for a failed pre-learning batch"),
        ("evaluate-scored", "infer under a fixed knowledge epoch and durably judge answers"),
        ("score", "judge existing evaluation runs without actor calls"),
        ("report", "recompute metrics and usage from durable evidence without model calls"),
        ("audit-usage", "audit retained usage before or after training without model calls"),
    ):
        command = commands.add_parser(phase, help=help_text)
        command.add_argument(
            "--prepared",
            type=Path,
            action="append",
            required=True,
            help="verified shard directory; repeat in fixed order, training before evaluation",
        )
        command.add_argument("--config", type=Path, required=True, help="workflow TOML")
        command.add_argument("--store", type=Path, required=True)
        command.add_argument("--batch-size", type=int, default=8)
        command.add_argument("--workers", type=int, default=1)
        command.add_argument("--queue-capacity", type=int, default=16)
        command.add_argument(
            "--publication-policy",
            default="publish-or-explicit-unchanged",
            choices=("publish-or-explicit-unchanged", "no-publish"),
        )
        command.add_argument(
            "--partial-policy",
            default="stop",
            choices=("stop", "accept-partial", TERMINAL_PARTIAL_POLICY),
            help="frozen policy; terminal-partial learns completed runs in a fully settled batch",
        )
        command.add_argument("--max-batch-attempts", type=int, default=3)
        command.add_argument(
            "--resume",
            action="store_true",
            help="required for an existing experiment and every phase except initial train",
        )
        command.add_argument("--recover", action="store_true", help="bounded tool reconciliation")
        command.add_argument(
            "--dry-run", action="store_true", help="validate inputs without calls or writes"
        )
        command.add_argument("--export", type=Path, help="directory for immutable report-ID files")
        if phase == "resample":
            command.add_argument("--batch-index", type=int, required=True)
            command.add_argument("--from-attempt", type=int, required=True)
            command.add_argument("--reason", required=True)
        if phase in {"evaluate-scored", "score", "report"}:
            command.add_argument("--judge-config", type=Path, required=True, help="test judge TOML")
            command.add_argument(
                "--scoring-name", default="primary", help="immutable named scoring campaign"
            )


def execute(args: argparse.Namespace) -> int:
    try:
        if args.experiment_command == "prepare":
            result = prepare_experiment_source(
                args.source,
                args.image_root,
                args.output,
                read_experiment_selection(args.selection),
                dry_run=args.dry_run,
            )
        else:
            result = asyncio.run(
                run_experiment(
                    args.store,
                    args.config,
                    tuple(args.prepared),
                    phase=args.experiment_command,
                    resume=args.resume,
                    recover=args.recover,
                    dry_run=args.dry_run,
                    output=args.export,
                    batch_size=args.batch_size,
                    workers=args.workers,
                    queue_capacity=args.queue_capacity,
                    publication_policy=args.publication_policy,
                    partial_policy=args.partial_policy,
                    max_batch_attempts=args.max_batch_attempts,
                    batch_index=getattr(args, "batch_index", None),
                    from_attempt=getattr(args, "from_attempt", None),
                    reason=getattr(args, "reason", None),
                    judge_config_path=getattr(args, "judge_config", None),
                    scoring_name=getattr(args, "scoring_name", "primary"),
                )
            )
    except WorkflowResumeError:
        print(json_bytes({"error": "experiment_workflow_resume_required_or_mismatched"}).decode())
        return 2
    except (StoreError, EmbeddingError):
        print(json_bytes({"error": "experiment_storage_or_embedding_error"}).decode())
        return 2
    except (ContractError, OSError, UnicodeError, sqlite3.DatabaseError):
        print(json_bytes({"error": "experiment_input_configuration_or_storage_invalid"}).decode())
        return 2
    except KeyboardInterrupt:
        print(json_bytes({"error": "cancelled"}).decode())
        return 130
    print(json_bytes(result).decode())
    if result.get("status") == "completed" and result.get("failed_rollouts", 0):
        return 2
    return (
        0
        if result.get("status") in {"prepared", "validated", "ready", "completed", "resampled"}
        else 2
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="insrc experiment", description=__doc__)
    configure_parser(parser)
    return execute(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
