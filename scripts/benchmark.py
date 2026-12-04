"""Fixed XSkill-format benchmark preparation and tool-only evaluation entry point."""

import argparse
import asyncio
import sys
from pathlib import Path

from insrc.adapters.config import load_config
from insrc.domain.codec import ContractError, json_bytes, require, to_data
from insrc.domain.hashing import sha256_text
from insrc.durable.storage_support import StoreError
from insrc.evaluation.application import actor_identity, read_judges, read_local, run_batch
from insrc.evaluation.benchmark import prepare_benchmark, read_selection, verify_prepared
from insrc.evaluation.pool import PoolConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Verify source hashes and freeze selected samples"
    )
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--image-root", type=Path, required=True)
    prepare.add_argument("--selection", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--dry-run", action="store_true")
    run = commands.add_parser("run", help="Run frozen samples; no retrieval or knowledge writes")
    run.add_argument("--prepared", type=Path, required=True)
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--judge-config", type=Path, required=True)
    run.add_argument("--store", type=Path, required=True)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--queue-capacity", type=int, default=16)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--recover", action="store_true")
    run.add_argument("--export", type=Path)
    run.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare_benchmark(
                args.source,
                args.image_root,
                args.output,
                read_selection(args.selection),
                dry_run=args.dry_run,
            )
        else:
            selection, _, receipt = verify_prepared(args.prepared)
            read_local(args.config, 65536)
            config = load_config(args.config)
            judges = read_judges(args.judge_config)
            require(bool(judges), "Explicit judge required")
            require(
                all(judge.kind == "openai-compatible" for judge in judges),
                "Semantic benchmark judge required",
            )
            require("code_interpreter" in config.run.allowed_tools, "Real tool profile required")
            schedule = PoolConfig(
                workers=args.workers, queue_capacity=args.queue_capacity, foreground_slots=0
            )
            identity = actor_identity(config, namespaced=True)
            metadata: dict[str, object] = {
                "benchmark": receipt,
                "purpose": selection.purpose,
                "profile": "tool-only/v1",
                "actor_identity_sha256": sha256_text(identity),
                "run_config": to_data(config.run),
                "schedule": to_data(schedule),
                "judge_versions": [judge.version for judge in judges],
            }
            if args.dry_run:
                result = {**metadata, "status": "validated"}
            else:
                result = {
                    **metadata,
                    **asyncio.run(
                        run_batch(
                            args.store,
                            args.prepared / "job.json",
                            args.config,
                            args.judge_config,
                            resume=args.resume,
                            recover=args.recover,
                            output=args.export,
                            schedule=schedule,
                        )
                    ),
                }
        print(json_bytes(result).decode())
        return 0 if result["status"] in {"prepared", "validated", "completed"} else 2
    except (ContractError, StoreError, OSError, UnicodeError):
        print(
            "Benchmark operation failed validation or local I/O; no raw inputs printed.",
            file=sys.stderr,
        )
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
