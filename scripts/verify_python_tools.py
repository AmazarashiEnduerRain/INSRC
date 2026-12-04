"""Verify real Docker tools; no model calls or submitted-source execution on the host."""

import argparse
import base64
import io
import json
import os
import platform
import random
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import uuid4, uuid5

from PIL import Image

from insrc.domain.codec import ContractError, json_bytes, require
from insrc.domain.hashing import sha256_bytes
from insrc.durable.storage_support import safe_root
from insrc.files import write_once
from insrc.tool_server.config import ServerConfig
from insrc.tool_server.docker import DockerEngine, ExecutionUnknown, container_command, scope_label
from insrc.tool_server.service import ToolServiceCore

PROBE = """
import os, json, socket, hashlib, sys
from importlib.metadata import version
from pathlib import Path
import numpy, sympy, matplotlib, cv2, scipy, pandas, sklearn, skimage
readonly = False
try:
    Path('/opt/insrc-verification-write').write_text('probe')
except OSError:
    readonly = True
network_blocked = False
try:
    with socket.create_connection(('192.0.2.1', 9), timeout=1):
        pass
except OSError:
    network_blocked = True
counter = 40
print(json.dumps({
    'uid': os.getuid(), 'gid': os.getgid(), 'readonly': readonly,
    'python_version': sys.version.split()[0],
    'network_blocked': network_blocked,
    'interfaces': [name for _, name in socket.if_nameindex()],
    'host_canary_absent': 'INSRC_VERIFY_HOST_SECRET' not in os.environ,
    'provider_keys_absent': not any(name in os.environ for name in (
        'INSRC_MODEL_API_KEY', 'INSRC_TOOLS_API_KEY', 'INSRC_JUDGE_API_KEY', 'OPENAI_API_KEY')),
    'memory_max': Path('/sys/fs/cgroup/memory.max').read_text().strip(),
    'pids_max': Path('/sys/fs/cgroup/pids.max').read_text().strip(),
    'cpu_max': Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
    'worker_sha256': hashlib.sha256(Path('/opt/insrc-worker.py').read_bytes()).hexdigest(),
    'packages': {m.__name__: m.__version__ for m in
                 (numpy, sympy, matplotlib, cv2, scipy, pandas, sklearn, skimage)},
    'distributions': {name: version(name) for name in
        ('Pillow', 'numpy', 'matplotlib', 'sympy', 'scipy', 'pandas',
         'scikit-image', 'scikit-learn', 'opencv-python-headless')},
    'original_sizes': [list(original_image.size), list(original_image_1.size)],
}))
display(original_image.crop((0, 0, 4, 4)))
plt.plot([0, 1], [0, 1])
plt.show()
"""


class VerificationFailure(RuntimeError):
    pass


def request(
    config: ServerConfig,
    code: str,
    previous: dict[str, Any] | None = None,
    *,
    tool: str = "code_interpreter",
    images: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    run, store, generation = uuid4(), uuid4(), uuid4()
    identity = (
        {k: previous[k] for k in ("run_id", "store_id", "generation", "session_ref")}
        if previous
        else {
            "run_id": str(run),
            "store_id": str(store),
            "generation": str(generation),
            "session_ref": str(uuid5(store, f"{generation}/{run}/sandbox/session/v2")),
        }
    )
    return {
        "protocol": "insrc.tools/v2",
        "deployment_id": config.deployment_id,
        **identity,
        "call_id": str(uuid4()),
        "attempt_id": str(uuid4()),
        "input_sha256": sha256_bytes(code.encode()),
        "tool": tool,
        "arguments": {"code": code},
        "commit_event_id": str(uuid4()),
        "start_event_id": str(uuid4()),
        "images": images or [],
    }


def query(item: dict[str, Any]) -> dict[str, Any]:
    return {
        **{
            k: v
            for k, v in item.items()
            if k not in {"tool", "arguments", "commit_event_id", "start_event_id", "images"}
        },
        "query_id": str(uuid4()),
    }


def image_entry(data: bytes, producer: str | None = None) -> dict[str, Any]:
    return {
        "artifact_id": str(uuid4()),
        "media_type": "image/png",
        "sha256": sha256_bytes(data),
        "data_base64": base64.b64encode(data).decode(),
        "origin": "tool" if producer else "input",
        "producer_tool": producer,
    }


def fixture_image(size: int, color: str) -> dict[str, Any]:
    stream = io.BytesIO()
    with Image.new("RGB", (size, size), color) as image:
        image.putpixel((0, 0), (0, 255, 0))
        image.save(stream, format="PNG")
    return image_entry(stream.getvalue())


class Verification:
    def __init__(
        self,
        config: ServerConfig,
        *,
        worker_source: Path | None = None,
        requirements: Path | None = None,
        large_image: Path | None = None,
    ) -> None:
        self.config = config
        self.worker_source = worker_source or (
            Path(__file__).resolve().parents[1] / "src/insrc/tool_server/worker.py"
        )
        self.requirements = requirements or (
            Path(__file__).resolve().parents[1] / "deploy/python-tools/requirements.txt"
        )
        self.large_image = large_image
        self.checks: dict[str, bool] = {}
        self.details: dict[str, Any] = {}

    def check(self, name: str, value: bool) -> None:
        self.checks[name] = bool(value)
        if not value:
            raise VerificationFailure(name)

    def docker(self, *args: str) -> bytes:
        result = subprocess.run(
            [self.config.docker_executable, *args], capture_output=True, timeout=20, check=False
        )
        require(result.returncode == 0, "Docker verification command failed")
        require(len(result.stdout) <= 1024 * 1024, "Docker inspection output limit")
        return result.stdout

    def config_for(self, name: str, **options: Any) -> ServerConfig:
        config = replace(self.config, state_dir=str(Path(self.config.state_dir) / name), **options)
        self.details.setdefault("probe_configurations", {})[name] = {
            "scope_label": scope_label(config),
            "state_dir": config.state_dir,
            "execution_seconds": config.execution_seconds,
            "session_wall_seconds": config.session_wall_seconds,
            "memory_mib": config.memory_mib,
            "max_sessions": config.max_sessions,
            "session_recovery": config.session_recovery,
        }
        return config

    def finish(self, core: ToolServiceCore, check_name: str) -> None:
        try:
            core.close()
        finally:
            engine = cast(DockerEngine, core.engine)
            remaining = self.docker("ps", "-aq", "--filter", "label=" + scope_label(core.config))
            self.check(
                check_name,
                engine.cleanup_confirmed and not engine.sessions and not remaining.strip(),
            )

    def inspect_boundary(self, engine: DockerEngine) -> None:
        records = []
        for session in tuple(engine.sessions.values()):
            value = json.loads(self.docker("inspect", session.name))[0]
            host, cfg = value["HostConfig"], value["Config"]
            env = cfg.get("Env") or []
            names = sorted(item.split("=", 1)[0] for item in env)
            self.check("inspect_running", value["State"]["Running"])
            self.check("inspect_image_id", value["Image"] == self.config.image_id)
            self.check("inspect_no_network", host["NetworkMode"] == "none")
            self.check(
                "inspect_unprivileged", not host["Privileged"] and cfg["User"] == "65532:65532"
            )
            self.check("inspect_readonly_root", host["ReadonlyRootfs"])
            self.check("inspect_capabilities_dropped", "ALL" in host["CapDrop"])
            self.check("inspect_no_new_privileges", "no-new-privileges:true" in host["SecurityOpt"])
            self.check(
                "inspect_no_host_mounts",
                not host.get("Binds")
                and all(
                    m["Type"] == "tmpfs" and m["Destination"] in {"/tmp", "/work"}  # noqa: S108 - container mounts only
                    for m in value["Mounts"]
                ),
            )
            self.check(
                "inspect_private_tmpfs",
                set(host.get("Tmpfs") or {}) == {"/tmp", "/work"}  # noqa: S108 - container mounts only
                and all(
                    "noexec" in v and "nosuid" in v and "nodev" in v for v in host["Tmpfs"].values()
                ),
            )
            self.check(
                "inspect_resource_limits",
                host["Memory"] == self.config.memory_mib * 1024 * 1024
                and host["MemorySwap"] == host["Memory"]
                and host["NanoCpus"] == int((self.config.cpus or 0) * 1_000_000_000)
                and host["PidsLimit"] == self.config.pids_limit,
            )
            ulimits = {item["Name"]: (item["Soft"], item["Hard"]) for item in host["Ulimits"]}
            self.check(
                "inspect_ulimits",
                ulimits.get("cpu") == (self.config.cpu_seconds, self.config.cpu_seconds)
                and ulimits.get("nofile") == (128, 128),
            )
            self.check(
                "inspect_no_host_canary",
                "INSRC_VERIFY_HOST_SECRET" not in names
                and not any(os.environ["INSRC_VERIFY_HOST_SECRET"] in item for item in env),
            )
            self.check(
                "inspect_no_credentials",
                not any(
                    name in names
                    for name in (
                        "INSRC_MODEL_API_KEY",
                        "INSRC_TOOLS_API_KEY",
                        "INSRC_JUDGE_API_KEY",
                        "OPENAI_API_KEY",
                    )
                ),
            )
            records.append(
                {
                    "image_id": value["Image"],
                    "network": host["NetworkMode"],
                    "user": cfg["User"],
                    "readonly_root": host["ReadonlyRootfs"],
                    "cap_drop": host["CapDrop"],
                    "security_options": host["SecurityOpt"],
                    "memory": host["Memory"],
                    "memory_swap": host["MemorySwap"],
                    "nano_cpus": host["NanoCpus"],
                    "pids_limit": host["PidsLimit"],
                    "ulimits": host["Ulimits"],
                    "tmpfs": host["Tmpfs"],
                    "mounts": value["Mounts"],
                    "environment_names": names,
                }
            )
        self.check("inspect_two_real_sessions", len(records) == 2)
        self.details["docker_inspect"] = records

    def normal(self) -> None:
        config = self.config_for("normal")
        engine = DockerEngine(config)
        core = ToolServiceCore(config, engine)
        inputs = [fixture_image(8, "red"), fixture_image(5, "blue")]
        first = request(config, PROBE, images=inputs)
        try:
            result = core.execute(first)
            if result["status"] != "succeeded":
                failure = re.search(
                    r"Python execution failed: ([A-Za-z_][A-Za-z0-9_]{0,127}):",
                    result.get("text", ""),
                )
                self.details["controlled_probe_error_type"] = failure[1] if failure else "unknown"
            self.check("real_execution", result["status"] == "succeeded")
            observed = json.loads(result["text"])
            self.details["container_observation"] = observed
            self.check("actual_uid", observed["uid"] == 65532 and observed["gid"] == 65532)
            self.check("actual_readonly", observed["readonly"])
            self.check(
                "actual_no_network",
                observed["network_blocked"] and observed["interfaces"] == ["lo"],
            )
            self.check(
                "actual_no_credentials",
                observed["provider_keys_absent"] and observed["host_canary_absent"],
            )
            self.check(
                "actual_cgroup_limits",
                observed["memory_max"] == str(config.memory_mib * 1024 * 1024)
                and observed["pids_max"] == str(config.pids_limit)
                and observed["cpu_max"] == "100000 100000",
            )
            self.check(
                "image_matches_worker_source",
                observed["worker_sha256"] == sha256_bytes(self.worker_source.read_bytes()),
            )
            expected_packages = dict(
                line.split("==", 1)
                for line in self.requirements.read_text().splitlines()
                if line.strip() and not line.startswith("#")
            )
            self.check("exact_dependency_versions", observed["distributions"] == expected_packages)
            self.check("two_original_aliases", observed["original_sizes"] == [[8, 8], [5, 5]])
            self.check("pil_and_matplotlib_output", len(result["images"]) == 2)
            code_images = [
                image_entry(
                    base64.b64decode(item["data_base64"], validate=True), "code_interpreter"
                )
                for item in result["images"]
            ]
            with Image.open(io.BytesIO(base64.b64decode(code_images[0]["data_base64"]))) as picture:
                self.check(
                    "pil_output_pixels",
                    picture.size == (4, 4) and picture.getpixel((0, 0)) == (0, 255, 0),
                )
            mutation = request(config, "counter += 1\nprint(counter)", first)
            receipt = core.execute(mutation)
            self.check("persistent_variables", receipt["text"].strip() == "41")
            self.check("immutable_repeat", core.execute(mutation) == receipt)
            self.check("receipt_query", core.query(query(mutation))["text"].strip() == "41")
            checked = core.execute(request(config, "print(counter)", first))
            self.check("repeat_not_reexecuted", checked["text"].strip() == "41")
            zoom = request(
                config,
                "assert 'counter' not in globals()\nassert tool_image_1.size == (4, 4)\n"
                "assert original_image_1.size == (5, 5)\ndisplay(tool_image_1.resize((6, 6)))",
                first,
                tool="zoom",
                images=[*inputs, *code_images],
            )
            zoom_result = core.execute(zoom)
            self.check(
                "independent_zoom_and_code_alias",
                zoom_result["status"] == "succeeded" and len(zoom_result["images"]) == 1,
            )
            zoom_image = image_entry(
                base64.b64decode(zoom_result["images"][0]["data_base64"]), "zoom"
            )
            final = core.execute(
                request(
                    config,
                    "assert counter == 41\nassert observation_1.size == (6, 6)\n"
                    "assert tool_image_1.size == (4, 4)\nprint('aliases-ok')",
                    first,
                    images=[*inputs, *code_images, zoom_image],
                )
            )
            self.check(
                "cross_tool_image_aliases",
                final["status"] == "succeeded" and final["text"].strip() == "aliases-ok",
            )
            for name, code, size in (
                ("last_expression_image", "original_image.crop((0, 0, 3, 3))", 3),
                (
                    "saved_image_discovery",
                    "original_image.crop((0, 0, 2, 2)).save('saved-output.png')",
                    2,
                ),
            ):
                output = core.execute(request(config, code, first))
                self.check(
                    name + "_returned",
                    output["status"] == "succeeded" and len(output["images"]) == 1,
                )
                with Image.open(
                    io.BytesIO(base64.b64decode(output["images"][0]["data_base64"]))
                ) as picture:
                    self.check(name + "_dimensions", picture.size == (size, size))
            error = core.execute(
                request(config, "raise ValueError('verification-known-error' + 'x' * 10000)", first)
            )
            self.check(
                "bounded_error_details",
                error["status"] == "failed"
                and not error["images"]
                and "verification-known-error" in error["text"]
                and len(error["text"].encode()) <= 65536,
            )
            recovered = core.execute(request(config, "print(counter)", first))
            self.check(
                "known_python_error_keeps_session",
                recovered["status"] == "succeeded" and recovered["text"].strip() == "41",
            )
            self.inspect_boundary(engine)
        finally:
            self.finish(core, "normal_scope_cleaned")
        reopened_engine = DockerEngine(config)
        reopened = ToolServiceCore(config, reopened_engine)
        try:
            self.check(
                "restart_receipt_query", reopened.query(query(mutation))["text"].strip() == "41"
            )
            self.check("restart_receipt_replay", reopened.execute(mutation) == receipt)
            if config.session_recovery == "strict":
                self.check(
                    "restart_old_session_unknown",
                    reopened.execute(request(config, "print(counter)", first))["status"]
                    == "unknown",
                )
                self.check("restart_never_recreates_old_session", not reopened_engine.sessions)
            else:
                notice = request(config, "restart_probe = 999", first)
                stopped = reopened.execute(notice)
                self.check(
                    "restart_notice_without_execution",
                    stopped["status"] == "failed"
                    and "confirmed stopped" in stopped["text"]
                    and not reopened_engine.sessions,
                )
                self.check("restart_notice_replay", reopened.execute(notice) == stopped)
                fresh = reopened.execute(
                    request(
                        config,
                        "assert 'counter' not in globals()\n"
                        "assert 'restart_probe' not in globals()\n"
                        "assert original_image.size == (8, 8)\nprint('fresh')",
                        first,
                        images=inputs,
                    )
                )
                self.check(
                    "restart_fresh_session_with_originals",
                    fresh["status"] == "succeeded" and fresh["text"].strip() == "fresh",
                )
        finally:
            self.finish(reopened, "reopened_scope_cleaned")

    def timeout(self) -> None:
        config = self.config_for("timeout", execution_seconds=8)
        core = ToolServiceCore(config, DockerEngine(config))
        try:
            warmup = request(config, "print('ready')")
            self.check("timeout_warmup", core.execute(warmup)["text"].strip() == "ready")
            looping = request(config, "while True:\n    pass", warmup)
            started = time.monotonic()
            output: dict[str, Any] | None = None
            try:
                output = core.execute(looping)
                unknown = False
            except ExecutionUnknown:
                unknown = True
            elapsed = time.monotonic() - started
            self.details["timeout_elapsed_seconds"] = round(elapsed, 3)
            if config.session_recovery == "strict":
                self.check("loop_timeout_unknown", unknown and 7 <= elapsed < 20)
                self.check(
                    "timeout_query_unknown", core.query(query(looping))["status"] == "unknown"
                )
                self.check("timeout_no_reexecution", core.execute(looping)["status"] == "unknown")
            else:
                self.confirmed_stop(core, looping, output, "timeout")
                self.check("timeout_bounded", not unknown and 7 <= elapsed < 40)
                recovered = core.execute(request(config, "print('fresh-after-timeout')", warmup))
                self.check(
                    "timeout_allows_new_call",
                    recovered["status"] == "succeeded"
                    and recovered["text"].strip() == "fresh-after-timeout",
                )
        finally:
            self.finish(core, "timeout_scope_cleaned")

    def lifetime(self) -> None:
        config = self.config_for("lifetime", session_wall_seconds=12, execution_seconds=30)
        core = ToolServiceCore(config, DockerEngine(config))
        try:
            initial = request(config, "print('ready')")
            started = time.monotonic()
            self.check("lifetime_warmup", core.execute(initial)["text"].strip() == "ready")
            for _ in range(2):
                result = core.execute(
                    request(config, "import time\ntime.sleep(2)\nprint('active')", initial)
                )
                self.check("lifetime_intermediate_calls", result["text"].strip() == "active")
            waiting = request(config, "import time\ntime.sleep(30)", initial)
            output: dict[str, Any] | None = None
            try:
                output = core.execute(waiting)
                unknown = False
            except ExecutionUnknown:
                unknown = True
            elapsed = time.monotonic() - started
            self.details["absolute_lifetime_elapsed_seconds"] = round(elapsed, 3)
            if config.session_recovery == "strict":
                self.check("absolute_lifetime_not_reset", unknown and 11 <= elapsed < 16)
                self.check(
                    "lifetime_query_unknown", core.query(query(waiting))["status"] == "unknown"
                )
                self.check(
                    "expired_session_not_recreated",
                    core.execute(request(config, "print('new')", initial))["status"] == "unknown",
                )
            else:
                self.confirmed_stop(core, waiting, output, "lifetime")
                self.check("absolute_lifetime_not_extended", not unknown and 11 <= elapsed < 45)
        finally:
            self.finish(core, "lifetime_scope_cleaned")

    def confirmed_stop(
        self,
        core: ToolServiceCore,
        item: dict[str, Any],
        output: dict[str, Any] | None,
        name: str,
    ) -> None:
        self.check(
            name + "_confirmed_failure",
            output is not None
            and output["status"] == "failed"
            and "confirmed stopped" in output["text"]
            and not output["images"],
        )
        self.check(
            name + "_daemon_empty",
            not self.docker("ps", "-aq", "--filter", "label=" + scope_label(core.config)).strip(),
        )
        queried = core.query(query(item))
        queried.pop("query_id")
        self.check(name + "_query_immutable", queried == output)
        self.check(name + "_replay_immutable", core.execute(item) == output)
        self.check(name + "_replay_no_container", not cast(DockerEngine, core.engine).sessions)

    def large_images(self) -> None:
        """Exercise decoded pixels and encoded bytes independently in real workers."""
        config = self.config_for("large-images")
        core = ToolServiceCore(config, DockerEngine(config))
        buffer = io.BytesIO()
        with Image.new("L", (5000, 4000), 93) as picture:
            picture.save(buffer, format="PNG")
        images = [image_entry(buffer.getvalue()) for _ in range(4)]
        initial = request(
            config,
            "assert original_image.size == (5000, 4000)\n"
            "assert original_image_3.size == (5000, 4000)\n"
            "from pathlib import Path\n"
            "print(Path('/sys/fs/cgroup/memory.peak').read_text().strip())",
            images=images,
        )
        try:
            accepted = core.execute(initial)
            self.check("eighty_megapixels_accepted", accepted["status"] == "succeeded")
            self.details["large_image_memory_peak_bytes"] = int(accepted["text"].strip())
            repeated = core.execute(
                request(config, "print(original_image_3.getpixel((0, 0)))", initial, images=images)
            )
            self.check(
                "same_artifacts_do_not_recharge_pixels",
                repeated["status"] == "succeeded" and repeated["text"].strip() == "93",
            )
            excessive = core.execute(
                request(
                    config,
                    "raise RuntimeError('must-not-execute')",
                    initial,
                    images=[fixture_image(1, "red")],
                )
            )
            self.check(
                "cumulative_pixel_overflow_rejected_before_code",
                excessive["status"] == "failed"
                and "Image dimensions" in excessive["text"]
                and "must-not-execute" not in excessive["text"],
            )
            output = core.execute(request(config, "display(original_image)", initial))
            self.check(
                "input_pixel_extension_does_not_extend_output",
                output["status"] == "failed"
                and "Output image pixel limit" in output["text"]
                and not output["images"],
            )
        finally:
            self.finish(core, "large_images_scope_cleaned")

        config = self.config_for("large-bytes")
        core = ToolServiceCore(config, DockerEngine(config))
        try:
            # Deterministic, incompressible 9 MiB fixture, no external dataset or RNG secret.
            with Image.frombytes(
                "L",
                (3072, 3072),
                random.Random(2026).randbytes(3072 * 3072),  # noqa: S311
            ) as picture:
                buffer = io.BytesIO()
                picture.save(buffer, format="PNG")
            raw = buffer.getvalue()
            self.check(
                "byte_fixture_crosses_old_limit", 8 * 1024 * 1024 < len(raw) <= 16 * 1024 * 1024
            )
            accepted = core.execute(
                request(config, "print(original_image.size)", images=[image_entry(raw)])
            )
            self.check(
                "over_eight_mib_original_accepted",
                accepted["status"] == "succeeded" and accepted["text"].strip() == "(3072, 3072)",
            )
            self.details["large_byte_fixture"] = {"bytes": len(raw), "sha256": sha256_bytes(raw)}
            before = core.db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0]
            overflow = request(
                config,
                "raise RuntimeError('must-not-execute')",
                images=[image_entry(b"x" * (16 * 1024 * 1024 + 1))],
            )
            rejected = False
            try:
                core.execute(overflow)
            except ContractError:
                rejected = True
            self.check(
                "over_sixteen_mib_rejected_without_receipt",
                rejected
                and core.db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0] == before,
            )
            with Image.new("L", (10001, 8000), 0) as picture:
                buffer = io.BytesIO()
                picture.save(buffer, format="PNG")
            too_many_pixels = core.execute(
                request(
                    config,
                    "raise RuntimeError('must-not-execute')",
                    images=[image_entry(buffer.getvalue())],
                )
            )
            self.check(
                "single_image_pixel_overflow_rejected_before_code",
                too_many_pixels["status"] == "failed"
                and (
                    "DecompressionBomb" in too_many_pixels["text"]
                    or "Image dimensions" in too_many_pixels["text"]
                )
                and "must-not-execute" not in too_many_pixels["text"],
            )
        finally:
            self.finish(core, "large_bytes_scope_cleaned")

        if self.large_image is not None:
            config = self.config_for("external-image")
            core = ToolServiceCore(config, DockerEngine(config))
            try:
                with self.large_image.open("rb") as stream:
                    raw = stream.read(16 * 1024 * 1024 + 1)
                require(0 < len(raw) <= 16 * 1024 * 1024, "External original byte limit")
                with Image.open(io.BytesIO(raw)) as picture:
                    size, media = picture.size, Image.MIME[picture.format or ""]
                item = image_entry(raw)
                item["media_type"] = media
                output = core.execute(request(config, "print(original_image.size)", images=[item]))
                self.check(
                    "external_original_dimensions_preserved",
                    output["status"] == "succeeded" and output["text"].strip() == str(size),
                )
                self.details["external_original"] = {
                    "bytes": len(raw),
                    "sha256": sha256_bytes(raw),
                    "size": list(size),
                }
            finally:
                self.finish(core, "external_original_scope_cleaned")

    def concurrency(self) -> None:
        config = self.config_for("concurrency")
        core = ToolServiceCore(config, DockerEngine(config))
        try:
            origins = [
                request(config, "counter = 0\nprint('ready')") for _ in range(config.max_sessions)
            ]
            for item in origins:
                self.check("concurrent_warmup", core.execute(item)["status"] == "succeeded")
            engine = cast(DockerEngine, core.engine)
            names = sorted(session.name for session in engine.sessions.values())
            barrier = threading.Barrier(config.max_sessions + 1)
            calls = [
                request(config, "import time\ntime.sleep(5)\ncounter += 1\nprint(counter)", item)
                for item in origins
            ]

            def run(item: dict[str, Any]) -> dict[str, Any]:
                barrier.wait(timeout=10)
                return core.execute(item)

            with ThreadPoolExecutor(max_workers=config.max_sessions) as pool:
                futures = [pool.submit(run, item) for item in calls]
                barrier.wait(timeout=10)
                deadline = time.monotonic() + 3
                busy = 0
                while time.monotonic() < deadline:
                    with core.lock:
                        busy = len(core.busy)
                    if busy == config.max_sessions:
                        break
                    time.sleep(0.01)
                self.check("all_execution_slots_active", busy == config.max_sessions)
                self.check(
                    "concurrent_duplicate_is_pending", core.execute(calls[0])["status"] == "pending"
                )
                with core.lock:
                    receipt_count = core.db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0]
                for name, item in (
                    ("busy_session", request(config, "counter += 100", origins[0])),
                    ("extra_session", request(config, "raise RuntimeError('must-not-execute')")),
                ):
                    rejected = False
                    try:
                        core.execute(item)
                    except ContractError:
                        rejected = True
                    self.check(name + "_rejected_before_execution", rejected)
                with core.lock:
                    self.check(
                        "capacity_rejections_create_no_receipts",
                        core.db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0]
                        == receipt_count,
                    )
                outputs = [future.result(timeout=30) for future in futures]
            self.check(
                "all_parallel_calls_complete",
                all(
                    item["status"] == "succeeded" and item["text"].strip() == "1"
                    for item in outputs
                ),
            )
            self.check(
                "busy_containers_not_evicted",
                names == sorted(session.name for session in engine.sessions.values()),
            )
            for item, output in zip(calls, outputs, strict=True):
                self.check("concurrent_receipt_replay", core.execute(item) == output)
                queried = core.query(query(item))
                queried.pop("query_id")
                self.check("concurrent_receipt_query", queried == output)
            self.details["concurrency"] = {
                "execution_slots": config.max_sessions,
                "simultaneously_busy": busy,
            }
        finally:
            self.finish(core, "concurrency_scope_cleaned")

    def orphan_cleanup(self) -> None:
        config = self.config_for("orphan")
        foreign = self.config_for("foreign")
        names: list[str] = []
        try:
            for item in (config, foreign):
                name = "insrc-verify-orphan-" + uuid4().hex
                argv = container_command(item, name)
                argv[argv.index("-i")] = "-d"
                argv[-2:] = ["-c", "import time; time.sleep(120)"]
                names.append(name)
                self.docker(*argv[1:])
                self.check(
                    "orphan_fixture_running",
                    json.loads(self.docker("inspect", name))[0]["State"]["Running"],
                )
            core = ToolServiceCore(config, DockerEngine(config))
            try:
                present = self.docker(
                    "ps", "-aq", "--filter", "name=^/" + names[0] + "$", "--no-trunc"
                ).strip()
                self.check("owned_scope_orphan_removed", not present)
                self.check(
                    "foreign_scope_preserved",
                    json.loads(self.docker("inspect", names[1]))[0]["State"]["Running"],
                )
            finally:
                self.finish(core, "owned_orphan_scope_cleaned")
        finally:
            cleaned = True
            for name in names:
                try:
                    subprocess.run(
                        [self.config.docker_executable, "rm", "--force", name],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=20,
                        check=False,
                    )
                    remaining = self.docker(
                        "ps", "-aq", "--filter", "name=^/" + name + "$", "--no-trunc"
                    )
                    cleaned = cleaned and not remaining.strip()
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    cleaned = False
            self.check("orphan_fixture_cleanup", cleaned)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-id", required=True)
    parser.add_argument(
        "--state-dir", type=Path, required=True, help="New absolute local directory"
    )
    parser.add_argument("--output", type=Path, required=True, help="New evidence JSON file")
    parser.add_argument("--profile", choices=("legacy", "confirmed-reset/v1"), default="legacy")
    parser.add_argument("--memory-mib", type=int)
    parser.add_argument("--max-sessions", type=int, default=4)
    parser.add_argument(
        "--worker-source", type=Path, help="Frozen worker file copied into the image"
    )
    parser.add_argument("--requirements", type=Path, help="Frozen worker dependency versions")
    parser.add_argument(
        "--large-image", type=Path, help="Optional original benchmark image; never written"
    )
    args = parser.parse_args(argv)
    try:
        require(sys.platform == "linux", "Run verification inside Linux/WSL")
        state, output = args.state_dir.absolute(), args.output.absolute()
        safe_root(state)
        safe_root(output)
        require(
            args.state_dir.is_absolute() and not state.exists() and not output.exists(),
            "Fresh state directory and evidence path required",
        )
        config = ServerConfig(
            deployment_id="verification-" + uuid4().hex,
            state_dir=str(state),
            image_id=args.image_id,
            cpus=1.0,
            session_recovery="strict" if args.profile == "legacy" else args.profile,
            memory_mib=args.memory_mib
            if args.memory_mib is not None
            else (512 if args.profile == "legacy" else 2048),
            pids_limit=64 if args.profile == "legacy" else 32,
            max_sessions=args.max_sessions,
        )
        require(config.max_sessions >= 2, "Verification needs independent code and zoom sessions")
        verify = Verification(
            config,
            worker_source=args.worker_source,
            requirements=args.requirements,
            large_image=args.large_image,
        )
        worker_hash = sha256_bytes(verify.worker_source.read_bytes())
        requirements_hash = sha256_bytes(verify.requirements.read_bytes())
        server = json.loads(verify.docker("version", "--format", "{{json .Server}}"))
        require(
            verify.docker("image", "inspect", config.image_id, "--format", "{{.Id}}")
            .decode()
            .strip()
            == config.image_id,
            "Existing local image required",
        )
        state.mkdir(parents=True)
        os.environ["INSRC_VERIFY_HOST_SECRET"] = uuid4().hex
        report: dict[str, Any] = {
            "schema_version": "insrc.python-tools-verification/v1"
            if args.profile == "legacy"
            else "insrc.python-tools-verification/v2",
            "verifier_sha256": sha256_bytes(Path(__file__).read_bytes()),
            "started_at": datetime.now(UTC).isoformat(),
            "image_id": config.image_id,
            "profile": args.profile,
            "configuration": {
                "session_recovery": config.session_recovery,
                "session_mode": config.session_mode,
                "memory_mib": config.memory_mib,
                "max_sessions": config.max_sessions,
                "cpus": config.cpus,
                "cpu_seconds": config.cpu_seconds,
                "pids_limit": config.pids_limit,
            },
            "expected_worker_sha256": worker_hash,
            "expected_requirements_sha256": requirements_hash,
            "coordinator_files": {
                name: {"path": str(path), "sha256": sha256_bytes(path.read_bytes())}
                for name in ("config", "docker", "service")
                for path in [Path(str(sys.modules["insrc.tool_server." + name].__file__))]
            },
            "environment": {
                "platform": platform.system(),
                "kernel": platform.release(),
                "python": platform.python_version(),
                "docker": {k: server.get(k) for k in ("Version", "ApiVersion", "Os", "Arch")},
            },
            "real_containers": True,
            "model_calls": 0,
            "limits_notice": "Controlled execution checks; arbitrary worker output remains untrusted.",
        }
        groups: dict[str, str] = {}
        cases: tuple[tuple[str, Callable[[], None]], ...] = (
            ("normal", verify.normal),
            ("timeout", verify.timeout),
            ("absolute_lifetime", verify.lifetime),
            ("orphan_cleanup", verify.orphan_cleanup),
        )
        if args.profile == "confirmed-reset/v1":
            cases += (("large_images", verify.large_images), ("concurrency", verify.concurrency))
        for name, run in cases:
            try:
                run()
                groups[name] = "passed"
            except Exception as error:
                groups[name] = type(error).__name__
            print(name + ": " + groups[name], flush=True)
        report.update(
            checks=verify.checks,
            details=verify.details,
            groups=groups,
            passed=all(value == "passed" for value in groups.values())
            and all(verify.checks.values()),
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        write_once(output, json_bytes(report))
        return 0 if report["passed"] else 1
    except (ContractError, OSError, ValueError, subprocess.TimeoutExpired):
        print(
            "Verification setup or evidence publication failed; no raw inputs printed.",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
