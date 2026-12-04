"""Immutable receipts and session ownership around the Docker execution boundary."""

import base64
import sqlite3
import threading
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID, uuid5

from insrc.domain.codec import compact_json, require
from insrc.domain.hashing import sha256_bytes, sha256_text
from insrc.durable.storage_support import StoreOwner, safe_path
from insrc.tool_server.config import ServerConfig
from insrc.tool_server.docker import ExecutionStopped

IDENTITY = {
    "protocol",
    "deployment_id",
    "run_id",
    "call_id",
    "attempt_id",
    "input_sha256",
    "session_ref",
}
EXTRA = {"tool", "arguments", "commit_event_id", "start_event_id", "images"}


def stopped_output(reason: str) -> dict[str, Any]:
    detail = (
        "The execution deadline was exceeded. "
        if reason == "execution_timeout"
        else "The Python session was lost or retired. "
    )
    return {
        "status": "failed",
        "text": detail
        + "The isolated sandbox has been confirmed stopped. Partial execution results are "
        "unavailable and its variables/files have been discarded. The previous code will not "
        "be replayed. Your next new tool call starts a fresh session with the original images "
        "and previously saved image artifacts; redefine any needed variables.",
        "images": [],
    }


class Engine(Protocol):
    def start_owned(self, root: Path) -> None: ...
    def execute(self, key: str, payload: dict[str, Any]) -> dict[str, Any]: ...
    def close_session(self, key: str) -> None: ...
    def close(self) -> None: ...


def _uuid(value: object) -> UUID:
    require(type(value) is str, "Identifier must be string")
    parsed = UUID(str(value))
    require(parsed.int != 0 and str(parsed) == value, "Canonical identifier required")
    return parsed


def identity(request: dict[str, Any], deployment: str, *, query: bool) -> dict[str, Any]:
    require(type(request) is dict, "Request object required")
    fields = IDENTITY | (
        {"store_id", "generation"} if request.get("protocol") == "insrc.tools/v2" else set()
    )
    require(request.get("protocol") in {"insrc.tools/v1", "insrc.tools/v2"}, "Tool protocol")
    require(set(request) == fields | ({"query_id"} if query else EXTRA), "Request fields")
    require(request["deployment_id"] == deployment, "Foreign deployment")
    run = _uuid(request["run_id"])
    for key in ("call_id", "attempt_id", "session_ref"):
        _uuid(request[key])
    if "store_id" in fields:
        store, generation = _uuid(request["store_id"]), _uuid(request["generation"])
        session = uuid5(store, f"{generation}/{run}/sandbox/session/v2")
    else:
        session = uuid5(run, "sandbox/session/v1")
    require(str(session) == request["session_ref"], "Foreign session namespace")
    digest = request["input_sha256"]
    require(
        type(digest) is str and len(digest) == 64 and all(x in "0123456789abcdef" for x in digest),
        "Input digest required",
    )
    if query:
        _uuid(request["query_id"])
    return {key: request[key] for key in sorted(fields)}


def _execution_key(values: dict[str, Any]) -> str:
    # Mutable asserted fingerprints/session refs cannot create a second execution under
    # an existing call/attempt. Their original values remain bound in the receipt.
    return sha256_text(
        compact_json({k: v for k, v in values.items() if k not in {"input_sha256", "session_ref"}})
    )


def validate_execution(request: dict[str, Any]) -> None:
    for field in ("commit_event_id", "start_event_id"):
        _uuid(request[field])
    require(request["tool"] in {"code_interpreter", "zoom"}, "Unsupported service tool")
    arguments = request["arguments"]
    require(type(arguments) is dict and set(arguments) == {"code"}, "Python argument fields")
    require(
        type(arguments["code"]) is str and 0 < len(arguments["code"]) <= 32768, "Code size limit"
    )
    images = request["images"]
    require(type(images) is list and len(images) <= 64, "Image count limit")
    seen: set[str] = set()
    total = 0
    for image in images:
        require(
            type(image) is dict
            and {"artifact_id", "media_type", "sha256", "data_base64"}
            <= image.keys()
            <= {"artifact_id", "media_type", "sha256", "data_base64", "origin", "producer_tool"},
            "Image fields",
        )
        _uuid(image["artifact_id"])
        require(image["artifact_id"] not in seen, "Duplicate input image")
        seen.add(image["artifact_id"])
        require(
            image["media_type"] in {"image/png", "image/jpeg", "image/webp"}, "Image media type"
        )
        require(
            type(image["data_base64"]) is str
            and len(image["data_base64"]) <= 4 * ((16 * 1024 * 1024 + 2) // 3),
            "Encoded image limit",
        )
        data = base64.b64decode(image["data_base64"], validate=True)
        total += len(data)
        require(len(data) <= 16 * 1024 * 1024 and total <= 16 * 1024 * 1024, "Decoded image budget")
        require(sha256_bytes(data) == image["sha256"], "Image content hash")
        require(image.get("origin", "input") in {"input", "tool"}, "Image origin")
        require(
            image.get("producer_tool")
            in {None, "code_interpreter", "zoom", "image_search", "visit"},
            "Image producer",
        )


class ToolServiceCore:
    def __init__(self, config: ServerConfig, engine: Engine) -> None:
        self.config, self.engine = config, engine
        self.owner = StoreOwner(Path(config.state_dir))
        self.lock = threading.RLock()
        self.busy: set[str] = set()
        self.failed = False
        try:
            self.db = sqlite3.connect(
                safe_path(self.owner.root, self.owner.root / "receipts.sqlite"),
                check_same_thread=False,
            )
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.executescript(
                "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT NOT NULL);"
                "CREATE TABLE IF NOT EXISTS sessions (key TEXT PRIMARY KEY,status TEXT NOT NULL);"
                "CREATE TABLE IF NOT EXISTS receipts (key TEXT PRIMARY KEY,identity_json TEXT NOT NULL,"
                "payload_sha256 TEXT NOT NULL,session_key TEXT NOT NULL,status TEXT NOT NULL,output_json TEXT);"
            )
            policy = compact_json(
                {
                    "deployment": config.deployment_id,
                    "image": config.image_id,
                    "mode": config.session_mode,
                    "timeout": config.execution_seconds,
                    "memory": config.memory_mib,
                    "cpus": config.cpus,
                    "pids": config.pids_limit,
                    "cpu_seconds": config.cpu_seconds,
                    "session_wall_seconds": config.session_wall_seconds,
                    **(
                        {"session_recovery": config.session_recovery}
                        if config.session_recovery != "strict"
                        else {}
                    ),
                }
            )
            old = self.db.execute("SELECT value FROM metadata WHERE key='policy'").fetchone()
            require(old is None or old[0] == policy, "Existing deployment configuration changed")
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('policy',?)", (policy,))
                self.db.execute("UPDATE sessions SET status='lost'")
                self.db.execute("UPDATE receipts SET status='unknown' WHERE status='pending'")
            self.engine.start_owned(self.owner.root)
            if config.session_recovery == "confirmed-reset/v1":
                require(callable(getattr(engine, "reset_session", None)), "Reset-capable engine")
                # start_owned proves the entire owned scope is empty. Only now
                # can abandoned attempts be resolved as stopped failures.
                with self.db:
                    self.db.execute("UPDATE sessions SET status='reset_notice'")
                    self.db.execute(
                        "UPDATE sessions SET status='reset_ready' WHERE key IN "
                        "(SELECT session_key FROM receipts WHERE status='unknown')"
                    )
                    self.db.execute(
                        "UPDATE receipts SET status='failed',output_json=? WHERE status='unknown'",
                        (compact_json(stopped_output("service_restart")),),
                    )
        except BaseException:
            if hasattr(self, "db"):
                self.db.close()
            self.owner.close()
            raise

    def execute(self, request: dict[str, Any]) -> dict[str, Any]:
        values = identity(request, self.config.deployment_id, query=False)
        validate_execution(request)
        key, encoded = _execution_key(values), compact_json(values)
        payload_hash = sha256_text(compact_json(request))
        namespace = {
            k: v for k, v in values.items() if k not in {"call_id", "attempt_id", "input_sha256"}
        }
        if self.config.session_mode == "per_tool":
            namespace["tool"] = request["tool"]
        session_key = sha256_text(compact_json(namespace))
        with self.lock:
            self.owner.check()
            require(not self.failed, "Service persistence unavailable; restart required")
            existing = self.db.execute(
                "SELECT identity_json,payload_sha256,status,output_json FROM receipts WHERE key=?",
                (key,),
            ).fetchone()
            if existing:
                require(
                    existing[0] == encoded and existing[1] == payload_hash,
                    "Changed execution request",
                )
                return self._reply(values, existing[2], existing[3])
            state = self.db.execute(
                "SELECT status FROM sessions WHERE key=?", (session_key,)
            ).fetchone()
            notice = False
            if state and state[0] != "active":
                if self.config.session_recovery == "strict":
                    return dict(values, status="unknown")
                self._reset_session(session_key)
                notice = state[0] != "reset_ready"
            require(session_key not in self.busy, "Session already executing")
            count = self.db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0]
            require(count < self.config.max_receipts, "Receipt capacity reached")
            pages = self.db.execute("PRAGMA page_count").fetchone()[0]
            size = self.db.execute("PRAGMA page_size").fetchone()[0]
            require(
                pages * size + (len(self.busy) + 1) * 16 * 1024 * 1024
                <= self.config.max_state_mib * 1024 * 1024,
                "Receipt storage capacity reached",
            )
            active = self.db.execute(
                "SELECT COUNT(*) FROM sessions WHERE status='active'"
            ).fetchone()[0]
            if (
                not notice
                and (state is None or state[0] != "active")
                and active >= self.config.max_sessions
            ):
                candidates = self.db.execute(
                    "SELECT key FROM sessions WHERE status='active' ORDER BY rowid"
                ).fetchall()
                victim = next((row[0] for row in candidates if row[0] not in self.busy), None)
                require(victim is not None, "All sessions are executing")
                assert isinstance(victim, str)  # noqa: S101 - checked SQLite key
                self.engine.close_session(victim)
                with self.db:
                    self.db.execute("UPDATE sessions SET status='lost' WHERE key=?", (victim,))
            with self.db:
                if notice:
                    output = stopped_output("session_lost")
                    self.db.execute(
                        "INSERT INTO receipts VALUES (?,?,?,?,?,?)",
                        (key, encoded, payload_hash, session_key, "failed", compact_json(output)),
                    )
                    self.db.execute(
                        "UPDATE sessions SET status='reset_ready' WHERE key=?", (session_key,)
                    )
                    return dict(values, **output)
                self.db.execute(
                    "INSERT OR IGNORE INTO sessions VALUES (?,'active')", (session_key,)
                )
                self.db.execute("UPDATE sessions SET status='active' WHERE key=?", (session_key,))
                self.db.execute(
                    "INSERT INTO receipts VALUES (?,?,?,?,?,NULL)",
                    (key, encoded, payload_hash, session_key, "pending"),
                )
            self.busy.add(session_key)
        try:
            stopped = False
            try:
                output = self.engine.execute(
                    session_key,
                    {
                        "tool": request["tool"],
                        "code": request["arguments"]["code"],
                        "images": request["images"],
                    },
                )
            except ExecutionStopped as error:
                require(self.config.session_recovery == "confirmed-reset/v1", "Recovery policy")
                output, stopped = stopped_output(str(error)), True
            self._validate_output(output)
            status = output["status"]
            serialized = compact_json(output)
            with self.lock, self.db:
                self.db.execute(
                    "UPDATE receipts SET status=?,output_json=? WHERE key=?",
                    (status, serialized, key),
                )
                if stopped:
                    self.db.execute(
                        "UPDATE sessions SET status='reset_ready' WHERE key=?", (session_key,)
                    )
                self.busy.discard(session_key)
        except BaseException as error:
            # Includes external cancellation/process boundary; execution is never inferred absent.
            try:
                self.engine.close_session(session_key)
                with self.lock, self.db:
                    self.db.execute("UPDATE receipts SET status='unknown' WHERE key=?", (key,))
                    self.db.execute("UPDATE sessions SET status='lost' WHERE key=?", (session_key,))
            except BaseException:
                self.failed = True
                raise
            finally:
                if isinstance(error, sqlite3.Error):
                    self.failed = True
                with self.lock:
                    self.busy.discard(session_key)
            raise
        return dict(values, **output)

    def _reset_session(self, key: str) -> None:
        reset = getattr(self.engine, "reset_session", None)
        if not callable(reset):
            raise ValueError("Reset-capable engine required")
        reset(key)

    @staticmethod
    def _validate_output(output: dict[str, Any]) -> None:
        require(
            type(output) is dict and set(output) == {"status", "text", "images"},
            "Worker output fields",
        )
        require(output["status"] in {"succeeded", "failed"}, "Worker terminal status")
        require(
            type(output["text"]) is str and len(output["text"].encode()) <= 65536,
            "Output text limit",
        )
        require(type(output["images"]) is list and len(output["images"]) <= 8, "Output image count")
        require(
            output["status"] != "failed" or not output["images"],
            "Failed code cannot publish images",
        )
        total = 0
        for image in output["images"]:
            require(type(image) is dict and set(image) == {"data_base64"}, "Output image fields")
            require(type(image["data_base64"]) is str, "Encoded output image")
            data = base64.b64decode(image["data_base64"], validate=True)
            total += len(data)
            require(len(data) <= 2 * 1024 * 1024 and total <= 8 * 1024 * 1024, "Output image bytes")

    @staticmethod
    def _reply(values: dict[str, Any], status: str, output: str | None) -> dict[str, Any]:
        from insrc.domain.codec import strict_json

        return (
            dict(values, **strict_json(output, 16 * 1024 * 1024))
            if output is not None
            else dict(values, status=status)
        )

    def query(self, request: dict[str, Any]) -> dict[str, Any]:
        values = identity(request, self.config.deployment_id, query=True)
        with self.lock:
            self.owner.check()
            row = self.db.execute(
                "SELECT identity_json,status,output_json FROM receipts WHERE key=?",
                (_execution_key(values),),
            ).fetchone()
            if row is None:
                result = dict(values, status="unknown")
            else:
                require(row[0] == compact_json(values), "Changed query identity")
                result = self._reply(
                    values, "unknown" if self.failed and row[1] == "pending" else row[1], row[2]
                )
            return dict(result, query_id=request["query_id"])

    def close(self) -> None:
        self.engine.close()
        with self.lock:
            self.db.close()
            self.owner.close()
