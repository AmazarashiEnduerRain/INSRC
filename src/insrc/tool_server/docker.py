"""Docker is the execution boundary; no host Python eval/exec or shell interpolation."""

import json
import queue
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from insrc.domain.codec import compact_json, require, strict_json
from insrc.domain.hashing import sha256_text
from insrc.tool_server.config import ServerConfig

MAX_WIRE = 48 * 1024 * 1024
MAX_REPLY = 16 * 1024 * 1024


class ExecutionUnknown(RuntimeError):
    """The execution or persistent session can no longer be confirmed."""


class ExecutionStopped(RuntimeError):
    """The sandbox is confirmed absent; partial execution has been discarded."""


def scope_label(config: ServerConfig) -> str:
    scope = sha256_text(
        compact_json(
            {
                "state_dir": str(Path(config.state_dir).absolute()),
                "deployment_id": config.deployment_id,
            }
        )
    )
    return "insrc.tool-service.scope=" + scope


def container_command(config: ServerConfig, name: str) -> list[str]:
    quota = ["--cpus", str(config.cpus)] if config.cpus is not None else []
    return [
        config.docker_executable,
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--label",
        scope_label(config),
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--user",
        "65532:65532",
        "--memory",
        f"{config.memory_mib}m",
        "--memory-swap",
        f"{config.memory_mib}m",
        *quota,
        "--pids-limit",
        str(config.pids_limit),
        "--ulimit",
        "nofile=128:128",
        "--ulimit",
        f"cpu={config.cpu_seconds}:{config.cpu_seconds}",
        "--workdir",
        "/work",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,noexec,size=64m,uid=65532,gid=65532,mode=700",  # noqa: S108 - private container tmpfs
        "--tmpfs",
        "/work:rw,nosuid,nodev,noexec,size=128m,uid=65532,gid=65532,mode=700",
        "--entrypoint",
        "python",
        config.image_id,
        "-u",
        "/opt/insrc-worker.py",
    ]


@dataclass
class _Session:
    process: subprocess.Popen[bytes]
    name: str
    replies: queue.Queue[bytes | None]
    reader: threading.Thread
    stop: threading.Event = field(default_factory=threading.Event)
    closed: threading.Event = field(default_factory=threading.Event)


class DockerEngine:
    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.sessions: dict[str, _Session] = {}
        self.closing: dict[str, _Session] = {}
        self._lock = threading.RLock()
        self.cleanup_confirmed = True
        self.owned = False
        self.lost: set[str] = set()
        self.confirmed_stopped: set[str] = set()

    def start_owned(self, root: Path) -> None:
        """Called only after the coordinator holds the deployment's StoreOwner lock."""
        require(
            not self.owned and root == Path(self.config.state_dir).absolute(), "Service ownership"
        )
        listing = [
            self.config.docker_executable,
            "ps",
            "-aq",
            "--no-trunc",
            "--filter",
            "label=" + scope_label(self.config),
        ]
        try:
            result = subprocess.run(listing, capture_output=True, timeout=10, check=False)  # noqa: S603
            require(result.returncode == 0, "Docker scope lookup failed")
            identifiers = result.stdout.decode("ascii").split()
            require(
                len(identifiers) <= self.config.max_receipts
                and all(re.fullmatch(r"[0-9a-f]{64}", value) for value in identifiers),
                "Invalid Docker scope listing",
            )
            for identifier in identifiers:
                removed = subprocess.run(  # noqa: S603 - immutable ID from exact deployment scope
                    [self.config.docker_executable, "rm", "--force", identifier],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                    check=False,
                )
                require(removed.returncode == 0, "Previous deployment container cleanup failed")
            confirmed = subprocess.run(listing, capture_output=True, timeout=10, check=False)  # noqa: S603
            require(
                confirmed.returncode == 0 and not confirmed.stdout.strip(), "Docker scope not empty"
            )
            self.owned = True
        except (ValueError, OSError, subprocess.TimeoutExpired):
            self.cleanup_confirmed = False
            raise ExecutionUnknown("startup_cleanup_unconfirmed") from None

    def _start(self, key: str) -> _Session:
        require(self.cleanup_confirmed, "Previous container cleanup unconfirmed; restart required")
        require(self.owned, "Coordinator must acquire deployment ownership first")
        require(
            len(self.sessions) + len(self.closing) < self.config.max_sessions, "Container capacity"
        )
        name = "insrc-python-" + uuid4().hex
        process = subprocess.Popen(  # noqa: S603 - fixed argv; explicit Docker boundary.
            container_command(self.config, name),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        replies: queue.Queue[bytes | None] = queue.Queue(maxsize=2)

        def read() -> None:
            assert process.stdout is not None  # noqa: S101 - internal Popen invariant
            try:
                while True:
                    line = process.stdout.readline(MAX_REPLY + 2)
                    if not line or len(line) > MAX_REPLY or not line.endswith(b"\n"):
                        replies.put_nowait(None)
                        return
                    replies.put_nowait(line)
            except (OSError, queue.Full):
                # A hostile/broken worker cannot grow an unbounded output queue.
                return

        reader = threading.Thread(target=read, daemon=True)
        session = _Session(process, name, replies, reader)
        self.sessions[key] = session
        reader.start()

        def expire() -> None:
            # Absolute lifetime never changes after creation, even when hostile
            # code forges a syntactically valid reply and keeps running afterward.
            if not session.stop.wait(self.config.session_wall_seconds):
                self._close_session(key, expected=session)

        threading.Thread(target=expire, daemon=True).start()
        return session

    def execute(self, key: str, payload: dict[str, Any]) -> dict[str, Any]:
        while True:
            with self._lock:
                closing = self.closing.get(key)
                if closing is None:
                    if key in self.lost or not self.cleanup_confirmed:
                        if (
                            self.config.session_recovery == "confirmed-reset/v1"
                            and key in self.confirmed_stopped
                            and self.cleanup_confirmed
                        ):
                            raise ExecutionStopped("session_lost")
                        raise ExecutionUnknown("session_or_cleanup_lost")
                    session = self.sessions.get(key) or self._start(key)
                    break
            if not self._wait_closed(closing):
                raise ExecutionUnknown("session_or_cleanup_lost")
        token = uuid4().hex
        request = (
            json.dumps({**payload, "request_token": token}, ensure_ascii=True).encode() + b"\n"
        )
        if len(request) > MAX_WIRE:
            raise ExecutionUnknown("request_limit")
        try:
            if session.process.poll() is not None or session.process.stdin is None:
                raise ExecutionUnknown("session_lost")
            # Writing a bounded large request must share the execution deadline. A worker
            # that stops consuming stdin must not block the HTTP worker indefinitely.
            sent: queue.Queue[BaseException | None] = queue.Queue(maxsize=1)

            def write() -> None:
                try:
                    assert session.process.stdin is not None  # noqa: S101
                    session.process.stdin.write(request)
                    session.process.stdin.flush()
                    sent.put_nowait(None)
                except BaseException as error:
                    sent.put_nowait(error)

            threading.Thread(target=write, daemon=True).start()
            import time

            deadline = time.monotonic() + self.config.execution_seconds
            error = sent.get(timeout=self.config.execution_seconds)
            if error is not None:
                raise ExecutionUnknown("session_lost")
            reply = session.replies.get(timeout=max(0.001, deadline - time.monotonic()))
            if reply is None:
                raise ExecutionUnknown("worker_output_lost")
            value = strict_json(reply.decode("utf-8"), MAX_REPLY)
            require(
                type(value) is dict and value.get("request_token") == token,
                "Invalid worker identity",
            )
            require(
                set(value) == {"request_token", "status", "text", "images"},
                "Invalid worker response",
            )
            require(value["status"] in {"succeeded", "failed"}, "Invalid worker status")
            require(
                type(value["text"]) is str and len(value["text"].encode()) <= 65536,
                "Worker text limit",
            )
            require(
                type(value["images"]) is list and len(value["images"]) <= 8, "Worker image limit"
            )
            return {k: v for k, v in value.items() if k != "request_token"}
        except (OSError, ValueError, queue.Empty, ExecutionUnknown) as error:
            self.close_session(key)
            if (
                self.config.session_recovery == "confirmed-reset/v1"
                and key in self.confirmed_stopped
                and self.cleanup_confirmed
            ):
                reason = "execution_timeout" if isinstance(error, queue.Empty) else "session_lost"
                raise ExecutionStopped(reason) from error
            raise ExecutionUnknown("execution_or_session_unknown") from error

    def close_session(self, key: str) -> None:
        self._close_session(key)

    def _close_session(self, key: str, expected: _Session | None = None) -> None:
        with self._lock:
            if expected is not None and self.sessions.get(key) is not expected:
                return
            pending = self.closing.get(key)
            session = None if pending is not None else self.sessions.pop(key, None)
            self.lost.add(key)
            if session is not None:
                self.closing[key] = session
        if pending is not None:
            self._wait_closed(pending)
            return
        if session is None:
            return
        try:
            self._dispose_session(key, session)
        except BaseException:
            with self._lock:
                self.cleanup_confirmed = False
            raise
        finally:
            with self._lock:
                self.closing.pop(key, None)
                session.closed.set()

    def _wait_closed(self, session: _Session) -> bool:
        # The lifetime timer and an in-flight execute may observe the same exit.
        # Wait for the owner's rm + daemon absence check, not just process exit.
        # No global lock is held while Docker or another session is executing.
        if not session.closed.wait(30):
            with self._lock:
                self.cleanup_confirmed = False
            return False
        return True

    def _dispose_session(self, key: str, session: _Session) -> None:
        session.stop.set()
        try:
            subprocess.run(  # noqa: S603 - generated container name; never a user argument.
                [self.config.docker_executable, "rm", "--force", session.name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            # Even rm exit=0 is followed by a daemon absence check. Killing the
            # client process alone says nothing about the container's lifetime.
            check = subprocess.run(  # noqa: S603
                [
                    self.config.docker_executable,
                    "ps",
                    "-aq",
                    "--filter",
                    f"name=^/{session.name}$",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            absent = check.returncode == 0 and not check.stdout.strip()
            with self._lock:
                self.cleanup_confirmed = self.cleanup_confirmed and absent
                if absent:
                    self.confirmed_stopped.add(key)
        except (OSError, subprocess.TimeoutExpired):
            with self._lock:
                self.cleanup_confirmed = False
        if session.process.poll() is None:
            session.process.kill()
        try:
            session.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        for stream in (session.process.stdin, session.process.stdout):
            if stream is not None:
                stream.close()
        session.reader.join(timeout=1)

    def reset_session(self, key: str) -> None:
        """Authorize a future fresh sandbox, never replay the previous request."""
        with self._lock:
            require(
                self.config.session_recovery == "confirmed-reset/v1"
                and self.owned
                and self.cleanup_confirmed
                and key not in self.sessions
                and key not in self.closing
                and (key not in self.lost or key in self.confirmed_stopped),
                "Sandbox termination is not confirmed",
            )
            self.lost.discard(key)
            self.confirmed_stopped.discard(key)

    def close(self) -> None:
        with self._lock:
            keys = tuple(set(self.sessions) | set(self.closing))
        for key in keys:
            self.close_session(key)
