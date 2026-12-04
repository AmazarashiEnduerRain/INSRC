"""Operator-owned deployment configuration, separate from model tool arguments."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

from insrc.domain.codec import Contract, ContractError, require, strict_json


@dataclass(frozen=True, kw_only=True)
class ServerConfig(Contract):
    deployment_id: str
    state_dir: str
    image_id: str
    api_key_env: str = "INSRC_TOOLS_API_KEY"
    host: str = "127.0.0.1"
    port: int = 8091
    docker_executable: str = "docker"
    session_mode: str = "per_tool"
    session_recovery: str = "strict"
    max_sessions: int = 4
    execution_seconds: float = 30.0
    session_wall_seconds: float = 600.0
    memory_mib: int = 512
    cpus: float | None = 1.0
    cpu_seconds: int = 120
    pids_limit: int = 64
    max_receipts: int = 4096
    max_state_mib: int = 512

    def validate(self) -> None:
        require(0 < len(self.deployment_id) <= 128, "Deployment identity required")
        require(bool(self.state_dir) and bool(self.docker_executable), "Deployment paths required")
        require(
            re.fullmatch(r"sha256:[0-9a-f]{64}", self.image_id) is not None,
            "Immutable local Docker image ID required",
        )
        require(
            re.fullmatch(r"[A-Z][A-Z0-9_]{0,127}", self.api_key_env) is not None,
            "Credential environment name required",
        )
        require(self.host in {"127.0.0.1", "::1"}, "Service must bind loopback")
        require(1024 <= self.port <= 65535, "Invalid service port")
        require(self.session_mode in {"shared", "per_tool"}, "Session policy")
        require(
            self.session_recovery in {"strict", "confirmed-reset/v1"}, "Session recovery policy"
        )
        require(
            1 <= self.max_sessions <= 16 and 1 <= self.max_receipts <= 65536, "Service capacity"
        )
        require(
            math.isfinite(self.execution_seconds) and 1 <= self.execution_seconds <= 300,
            "Execution timeout",
        )
        require(
            math.isfinite(self.session_wall_seconds) and 1 <= self.session_wall_seconds <= 3600,
            "Absolute session wall lifetime",
        )
        require(
            128 <= self.memory_mib <= 4096 and 16 <= self.pids_limit <= 256,
            "Container resource bounds",
        )
        require(
            self.cpus is None or (math.isfinite(self.cpus) and 0.25 <= self.cpus <= 8), "CPU quota"
        )
        require(1 <= self.cpu_seconds <= 3600, "Cumulative per-process CPU time bound")
        require(32 <= self.max_state_mib <= 4096, "Receipt storage capacity")


def load_server_config(path: Path) -> ServerConfig:
    try:
        with path.open("rb") as stream:
            data = stream.read(65537)
        require(len(data) <= 65536, "Configuration size")
        value = strict_json(data.decode("utf-8"), 65536)
        require(type(value) is dict, "Configuration object")
        config = ServerConfig(**value)
        require(Path(config.state_dir).is_absolute(), "Absolute state directory required")
        return config
    except (OSError, UnicodeError, TypeError, ValueError):
        raise ContractError("Invalid tool service configuration") from None
