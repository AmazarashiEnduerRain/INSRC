"""Strict local TOML configuration; only environment variable names may identify credentials."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from insrc.adapters.http import credential
from insrc.adapters.interaction import LEGACY, TIR_PROFILES, prompt_version
from insrc.adapters.openai_compatible import ModelConfig
from insrc.adapters.tool_service import ToolServiceConfig, service_specs
from insrc.domain.codec import ContractError, require
from insrc.domain.contracts import RunConfig


@dataclass(frozen=True)
class AdapterConfig:
    model: ModelConfig
    run: RunConfig
    tools: ToolServiceConfig | None = None
    interaction_profile: str = LEGACY


def load_config(path: Path) -> AdapterConfig:
    try:
        with path.open("rb") as stream:
            data = stream.read(65537)
        require(len(data) <= 65536, "Configuration byte limit")
        document = tomllib.loads(data.decode("utf-8"))
        require(
            {"model", "run"} <= document.keys() <= {"model", "run", "tools", "interaction"},
            "Configuration sections",
        )
        model = ModelConfig(**document["model"])
        options = dict(document["run"])
        allowed = options.get("allowed_tools", [])
        require(type(allowed) is list, "Tool allowlist must be array")
        options["allowed_tools"] = tuple(allowed)
        run = RunConfig(**options)
        interaction = document.get("interaction", {})
        require(type(interaction) is dict and set(interaction) <= {"profile"}, "Interaction fields")
        profile = interaction.get("profile", LEGACY)
        prompt_version(profile)
        if profile in TIR_PROFILES:
            require(
                run.allowed_tools == ("code_interpreter",) and run.max_tool_calls == 1,
                "TIR interaction requires only code_interpreter and one call per action",
            )
            require(
                model.parallel_tool_calls is not True, "TIR profile disables parallel tool calls"
            )
        require(
            1 <= run.max_steps <= 64
            and 1 <= run.max_tool_calls <= 16
            and 0 < run.model_timeout_seconds <= 300
            and 0 < run.tool_timeout_seconds <= 300,
            "Run budget exceeds adapter profile",
        )
        tools = ToolServiceConfig(**document["tools"]) if "tools" in document else None
        external = tuple(name for name in run.allowed_tools if name != "sum")
        require(not external or tools is not None, "External tool service configuration required")
        if tools is not None:
            service_specs(external, tools)
        return AdapterConfig(model, run, tools, profile)
    except (OSError, UnicodeError, ValueError, TypeError, KeyError):
        raise ContractError("Invalid local adapter configuration") from None


def check_credentials(config: AdapterConfig) -> None:
    credential(config.model.api_key_env)
    if config.tools is not None:
        credential(config.tools.api_key_env)
