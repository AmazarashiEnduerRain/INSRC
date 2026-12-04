"""Operator entrypoint: python -m insrc.tool_server --config /absolute/server.json."""

import argparse
from pathlib import Path

from insrc.adapters.http import credential
from insrc.domain.codec import require
from insrc.tool_server.config import load_server_config
from insrc.tool_server.docker import DockerEngine
from insrc.tool_server.http import ToolHTTPServer
from insrc.tool_server.service import ToolServiceCore


def main() -> int:
    parser = argparse.ArgumentParser(description="INSRC isolated Python tool service")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    try:
        config = load_server_config(args.config)
        token = credential(config.api_key_env)
        require(
            token is not None and len(token) >= 32,
            "Service bearer token must contain at least 32 characters",
        )
        assert token is not None  # noqa: S101 - validated above
        core = ToolServiceCore(config, DockerEngine(config))
        try:
            with ToolHTTPServer(core, token) as server:
                print(
                    "INSRC isolated tool service listening on configured loopback endpoint",
                    flush=True,
                )
                try:
                    server.serve_forever(poll_interval=0.2)
                except KeyboardInterrupt:
                    pass
        finally:
            core.close()
        return 0
    except Exception:
        print(
            "Tool service failed; check deployment configuration, credentials and isolation availability"
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
