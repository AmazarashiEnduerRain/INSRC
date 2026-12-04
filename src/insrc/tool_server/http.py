"""Authenticated loopback-only HTTP boundary with bounded concurrent requests."""

import hmac
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from insrc.domain.codec import ContractError, json_bytes, strict_json
from insrc.tool_server.docker import MAX_WIRE, ExecutionUnknown
from insrc.tool_server.service import ToolServiceCore, identity


class ToolHTTPServer(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True

    def __init__(self, core: ToolServiceCore, token: str) -> None:
        if core.config.host == "::1":
            self.address_family = socket.AF_INET6
        self.core, self.token = core, token
        self.slots = threading.BoundedSemaphore(core.config.max_sessions + 4)
        super().__init__((core.config.host, core.config.port), ToolHandler)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        # Never log request bodies, tokens, tracebacks or model-generated source.
        pass


class ToolHandler(BaseHTTPRequestHandler):
    server: ToolHTTPServer
    protocol_version = "HTTP/1.0"

    def setup(self) -> None:
        self.request.settimeout(10)
        super().setup()

    def log_message(self, _format: str, *_args: Any) -> None:
        pass

    def _reply(self, status: int, document: dict[str, Any]) -> None:
        body = json_bytes(document)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        authorizations = self.headers.get_all("Authorization", [])
        if len(authorizations) != 1 or not hmac.compare_digest(
            authorizations[0].encode("utf-8"), ("Bearer " + self.server.token).encode("ascii")
        ):
            self._reply(401, {"error": "authentication_required"})
            return
        if self.path not in {"/execute", "/query"}:
            self._reply(404, {"error": "unknown_endpoint"})
            return
        try:
            lengths = self.headers.get_all("Content-Length", [])
            if (
                len(lengths) != 1
                or not lengths[0].isascii()
                or not lengths[0].isdecimal()
                or self.headers.get("Transfer-Encoding") is not None
                or self.headers.get_content_type() != "application/json"
            ):
                raise ContractError("Invalid HTTP framing")
            size = int(lengths[0])
            if not 1 <= size <= MAX_WIRE:
                raise ContractError("Invalid request size")
            body = self.rfile.read(size)
            if len(body) != size:
                raise ContractError("Incomplete request")
            request = strict_json(body.decode("utf-8"), MAX_WIRE)
            if type(request) is not dict:
                raise ContractError("Request object required")
            if self.path == "/query":
                output = self.server.core.query(request)
            else:
                try:
                    output = self.server.core.execute(request)
                except ExecutionUnknown:
                    output = dict(
                        identity(request, self.server.core.config.deployment_id, query=False),
                        status="unknown",
                    )
            self._reply(200, output)
        except (ValueError, TypeError, KeyError, UnicodeError):
            self._reply(400, {"error": "invalid_request"})
        except Exception:
            # A client must reconcile this uncertain response; nothing retries execution.
            self._reply(503, {"error": "service_unavailable"})
