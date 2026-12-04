"""Standalone container entrypoint. Never run submitted code in the host process.

Independent implementation of XSkill's Python/image affordances; no upstream code copied.
This module is copied into the isolated image, without INSRC or deployment credentials.
"""

import ast
import base64
import contextlib
import hashlib
import importlib
import io
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, cast

MAX_WIRE = 48 * 1024 * 1024
MAX_TEXT = 65536
MAX_IMAGE = 2 * 1024 * 1024
MAX_IMAGES = 8
MAX_PIXELS = 16_000_000
MAX_INPUT_PIXELS = 80_000_000
MAX_INPUT_BYTES = 16 * 1024 * 1024


class OutputLimit(RuntimeError):
    pass


class BoundedText(io.TextIOBase):
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.size = 0

    def write(self, text: str) -> int:
        data = text.encode("utf-8", errors="replace")
        remaining = MAX_TEXT - self.size
        if len(data) > remaining:
            self.parts.append(data[:remaining].decode("utf-8", errors="ignore"))
            self.size = MAX_TEXT
            raise OutputLimit("Text output limit exceeded")
        self.parts.append(text)
        self.size += len(data)
        return len(text)

    def value(self) -> str:
        return "".join(self.parts)


class ImageBuffer(io.BytesIO):
    def write(self, data: Any) -> int:
        if self.tell() + len(data) > MAX_IMAGE:
            raise OutputLimit("Image output limit exceeded")
        return super().write(data)


class PythonWorker:
    def __init__(self) -> None:
        self.Image = cast(Any, importlib.import_module("PIL.Image"))
        self.Image.MAX_IMAGE_PIXELS = MAX_INPUT_PIXELS
        warnings.simplefilter("error", self.Image.DecompressionBombWarning)
        self.np = importlib.import_module("numpy")
        matplotlib = importlib.import_module("matplotlib")
        matplotlib.use("Agg")
        self.plt = cast(Any, importlib.import_module("matplotlib.pyplot"))
        self.sympy = importlib.import_module("sympy")
        self.image_map: dict[str, Any] = {}
        self.loaded_pixels = 0
        self.artifact_hashes: dict[str, str] = {}
        self.names: dict[str, str] = {}
        self.counters = {"original_image": 0, "tool_image": 0, "observation": 0}
        self.outputs: list[dict[str, str]] = []
        self.output_hashes: set[str] = set()
        self.output_bytes = 0
        self.saved_files: dict[str, str] = {}
        self.namespace: dict[str, Any] = {
            "__name__": "__main__",
            "Image": self.Image,
            "np": self.np,
            "plt": self.plt,
            "sympy": self.sympy,
            "image_map": self.image_map,
            "display": self.display,
        }
        # Matplotlib's lazy backend loader assigns __signature__ on pyplot.show;
        # a plain function supports that attribute, whereas a bound method does not.
        self.plt.show = lambda *args, **kwargs: self.show(*args, **kwargs)
        self.Image.Image.show = lambda image, *_args, **_kwargs: self.display(image)

    def load_images(self, images: list[dict[str, Any]], tool: str) -> None:
        for item in images:
            key, digest = item["artifact_id"], item["sha256"]
            if key in self.artifact_hashes:
                if self.artifact_hashes[key] != digest:
                    raise ValueError("Input image identity changed")
                continue
            raw = base64.b64decode(item["data_base64"], validate=True)
            if len(raw) > MAX_INPUT_BYTES:
                raise ValueError("Input image byte limit exceeded")
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Input image hash mismatch")
            with self.Image.open(io.BytesIO(raw)) as opened:
                pixels = opened.width * opened.height
                if (
                    self.loaded_pixels + pixels > MAX_INPUT_PIXELS
                    or getattr(opened, "n_frames", 1) != 1
                ):
                    raise ValueError("Image dimensions or frame count unsupported")
                opened.load()
                image = opened.copy()
            self.image_map[key] = image
            self.loaded_pixels += pixels
            self.artifact_hashes[key] = digest
            origin, producer = item.get("origin", "input"), item.get("producer_tool")
            if origin == "input":
                prefix = "original_image"
            elif producer == "code_interpreter":
                prefix = "tool_image"
            else:
                prefix = "observation"
            self.counters[prefix] += 1
            if prefix == "original_image":
                index = self.counters[prefix] - 1
                alias = prefix if index == 0 else f"{prefix}_{index}"
            else:
                alias = f"{prefix}_{self.counters[prefix]}"
            self.names[alias] = key
            self.image_map[alias] = image
            self.namespace[alias] = image

    def add_image(self, image: Any) -> None:
        if image.width * image.height > MAX_PIXELS:
            raise OutputLimit("Output image pixel limit exceeded")
        buffer = ImageBuffer()
        image.save(buffer, format="PNG")
        raw = buffer.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in self.output_hashes:
            return
        if len(self.outputs) >= MAX_IMAGES or self.output_bytes + len(raw) > 8 * 1024 * 1024:
            raise OutputLimit("Image output count or bytes exceeded")
        self.output_hashes.add(digest)
        self.output_bytes += len(raw)
        self.outputs.append({"data_base64": base64.b64encode(raw).decode("ascii")})

    def display(self, *values: Any) -> None:
        for value in values:
            if isinstance(value, self.Image.Image):
                self.add_image(value)
            elif hasattr(value, "savefig"):
                buffer = ImageBuffer()
                value.savefig(buffer, format="png")
                with self.Image.open(io.BytesIO(buffer.getvalue())) as image:
                    self.add_image(image)
            elif value is not None:
                print(repr(value))

    def show(self, *_args: Any, **_kwargs: Any) -> None:
        for number in self.plt.get_fignums():
            self.display(self.plt.figure(number))
        self.plt.close("all")

    def saved_images(self) -> None:
        # Image files written directly to the working directory also behave as
        # outputs. No recursive traversal, symlinks, or reads beyond the byte cap.
        entries = list(Path("/work").iterdir())
        if len(entries) > 128:
            raise OutputLimit("Working directory file count exceeded")
        for path in sorted(entries):
            if (
                path.is_symlink()
                or not path.is_file()
                or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}
            ):
                continue
            with path.open("rb") as stream:
                raw = stream.read(MAX_IMAGE + 1)
            if len(raw) > MAX_IMAGE:
                raise OutputLimit("Saved image byte limit exceeded")
            digest = hashlib.sha256(raw).hexdigest()
            if self.saved_files.get(path.name) == digest:
                continue
            with self.Image.open(io.BytesIO(raw)) as image:
                self.add_image(image)
            self.saved_files[path.name] = digest

    def execute(self, request: dict[str, Any]) -> dict[str, Any]:
        self.outputs, self.output_hashes, self.output_bytes = [], set(), 0
        captured = BoundedText()
        status = "succeeded"
        try:
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                self.load_images(request["images"], request["tool"])
                self.namespace["image_map"] = self.image_map
                self.namespace["display"] = self.display
                self.plt.show = lambda *args, **kwargs: self.show(*args, **kwargs)
                tree = ast.parse(request["code"], filename="<tool-code>", mode="exec")
                last = (
                    tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
                )
                # This intentionally executes arbitrary code ONLY within the Docker worker.
                exec(compile(tree, "<tool-code>", "exec"), self.namespace)  # noqa: S102
                if isinstance(last, ast.Expr):
                    result = eval(  # noqa: S307 - only the isolated container worker executes source
                        compile(ast.Expression(last.value), "<tool-code>", "eval"), self.namespace
                    )
                    self.display(result)
                self.show()
                self.saved_images()
        except BaseException as error:
            status = "failed"
            self.outputs = []
            # Container exception details help the model repair missing imports and
            # invalid keys. They remain untrusted tool output; no host secrets are here.
            try:
                detail = str(error)[:4096]
            except BaseException:
                detail = "Exception message unavailable"
            suffix = "\nPython execution failed: " + type(error).__name__[:128] + ": " + detail
            text = captured.value().encode("utf-8")[: MAX_TEXT - len(suffix.encode())]
            return {
                "status": status,
                "text": text.decode("utf-8", errors="ignore") + suffix,
                "images": [],
            }
        finally:
            self.plt.close("all")
        return {"status": status, "text": captured.value(), "images": self.outputs}


def main() -> None:
    # Explicit marker prevents accidentally invoking the executable worker on the host.
    if os.environ.get("INSRC_CONTAINER_WORKER") != "1":
        raise SystemExit("This worker must run inside its configured container image")
    worker = PythonWorker()
    source, target = sys.stdin.buffer, sys.stdout.buffer
    while True:
        line = source.readline(MAX_WIRE + 1)
        if not line:
            return
        if len(line) > MAX_WIRE or not line.endswith(b"\n"):
            raise SystemExit(2)
        request = json.loads(line)
        token = request["request_token"]
        response = {"request_token": token, **worker.execute(request)}
        target.write(
            json.dumps(response, ensure_ascii=True, allow_nan=False).encode("ascii") + b"\n"
        )
        target.flush()


if __name__ == "__main__":
    main()
