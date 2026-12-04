"""Static image ingestion and explicit, provenance-preserving model derivatives."""

import io
import math
from pathlib import Path
from uuid import UUID, uuid5

from PIL import Image, ImageOps, UnidentifiedImageError

from insrc.domain.codec import ContractError, require
from insrc.domain.contracts import ArtifactRef
from insrc.domain.model_io import ImageTransform
from insrc.durable.artifacts import ArtifactFiles

MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_INPUT_TOTAL_BYTES = 64 * 1024 * 1024
MAX_SOURCE_PIXELS = 80_000_000
MAX_DERIVATIVE_BYTES = 8 * 1024 * 1024
MAX_SOURCE_EDGE = 16384
MIN_MODEL_PIXELS = 40_000
MAX_MODEL_PIXELS = 2_000_000
MAX_MODEL_EDGE = 4096
MAX_INPUT_IMAGES = 16
MAX_REQUEST_IMAGES = 16
MAX_TOOL_IMAGES = 32
RECIPE = "static-rgb-jpeg/v1;exif-orient;strip-metadata;40k-2m-pixels;edge4096;q90"
FORMATS = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}


def decode(data: bytes) -> tuple[Image.Image, str, tuple[int, int]]:
    require(0 < len(data) <= MAX_IMAGE_BYTES, "Image byte limit")
    try:
        with Image.open(io.BytesIO(data), formats=list(FORMATS)) as source:
            require(
                source.width * source.height <= MAX_SOURCE_PIXELS
                and max(source.size) <= MAX_SOURCE_EDGE
                and getattr(source, "n_frames", 1) == 1,
                "Static image dimension/frame limit",
            )
            mime = FORMATS[source.format or ""]
            size = source.size
            oriented = ImageOps.exif_transpose(source)
            try:
                # Composite alpha on white; output is an independent image with no source metadata.
                if "A" in oriented.getbands() or "transparency" in oriented.info:
                    rgba = oriented.convert("RGBA")
                    try:
                        rgb = Image.new("RGB", rgba.size, "white")
                        rgb.paste(rgba, mask=rgba.getchannel("A"))
                    finally:
                        rgba.close()
                else:
                    rgb = oriented.convert("RGB")
                rgb.info.clear()
                return rgb, mime, size
            finally:
                oriented.close()
    except (
        OSError,
        ValueError,
        KeyError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ):
        raise ContractError("Invalid or unsupported static image") from None


def ingest_bytes(
    files: ArtifactFiles,
    data: bytes,
    *,
    run_id: UUID,
    action_id: UUID | None,
    artifact_id: UUID | None = None,
) -> ArtifactRef:
    image, mime, size = decode(data)
    image.close()
    return files.prepare(
        io.BytesIO(data),
        run_id=run_id,
        action_id=action_id,
        artifact_id=artifact_id,
        media_type=mime,
        width=size[0],
        height=size[1],
    )


def ingest_path(files: ArtifactFiles, path: Path, *, run_id: UUID) -> ArtifactRef:
    # Read at most limit + 1, including if the file grows during ingestion.
    with path.open("rb") as stream:
        return ingest_bytes(files, stream.read(MAX_IMAGE_BYTES + 1), run_id=run_id, action_id=None)


def derivative(files: ArtifactFiles, ref: ArtifactRef, *, action_id: UUID) -> ImageTransform:
    require(ref.byte_size <= MAX_IMAGE_BYTES, "Image byte limit")
    with files.open_verified(ref) as stream:
        data = stream.read(MAX_IMAGE_BYTES + 1)
    image, mime, size = decode(data)
    try:
        require(
            mime == ref.media_type and size == (ref.width, ref.height),
            "Image metadata/content mismatch",
        )
        pixels = image.width * image.height
        target = min(MAX_MODEL_PIXELS, max(MIN_MODEL_PIXELS, pixels))
        factor = min(math.sqrt(target / pixels), MAX_MODEL_EDGE / max(image.size))
        dimensions = (max(1, int(image.width * factor)), max(1, int(image.height * factor)))
        with image.resize(dimensions, Image.Resampling.LANCZOS) as resized:
            buffer = io.BytesIO()
            resized.save(buffer, format="JPEG", quality=90)
            require(buffer.tell() <= MAX_DERIVATIVE_BYTES, "Processed image byte limit")
            buffer.seek(0)
            output = files.prepare(
                buffer,
                run_id=ref.run_id,
                action_id=action_id,
                media_type="image/jpeg",
                width=dimensions[0],
                height=dimensions[1],
                artifact_id=uuid5(action_id, f"{ref.artifact_id}/{RECIPE}"),
            )
        return ImageTransform(original=ref, processed=output, recipe=RECIPE)
    finally:
        image.close()
