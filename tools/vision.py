"""Decode image inputs for native Muse prefill. No network access."""

import base64
import io
import math
import struct
import zlib

from .atem import ValidationError

FRAME = struct.Struct("<HH")
PIXELS_PER_TOKEN = 28 * 28
PATCH = 200092


def image_grid(width, height, limit=1024):
    """Pick merged patch counts (columns, rows) closest to the input aspect."""
    if not 1 <= limit <= 4096 or width <= 0 or height <= 0:
        raise ValidationError("bad vision dimensions or token limit")
    x, y = width / 28, height / 28
    if x * y > limit:
        y = math.sqrt(limit * height / width)
        x = y * width / height
    candidates = [
        (abs(r / c - height / width), -r * c, c, r)
        for r in (math.floor(y), math.ceil(y))
        for c in (math.floor(x), math.ceil(x))
        if 0 < c * r <= limit
    ]
    if candidates:
        return min(candidates)[2:]
    # Thin panoramas can have one axis below one token after scaling.
    return (limit, 1) if width > height else (1, limit)


def decode_image(url, limit=1024):
    from PIL import Image, ImageOps

    header, _, data = url.partition(",")
    formats = {"data:image/png;base64": "PNG", "data:image/jpeg;base64": "JPEG"}
    if header not in formats or len(data) > 8 * 1024**2:
        raise ValidationError("expected inline base64 PNG or JPEG up to 6 MiB")
    try:
        raw = base64.b64decode(data, validate=True)
        with Image.open(io.BytesIO(raw), formats=[formats[header]]) as image:
            if image.width * image.height > 12_000_000 or getattr(
                image, "is_animated", False
            ):
                raise ValidationError("expected a still image up to 12 megapixels")
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            cols, rows = image_grid(*rgb.size, limit)
            resized = rgb.resize(
                (cols * 28, rows * 28), getattr(Image, "Resampling", Image).LANCZOS
            )
            return FRAME.pack(cols, rows) + resized.tobytes()
    except (
        ValueError,
        OSError,
        SyntaxError,
        zlib.error,
        struct.error,
        EOFError,
        Image.DecompressionBombError,
    ) as exc:
        raise ValidationError("invalid image data") from exc


def image_payload(messages, enabled, limit=1024):
    images = []
    for msg in messages:
        if not isinstance(msg.get("content"), list):
            continue
        for part in msg["content"]:
            if not isinstance(part, dict) or part.get("type") not in (
                "image_url",
                "input_image",
            ):
                continue
            if not enabled:
                raise ValidationError("image input requires --vision")
            if msg.get("role") != "user" or len(images) >= 4:
                raise ValidationError(
                    "only user images supported, up to four per request"
                )
            url = part.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            if not isinstance(url, str):
                raise ValidationError("missing image_url")
            images.append(decode_image(url, limit))
    return b"".join(images)


def expand_patches(ids, rgb):
    offset = 0
    expanded = []
    for token in ids:
        if token == PATCH:
            if offset + FRAME.size > len(rgb):
                raise ValidationError("missing image frame")
            cols, rows = FRAME.unpack_from(rgb, offset)
            count = cols * rows
            if not 1 <= count <= 4096:
                raise ValidationError("invalid image grid")
            offset += FRAME.size + count * PIXELS_PER_TOKEN * 3
            expanded.extend([200080] + [PATCH] * count + [200081])
        else:
            expanded.append(token)
    if offset != len(rgb):
        raise ValidationError("image placeholder count mismatch")
    return expanded
