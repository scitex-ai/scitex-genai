"""Image parts for a prompt: the bytes as given, labelled with their real type.

An image is sent as it was given (no re-encoding, no resizing) whenever it is
PNG, JPEG, WebP or GIF, and labelled with the MIME type its bytes carry, so a
PNG page reaches the model as ``image/png``. Only another format (BMP, TIFF,
...) is converted, losslessly to PNG, which needs Pillow
(``pip install scitex-genai[image]``).

An image may be given as

* ``bytes`` / ``bytearray``;
* a ``pathlib.Path`` or a path string;
* a ``data:<mime>;base64,...`` URL or a bare base64 string;
* ``{"data": <any of the above>, "mime_type": "image/png"}`` to state the
  type instead of sniffing it.
"""

from __future__ import annotations

import base64
import binascii
import io
import os
from pathlib import Path
from typing import Any

#: The types sent unchanged; every OpenAI-compatible vision endpoint accepts them.
PASSTHROUGH_MIME_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")


def sniff_mime(data: bytes) -> str | None:
    """The MIME type the leading bytes of *data* carry, or ``None``."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return None


def _to_png(data: bytes) -> bytes:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "this image is not PNG/JPEG/WebP/GIF; converting it needs pillow: "
            "pip install scitex-genai[image]"
        ) from exc
    try:
        img = Image.open(io.BytesIO(data))
    except Exception as exc:
        raise ValueError("image data is not a readable image") from exc
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def _raw_bytes(image: Any) -> bytes:
    """The image's bytes, from bytes, a path, a data URL or base64."""
    if isinstance(image, (bytes, bytearray, memoryview)):
        return bytes(image)
    if isinstance(image, Path):
        return image.read_bytes()
    if isinstance(image, str):
        text = image.strip()
        if text.startswith("data:"):
            _, _, text = text.partition(",")
            return base64.b64decode(text, validate=False)
        if len(text) < 4096 and os.path.isfile(os.path.expanduser(text)):
            return Path(os.path.expanduser(text)).read_bytes()
        try:
            return base64.b64decode(text, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(
                "image string is neither an existing file, a data URL nor base64"
            ) from exc
    raise ValueError(f"unsupported image input: {type(image).__name__}")


def encode_image(image: Any) -> tuple[str, str]:
    """``(base64, mime_type)`` for one image input (see the module docstring)."""
    mime_type = None
    if isinstance(image, dict):
        mime_type = image.get("mime_type") or image.get("mime")
        image = image.get("data")
        if image is None:
            raise ValueError('an image dict needs a "data" entry')
    if isinstance(image, str) and image.strip().startswith("data:") and not mime_type:
        header = image.strip()[5:].split(",", 1)[0]
        mime_type = header.split(";", 1)[0] or None
    data = _raw_bytes(image)
    if not data:
        raise ValueError("image is empty")
    if mime_type is None:
        mime_type = sniff_mime(data)
        if mime_type is None:
            data, mime_type = _to_png(data), "image/png"
    return base64.b64encode(data).decode("ascii"), str(mime_type)


# EOF
