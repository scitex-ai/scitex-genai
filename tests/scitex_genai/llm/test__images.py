"""Image parts keep their real MIME type and their bytes."""

from __future__ import annotations

import base64

import pytest

from scitex_genai.llm import GenAI
from scitex_genai.llm._images import encode_image, sniff_mime

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR-page-one"
JPEG = b"\xff\xd8\xff\xe0" + b"jpeg-body"
WEBP = b"RIFF\x10\x00\x00\x00WEBPVP8 " + b"webp-body"


def test_a_png_page_reaches_the_endpoint_as_image_png_unchanged(tsubame):
    # Arrange
    endpoint, _, seen = tsubame
    ai = GenAI(endpoint=endpoint)

    # Act
    ai.complete("Transcribe this page.", images=[PNG])

    # Assert
    parts = seen[-1]["body"]["messages"][-1]["content"]
    url = next(p["image_url"]["url"] for p in parts if p["type"] == "image_url")
    header, _, data = url.partition(",")
    assert (header, base64.b64decode(data)) == ("data:image/png;base64", PNG)


@pytest.mark.parametrize(
    "data, expected",
    [(PNG, "image/png"), (JPEG, "image/jpeg"), (WEBP, "image/webp"), (b"BM..", None)],
)
def test_the_mime_type_is_sniffed_from_the_bytes(data, expected):
    # Arrange
    head = bytes(data)

    # Act
    actual = sniff_mime(head)

    # Assert
    assert actual == expected


def test_a_stated_type_a_path_and_a_data_url_keep_their_type(tmp_path):
    # Arrange
    page = tmp_path / "page.png"
    page.write_bytes(PNG)
    data_url = "data:image/webp;base64," + base64.b64encode(WEBP).decode()

    # Act
    types = [
        encode_image({"data": JPEG, "mime_type": "image/jpeg"})[1],
        encode_image(str(page))[1],
        encode_image(page)[1],
        encode_image(data_url)[1],
        encode_image(base64.b64encode(PNG).decode())[1],
    ]

    # Assert
    assert types == ["image/jpeg", "image/png", "image/png", "image/webp", "image/png"]


def test_png_bytes_are_sent_unchanged(tmp_path):
    # Arrange
    page = tmp_path / "page.png"
    page.write_bytes(PNG)

    # Act
    data, _ = encode_image(page)

    # Assert
    assert base64.b64decode(data) == PNG


# EOF
