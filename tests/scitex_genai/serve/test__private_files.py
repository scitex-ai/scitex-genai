"""Files of a launch are 0600, whatever was there before."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from scitex_genai.serve._private_files import open_private_log, write_private


def _mode(path: Path) -> str:
    return oct(path.stat().st_mode & 0o777)


@pytest.fixture
def wide(tmp_path: Path) -> Path:
    """A file everybody can read, with one line in it."""
    path = tmp_path / "wide"
    path.write_text("before\n")
    path.chmod(0o666)
    return path


def test_a_new_file_is_private(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "sub" / "new.yaml"

    # Act
    write_private(path, "text")

    # Assert
    assert (_mode(path), path.read_text()) == ("0o600", "text")


def test_a_wide_file_is_replaced_by_a_private_one(wide: Path) -> None:
    # Arrange
    text = "after"

    # Act
    write_private(wide, text)

    # Assert
    assert (_mode(wide), wide.read_text()) == ("0o600", text)


def test_no_temporary_file_is_left(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "new.yaml"

    # Act
    write_private(path, "text")

    # Assert
    assert list(tmp_path.iterdir()) == [path]


def test_a_new_log_is_private(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "new.log"

    # Act
    os.close(open_private_log(path))

    # Assert
    assert _mode(path) == "0o600"


def test_a_wide_log_becomes_private_and_keeps_its_lines(wide: Path) -> None:
    # Arrange
    descriptor = open_private_log(wide)

    # Act
    os.write(descriptor, b"after\n")
    os.close(descriptor)

    # Assert
    assert (_mode(wide), wide.read_text()) == ("0o600", "before\nafter\n")
