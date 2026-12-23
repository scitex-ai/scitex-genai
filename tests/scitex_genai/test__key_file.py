"""One key in one file, for the gateway and for serve."""

from __future__ import annotations

from pathlib import Path

import pytest

from scitex_genai._key_file import KeyFileError, check_key_file, read_key


def test_nothing_set_stays_nothing() -> None:
    # Arrange
    value = None

    # Act
    path = check_key_file(value)

    # Assert
    assert path == ""


def test_an_error_uses_the_name_the_user_knows() -> None:
    # Arrange
    value = "relative.key"

    # Act
    # Assert
    with pytest.raises(ValueError, match="^API_KEY_FILE must be an absolute path"):
        check_key_file(value, name="API_KEY_FILE")


def test_a_missing_file_is_named_with_its_setting(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "missing.key"

    # Act
    # Assert
    with pytest.raises(KeyFileError, match="cannot read API_KEY_FILE .*missing.key"):
        read_key(path, name="API_KEY_FILE")


def test_the_key_comes_without_surrounding_space(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "a.key"
    path.write_text("  one-key \n")

    # Act
    key = read_key(path)

    # Assert
    assert key == "one-key"
