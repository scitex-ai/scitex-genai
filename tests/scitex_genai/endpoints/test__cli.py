"""``scitex-genai-endpoints list|show``: never prints a key."""

from __future__ import annotations

import io

from scitex_genai.endpoints._cli import main as cli_main


def test_cli_list_and_show_never_print_the_key(tsubame):
    # Arrange
    endpoint, _, _ = tsubame
    out = io.StringIO()
    argv_sets = (
        ["list", "--config", endpoint.source],
        ["list", "--json", "--config", endpoint.source],
        ["show", "tsubame", "--config", endpoint.source],
        ["show", "tsubame", "--json", "--config", endpoint.source],
    )

    # Act
    codes = [cli_main(argv, stdout=out, stderr=io.StringIO()) for argv in argv_sets]

    # Assert
    text = out.getvalue()
    assert (codes, "key-window" in text, "tsubame-serve.key" in text) == (
        [0, 0, 0, 0],
        False,
        True,
    )


def test_cli_show_of_an_unknown_endpoint_exits_2_with_the_reason(tsubame):
    # Arrange
    endpoint, _, _ = tsubame
    err = io.StringIO()

    # Act
    code = cli_main(
        ["show", "nope", "--config", endpoint.source], stdout=io.StringIO(), stderr=err
    )

    # Assert
    assert (code, "Unknown endpoint 'nope'" in err.getvalue()) == (2, True)


# EOF
