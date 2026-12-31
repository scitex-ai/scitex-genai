"""Named endpoints resolve from the user and project config.yaml; unknown names
fail with the configured names and the files read."""

from __future__ import annotations

from scitex_genai import endpoints
from scitex_genai.endpoints import EndpointError, UnknownEndpointError
from scitex_genai.llm import GenAI


def test_an_unknown_endpoint_names_the_configured_ones_and_the_files(
    tmp_path, endpoints_config, raised_message
):
    # Arrange
    config = endpoints_config(
        tmp_path / "config.yaml", "http://127.0.0.1:9/v1", tmp_path / "k"
    )

    # Act
    message = raised_message(
        lambda: endpoints.get("tsubme", paths=[config]), UnknownEndpointError
    )

    # Assert
    assert (
        "'tsubme'" in message,
        "['tsubame']" in message,
        str(config) in message,
    ) == (True, True, True)


def test_genai_refuses_an_unknown_endpoint_before_any_request(
    scitex_scope, raised_message
):
    # Arrange
    make = lambda: GenAI(endpoint="no-such-endpoint")  # noqa: E731

    # Act
    with scitex_scope:
        message = raised_message(make, UnknownEndpointError)

    # Assert
    assert "Unknown endpoint 'no-such-endpoint'" in message


def test_the_project_entry_replaces_the_user_entry_of_the_same_name(
    tmp_path, scitex_scope, endpoints_config
):
    # Arrange
    endpoints_config(
        scitex_scope.user / "genai" / "config.yaml", "http://user:1/v1", tmp_path / "k"
    )
    endpoints_config(
        scitex_scope.project / ".scitex" / "genai" / "config.yaml",
        "http://project:2/v1",
        tmp_path / "k",
    )

    # Act
    with scitex_scope:
        endpoint = endpoints.get("tsubame")

    # Assert
    assert endpoint.base_url == "http://project:2/v1"


def test_the_user_entry_is_used_when_the_project_has_none(
    tmp_path, scitex_scope, endpoints_config
):
    # Arrange
    endpoints_config(
        scitex_scope.user / "genai" / "config.yaml", "http://user:1/v1", tmp_path / "k"
    )

    # Act
    with scitex_scope:
        names = [ep.name for ep in endpoints.list_endpoints()]

    # Assert
    assert names == ["tsubame"]


def test_a_key_written_into_the_config_is_refused(tmp_path, raised_message):
    # Arrange
    config = tmp_path / "config.yaml"
    config.write_text(
        "endpoints:\n  x:\n    base_url: http://h/v1\n    model: m\n    api_key: s\n"
    )

    # Act
    message = raised_message(lambda: endpoints.list_endpoints([config]), EndpointError)

    # Assert
    assert "use api_key_file" in message


# EOF
