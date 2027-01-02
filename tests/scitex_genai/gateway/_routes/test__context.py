"""Gateway context refusals can be displayed by HTTP clients."""

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from scitex_genai.gateway._server import create_app

ACCESS = {"Authorization": "Bearer context-test-fixture"}


def test_gateway_context_refusal_includes_the_numbers_and_the_source():
    # Arrange
    client = TestClient(create_app(object(), api_key="context-test-fixture"))

    # Act
    response = client.post(
        "/v1/context/check",
        headers=ACCESS,
        json={
            "text": "人口",
            "context_size": 12,
            "input_tokens": 10,
            "answer_tokens": 3,
        },
    )
    error = response.json()["error"]

    # Assert
    assert (
        response.status_code,
        error["type"],
        error["input_tokens"],
        error["input_limit"],
        error["context_size"],
        error["answer_tokens"],
        error["limit_source"],
    ) == (400, "context_length_exceeded", 10, 9, 12, 3, "server")


def test_gateway_context_unknown_returns_an_unchecked_result():
    # Arrange
    client = TestClient(create_app(object(), api_key="context-test-fixture"))

    # Act
    response = client.post(
        "/v1/context/check",
        headers=ACCESS,
        json={"text": "人口", "model": "unknown-model"},
    )

    # Assert
    assert (
        response.status_code,
        response.json()["reason"],
        response.json()["fits"],
    ) == (200, "context_size_not_known", None)


def test_gateway_context_check_requires_the_gateway_key():
    # Arrange
    client = TestClient(create_app(object(), api_key="context-test-fixture"))

    # Act
    response = client.post("/v1/context/check", json={"text": "人口"})

    # Assert
    assert response.status_code == 401
