"""``GenAI(...).complete()`` returns the text and the tokens the endpoint reported."""

from __future__ import annotations

from scitex_genai.llm import GenAI
from scitex_genai.llm._completion import Usage


def test_the_completion_returns_the_tokens_the_endpoint_reported(tsubame, server_usage):
    # Arrange
    endpoint, _, _ = tsubame
    ai = GenAI(endpoint=endpoint)

    # Act
    result = ai.complete("Transcribe this page.")

    # Assert
    assert (result.text, result.usage.as_dict(), ai.last_usage) == (
        "page text",
        {
            "input_tokens": server_usage["prompt_tokens"],
            "output_tokens": server_usage["completion_tokens"],
            "total_tokens": server_usage["prompt_tokens"]
            + server_usage["completion_tokens"],
        },
        result.usage,
    )


def test_usage_counts_one_request_not_the_running_total(tsubame, server_usage):
    # Arrange
    endpoint, _, _ = tsubame
    ai = GenAI(endpoint=endpoint)
    ai.complete("first")

    # Act
    second = ai.complete("second")

    # Assert
    assert second.usage.input_tokens == server_usage["prompt_tokens"]


def test_a_failed_request_raises_and_leaves_the_history_unchanged(raised_message):
    # Arrange
    ai = GenAI(model="m", base_url="http://127.0.0.1:9/v1", api_key="k")
    before = list(ai.history)

    # Act
    message = raised_message(lambda: ai.complete("hi"), Exception)

    # Assert
    assert (bool(message), ai.history) == (True, before)


def test_total_tokens_is_input_plus_output():
    # Arrange
    usage = Usage(input_tokens=3, output_tokens=4)

    # Act
    total = usage.total_tokens

    # Assert
    assert total == 7


# EOF
