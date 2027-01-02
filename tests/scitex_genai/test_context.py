"""Context checks at the boundary, without any completion requests."""

import pytest

from scitex_genai import ContextOverflowError, check_context


def test_check_context_accepts_an_exact_fit():
    # Arrange
    messages = [{"role": "user", "content": "Population"}]

    # Act
    check = check_context(
        messages,
        model="a-server-alias",
        context_size=12,
        input_tokens=9,
        answer_tokens=3,
    )

    # Assert
    assert (
        check.fits,
        check.input_tokens,
        check.context_size,
        check.answer_tokens,
        check.input_limit,
        check.limit_source,
        check.count_source,
    ) == (True, 9, 12, 3, 9, "server", "server")


def test_check_context_refuses_one_token_over_with_both_numbers():
    # Arrange
    prompt = "Population"

    # Act
    # Assert
    with pytest.raises(
        ContextOverflowError,
        match="Input uses 10 tokens and 3 are reserved for the answer. The context limit is 12 tokens.",
    ):
        check_context(prompt, context_size=12, input_tokens=10, answer_tokens=3)


def test_check_context_reports_unknown_model_without_a_guess():
    # Arrange
    model = "gpt-4o-mini-invented-model"

    # Act
    check = check_context("Population", model=model)

    # Assert
    assert (check.fits, check.input_tokens, check.context_size, check.reason) == (
        None,
        None,
        None,
        "context_size_not_known",
    )


def test_check_context_counts_japanese_text_in_model_tokens():
    # Arrange
    text = "お誕生日おめでとう"

    # Act
    check = check_context(text, model="gpt-4o-mini", answer_tokens=10)

    # Assert
    assert (
        check.input_tokens,
        check.context_size,
        check.limit_source,
        check.count_source,
    ) == (8, 128_000, "model_table", "tokenizer")


def test_check_context_measured_window_without_a_tokenizer_is_unchecked():
    # Arrange
    text = "人口の推移"

    # Act
    check = check_context(text, context_size=8192)

    # Assert
    assert (check.fits, check.context_size, check.reason) == (
        None,
        8192,
        "input_count_not_known",
    )
