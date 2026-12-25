"""The self-test's settings in an engine's conf: on by default, and refused when they make no sense."""

from __future__ import annotations

import pytest

from scitex_genai.serve._conf import parse_engine_conf
from scitex_genai.serve._selftest_conf import SelftestConf, selftest_conf

CONF = (
    "MODEL_PATH=/weights/m\nSERVED_NAME=m\nVLLM_PORT=8768\nLITELLM_PORT=4003\n"
    "TUNNEL_PORT=18773\nMAX_MODEL_LEN=1024\nAPI_KEY_FILE=/keys/m.key\n"
)


def test_a_conf_that_says_nothing_gets_the_whole_test() -> None:
    # Arrange
    text = CONF

    # Act
    conf = parse_engine_conf("m", text)

    # Assert
    assert conf.selftest == SelftestConf(
        enabled=True, concurrency=4, tools=True, timeout_s=600.0
    )


def test_every_setting_is_read_from_the_conf() -> None:
    # Arrange
    text = CONF + (
        "SELFTEST=0\nSELFTEST_CONCURRENCY=2\nSELFTEST_TOOLS=0\nSELFTEST_TIMEOUT_S=90\n"
    )

    # Act
    conf = parse_engine_conf("m", text)

    # Assert
    assert conf.selftest == SelftestConf(
        enabled=False, concurrency=2, tools=False, timeout_s=90.0
    )


def test_the_settings_do_not_reach_the_engine() -> None:
    # Arrange
    text = CONF + "export SELFTEST_TOOLS=0\n"

    # Act
    conf = parse_engine_conf("m", text)

    # Assert
    assert conf.env == {}


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("SELFTEST", "yes"),
        ("SELFTEST_TOOLS", "false"),
        ("SELFTEST_CONCURRENCY", "0"),
        ("SELFTEST_CONCURRENCY", "65"),
        ("SELFTEST_CONCURRENCY", "two"),
        ("SELFTEST_TIMEOUT_S", "0"),
        ("SELFTEST_TIMEOUT_S", "nan"),
        ("SELFTEST_TIMEOUT_S", "inf"),
        ("SELFTEST_TIMEOUT_S", "10m"),
    ],
)
def test_a_senseless_value_is_refused_by_name(name, value) -> None:
    # Arrange
    values = {name: value}

    # Act
    # Assert
    with pytest.raises(ValueError, match=f"^{name} must be"):
        selftest_conf(values)


@pytest.mark.parametrize(
    ("max_model_len", "budgets"),
    [(1024, (512, 512)), (6000, (3000, 2048)), (262144, (4096, 2048))],
)
def test_the_reply_budget_fits_into_the_context(max_model_len, budgets) -> None:
    # Arrange
    conf = SelftestConf()

    # Act
    options = conf.options(max_model_len)

    # Assert
    assert (options["max_tokens"], options["tool_max_tokens"]) == budgets
