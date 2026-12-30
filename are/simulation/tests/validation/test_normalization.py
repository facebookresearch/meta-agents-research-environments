# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import string
import unicodedata
from unittest.mock import MagicMock

import pytest

from are.simulation.types import CompletedEvent
from are.simulation.validation.configs import SoftToolJudgeConfig
from are.simulation.validation.constants import CheckerType, SoftCheckerType
from are.simulation.validation.tool_judge import HardToolJudge, SoftToolJudge
from are.simulation.validation.utils.misc import normalize_arg
from are.simulation.validation.utils.scenario_utils import CompletedOracleEvent

DIFFERENT = [
    ("The average price is $1.50.", "The average price is $150."),
    ("12.5", "125"),
    ("1.25", "12.5"),
    ("192.168.0.1", "192.168.01"),
    ("-5", "5"),
    ("Temperature: -5°C", "Temperature: 5°C"),
    ("(-5)", "(5)"),
    ("$-5", "$5"),
    ("-.5", ".5"),
    (".5", "5"),
    ("12:30", "1230"),
    ("12:30", "1:23:0"),
    ("-1.25", "1.25"),
    ("١٢.٥", "١٢٥"),
    ("バリ", "パリ"),
    ("バリ出張", "パリ出張"),
    ("さがき", "さかき"),
    ("कल", "कुल"),
    ("हाँ", "हा"),
    ("ёлка", "елка"),
    ("Ελλάδα", "Ελλαδα"),
]

EQUIVALENT = [
    ("Réunion", "REUNION"),
    ("$2,000", "2000"),
    ("J. Smith", "J Smith"),
    ("  Hello, world!  ", "hello world"),
    ("The price is 5.", "the price is 5"),
    ("Tiếng Việt", "tieng viet"),
    ("İstanbul", "istanbul"),
    ("well-known", "wellknown"),
    ("Note: hello", "note hello"),
    ("- item", "item"),
    ("Café バリ", "CAFE バリ"),
    ("  [Hello]  ", "hello"),
    ("...", "!?"),
]


@pytest.mark.parametrize("oracle,agent", DIFFERENT)
def test_distinct_values_remain_distinct(oracle, agent):
    for form in ("NFC", "NFD"):
        a = unicodedata.normalize(form, oracle)
        b = unicodedata.normalize(form, agent)
        assert normalize_arg(a) != normalize_arg(b)
        assert normalize_arg(b) != normalize_arg(a)
        assert normalize_arg(a) == normalize_arg(unicodedata.normalize("NFC", a))


@pytest.mark.parametrize("oracle,agent", EQUIVALENT)
def test_harmless_formatting_remains_equivalent(oracle, agent):
    assert normalize_arg(oracle) == normalize_arg(agent)
    decomposed = unicodedata.normalize("NFD", oracle)
    assert normalize_arg(decomposed) == normalize_arg(agent)


@pytest.mark.parametrize(
    "value,expected",
    [
        (0, "0"),
        (125, "125"),
        (-5, "-5"),
        (1.5, "1.5"),
        (-1.5, "-1.5"),
        (None, "none"),
        (False, "false"),
        (["Paris", "Bali"], "paris bali"),
    ],
)
def test_non_string_arguments(value, expected):
    assert normalize_arg(value) == expected


def test_mixed_scripts_and_standalone_marks():
    assert normalize_arg("éパéバ") == unicodedata.normalize("NFD", "eパeバ")
    assert normalize_arg("\u0301") == "\u0301"
    assert normalize_arg("e\u0301\u0323") == "e"
    assert normalize_arg(string.punctuation) == ""


def test_long_input():
    text = "Café -12.50 バリ! " * 1000
    expected = unicodedata.normalize("NFD", "cafe -12.50 バリ " * 1000).strip()
    assert normalize_arg(text) == expected


@pytest.mark.parametrize("verdict", [True, False])
@pytest.mark.parametrize("oracle,agent", DIFFERENT)
def test_distinct_values_use_llm_judge(oracle, agent, verdict):
    judge, agent_event, oracle_event = _soft_judge(oracle, agent)
    checker = MagicMock(return_value=verdict)
    judge.soft_checkers[SoftCheckerType.content_checker.value] = checker
    judge.get_checker_kwargs = MagicMock(return_value={})

    assert judge.compare(agent_event, oracle_event) is verdict
    checker.assert_called_once()


@pytest.mark.parametrize("oracle,agent", EQUIVALENT)
def test_equivalent_values_skip_llm_judge(oracle, agent):
    judge, agent_event, oracle_event = _soft_judge(oracle, agent)
    checker = MagicMock(side_effect=AssertionError("Unexpected LLM check"))
    judge.soft_checkers[SoftCheckerType.content_checker.value] = checker

    assert judge.compare(agent_event, oracle_event) is True
    checker.assert_not_called()


def _soft_judge(oracle, agent):
    config = MagicMock(spec=SoftToolJudgeConfig)
    config.tool_name = "test_tool"
    config.arg_to_checker_type = {"content": CheckerType.llm_checker}
    config.soft_checker_types = [SoftCheckerType.content_checker]
    config.tracer = None
    config.engine = MagicMock()
    judge = SoftToolJudge(config)
    agent_event = MagicMock(spec=CompletedEvent)
    oracle_event = MagicMock(spec=CompletedOracleEvent)
    agent_event.get_args.return_value = {"content": agent}
    oracle_event.get_args.return_value = {"content": oracle}
    oracle_event.event_time = 1672531200
    return judge, agent_event, oracle_event


def test_attendees_preserve_script_distinctions():
    config = MagicMock()
    config.tracer = None
    judge = HardToolJudge(config)
    assert not judge.list_attendees_checker(["パリ"], ["バリ"])
    assert judge.list_attendees_checker(["バリ", "Rene"], ["René", "バリ"])
    assert judge.list_attendees_checker([], [])


def test_missing_main_argument_raises():
    judge, _, _ = _soft_judge("Paris", "Paris")
    with pytest.raises(KeyError):
        judge.equality_checker(agent_args={}, oracle_args={"content": "Paris"})
