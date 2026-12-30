# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import string
import unicodedata

import pytest
from gaia2_core.judge.checkers import (
    build_llm_checkers,
    list_attendees_checker,
    normalize_arg,
    soft_compare,
)
from gaia2_core.judge.config import SoftCheckerType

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


@pytest.mark.parametrize("verdict", [True, False, None])
@pytest.mark.parametrize("oracle,agent", DIFFERENT)
def test_distinct_values_use_llm_judge(oracle, agent, verdict):
    calls = []

    def engine(messages):
        calls.append(messages)
        if verdict is None:
            return "undecided", {}
        return ("[[Success]]" if verdict else "[[Failure]]"), {}

    result, _, _ = soft_compare(
        agent_args={"content": agent},
        oracle_args={"content": oracle},
        tool_name="test_tool",
        soft_checker_types=[SoftCheckerType.content_checker],
        llm_checkers=build_llm_checkers(engine),
    )
    assert len(calls) == 1
    assert result is verdict


@pytest.mark.parametrize("oracle,agent", EQUIVALENT)
def test_equivalent_values_skip_llm_judge(oracle, agent):
    def engine(messages):
        raise AssertionError("Equivalent arguments should not need the LLM")

    result = soft_compare(
        agent_args={"content": agent},
        oracle_args={"content": oracle},
        tool_name="test_tool",
        soft_checker_types=[SoftCheckerType.content_checker],
        llm_checkers=build_llm_checkers(engine),
    )
    assert result == (True, "", "")


def test_missing_argument_does_not_match():
    calls = []

    def engine(messages):
        calls.append(messages)
        return "[[Failure]]", {}

    result, _, _ = soft_compare(
        agent_args={},
        oracle_args={"content": "-1.5"},
        tool_name="test_tool",
        soft_checker_types=[SoftCheckerType.content_checker],
        llm_checkers=build_llm_checkers(engine),
    )
    assert result is False
    assert len(calls) == 1


def test_attendees_preserve_script_distinctions():
    assert not list_attendees_checker(["パリ"], ["バリ"])
    assert list_attendees_checker(["バリ", "Réne"], ["René", "バリ"])
    assert list_attendees_checker([], [])
