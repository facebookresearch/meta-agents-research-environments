# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import click
import pytest
from click.testing import CliRunner, Result

from are.simulation.agents.are_simulation_agent_config import LLMEngineConfig
from are.simulation.agents.llm.llm_engine import LLMEngineException
from are.simulation.benchmark import cli, model_check
from are.simulation.benchmark.model_check import check_models_reachable
from are.simulation.validation.configs import DEFAULT_JUDGE_MODEL

AGENT = LLMEngineConfig(
    model_name="my-model", provider="local", endpoint="http://localhost:8000/v1"
)
JUDGE = LLMEngineConfig(model_name=DEFAULT_JUDGE_MODEL, provider="local")


class FakeEngine:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.calls = 0

    def chat_completion(self, messages, stop_sequences=[], **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return "OK", None


def patch_engines(monkeypatch, agent: FakeEngine, judge: FakeEngine) -> None:
    monkeypatch.setattr(
        model_check.LLMEngineBuilder,
        "create_engine",
        lambda self, engine_config: agent,
    )
    monkeypatch.setattr(model_check, "create_judge_engine", lambda config: judge)


def test_both_models_answer(monkeypatch):
    agent, judge = FakeEngine(), FakeEngine()
    patch_engines(monkeypatch, agent, judge)

    check_models_reachable(AGENT, JUDGE)

    assert (agent.calls, judge.calls) == (1, 1)


def test_unreachable_agent_is_named(monkeypatch):
    patch_engines(
        monkeypatch, FakeEngine(ConnectionError("Connection refused")), FakeEngine()
    )

    with pytest.raises(click.ClickException) as exc:
        check_models_reachable(AGENT, JUDGE)

    message = exc.value.message
    assert message.startswith("The agent model did not answer a test request")
    assert "model=my-model" in message
    assert "provider=local" in message
    assert "endpoint=http://localhost:8000/v1" in message
    assert "ConnectionError: Connection refused" in message


def test_unreachable_judge_points_to_the_judge_flags(monkeypatch):
    error = LLMEngineException("Auth error in litellm.")
    error.__cause__ = ValueError("Incorrect API key provided")
    patch_engines(monkeypatch, FakeEngine(), FakeEngine(error))

    with pytest.raises(click.ClickException) as exc:
        check_models_reachable(AGENT, JUDGE)

    message = exc.value.message
    assert message.startswith("The judge model did not answer a test request")
    assert (
        "LLMEngineException: Auth error in litellm. "
        "(ValueError: Incorrect API key provided)" in message
    )
    assert "--judge_model, --judge_provider and --judge_endpoint" in message


def test_unused_and_mock_models_are_not_called(monkeypatch):
    agent, judge = FakeEngine(), FakeEngine()
    patch_engines(monkeypatch, agent, judge)

    check_models_reachable(None, LLMEngineConfig(model_name="m", provider="mock"))

    assert (agent.calls, judge.calls) == (0, 0)


def run_cli(monkeypatch, args: list[str]) -> tuple[dict, Result]:
    """Run the benchmark CLI with a check that records its arguments and stops."""
    seen = {}

    def fake_check(agent_config, judge_config):
        seen["agent"], seen["judge"] = agent_config, judge_config
        raise click.ClickException("The agent model did not answer a test request")

    monkeypatch.setattr(cli, "check_models_reachable", fake_check)
    monkeypatch.setattr(
        cli, "run_dataset", lambda **kwargs: pytest.fail("run_dataset must not run")
    )
    result = CliRunner().invoke(cli.main, args)
    return seen, result


def test_cli_checks_both_models_before_running(monkeypatch):
    seen, result = run_cli(
        monkeypatch,
        [
            "run",
            "--hf",
            "some/dataset",
            "--model",
            "my-model",
            "--provider",
            "local",
            "--endpoint",
            "http://localhost:8000/v1",
        ],
    )

    assert result.exit_code == 1
    assert "The agent model did not answer" in result.output
    assert seen["agent"] == AGENT
    assert seen["judge"] == JUDGE


def test_cli_oracle_run_checks_no_model(monkeypatch):
    seen, _ = run_cli(
        monkeypatch, ["run", "--hf", "some/dataset", "--oracle", "--provider", "local"]
    )

    assert seen == {"agent": None, "judge": None}


def test_cli_judge_run_checks_only_the_judge(monkeypatch):
    seen, _ = run_cli(
        monkeypatch,
        ["judge", "--hf", "some/dataset", "--provider", "local", "--model", "m"],
    )

    assert seen["agent"] is None
    assert seen["judge"] == JUDGE
