# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Check that the agent and judge models answer before a benchmark run starts."""

from collections.abc import Callable

import click

from are.simulation.agents.are_simulation_agent_config import LLMEngineConfig
from are.simulation.agents.llm.llm_engine import LLMEngine
from are.simulation.agents.llm.llm_engine_builder import LLMEngineBuilder
from are.simulation.validation.configs import DEFAULT_JUDGE_MODEL, create_judge_engine

CHECK_MESSAGES = [{"role": "user", "content": "Reply with OK."}]


def check_models_reachable(
    agent_config: LLMEngineConfig | None,
    judge_config: LLMEngineConfig | None,
) -> None:
    """Send one short request to the agent model and to the judge model.

    A model that cannot answer (missing key, unknown model, endpoint down)
    raises a ``click.ClickException`` that names it, before any scenario runs.
    Pass ``None`` for a model the run does not use. ``mock`` providers are not
    checked.
    """
    if agent_config is not None and agent_config.provider != "mock":
        _check(
            "agent",
            agent_config,
            lambda config: LLMEngineBuilder().create_engine(engine_config=config),
            hint="",
        )
    if judge_config is not None and judge_config.provider != "mock":
        _check(
            "judge",
            judge_config,
            create_judge_engine,
            hint=(
                f"\nThe judge defaults to {DEFAULT_JUDGE_MODEL} on the agent's provider. "
                "Choose it with --judge_model, --judge_provider and --judge_endpoint."
            ),
        )


def _check(
    role: str,
    config: LLMEngineConfig,
    make_engine: Callable[[LLMEngineConfig], LLMEngine],
    hint: str,
) -> None:
    try:
        make_engine(config).chat_completion(CHECK_MESSAGES)
    except Exception as e:
        raise click.ClickException(
            f"The {role} model did not answer a test request "
            f"(model={config.model_name}, provider={config.provider}, "
            f"endpoint={config.endpoint or 'default'}): {_describe(e)}{hint}"
        ) from e


def _describe(error: BaseException) -> str:
    """First line of the error and of its cause, e.g. litellm's auth error."""

    def first_line(e: BaseException) -> str:
        lines = str(e).strip().splitlines()
        return f"{type(e).__name__}: {lines[0][:300] if lines else ''}"

    text = first_line(error)
    if error.__cause__ is not None:
        text += f" ({first_line(error.__cause__)})"
    return text
