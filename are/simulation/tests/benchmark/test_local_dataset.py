# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""`are-benchmark run -d ...` on local datasets, in oracle mode so that no model is called."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from are.simulation.benchmark import cli


def write_scenario(directory: Path, scenario_id: str) -> Path:
    """Write a scenario in which the user says hello and the agent answers."""

    def event(class_name: str, event_type: str, function: str, **kwargs) -> dict:
        return {
            "class_name": class_name,
            "event_type": event_type,
            "event_id": function,
            "event_time": 0.0,
            "event_relative_time": 0.0,
            "dependencies": [],
            "action": {
                "action_id": function,
                "app": "AgentUserInterface",
                "function": function,
                "args": [{"name": "content", "value": "Hello", "value_type": "str"}],
            },
            **kwargs,
        }

    scenario = {
        "version": "are_simulation_v1",
        "metadata": {
            "definition": {
                "scenario_id": scenario_id,
                "start_time": 1728975600.0,
                "duration": 60.0,
            }
        },
        "apps": [
            {
                "name": "AgentUserInterface",
                "class_name": "AgentUserInterface",
                "app_state": {"messages": []},
            }
        ],
        "events": [
            event("Event", "USER", "send_message_to_agent"),
            event(
                "OracleEvent",
                "AGENT",
                "send_message_to_user",
                dependencies=["send_message_to_agent"],
            ),
        ],
    }
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{scenario_id}.json"
    path.write_text(json.dumps(scenario))
    return path


def run_benchmark(dataset: Path, output_dir: Path, *args: str) -> dict[str, set[str]]:
    """Run the benchmark CLI and return the scenario ids that ran for each config."""
    result = CliRunner().invoke(
        cli.main,
        [
            "run",
            "--dataset",
            str(dataset),
            "--output_dir",
            str(output_dir),
            "--oracle",
            "--num_runs",
            "1",
            "--max_concurrent_scenarios",
            "1",
            *args,
        ],
        standalone_mode=False,
    )
    assert result.exception is None, result.exception
    return {
        config: {scenario_id for scenario_id, _ in config_result.scenario_results}
        for config, config_result in result.return_value.items()
    }


def test_directory_of_scenario_files(tmp_path):
    write_scenario(tmp_path / "scenarios", "scenario_a")
    write_scenario(tmp_path / "scenarios", "scenario_b")

    ran = run_benchmark(tmp_path / "scenarios", tmp_path / "out")

    assert ran == {"local": {"scenario_a", "scenario_b"}}
    stats = json.loads((tmp_path / "out" / "benchmark_stats.json").read_text())
    assert stats["statistics"]["global"]["total_runs"] == 2
    assert list(stats["statistics"]["per_capability"]) == ["local"]


def test_jsonl_file_listing_scenarios(tmp_path):
    path_a = write_scenario(tmp_path / "scenarios", "scenario_a")
    write_scenario(tmp_path / "scenarios", "scenario_b")
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(json.dumps({"trace_id": str(path_a)}) + "\n")

    assert run_benchmark(dataset, tmp_path / "out") == {"local": {"scenario_a"}}


@pytest.mark.parametrize(
    "args, expected",
    [
        ([], {"execution": {"scenario_a"}, "time": {"scenario_b"}}),
        (["--config", "time"], {"time": {"scenario_b"}}),
    ],
)
def test_capability_subdirectories_keep_their_configs(tmp_path, args, expected):
    write_scenario(tmp_path / "scenarios" / "execution", "scenario_a")
    write_scenario(tmp_path / "scenarios" / "time", "scenario_b")

    assert run_benchmark(tmp_path / "scenarios", tmp_path / "out", *args) == expected
