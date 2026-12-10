# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Tests for ContainerRunner."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from gaia2_runner.launcher import ContainerLauncher
from gaia2_runner.runner import CarriedState, ContainerRunner

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_scenario(
    tmpdir: Path,
    *,
    scenario_id: str = "test_scenario",
    duration: float | None = None,
    events: list | None = None,
    faketime: str | None = None,
) -> Path:
    """Create a minimal scenario JSON and return its path."""
    data: dict = {
        "metadata": {
            "definition": {
                "scenario_id": scenario_id,
            },
        },
    }
    if duration is not None:
        data["metadata"]["definition"]["duration"] = duration
    if faketime is not None:
        data["metadata"]["definition"]["start_time"] = 1728975600.0
    if events is not None:
        data["events"] = events
    path = tmpdir / f"{scenario_id}.json"
    path.write_text(json.dumps(data))
    return path


def _make_user_event(content: str = "Do the task") -> dict:
    """Create a USER event with send_message_to_agent."""
    return {
        "event_type": "USER",
        "event_id": "Event-USER-abc",
        "action": {
            "function": "send_message_to_agent",
            "args": {"content": content},
        },
    }


def _mock_launcher() -> MagicMock:
    """Create a mock ContainerLauncher with sensible defaults."""
    launcher = MagicMock(spec=ContainerLauncher)
    launcher.launch.return_value = "container-123"
    launcher.get_host_adapter_port.return_value = None
    launcher.exec.return_value = ""
    return launcher


def _make_runner(launcher: MagicMock | None = None) -> ContainerRunner:
    """Create a ContainerRunner with a mock launcher."""
    return ContainerRunner(
        launcher=launcher or _mock_launcher(),
        image="test-image:latest",
    )


@pytest.fixture(autouse=True)
def required_judge_env(monkeypatch) -> None:
    """Provide required judge settings for direct runner tests by default."""
    monkeypatch.setenv("GAIA2_JUDGE_MODEL", "judge-model-test")
    monkeypatch.setenv("GAIA2_JUDGE_PROVIDER", "judge-provider-test")


# ---------------------------------------------------------------------------
# TestExtractMessageText
# ---------------------------------------------------------------------------


class TestExtractMessageText:
    def test_plain_string(self) -> None:
        assert ContainerRunner._extract_message_text("hello") == "hello"

    def test_dict_with_string_content(self) -> None:
        assert ContainerRunner._extract_message_text({"content": "hi"}) == "hi"

    def test_dict_with_content_blocks(self) -> None:
        raw = {
            "content": [
                {"type": "text", "text": "line1"},
                {"type": "text", "text": "line2"},
            ]
        }
        assert ContainerRunner._extract_message_text(raw) == "line1\nline2"

    def test_dict_with_mixed_blocks(self) -> None:
        raw = {"content": ["plain", {"type": "text", "text": "block"}]}
        assert ContainerRunner._extract_message_text(raw) == "plain\nblock"

    def test_dict_with_error_message(self) -> None:
        raw = {"errorMessage": "something failed"}
        assert ContainerRunner._extract_message_text(raw) == "something failed"

    def test_none_returns_empty(self) -> None:
        assert ContainerRunner._extract_message_text(None) == ""

    def test_number_returns_str(self) -> None:
        assert ContainerRunner._extract_message_text(42) == "42"


# ---------------------------------------------------------------------------
# TestExtractResponseFromEvents
# ---------------------------------------------------------------------------


class TestExtractResponseFromEvents:
    def test_extracts_send_message_to_user(self) -> None:
        events = "\n".join(
            [
                json.dumps(
                    {
                        "app": "EmailClientV2",
                        "fn": "send_email",
                        "args": {},
                        "w": True,
                    }
                ),
                json.dumps(
                    {
                        "app": "AgentUserInterface",
                        "fn": "send_message_to_user",
                        "args": {"content": "Done!"},
                        "w": True,
                    }
                ),
            ]
        )
        assert ContainerRunner._extract_response_from_events(events) == "Done!"

    def test_returns_last_message(self) -> None:
        events = "\n".join(
            [
                json.dumps(
                    {
                        "app": "AgentUserInterface",
                        "fn": "send_message_to_user",
                        "args": {"content": "First"},
                        "w": True,
                    }
                ),
                json.dumps(
                    {
                        "app": "AgentUserInterface",
                        "fn": "send_message_to_user",
                        "args": {"content": "Second"},
                        "w": True,
                    }
                ),
            ]
        )
        assert ContainerRunner._extract_response_from_events(events) == "Second"

    def test_no_message_returns_none(self) -> None:
        events = json.dumps(
            {"app": "Calendar", "fn": "add_event", "args": {}, "w": True}
        )
        assert ContainerRunner._extract_response_from_events(events) is None

    def test_empty_string(self) -> None:
        assert ContainerRunner._extract_response_from_events("") is None

    def test_malformed_json_skipped(self) -> None:
        events = "not json\n" + json.dumps(
            {
                "app": "AgentUserInterface",
                "fn": "send_message_to_user",
                "args": {"content": "ok"},
                "w": True,
            }
        )
        assert ContainerRunner._extract_response_from_events(events) == "ok"


# ---------------------------------------------------------------------------
# TestExtractUserTask
# ---------------------------------------------------------------------------


class TestExtractUserTask:
    def test_current_format(self) -> None:
        runner = _make_runner()
        data = {
            "events": [_make_user_event("Hello agent")],
        }
        assert runner._extract_user_task(data) == "Hello agent"

    def test_legacy_format(self) -> None:
        runner = _make_runner()
        data = {
            "events": [
                {
                    "event_type": "USER",
                    "action": {
                        "function_name": "send_message_to_agent",
                        "args": {"content": "Legacy task"},
                    },
                }
            ],
        }
        assert runner._extract_user_task(data) == "Legacy task"

    def test_list_args_format(self) -> None:
        runner = _make_runner()
        data = {
            "events": [
                {
                    "event_type": "USER",
                    "action": {
                        "function": "send_message_to_agent",
                        "args": [{"name": "content", "value": "List format"}],
                    },
                }
            ],
        }
        assert runner._extract_user_task(data) == "List format"

    def test_no_events(self) -> None:
        runner = _make_runner()
        assert runner._extract_user_task({}) is None

    def test_no_user_event(self) -> None:
        runner = _make_runner()
        data = {
            "events": [
                {
                    "event_type": "AGENT",
                    "action": {"function": "send_email", "args": {}},
                }
            ],
        }
        assert runner._extract_user_task(data) is None


# ---------------------------------------------------------------------------
# TestLoadScenario
# ---------------------------------------------------------------------------


class TestLoadScenario:
    def test_loads_valid_scenario(self, tmp_path: Path) -> None:
        path = _make_scenario(tmp_path, scenario_id="scen_abc")
        runner = _make_runner()
        result_path, data, scenario_id = runner._load_scenario(str(path))
        assert scenario_id == "scen_abc"
        assert data["metadata"]["definition"]["scenario_id"] == "scen_abc"
        assert result_path == path.resolve()

    def test_missing_file_raises(self) -> None:
        runner = _make_runner()
        with pytest.raises(FileNotFoundError):
            runner._load_scenario("/nonexistent/path.json")

    def test_missing_scenario_id_defaults_to_unknown(self, tmp_path: Path) -> None:
        path = tmp_path / "bare.json"
        path.write_text(json.dumps({"metadata": {"definition": {}}}))
        runner = _make_runner()
        _, _, scenario_id = runner._load_scenario(str(path))
        assert scenario_id == "unknown"


# ---------------------------------------------------------------------------
# TestJudgeContext
# ---------------------------------------------------------------------------

_JUDGE_TEXT = "Find the txt file about Copa America 2024 in my news folder."


def _write_judge_context(scenario_path: Path, turns: dict, version: int = 1) -> Path:
    """Write ``<scenario stem>.judge_context.json`` next to *scenario_path*."""
    path = scenario_path.with_name(scenario_path.stem + ".judge_context.json")
    path.write_text(
        json.dumps(
            {"version": version, "turns": {k: {"text": v} for k, v in turns.items()}}
        )
    )
    path.chmod(0o600)
    return path


class TestJudgeContext:
    """The judge-only task text sidecar (gaia2_core.judge_context)."""

    def _run(self, scenario_path: Path, daemon_status: dict) -> tuple[dict, MagicMock]:
        launcher = _mock_launcher()
        runner = _make_runner(launcher)

        def fake_poll(*_args, **_kwargs):
            runner._last_daemon_status = daemon_status
            return "Agent response", daemon_status["status"]

        with (
            patch.object(runner, "_poll_for_response", side_effect=fake_poll),
            patch.object(runner, "_collect_events", return_value=("", None)),
            patch.object(runner, "_extract_trace_file"),
        ):
            return runner.run_scenario(str(scenario_path)), launcher

    @pytest.mark.parametrize(
        "turns, version, expected",
        [
            ({"Event-USER-abc": _JUDGE_TEXT}, 2, "unsupported version 2"),
            ({"Event-USER-typo": _JUDGE_TEXT}, 1, "Event-USER-typo"),
        ],
    )
    def test_a_bad_judge_context_fails_before_launch(
        self, tmp_path: Path, turns: dict, version: int, expected: str
    ) -> None:
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        _write_judge_context(scenario_path, turns, version)

        result, launcher = self._run(scenario_path, {"status": "complete"})

        launcher.launch.assert_not_called()
        assert result["success"] is None
        assert expected in result["error"]
        assert _JUDGE_TEXT not in result["error"]

    def test_a_world_readable_judge_context_fails_before_launch(
        self, tmp_path: Path
    ) -> None:
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        _write_judge_context(scenario_path, {"Event-USER-abc": _JUDGE_TEXT}).chmod(
            0o644
        )

        result, launcher = self._run(scenario_path, {"status": "complete"})

        launcher.launch.assert_not_called()
        assert result["success"] is None
        assert "chmod 600" in result["error"]

    def test_verdict_stands_when_the_daemon_applied_the_judge_context(
        self, tmp_path: Path
    ) -> None:
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        _write_judge_context(scenario_path, {"Event-USER-abc": _JUDGE_TEXT})

        result, launcher = self._run(
            scenario_path,
            {
                "status": "complete",
                "turn": 1,
                "nb_turns": 1,
                "judge_context_turns": 1,
                "judgment": {"success": True},
            },
        )

        launcher.launch.assert_called_once()
        assert result["success"] is True
        assert result["reward"] == 1.0

    def test_verdict_is_discarded_when_the_daemon_did_not_apply_it(
        self, tmp_path: Path
    ) -> None:
        # An image without judge-context support grades the carrier text;
        # its verdict must not be scored as if it graded the prompt.
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        _write_judge_context(scenario_path, {"Event-USER-abc": _JUDGE_TEXT})

        result, _ = self._run(
            scenario_path,
            {
                "status": "complete",
                "turn": 1,
                "nb_turns": 1,
                "judgment": {"success": True},
            },
        )

        assert result["success"] is None
        assert "reward" not in result
        assert "applied 0" in result["error"]
        assert _JUDGE_TEXT not in json.dumps(result)

    def test_daemon_refusal_of_the_judge_context_is_reported(
        self, tmp_path: Path
    ) -> None:
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        _write_judge_context(scenario_path, {"Event-USER-abc": _JUDGE_TEXT})
        reason = (
            "Invalid judge context: judge context /var/gaia2/judge_context.json: "
            "mode is 0640; it must be 0600"
        )

        result, _ = self._run(
            scenario_path,
            {"status": "error", "turn": 0, "nb_turns": 1, "error": reason},
        )

        assert result["success"] is None
        assert result["error"] == f"Daemon error: {reason} (0 tool calls; see eventd.log)"


# ---------------------------------------------------------------------------
# TestBuildContainerEnv
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# TestScenarioTimeout
# ---------------------------------------------------------------------------


class TestScenarioTimeout:
    """Test per-scenario timeout from duration field."""

    def _run_with_timeout(
        self,
        tmp_path: Path,
        *,
        duration: float | None = None,
        simulate_timeout: bool = False,
        daemon_judgment: dict | None = None,
        response_timeout: int = 1200,
    ) -> dict:
        """Helper: run a scenario with mocked internals, return result."""
        scenario_path = _make_scenario(
            tmp_path,
            duration=duration,
            events=[_make_user_event()],
        )
        launcher = _mock_launcher()
        runner = _make_runner(launcher)

        # Build daemon status based on test params
        if daemon_judgment is not None:
            daemon_data = {
                "status": "complete",
                "turn": 1,
                "nb_turns": 1,
                "judgment": daemon_judgment,
            }
        elif simulate_timeout:
            daemon_data = {
                "status": "error",
                "turn": 0,
                "nb_turns": 1,
                "num_events": 5,
            }
        else:
            daemon_data = {
                "status": "complete",
                "turn": 1,
                "nb_turns": 1,
                "judgment": {"success": True},
            }

        # Mock _poll_for_response to return immediately
        if simulate_timeout:
            # Simulate elapsed time exceeding the timeout
            def fake_poll(url, timeout=600, **kwargs):
                runner._last_daemon_status = daemon_data
                # Sleep just enough so timed_out = True
                # (poll_elapsed >= effective_timeout - 1)
                return None, "timeout"

            # We need to make poll_elapsed >= effective_timeout - 1
            # Patch time.monotonic to simulate elapsed time
            effective_timeout = (
                max(int(duration) + 60, response_timeout)
                if duration is not None
                else response_timeout
            )
            start_time = 1000.0
            with (
                patch.object(runner, "_poll_for_response", side_effect=fake_poll),
                patch.object(runner, "_collect_events", return_value=("", None)),
                patch.object(runner, "_extract_trace_file"),
                patch.object(runner, "_save_artifacts"),
                patch.object(runner, "_extract_daemon_logs"),
                patch("gaia2_runner.runner.time") as mock_time,
            ):
                mock_time.monotonic.side_effect = [
                    start_time,  # poll_start
                    start_time + effective_timeout,  # poll_elapsed check
                ]
                return runner.run_scenario(
                    str(scenario_path), response_timeout=response_timeout
                )
        else:

            def fake_poll(url, timeout=600, **kwargs):
                runner._last_daemon_status = daemon_data
                return "Agent response", "complete"

            with (
                patch.object(runner, "_poll_for_response", side_effect=fake_poll),
                patch.object(runner, "_collect_events", return_value=("", None)),
                patch.object(runner, "_extract_trace_file"),
                patch.object(runner, "_save_artifacts"),
                patch.object(runner, "_extract_daemon_logs"),
            ):
                return runner.run_scenario(
                    str(scenario_path), response_timeout=response_timeout
                )

    def test_duration_timeout_is_fail(self, tmp_path: Path) -> None:
        """Timeout with scenario duration should be FAIL, not ERROR."""
        result = self._run_with_timeout(tmp_path, duration=330.0, simulate_timeout=True)
        assert result["success"] is False
        assert "Scenario timeout" in result["failure_reasons"][0]
        assert "330s" in result["failure_reasons"][0]

    def test_timeout_without_duration_is_error(self, tmp_path: Path) -> None:
        """Timeout without duration should be ERROR (success=None)."""
        result = self._run_with_timeout(
            tmp_path, duration=None, simulate_timeout=True, response_timeout=600
        )
        assert result["success"] is None
        assert "error" in result

    def test_judgment_pass_not_affected_by_duration(self, tmp_path: Path) -> None:
        """If daemon judged PASS, duration doesn't change the result."""
        result = self._run_with_timeout(
            tmp_path,
            duration=330.0,
            daemon_judgment={"success": True},
        )
        assert result["success"] is True

    def test_judgment_fail_not_affected_by_duration(self, tmp_path: Path) -> None:
        """If daemon judged FAIL, duration doesn't change the result."""
        result = self._run_with_timeout(
            tmp_path,
            duration=330.0,
            daemon_judgment={"success": False, "failure_reason": "wrong args"},
        )
        assert result["success"] is False
        assert "wrong args" in result["failure_reasons"][0]

    def test_inconclusive_judgment_is_error(self, tmp_path: Path) -> None:
        """A judge LLM failure is an error (success=None), not a FAIL."""
        result = self._run_with_timeout(
            tmp_path,
            daemon_judgment={
                "success": False,
                "failure_reason": "a1: inconclusive (user_message_checker)",
                "inconclusive": True,
            },
        )
        assert result["success"] is None
        assert "Judge inconclusive" in result["error"]
        assert "failure_reasons" not in result
        assert "reward" not in result

    def test_conclusive_fail_stays_fail(self, tmp_path: Path) -> None:
        """A verdict that carries inconclusive=False is still a FAIL."""
        result = self._run_with_timeout(
            tmp_path,
            daemon_judgment={
                "success": False,
                "failure_reason": "wrong args",
                "inconclusive": False,
            },
        )
        assert result["success"] is False
        assert result["reward"] == 0.0

    def test_no_duration_uses_response_timeout(self, tmp_path: Path) -> None:
        """Without duration, the CLI --timeout value is used."""
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        launcher = _mock_launcher()
        runner = _make_runner(launcher)

        captured_timeout = {}

        def capture_poll(url, timeout=600, **kwargs):
            captured_timeout["value"] = timeout
            runner._last_daemon_status = {
                "status": "complete",
                "turn": 1,
                "nb_turns": 1,
                "judgment": {"success": True},
            }
            return "ok", "complete"

        with (
            patch.object(runner, "_poll_for_response", side_effect=capture_poll),
            patch.object(runner, "_collect_events", return_value=("", None)),
            patch.object(runner, "_extract_trace_file"),
            patch.object(runner, "_save_artifacts"),
            patch.object(runner, "_extract_daemon_logs"),
        ):
            runner.run_scenario(str(scenario_path), response_timeout=800)

        assert captured_timeout["value"] == 800

    def test_duration_does_not_lower_timeout(self, tmp_path: Path) -> None:
        """With duration=330 and response_timeout=1200, effective timeout should be 1200 (max wins)."""
        scenario_path = _make_scenario(
            tmp_path, duration=330.0, events=[_make_user_event()]
        )
        launcher = _mock_launcher()
        runner = _make_runner(launcher)

        captured_timeout = {}

        def capture_poll(url, timeout=600, **kwargs):
            captured_timeout["value"] = timeout
            runner._last_daemon_status = {
                "status": "complete",
                "turn": 1,
                "nb_turns": 1,
                "judgment": {"success": True},
            }
            return "ok", "complete"

        with (
            patch.object(runner, "_poll_for_response", side_effect=capture_poll),
            patch.object(runner, "_collect_events", return_value=("", None)),
            patch.object(runner, "_extract_trace_file"),
            patch.object(runner, "_save_artifacts"),
            patch.object(runner, "_extract_daemon_logs"),
        ):
            runner.run_scenario(str(scenario_path), response_timeout=1200)

        # max(330+60, 1200) = 1200
        assert captured_timeout["value"] == 1200

    def test_duration_raises_timeout(self, tmp_path: Path) -> None:
        """With duration=330 and response_timeout=200, effective timeout should be 390 (duration+60 wins)."""
        scenario_path = _make_scenario(
            tmp_path, duration=330.0, events=[_make_user_event()]
        )
        launcher = _mock_launcher()
        runner = _make_runner(launcher)

        captured_timeout = {}

        def capture_poll(url, timeout=600, **kwargs):
            captured_timeout["value"] = timeout
            runner._last_daemon_status = {
                "status": "complete",
                "turn": 1,
                "nb_turns": 1,
                "judgment": {"success": True},
            }
            return "ok", "complete"

        with (
            patch.object(runner, "_poll_for_response", side_effect=capture_poll),
            patch.object(runner, "_collect_events", return_value=("", None)),
            patch.object(runner, "_extract_trace_file"),
            patch.object(runner, "_save_artifacts"),
            patch.object(runner, "_extract_daemon_logs"),
        ):
            runner.run_scenario(str(scenario_path), response_timeout=200)

        # max(330+60, 200) = 390
        assert captured_timeout["value"] == 390


class TestDaemonStatusFallback:
    def test_http_status_success_does_not_copy_daemon_status(self) -> None:
        launcher = _mock_launcher()
        runner = _make_runner(launcher)
        response = MagicMock()
        response.json.return_value = {
            "status": "complete",
            "turn": 1,
            "nb_turns": 1,
            "num_events": 3,
            "last_response": "done",
            "judgment": {"success": True},
        }
        runner._local_session.get = MagicMock(return_value=response)

        agent_response, daemon_status = runner._poll_for_response(
            "http://127.0.0.1:8090",
            timeout=1,
            interval=0,
            container_id="container-123",
        )

        assert agent_response == "done"
        assert daemon_status == "complete"
        assert runner._last_daemon_status == response.json.return_value
        launcher.copy_from.assert_not_called()

    def test_polling_falls_back_to_container_daemon_status(self) -> None:
        launcher = _mock_launcher()

        def fake_copy_from(container_id: str, src: str, dst: str) -> None:
            Path(dst).write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "turn": 1,
                        "nb_turns": 1,
                        "num_events": 4,
                        "last_response": "45",
                        "judgment": {"success": True},
                    }
                )
            )

        launcher.copy_from.side_effect = fake_copy_from
        runner = _make_runner(launcher)
        runner._local_session.get = MagicMock(side_effect=ConnectionError("refused"))

        agent_response, daemon_status = runner._poll_for_response(
            "http://127.0.0.1:8090",
            timeout=5,
            interval=0,
            container_id="container-123",
        )

        assert agent_response == "45"
        assert daemon_status == "complete"
        assert runner._last_daemon_status["judgment"]["success"] is True
        assert runner._local_session.get.call_count == 5
        launcher.copy_from.assert_called_once()

    def test_run_scenario_uses_extracted_daemon_status_fallback(
        self,
        tmp_path: Path,
    ) -> None:
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        output_dir = tmp_path / "out"
        runner = _make_runner()

        def fake_extract_daemon_logs(container_id: str, artifact_dir: Path) -> None:
            (artifact_dir / "daemon_status.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "turn": 1,
                        "nb_turns": 1,
                        "last_response": "recovered response",
                        "judgment": {"success": True, "failure_reason": ""},
                    }
                )
            )

        with (
            patch.object(
                runner,
                "_poll_for_response",
                return_value=(None, "activity_timeout"),
            ),
            patch.object(runner, "_collect_events", return_value=("", None)),
            patch.object(
                runner,
                "_extract_daemon_logs",
                side_effect=fake_extract_daemon_logs,
            ),
            patch.object(runner, "_extract_trace_file"),
        ):
            result = runner.run_scenario(
                str(scenario_path),
                output_dir=str(output_dir),
            )

        assert result["success"] is True
        assert result["reward"] == 1.0
        assert result["agent_response"] == "recovered response"
        assert result["daemon_status"]["judgment"]["success"] is True

    def test_malformed_daemon_status_file_is_ignored(self, tmp_path: Path) -> None:
        runner = _make_runner()
        malformed = tmp_path / "daemon_status.json"
        malformed.write_text("{not-json")
        missing = tmp_path / "missing.json"

        assert runner._read_daemon_status_file(malformed) is None
        assert runner._read_daemon_status_file(missing) is None

    def test_run_scenario_resets_stale_daemon_status(
        self,
        tmp_path: Path,
    ) -> None:
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        runner = _make_runner()
        runner._last_daemon_status = {
            "status": "complete",
            "judgment": {"success": True},
        }

        with (
            patch.object(
                runner,
                "_poll_for_response",
                return_value=("fresh response", "activity_timeout"),
            ),
            patch.object(
                runner,
                "_collect_events",
                return_value=("", "fresh response"),
            ),
            patch.object(runner, "_extract_trace_file"),
        ):
            result = runner.run_scenario(str(scenario_path))

        assert result["success"] is None
        assert result["agent_response"] == "fresh response"
        assert result["daemon_status"] == {}


class TestExtractDaemonLogs:
    def test_judgments_come_from_the_gaia2_only_log_dir(self, tmp_path: Path) -> None:
        launcher = _mock_launcher()

        def copy_from(container_id: str, src: str, dst: str) -> None:
            Path(dst).write_text(src)

        launcher.copy_from.side_effect = copy_from
        runner = _make_runner(launcher)

        runner._extract_daemon_logs("container-123", tmp_path)

        assert (tmp_path / "daemon_judgments.jsonl").read_text() == (
            "/var/gaia2/logs/judgments.jsonl"
        )
        sources = [call.args[1] for call in launcher.copy_from.call_args_list]
        assert "/var/gaia2/state/judgments.jsonl" not in sources

    def test_judgments_fall_back_to_the_state_dir_on_older_images(
        self, tmp_path: Path
    ) -> None:
        launcher = _mock_launcher()

        def copy_from(container_id: str, src: str, dst: str) -> None:
            if src.startswith("/var/gaia2/logs/"):
                raise RuntimeError("no such file")
            Path(dst).write_text(src)

        launcher.copy_from.side_effect = copy_from
        runner = _make_runner(launcher)

        runner._extract_daemon_logs("container-123", tmp_path)

        assert (tmp_path / "daemon_judgments.jsonl").read_text() == (
            "/var/gaia2/state/judgments.jsonl"
        )

    def test_daemon_status_read_prefers_logs_then_state(self, tmp_path: Path) -> None:
        launcher = _mock_launcher()
        seen: list[str] = []

        def copy_from(container_id: str, src: str, dst: str) -> None:
            seen.append(src)
            if src == "/var/gaia2/logs/daemon_status.json":
                Path(dst).write_text(
                    '{"status": "stopped", "judgment": {"success": false}}'
                )
            else:
                raise FileNotFoundError(src)

        launcher.copy_from.side_effect = copy_from
        runner = _make_runner(launcher)

        data = runner._read_daemon_status_from_container("c123")

        assert data is not None
        assert data["judgment"]["success"] is False
        assert seen[0] == "/var/gaia2/logs/daemon_status.json"

    def test_daemon_status_read_does_not_fall_back_to_state_on_new_images(
        self, tmp_path: Path
    ) -> None:
        # New image (log dir present) with a missing log-dir verdict copy must
        # NOT read the agent-writable state copy to decide the grade.
        launcher = _mock_launcher()
        seen: list[str] = []

        def copy_from(container_id: str, src: str, dst: str) -> None:
            seen.append(src)
            if src == "/var/gaia2/logs":
                return  # the gaia2-only log dir exists
            if src == "/var/gaia2/state/daemon_status.json":
                Path(dst).write_text('{"judgment": {"success": true}}')
                return
            raise FileNotFoundError(src)  # no log-dir verdict copy

        launcher.copy_from.side_effect = copy_from
        runner = _make_runner(launcher)

        data = runner._read_daemon_status_from_container("c123")

        assert data is None
        assert "/var/gaia2/state/daemon_status.json" not in seen

    def test_daemon_status_read_falls_back_to_state_on_old_images(
        self, tmp_path: Path
    ) -> None:
        # Old image (no log dir): the state copy is still the only verdict.
        launcher = _mock_launcher()

        def copy_from(container_id: str, src: str, dst: str) -> None:
            if src == "/var/gaia2/state/daemon_status.json":
                Path(dst).write_text('{"judgment": {"success": true}}')
                return
            raise FileNotFoundError(src)  # no log dir, no log-dir copy

        launcher.copy_from.side_effect = copy_from
        runner = _make_runner(launcher)

        data = runner._read_daemon_status_from_container("c123")

        assert data is not None
        assert data["judgment"]["success"] is True

    def test_extracted_daemon_status_does_not_fall_back_to_state_on_new_images(
        self, tmp_path: Path
    ) -> None:
        # Same gate for the extraction path (its artifact feeds the verdict):
        # a missing log-dir copy on a new image must not pull the state copy.
        launcher = _mock_launcher()
        seen: list[str] = []

        def copy_from(container_id: str, src: str, dst: str) -> None:
            seen.append(src)
            if src == "/var/gaia2/logs":
                return  # log dir exists
            if src == "/var/gaia2/logs/daemon_status.json":
                raise FileNotFoundError(src)  # verdict copy missing
            if src == "/var/gaia2/state/daemon_status.json":
                Path(dst).write_text("STATE-VERDICT")
                return
            Path(dst).write_text(src)

        launcher.copy_from.side_effect = copy_from
        runner = _make_runner(launcher)

        runner._extract_daemon_logs("c123", tmp_path)

        assert not (tmp_path / "daemon_status.json").exists()
        assert "/var/gaia2/state/daemon_status.json" not in seen

    def test_extracted_daemon_status_falls_back_to_state_on_old_images(
        self, tmp_path: Path
    ) -> None:
        launcher = _mock_launcher()

        def copy_from(container_id: str, src: str, dst: str) -> None:
            if src.startswith("/var/gaia2/logs"):
                raise FileNotFoundError(src)  # no log dir and no log-dir copy
            if src == "/var/gaia2/state/daemon_status.json":
                Path(dst).write_text("STATE-VERDICT")
                return
            Path(dst).write_text(src)

        launcher.copy_from.side_effect = copy_from
        runner = _make_runner(launcher)

        runner._extract_daemon_logs("c123", tmp_path)

        assert (tmp_path / "daemon_status.json").read_text() == "STATE-VERDICT"


class TestDaemonFatalError:
    """A daemon that cannot run the scenario fails the run in seconds."""

    _SETUP_ERROR = (
        "gaia2-eventd setup failed: FileNotFoundError: "
        "[Errno 2] No such file or directory (at ssl.py:707 in create_default_context)"
    )

    def _status_response(self, data: dict) -> MagicMock:
        response = MagicMock()
        response.json.return_value = data
        return response

    def test_poll_returns_as_soon_as_daemon_reports_error(self) -> None:
        runner = _make_runner()
        data = {
            "status": "error",
            "turn": 0,
            "nb_turns": 1,
            "num_events": 0,
            "error": self._SETUP_ERROR,
        }
        runner._local_session.get = MagicMock(return_value=self._status_response(data))

        agent_response, daemon_status = runner._poll_for_response(
            "http://127.0.0.1:8090", timeout=600, interval=0
        )

        assert (agent_response, daemon_status) == (None, "error")
        assert runner._local_session.get.call_count == 1
        assert runner._last_daemon_status["error"] == self._SETUP_ERROR

    @staticmethod
    def _clocked_get(statuses, step: float):
        """A fake GET /status that advances a fake clock by *step* per poll."""
        clock = {"now": 0.0}

        def get(*_args, **_kwargs):
            clock["now"] += step
            response = MagicMock()
            response.json.return_value = next(statuses)
            return response

        return get, lambda: clock["now"]

    def test_poll_gives_up_when_daemon_never_writes_status(self) -> None:
        runner = _make_runner()
        polls = iter([{"status": "waiting"}] * 10)
        get, now = self._clocked_get(polls, step=61.0)
        runner._local_session.get = MagicMock(side_effect=get)

        with patch("gaia2_runner.runner.time") as mock_time:
            mock_time.monotonic.side_effect = now
            agent_response, daemon_status = runner._poll_for_response(
                "http://127.0.0.1:8090", timeout=600, interval=0
            )

        assert (agent_response, daemon_status) == (None, "daemon_missing")
        assert runner._local_session.get.call_count == 2  # at 61 s and 122 s

    def test_poll_keeps_waiting_once_daemon_has_reported(self) -> None:
        """A slow agent is not a dead daemon: no startup cut-off after "running"."""
        runner = _make_runner()
        polls = iter(
            [
                {"status": "running", "turn": 0, "nb_turns": 1, "num_events": 0},
                {"status": "waiting"},  # status file briefly unreadable
                {"status": "complete", "turn": 1, "nb_turns": 1, "num_events": 3},
            ]
        )
        get, now = self._clocked_get(polls, step=100.0)
        runner._local_session.get = MagicMock(side_effect=get)

        with patch("gaia2_runner.runner.time") as mock_time:
            mock_time.monotonic.side_effect = now
            _, daemon_status = runner._poll_for_response(
                "http://127.0.0.1:8090", timeout=600, interval=0
            )

        assert daemon_status == "complete"

    def test_run_scenario_reports_daemon_error_message(self, tmp_path: Path) -> None:
        """Before: "Agent produced no response and no events" after 600 s."""
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        launcher = _mock_launcher()
        launcher.exec.return_value = ""  # empty events.jsonl
        runner = _make_runner(launcher)
        data = {
            "status": "error",
            "turn": 0,
            "nb_turns": 1,
            "num_events": 0,
            "error": self._SETUP_ERROR,
        }
        runner._local_session.get = MagicMock(return_value=self._status_response(data))

        with (
            patch.object(runner, "_extract_trace_file"),
            patch.object(runner, "_extract_daemon_logs"),
        ):
            result = runner.run_scenario(str(scenario_path))

        assert result["success"] is None
        assert result["error"] == (
            f"Daemon error: {self._SETUP_ERROR} (0 tool calls; see eventd.log)"
        )
        assert result["daemon_status"]["error"] == self._SETUP_ERROR

    def test_run_scenario_reports_missing_daemon(self, tmp_path: Path) -> None:
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        runner = _make_runner()

        with (
            patch.object(
                runner, "_poll_for_response", return_value=(None, "daemon_missing")
            ),
            patch.object(runner, "_extract_trace_file"),
            patch.object(runner, "_extract_daemon_logs"),
        ):
            result = runner.run_scenario(str(scenario_path))

        assert result["success"] is None
        assert result["error"].startswith(
            "Daemon error: gaia2-eventd wrote no status within 120s"
        )

    def test_daemon_error_wins_over_scenario_timeout(self, tmp_path: Path) -> None:
        """An infrastructure failure is an error, never a model FAIL.

        Without a daemon error the same timeout is a FAIL
        (TestScenarioTimeout.test_duration_timeout_is_fail).
        """
        scenario_path = _make_scenario(
            tmp_path, duration=330.0, events=[_make_user_event()]
        )
        runner = _make_runner()

        def fake_poll(url, timeout=600, **kwargs):
            runner._last_daemon_status = {"status": "error", "error": "boom"}
            return None, "error"

        with (
            patch.object(runner, "_poll_for_response", side_effect=fake_poll),
            patch.object(runner, "_collect_events", return_value=("", None)),
            patch.object(runner, "_extract_trace_file"),
            patch.object(runner, "_extract_daemon_logs"),
            patch("gaia2_runner.runner.time") as mock_time,
        ):
            mock_time.monotonic.side_effect = [1000.0, 1000.0 + 1200]
            result = runner.run_scenario(str(scenario_path), response_timeout=1200)

        assert result["success"] is None
        assert result["error"].startswith("Daemon error: boom")

    def test_status_without_error_keeps_existing_message(self, tmp_path: Path) -> None:
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        runner = _make_runner()

        def fake_poll(url, timeout=600, **kwargs):
            runner._last_daemon_status = {"status": "error", "num_events": 2}
            return None, "error"

        with (
            patch.object(runner, "_poll_for_response", side_effect=fake_poll),
            patch.object(runner, "_collect_events", return_value=("x\n", None)),
            patch.object(runner, "_extract_trace_file"),
            patch.object(runner, "_extract_daemon_logs"),
        ):
            result = runner.run_scenario(str(scenario_path))

        assert result["error"].startswith("Daemon error: no turn boundary detected")

    def test_empty_run_without_daemon_error_still_raises(self) -> None:
        runner = _make_runner()
        with pytest.raises(RuntimeError, match="no response and no events"):
            runner._collect_events("container-123", None)


class TestBuildContainerEnv:
    def test_uses_required_judge_config_without_judge_type(self) -> None:
        runner = _make_runner()

        env = runner._build_container_env(
            scenario_data={"metadata": {"definition": {}}},
            container_env={"BASE_URL": "https://example.invalid/v1"},
            output_dir=None,
        )

        assert env["GAIA2_JUDGE_FINAL_TURN"] == "1"
        assert env["GAIA2_JUDGE_MODEL"] == "judge-model-test"
        assert env["GAIA2_JUDGE_PROVIDER"] == "judge-provider-test"
        assert "GAIA2_JUDGE_TYPE" not in env

    def test_requires_judge_model_and_provider(self, monkeypatch) -> None:
        monkeypatch.delenv("GAIA2_JUDGE_MODEL", raising=False)
        monkeypatch.delenv("GAIA2_JUDGE_PROVIDER", raising=False)

        runner = _make_runner()

        with pytest.raises(RuntimeError, match="GAIA2_JUDGE_MODEL"):
            runner._build_container_env(
                scenario_data={"metadata": {"definition": {}}},
                container_env={},
                output_dir=None,
            )

    def test_resolves_judge_api_key_from_provider_env(self, monkeypatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "judge-test-key")

        runner = _make_runner()

        env = runner._build_container_env(
            scenario_data={"metadata": {"definition": {}}},
            container_env={
                "GAIA2_JUDGE_MODEL": "judge-model-test",
                "GAIA2_JUDGE_PROVIDER": "openai",
            },
            output_dir=None,
        )

        assert env["GAIA2_JUDGE_API_KEY"] == "judge-test-key"

    def test_does_not_export_provider_specific_judge_keys(self, monkeypatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "judge-test-key")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "unused-judge-key")

        runner = _make_runner()

        env = runner._build_container_env(
            scenario_data={"metadata": {"definition": {}}},
            container_env={
                "GAIA2_JUDGE_MODEL": "judge-model-test",
                "GAIA2_JUDGE_PROVIDER": "openai",
            },
            output_dir=None,
        )

        assert env["GAIA2_JUDGE_API_KEY"] == "judge-test-key"
        assert "OPENAI_API_KEY" not in env
        assert "ANTHROPIC_API_KEY" not in env

    def test_forwards_judge_base_url(self) -> None:
        runner = _make_runner()

        env = runner._build_container_env(
            scenario_data={"metadata": {"definition": {}}},
            container_env={
                "GAIA2_JUDGE_MODEL": "judge-model-test",
                "GAIA2_JUDGE_PROVIDER": "openai",
                "GAIA2_JUDGE_BASE_URL": "https://judge.example/v1",
            },
            output_dir=None,
        )

        assert env["GAIA2_JUDGE_BASE_URL"] == "https://judge.example/v1"

    def test_forwards_explicit_judge_api_key(self) -> None:
        runner = _make_runner()

        env = runner._build_container_env(
            scenario_data={"metadata": {"definition": {}}},
            container_env={
                "GAIA2_JUDGE_MODEL": "judge-model-test",
                "GAIA2_JUDGE_PROVIDER": "openai",
                "GAIA2_JUDGE_API_KEY": "judge-key",
            },
            output_dir=None,
        )

        assert env["GAIA2_JUDGE_API_KEY"] == "judge-key"

    def test_resolves_judge_api_key_from_provider_specific_env(
        self, monkeypatch, caplog
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "openai-judge-key")

        runner = _make_runner()

        with caplog.at_level("WARNING"):
            env = runner._build_container_env(
                scenario_data={"metadata": {"definition": {}}},
                container_env={
                    "GAIA2_JUDGE_MODEL": "judge-model-test",
                    "GAIA2_JUDGE_PROVIDER": "openai",
                },
                output_dir=None,
            )

        assert env["GAIA2_JUDGE_API_KEY"] == "openai-judge-key"
        assert "pulling from OPENAI_API_KEY" in caplog.text


# ---------------------------------------------------------------------------
# State carried between chained scenarios (sequential runs)
# ---------------------------------------------------------------------------


def _fake_copy_from(trees: dict[str, dict[str, str]]):
    """copy_from side effect that materializes canned container directories."""

    def copy_from(container_id: str, src_path: str, dst_path: str) -> None:
        for relative, content in trees.get(src_path, {}).items():
            path = Path(dst_path) / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)

    return copy_from


class TestCarriedState:
    def _run(
        self,
        runner: ContainerRunner,
        scenario_path: Path,
        **kwargs,
    ) -> dict:
        def fake_poll(*args, **poll_kwargs):
            runner._last_daemon_status = {
                "status": "complete",
                "judgment": {"success": True},
            }
            return "done", "complete"

        with (
            patch.object(runner, "_poll_for_response", side_effect=fake_poll),
            patch.object(runner, "_collect_events", return_value=("", "done")),
            patch.object(runner, "_extract_trace_file"),
            patch.object(runner, "_extract_daemon_logs"),
        ):
            return runner.run_scenario(str(scenario_path), **kwargs)

    def test_seeds_carried_state_and_captures_the_next_one(
        self, tmp_path: Path
    ) -> None:
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        launcher = _mock_launcher()
        launcher.copy_from.side_effect = _fake_copy_from(
            {
                "/home/agent/.": {
                    "MEMORY.md": "remember",
                    ".openclaw/agents/main/sessions/main.jsonl": "{}",
                },
                "/var/gaia2/state/.": {
                    "Calendar.json": "{}",
                    "filesystem/notes.txt": "hi",
                    "events.jsonl": "",
                    "daemon_status.json": "{}",
                    "user_details.json": "{}",
                    "Calendar.lock": "",
                },
            }
        )
        runner = ContainerRunner(launcher=launcher, image="localhost/gaia2-oc:latest")
        carry_in = CarriedState(
            home_dir=tmp_path / "in_home", app_state_dir=tmp_path / "in_state"
        )
        carry_out = CarriedState(
            home_dir=tmp_path / "out_home", app_state_dir=tmp_path / "out_state"
        )

        result = self._run(
            runner,
            scenario_path,
            output_dir=str(tmp_path / "out"),
            carry_in=carry_in,
            carry_out=carry_out,
            result_metadata={"universe_id": "21", "universe_position": 3},
        )

        assert launcher.launch.call_args.kwargs["seed_dirs"] == {
            "/home/agent": str(tmp_path / "in_home"),
            "/var/gaia2/carried_state": str(tmp_path / "in_state"),
        }
        assert result["success"] is True
        assert "carry_error" not in result
        assert (tmp_path / "out_home" / "MEMORY.md").read_text() == "remember"
        assert sorted(p.name for p in (tmp_path / "out_state").iterdir()) == [
            "Calendar.json",
            "filesystem",
        ]
        saved = json.loads(
            (tmp_path / "out" / "test_scenario" / "result.json").read_text()
        )
        assert (saved["universe_id"], saved["universe_position"]) == ("21", 3)

    def test_first_scenario_of_a_chain_is_not_seeded(self, tmp_path: Path) -> None:
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        launcher = _mock_launcher()
        runner = ContainerRunner(launcher=launcher, image="localhost/gaia2-oc:latest")

        self._run(
            runner,
            scenario_path,
            carry_out=CarriedState(
                home_dir=tmp_path / "out_home", app_state_dir=tmp_path / "out_state"
            ),
        )

        assert launcher.launch.call_args.kwargs["seed_dirs"] is None

    def test_config_holding_the_api_key_is_not_carried(self, tmp_path: Path) -> None:
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        launcher = _mock_launcher()
        launcher.copy_from.side_effect = _fake_copy_from(
            {
                "/home/agent/.": {
                    ".openclaw/openclaw.json": '{"apiKey": "sk-test"}',
                    ".openclaw/agents/main/agent/auth-profiles.json": "sk-test",
                    ".openclaw/agents/main/sessions/main.jsonl": "{}",
                },
            }
        )
        runner = ContainerRunner(launcher=launcher, image="localhost/gaia2-oc:latest")
        home = tmp_path / "out_home"

        self._run(runner, scenario_path, carry_out=CarriedState(home_dir=home))

        assert sorted(
            p.relative_to(home).as_posix() for p in home.rglob("*") if p.is_file()
        ) == [".openclaw/agents/main/sessions/main.jsonl"]

    def test_verdict_without_captured_state_becomes_an_error(
        self, tmp_path: Path
    ) -> None:
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        launcher = _mock_launcher()
        launcher.copy_from.side_effect = RuntimeError("podman cp failed")
        runner = ContainerRunner(launcher=launcher, image="localhost/gaia2-oc:latest")
        carry_out = CarriedState(
            home_dir=tmp_path / "out_home", app_state_dir=tmp_path / "out_state"
        )

        result = self._run(runner, scenario_path, carry_out=carry_out)

        assert result["success"] is None
        assert result["carry_error"] == "podman cp failed"
        assert not (tmp_path / "out_home").exists()
        assert not (tmp_path / "out_home.partial").exists()

    def test_images_without_an_agent_home_cannot_carry_state(
        self, tmp_path: Path
    ) -> None:
        scenario_path = _make_scenario(tmp_path, events=[_make_user_event()])
        runner = _make_runner()

        result = self._run(
            runner,
            scenario_path,
            carry_in=CarriedState(home_dir=tmp_path / "home"),
            result_metadata={"universe_position": 1},
        )

        assert result["success"] is None
        assert "does not support sequential runs" in result["error"]
        assert result["universe_position"] == 1
