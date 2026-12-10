# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Container-based scenario runner for Gaia2.

Orchestrates running a single Gaia2 scenario inside a container:
launch → init → send task → wait for completion → extract events → collect result.

Judging is done entirely in-container by gaia2-eventd (final-turn judge).
The runner reads the verdict from daemon_status.json and constructs the result.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from gaia2_core.judge_context import (
    JudgeContextError,
    check_user_turn_ids,
    judge_context_sidecar_path,
    load_judge_context,
)

from gaia2_runner.events_converter import convert_events_jsonl
from gaia2_runner.launcher import ContainerLauncher

logger: logging.Logger = logging.getLogger(__name__)

_RED = "\033[31m"
_RESET = "\033[0m"

# Timeout for polling agent response (seconds)
DEFAULT_RESPONSE_TIMEOUT = 600
# Timeout for waiting for adapter health (seconds)
DEFAULT_HEALTH_TIMEOUT = 120
# Seconds the adapter may keep answering "waiting" (no daemon_status.json yet)
# once polling starts. gaia2-eventd writes its first status within seconds of
# starting, before the adapter even reports ready, so a daemon still silent
# after this long died before it could report (and never sent the task).
DEFAULT_DAEMON_STARTUP_TIMEOUT = 120

# Container path where the LLM trace is written (read back by _extract_trace_file)
_CONTAINER_TRACE_PATH = "/tmp/trace.jsonl"
# The verdict copy of daemon_status.json lives in the gaia2-only log dir (out of
# the agent's reach, even under launchers that cannot honour setuid, e.g.
# apptainer); older images wrote it to the state dir.
_CONTAINER_DAEMON_STATUS_PATH = "/var/gaia2/logs/daemon_status.json"
_LEGACY_CONTAINER_DAEMON_STATUS_PATH = "/var/gaia2/state/daemon_status.json"
# The gaia2-only log dir itself. A new image always has it, so a merely-missing
# verdict copy there must not fall back to the agent-writable state copy; only
# genuinely old images (no log dir) use the legacy path.
_CONTAINER_LOGS_DIR = "/var/gaia2/logs"
# gaia2-eventd writes judgments (oracle events per judged turn) into a
# gaia2-only directory, out of the agent's reach; older images used the state dir.
_CONTAINER_JUDGMENTS_PATH = "/var/gaia2/logs/judgments.jsonl"
_LEGACY_CONTAINER_JUDGMENTS_PATH = "/var/gaia2/state/judgments.jsonl"
_TERMINAL_DAEMON_STATUSES = frozenset({"complete", "stopped", "error"})
# Returned by _poll_for_response when the daemon never wrote a status.
_DAEMON_MISSING = "daemon_missing"
_POLL_FAILURE_SHORTCIRCUIT_THRESHOLD = 5

# App state carried between chained scenarios (sequential runs). The init
# entrypoint lays the carried copy over the fresh scenario state.
_CONTAINER_STATE_DIR = "/var/gaia2/state"
_CONTAINER_CARRIED_STATE_DIR = "/var/gaia2/carried_state"
# Files the daemon and CLI tools write for one scenario run; everything else
# in the state dir is app state.
_SCENARIO_RUNTIME_STATE_FILES = frozenset(
    {
        "events.jsonl",
        "daemon_status.json",
        "judgments.jsonl",
        "notifications.jsonl",
        "agent_responses.jsonl",
        "user_details.json",
    }
)


def _is_scenario_runtime_file(name: str) -> bool:
    return name in _SCENARIO_RUNTIME_STATE_FILES or name.endswith(".lock")


@dataclass(frozen=True, slots=True)
class CarriedState:
    """Host directories with the state one chained scenario hands to the next.

    ``home_dir`` mirrors the agent's home directory (memory, conversation
    session, scratch files) and ``app_state_dir`` holds the app state files.
    Either is ``None`` when there is nothing to carry.
    """

    home_dir: Path | None = None
    app_state_dir: Path | None = None


class ContainerRunner:
    """Run a single Gaia2 scenario inside a container and grade the result."""

    def __init__(
        self,
        launcher: ContainerLauncher,
        image: str,
        adapter_port: int = 8090,
    ) -> None:
        self.launcher = launcher
        self.image = image
        self.adapter_port = adapter_port
        # Use a session that bypasses proxy for localhost (the adapter runs
        # inside the container on 127.0.0.1). Without this, inherited proxy
        # env vars can route adapter requests through an outbound proxy and
        # break local health/status polling.
        self._local_session = requests.Session()
        self._local_session.trust_env = False
        self._last_daemon_status: dict | None = None

    def run_scenario(
        self,
        scenario_json_path: str,
        *,
        response_timeout: int = DEFAULT_RESPONSE_TIMEOUT,
        health_timeout: int = DEFAULT_HEALTH_TIMEOUT,
        container_env: dict[str, str] | None = None,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        extra_volumes: tuple[str, ...] | None = None,
        output_dir: str | None = None,
        gateway_port: int | None = None,
        carry_in: CarriedState | None = None,
        carry_out: CarriedState | None = None,
        result_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run a scenario end-to-end and return the result.

        Args:
            scenario_json_path: Path to the scenario JSON file.
            response_timeout: Max seconds to wait for agent response.
            health_timeout: Max seconds to wait for adapter health.
            container_env: Extra environment variables for the container.
            provider: LLM provider name (e.g. "anthropic", "openai").
                When set, provider/model/key are injected as env vars.
            model: Model ID override for the provider.
            api_key: API key for the provider.
            extra_volumes: Extra bind mounts passed to the local container launcher.
            output_dir: Directory to save run artifacts (events, response,
                result, openclaw log). Each scenario gets a subdirectory
                named by its scenario_id. Pass ``None`` to skip saving.
            gateway_port: OpenClaw gateway port override.  When set, the
                container binds the gateway to this port instead of the
                default (18789).  Required for concurrent execution with
                ``--network=host``.
            carry_in: State left by the previous scenario of a chain, copied
                into the container before it starts (sequential runs).
            carry_out: Host directories, which must not exist yet, that
                receive the agent home and app state once the scenario ends.
                A verdict whose state could not be captured is reported as
                an error, since the chain cannot continue from it.
            result_metadata: Extra fields recorded in the result.

        Returns:
            Dict with keys: scenario_id, success, reward, num_agent_events,
            num_oracle_events, agent_response, error (if any).
        """
        self._last_daemon_status = None
        scenario_path, scenario_data, scenario_id = self._load_scenario(
            scenario_json_path
        )
        # Resolve the original scenario file path for explorer links
        scenario_file = str(Path(scenario_json_path).resolve())

        # Use scenario duration as timeout if declared, otherwise CLI default.
        scenario_duration = scenario_data.get("metadata", {}).get("definition", {}).get(
            "duration"
        ) or scenario_data.get("duration")
        if scenario_duration is not None:
            scenario_duration = float(scenario_duration)
            effective_timeout = max(int(scenario_duration) + 60, response_timeout)
            logger.info(
                "Scenario duration=%ds, effective timeout=%ds (cli=%ds)",
                int(scenario_duration),
                effective_timeout,
                response_timeout,
            )
        else:
            effective_timeout = response_timeout

        container_id = None
        artifact_dir: Path | None = None
        try:
            # Fail before launching if the judge-only task text is malformed;
            # the launcher installs it for gaia2-eventd.
            judge_context_turns = self._judge_context_turns(
                scenario_path, scenario_data
            )

            effective_env = self._build_container_env(
                scenario_data, container_env, output_dir
            )

            container_id = self.launcher.launch(
                self.image,
                str(scenario_path),
                env=effective_env or None,
                provider=provider,
                model=model,
                api_key=api_key,
                extra_volumes=extra_volumes,
                adapter_port=self.adapter_port,
                gateway_port=gateway_port,
                seed_dirs=self._seed_dirs(carry_in),
            )

            host_adapter_port = (
                self.launcher.get_host_adapter_port() or self.adapter_port
            )

            self.launcher.wait_for_adapter(
                container_id,
                port=host_adapter_port,
                timeout=health_timeout,
            )

            adapter_url = f"http://127.0.0.1:{host_adapter_port}"
            user_task = self._extract_user_task(scenario_data)

            # gaia2-eventd sends the initial user message for scenario-driven
            # runs (where events exist).  Only send from the runner when
            # there is no scenario / daemon.
            if user_task and not scenario_data.get("events"):
                logger.info(
                    "No scenario events; sending user task (%d chars) via /notify",
                    len(user_task),
                )
                resp = self._local_session.post(
                    f"{adapter_url}/notify",
                    json={"message": user_task},
                    timeout=10,
                )
                resp.raise_for_status()
                notify_result = resp.json()
                if not notify_result.get("ok"):
                    return {
                        "scenario_id": scenario_id,
                        "success": None,
                        "error": f"Failed to send task: {notify_result}",
                    }
                logger.info("Task sent, runId=%s", notify_result.get("runId"))
            else:
                logger.info(
                    "Daemon will send initial task (%d chars); waiting for response",
                    len(user_task or ""),
                )

            # 4. Poll for scenario completion via daemon status.
            # The daemon is the single authority on turn counting and
            # scenario lifecycle. The runner just polls GET /status
            # until the daemon reports completion (or timeout expires).
            poll_start = time.monotonic()
            agent_response, daemon_status = self._poll_for_response(
                adapter_url,
                timeout=effective_timeout,
                container_id=container_id,
            )
            poll_elapsed = time.monotonic() - poll_start
            timed_out = poll_elapsed >= effective_timeout - 1

            # A daemon that stopped with an error says why; an empty run is
            # then expected and must not hide that reason.
            daemon_error = self._daemon_error(self._last_daemon_status)
            if daemon_error is None and daemon_status == _DAEMON_MISSING:
                daemon_error = (
                    "gaia2-eventd wrote no status within "
                    f"{DEFAULT_DAEMON_STARTUP_TIMEOUT}s of the adapter becoming "
                    "ready, so it most likely failed to start and the task was "
                    "never sent"
                )
            events_raw, agent_response = self._collect_events(
                container_id,
                agent_response,
                require_activity=daemon_error is None,
            )

            artifact_dir = self._ensure_artifact_dir(output_dir, scenario_id)

            # Extract daemon artifacts (logs, status, judgments) for debugging.
            if container_id and artifact_dir:
                self._extract_daemon_logs(container_id, artifact_dir)

            daemon_status_data = self._last_daemon_status
            if daemon_status_data is None and artifact_dir:
                daemon_status_data = self._read_extracted_daemon_status(artifact_dir)
                if daemon_status_data is not None:
                    self._last_daemon_status = daemon_status_data
                    if daemon_status_data.get("last_response") and not agent_response:
                        agent_response = daemon_status_data["last_response"]

            daemon_status = daemon_status_data or {}
            daemon_judgment = daemon_status.get("judgment")
            if daemon_judgment is not None and daemon_judgment.get("inconclusive"):
                # The judge LLM returned no answer, so the agent was neither
                # shown right nor wrong. Report an error (success=None) so the
                # scenario stays out of the pass rate and --retry re-runs it.
                reason = daemon_judgment.get("failure_reason", "")
                error_msg = f"Judge inconclusive (judge LLM call failed): {reason}"
                logger.warning(
                    "Inconclusive in-container judgment for %s: %s",
                    scenario_id,
                    reason,
                )
                result = {
                    "scenario_id": scenario_id,
                    "success": None,
                    "error": error_msg,
                    "num_agent_events": len(convert_events_jsonl(events_raw)),
                    "agent_response": agent_response,
                    "judged_in_container": True,
                }
            elif daemon_judgment is not None:
                success = daemon_judgment.get("success", False)
                result = {
                    "scenario_id": scenario_id,
                    "success": success,
                    "reward": 1.0 if success else 0.0,
                    "num_agent_events": len(convert_events_jsonl(events_raw)),
                    "num_oracle_events": 0,
                    "agent_response": agent_response,
                    "judged_in_container": True,
                }
                if not success:
                    reason = daemon_judgment.get("failure_reason", "")
                    result["failure_reasons"] = (
                        [reason]
                        if reason
                        else [f"daemon status: {daemon_status.get('status')}"]
                    )
                logger.info(
                    "In-container judgment: %s",
                    "PASS" if success else "FAIL",
                )
                applied = daemon_status.get("judge_context_turns", 0)
                if judge_context_turns and applied != judge_context_turns:
                    # The verdict graded what the agent was sent (e.g. an
                    # audio carrier string), not the original prompt.
                    error_msg = (
                        f"Judge context covers {judge_context_turns} user "
                        f"turn(s) but gaia2-eventd applied {applied}: the "
                        "image may predate judge-context support (rebuild "
                        "it) or the launcher did not mount the judge context"
                    )
                    logger.error("%s: %s", scenario_id, error_msg)
                    result = {
                        "scenario_id": scenario_id,
                        "success": None,
                        "error": error_msg,
                        "num_agent_events": result["num_agent_events"],
                        "agent_response": agent_response,
                    }
            else:
                # No judgment — the daemon never saw a turn boundary
                # (no send_message_to_user in events.jsonl), or it
                # hit the idle timeout waiting for agent activity.
                ds = daemon_status.get("status", "unknown")
                num_events = len(convert_events_jsonl(events_raw))
                daemon_error = self._daemon_error(daemon_status) or daemon_error
                if daemon_error is not None:
                    error_msg = (
                        f"Daemon error: {daemon_error} "
                        f"({num_events} tool calls; see eventd.log)"
                    )
                elif ds == "error":
                    error_msg = (
                        f"Daemon error: no turn boundary detected "
                        f"({num_events} tool calls, idle timeout or agent stuck)"
                    )
                elif ds == "unknown":
                    error_msg = (
                        "Adapter /status endpoint unreachable before scenario end "
                        "and no daemon_status.json recovered from container"
                    )
                else:
                    error_msg = (
                        f"No judgment (daemon status: {ds}, {num_events} agent events)"
                    )
                logger.warning(
                    "No in-container judgment for %s: %s",
                    scenario_id,
                    error_msg,
                )
                if timed_out and scenario_duration is not None and daemon_error is None:
                    # Agent exceeded the scenario's declared duration
                    # (e.g. 330s for time scenarios) plus a 60s buffer.
                    # This is a model failure, not an infra error.
                    result = {
                        "scenario_id": scenario_id,
                        "success": False,
                        "reward": 0.0,
                        "num_agent_events": num_events,
                        "agent_response": agent_response,
                        "failure_reasons": [
                            f"Scenario timeout: agent did not complete within "
                            f"{int(scenario_duration)}s scenario duration "
                            f"({num_events} tool calls)"
                        ],
                    }
                    logger.info(
                        "Scenario timeout → FAIL (duration=%ds)",
                        int(scenario_duration),
                    )
                else:
                    result = {
                        "scenario_id": scenario_id,
                        "success": None,
                        "error": error_msg,
                        "num_agent_events": num_events,
                        "agent_response": agent_response,
                    }
            if timed_out:
                result["timed_out"] = True
                result["timeout_seconds"] = effective_timeout
            result["daemon_status"] = daemon_status
            result["scenario_file"] = scenario_file

            self._extract_trace_file(container_id, artifact_dir)

            if carry_out is not None:
                carry_error = self._capture_carried_state(container_id, carry_out)
                if carry_error is not None:
                    result["carry_error"] = carry_error
                    if result.get("success") is not None:
                        result["success"] = None
                        result.pop("reward", None)
                        result["error"] = f"Carried state not captured: {carry_error}"
            if result_metadata:
                result.update(result_metadata)

            if output_dir:
                self._save_artifacts(
                    output_dir=output_dir,
                    scenario_id=scenario_id,
                    events_raw=events_raw,
                    agent_response=agent_response,
                    result=result,
                    container_id=container_id,
                )
                # Verify result.json was persisted — _save_artifacts
                # swallows exceptions, so an in-memory pass/fail that
                # never reaches disk would silently corrupt --retry.
                result_path = Path(output_dir) / scenario_id / "result.json"
                if not result_path.exists():
                    logger.error(
                        "result.json NOT written for %s — marking as error",
                        scenario_id,
                    )
                    result = {
                        "scenario_id": scenario_id,
                        "success": None,
                        "error": "Artifacts failed to save (result.json missing)",
                        **(result_metadata or {}),
                    }

            return result

        except Exception as exc:
            logger.error("Scenario %s failed: %s", scenario_id, exc, exc_info=True)
            error_result = {
                "scenario_id": scenario_id,
                "success": None,
                "error": str(exc),
                "scenario_file": scenario_file,
                **(result_metadata or {}),
            }
            if output_dir:
                self._save_artifacts(
                    output_dir=output_dir,
                    scenario_id=scenario_id,
                    events_raw="",
                    agent_response=None,
                    result=error_result,
                    container_id=container_id,
                )
            return error_result
        finally:
            if container_id:
                try:
                    self.launcher.stop(container_id)
                except Exception:
                    logger.warning("Failed to stop container %s", container_id)

    # ── State carried between chained scenarios ──────────────────────────

    def _agent_home(self) -> str:
        from gaia2_runner.container_env import detect_profile

        agent_home = detect_profile(self.image).agent_home
        if agent_home is None:
            raise RuntimeError(
                f"Image {self.image!r} does not support sequential runs "
                "(no agent home to carry between scenarios)"
            )
        return agent_home

    def _seed_dirs(self, carry_in: CarriedState | None) -> dict[str, str] | None:
        """Map container paths to the carried host dirs to copy in at launch."""
        if carry_in is None:
            return None
        seed_dirs: dict[str, str] = {}
        if carry_in.home_dir is not None:
            seed_dirs[self._agent_home()] = str(carry_in.home_dir)
        if carry_in.app_state_dir is not None:
            seed_dirs[_CONTAINER_CARRIED_STATE_DIR] = str(carry_in.app_state_dir)
        return seed_dirs or None

    def _capture_carried_state(
        self,
        container_id: str,
        carry_out: CarriedState,
    ) -> str | None:
        """Copy the agent home and app state out for the next chained scenario.

        Returns an error message if either could not be captured.
        """
        from gaia2_runner.container_env import detect_profile

        try:
            if carry_out.home_dir is not None:
                self._copy_dir_from(
                    container_id,
                    self._agent_home(),
                    carry_out.home_dir,
                    exclude_paths=detect_profile(self.image).agent_home_exclude,
                )
            if carry_out.app_state_dir is not None:
                self._copy_dir_from(
                    container_id,
                    _CONTAINER_STATE_DIR,
                    carry_out.app_state_dir,
                    exclude=_is_scenario_runtime_file,
                )
        except Exception as exc:
            logger.warning(
                "Could not capture carried state from %s: %s", container_id[:12], exc
            )
            return str(exc)
        return None

    def _copy_dir_from(
        self,
        container_id: str,
        src_dir: str,
        dst: Path,
        *,
        exclude: Callable[[str], bool] | None = None,
        exclude_paths: tuple[str, ...] = (),
    ) -> None:
        """Copy a container directory's contents to *dst*, which must not exist.

        *exclude* drops matching top-level entries and *exclude_paths* the
        given paths relative to *src_dir*. *dst* only appears once the copy
        is complete, so a failed copy never leaves a partial tree for the
        next scenario to start from.
        """
        partial = dst.with_name(dst.name + ".partial")
        partial.mkdir(parents=True)
        try:
            self.launcher.copy_from(
                container_id, src_dir.rstrip("/") + "/.", str(partial)
            )
            if exclude is not None:
                for child in partial.iterdir():
                    if exclude(child.name):
                        child.unlink()
            for relative in exclude_paths:
                (partial / relative).unlink(missing_ok=True)
            partial.rename(dst)
        except BaseException:
            shutil.rmtree(partial, ignore_errors=True)
            raise

    # ── Helpers extracted from run_scenario ──────────────────────────────

    def _load_scenario(
        self,
        scenario_json_path: str,
    ) -> tuple[Path, dict[str, Any], str]:
        """Load and validate the scenario JSON.

        Returns (scenario_path, scenario_data, scenario_id).
        """
        scenario_path = Path(scenario_json_path).resolve()
        if not scenario_path.exists():
            raise FileNotFoundError(f"Scenario not found: {scenario_path}")

        with open(scenario_path) as f:
            scenario_data = json.load(f)

        scenario_id = (
            scenario_data.get("metadata", {})
            .get("definition", {})
            .get("scenario_id", "unknown")
        )
        logger.info("Running scenario %s from %s", scenario_id, scenario_path.name)

        return scenario_path, scenario_data, scenario_id

    @staticmethod
    def _judge_context_turns(
        scenario_path: Path,
        scenario_data: dict[str, Any],
    ) -> int:
        """Validate the scenario's judge context; return how many turns it covers.

        The judge context (``<scenario stem>.judge_context.json`` next to the
        scenario, see ``gaia2_core.judge_context``) holds the original text of
        user turns the agent receives in another form, such as audio.  Returns
        0 when there is none.

        Raises:
            JudgeContextError: It is world-readable, malformed, or names events
                that are not user turns of this scenario.
        """
        sidecar = judge_context_sidecar_path(scenario_path)
        texts = load_judge_context(sidecar, missing_ok=True)
        if texts is None:
            return 0
        mode = sidecar.stat().st_mode & 0o777
        if mode & 0o004:
            # Inside the container the agent would be "other" too, and the
            # init entrypoint refuses to start; say so before launching.
            raise JudgeContextError(
                f"judge context {sidecar} is readable by every user (mode "
                f"{mode:04o}); chmod 600 it so the agent cannot read it"
            )
        user_turn_ids = {
            str(ev.get("event_id"))
            for ev in scenario_data.get("events") or []
            if isinstance(ev, dict)
            and ev.get("event_type") == "USER"
            and (ev.get("action") or {}).get("function") == "send_message_to_agent"
        }
        check_user_turn_ids(texts, user_turn_ids)
        logger.info("Judge context: original text for %d user turn(s)", len(texts))
        return len(texts)

    def _build_container_env(
        self,
        scenario_data: dict[str, Any],
        container_env: dict[str, str] | None,
        output_dir: str | None,
    ) -> dict[str, str]:
        """Build the effective environment dict for the container."""
        from gaia2_runner.container_env import resolve_api_key_details

        effective_env = dict(container_env) if container_env else {}

        if "BASE_URL" not in effective_env and "BASE_URL" in os.environ:
            effective_env["BASE_URL"] = os.environ["BASE_URL"]

        if output_dir:
            effective_env["GAIA2_TRACE_FILE"] = _CONTAINER_TRACE_PATH

        start_time = (
            scenario_data.get("metadata", {}).get("definition", {}).get("start_time")
        )
        if start_time and "FAKETIME" not in effective_env:
            dt = datetime.fromtimestamp(float(start_time), tz=timezone.utc)
            effective_env["FAKETIME"] = dt.strftime("%Y-%m-%d %H:%M:%S")

        # Always enable in-container final-turn judging.
        effective_env["GAIA2_JUDGE_FINAL_TURN"] = "1"

        judge_model = (
            effective_env.get("GAIA2_JUDGE_MODEL")
            or os.environ.get("GAIA2_JUDGE_MODEL", "")
        ).strip()
        judge_provider = (
            effective_env.get("GAIA2_JUDGE_PROVIDER")
            or os.environ.get("GAIA2_JUDGE_PROVIDER", "")
        ).strip()
        if not judge_model or not judge_provider:
            missing = []
            if not judge_model:
                missing.append("GAIA2_JUDGE_MODEL")
            if not judge_provider:
                missing.append("GAIA2_JUDGE_PROVIDER")
            raise RuntimeError(
                "In-container judge configuration is required for benchmark runs. "
                f"Missing: {', '.join(missing)}"
            )

        effective_env["GAIA2_JUDGE_MODEL"] = judge_model
        effective_env["GAIA2_JUDGE_PROVIDER"] = judge_provider

        judge_api_key = (
            effective_env.get("GAIA2_JUDGE_API_KEY")
            or os.environ.get("GAIA2_JUDGE_API_KEY", "")
        ).strip()
        if not judge_api_key:
            resolved_judge_key = resolve_api_key_details(
                judge_provider, env=effective_env
            )
            judge_api_key = resolved_judge_key.value
            if resolved_judge_key.from_env and resolved_judge_key.source:
                logger.warning(
                    "%sJudge API key not passed via --judge-api-key; pulling from %s%s",
                    _RED,
                    resolved_judge_key.source,
                    _RESET,
                )
        if judge_api_key:
            effective_env["GAIA2_JUDGE_API_KEY"] = judge_api_key

        judge_base_url = effective_env.get("GAIA2_JUDGE_BASE_URL") or os.environ.get(
            "GAIA2_JUDGE_BASE_URL", ""
        )
        if judge_base_url:
            effective_env["GAIA2_JUDGE_BASE_URL"] = judge_base_url

        return effective_env

    def _collect_events(
        self,
        container_id: str,
        agent_response: str | None,
        *,
        require_activity: bool = True,
    ) -> tuple[str, str | None]:
        """Extract events.jsonl and resolve the agent response.

        Falls back to extracting the response from events.jsonl if the
        polling loop didn't catch it (e.g. race condition).

        Returns (events_raw, resolved_agent_response).
        Raises RuntimeError if the agent produced no response and no events,
        unless *require_activity* is False (the daemon already reported why).
        """
        events_raw = self._read_events_jsonl(container_id)

        if not agent_response:
            agent_response = self._extract_response_from_events(events_raw)

        if require_activity and not agent_response and not events_raw.strip():
            raise RuntimeError(
                "Agent produced no response and no events (container or LLM failure)"
            )

        return events_raw, agent_response

    @staticmethod
    def _ensure_artifact_dir(
        output_dir: str | None,
        scenario_id: str,
    ) -> Path | None:
        """Create and return the artifact directory, or None if unset."""
        if not output_dir:
            return None
        artifact_dir = Path(output_dir) / scenario_id
        artifact_dir.mkdir(parents=True, exist_ok=True)
        return artifact_dir

    def _extract_trace_file(
        self,
        container_id: str | None,
        artifact_dir: Path | None,
    ) -> None:
        """Copy the LLM trace file from the container to the artifact dir."""
        if not artifact_dir or not container_id:
            return
        trace_path = str(artifact_dir / "trace.jsonl")
        try:
            self.launcher.copy_from(container_id, _CONTAINER_TRACE_PATH, trace_path)
            logger.info("Extracted trace: %s", trace_path)
        except Exception:
            logger.debug("No trace file in container (no LLM calls?)")

    def _extract_user_task(self, scenario_data: dict[str, Any]) -> str | None:
        """Extract the initial user task message from the scenario JSON.

        Looks for the first send_message_to_agent event in the scenario's
        events list (oracle events with EventType USER).

        Handles two action formats:
        - Legacy: ``action.function_name``, ``action.args`` is a plain dict
        - Current: ``action.function``, ``action.args`` is a list of
          ``{name, value}`` dicts
        """
        for events_key in ("events", "completed_events"):
            for event in scenario_data.get(events_key, []):
                action = event.get("action", {})
                fn = action.get("function_name") or action.get("function", "")
                if fn != "send_message_to_agent":
                    continue
                args = action.get("args", {})
                # args may be a plain dict or a list of {name, value} dicts
                if isinstance(args, dict):
                    content = args.get("content", "")
                elif isinstance(args, list):
                    content = ""
                    for arg in args:
                        if arg.get("name") == "content":
                            content = arg.get("value", "")
                            break
                else:
                    continue
                if content:
                    return content
        return None

    def _poll_for_response(
        self,
        adapter_url: str,
        timeout: int = DEFAULT_RESPONSE_TIMEOUT,
        interval: float = 2.0,
        activity_timeout: float = 600.0,
        container_id: str | None = None,
        startup_timeout: float = DEFAULT_DAEMON_STARTUP_TIMEOUT,
    ) -> tuple[str | None, str]:
        """Poll GET /status until the daemon reports scenario completion.

        The daemon writes ``daemon_status.json`` with its progress:
        ``{"status": "running"|"complete"|"stopped"|"error", "turn": N,
        "nb_turns": M, "last_response": "..."}``, plus ``"error"`` with the
        reason when it stops because it cannot run the scenario.

        The adapter serves it via ``GET /status``, answering
        ``{"status": "waiting"}`` until the file exists.  This method polls
        until ``status`` is a terminal value or *timeout* expires.  If the
        adapter still answers ``"waiting"`` after *startup_timeout*, the
        daemon never started and polling stops early.

        Returns ``(agent_response, daemon_status)`` where *daemon_status*
        is the last observed status string (``"complete"``, ``"error"``,
        ``"timeout"``, ``"daemon_missing"``, etc.).
        """
        deadline = time.monotonic() + timeout
        activity_deadline = time.monotonic() + activity_timeout
        startup_deadline = time.monotonic() + startup_timeout
        daemon_reported = False
        last_turn = -1
        last_num_events = -1
        last_response: str | None = None
        daemon_status = "unknown"
        consecutive_poll_failures = 0

        def observe_status(data: dict[str, Any], *, source: str) -> str:
            nonlocal activity_deadline
            nonlocal daemon_reported
            nonlocal daemon_status
            nonlocal last_num_events
            nonlocal last_response
            nonlocal last_turn

            daemon_status = data.get("status", "waiting")
            if daemon_status != "waiting":
                daemon_reported = True
            turn = data.get("turn", 0)
            nb_turns = data.get("nb_turns", 1)
            num_events = data.get("num_events", 0)

            if turn != last_turn or num_events != last_num_events:
                last_turn = turn
                last_num_events = num_events
                activity_deadline = time.monotonic() + activity_timeout
                logger.info(
                    "Daemon status from %s: %s (turn %s/%s, events=%s)",
                    source,
                    daemon_status,
                    turn,
                    nb_turns,
                    num_events,
                )

            if data.get("last_response"):
                last_response = data["last_response"]

            if daemon_status in _TERMINAL_DAEMON_STATUSES:
                logger.info(
                    "Daemon finished from %s: status=%s turn=%s/%s",
                    source,
                    daemon_status,
                    turn,
                    nb_turns,
                )
                self._last_daemon_status = data

            return daemon_status

        while time.monotonic() < deadline:
            try:
                resp = self._local_session.get(f"{adapter_url}/status", timeout=5)
                data = resp.json()
                consecutive_poll_failures = 0
                daemon_status = observe_status(data, source="adapter")
                if daemon_status in _TERMINAL_DAEMON_STATUSES:
                    return last_response, daemon_status
                if (
                    daemon_status == "waiting"
                    and not daemon_reported
                    and time.monotonic() > startup_deadline
                ):
                    logger.warning(
                        "Adapter is up but gaia2-eventd wrote no status for "
                        "%.0fs — it probably failed to start (see eventd.log)",
                        startup_timeout,
                    )
                    return last_response, _DAEMON_MISSING

            except Exception as exc:
                consecutive_poll_failures += 1
                logger.debug("Status poll error: %s", exc)
                should_check_container = container_id is not None and (
                    consecutive_poll_failures % _POLL_FAILURE_SHORTCIRCUIT_THRESHOLD
                    == 0
                )
                if should_check_container:
                    data = self._read_daemon_status_from_container(container_id)
                    if data is not None:
                        daemon_status = observe_status(
                            data,
                            source="container file",
                        )
                        if daemon_status in _TERMINAL_DAEMON_STATUSES:
                            return last_response, daemon_status

            # Activity timeout — daemon may be dead
            if time.monotonic() > activity_deadline:
                logger.warning(
                    "No activity for %.0fs — daemon may be stuck", activity_timeout
                )
                return last_response, "activity_timeout"

            time.sleep(interval)

        logger.warning("Timed out waiting for daemon completion after %ds", timeout)
        return last_response, "timeout"

    @staticmethod
    def _daemon_error(daemon_status: Mapping[str, Any] | None) -> str | None:
        """Return the reason a daemon gave for stopping with ``status="error"``.

        gaia2-eventd records it in ``daemon_status.json`` when it cannot run
        the scenario at all (e.g. its setup failed), so nothing will happen
        until the activity timeout.
        """
        if not daemon_status or daemon_status.get("status") != "error":
            return None
        error = daemon_status.get("error")
        return str(error) if error else None

    @staticmethod
    def _read_daemon_status_file(path: Path) -> dict[str, Any] | None:
        """Read a daemon_status.json file if it exists and contains a JSON object."""
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            logger.debug("Could not read daemon status from %s: %s", path, exc)
            return None
        if not isinstance(data, dict):
            logger.debug("Ignoring daemon status from %s: expected object", path)
            return None
        return data

    def _read_daemon_status_from_container(
        self,
        container_id: str,
    ) -> dict[str, Any] | None:
        """Copy daemon_status.json out of the container and parse it.

        Reads the gaia2-only log-dir copy (the verdict the agent cannot forge,
        even under launchers that cannot honour setuid). Only genuinely old images without a
        log dir fall back to the agent-writable state copy; a merely-missing
        log-dir copy on a new image must not let the state copy decide the grade.
        """
        with tempfile.NamedTemporaryFile(
            mode="r",
            suffix=".json",
            prefix="daemon-status-",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
        try:
            for src in (
                _CONTAINER_DAEMON_STATUS_PATH,
                _LEGACY_CONTAINER_DAEMON_STATUS_PATH,
            ):
                if (
                    src == _LEGACY_CONTAINER_DAEMON_STATUS_PATH
                    and self._container_has_logs_dir(container_id)
                ):
                    break
                try:
                    self.launcher.copy_from(container_id, src, str(tmp_path))
                except Exception:
                    continue
                data = self._read_daemon_status_file(tmp_path)
                if data is not None:
                    return data
            logger.debug("Could not copy daemon status from %s", container_id[:12])
            return None
        finally:
            try:
                tmp_path.unlink()
            except OSError:
                pass

    def _container_has_logs_dir(self, container_id: str) -> bool:
        """Whether the gaia2-only log dir exists in the container.

        Probed with ``copy_from`` (which, unlike ``exec``, works on a
        stopped/exited container — the gateway can exit on its own before the
        verdict is read). Returns ``False`` when the dir cannot be copied,
        which gates the legacy state-dir verdict fallback to genuinely old
        images that never had the log dir.
        """
        with tempfile.TemporaryDirectory(prefix="gaia2-logs-probe-") as probe_dir:
            try:
                self.launcher.copy_from(container_id, _CONTAINER_LOGS_DIR, probe_dir)
            except Exception:
                return False
        return True

    def _read_extracted_daemon_status(
        self,
        artifact_dir: Path,
    ) -> dict[str, Any] | None:
        """Read daemon_status.json already extracted into an artifact dir."""
        return self._read_daemon_status_file(artifact_dir / "daemon_status.json")

    @staticmethod
    def _extract_message_text(raw: Any) -> str:
        """Extract plain text from an adapter message payload.

        Handles:
        - Plain string → returned as-is
        - Dict with ``content`` list of ``{type, text}`` blocks → concatenated
        - Dict with ``content`` string → returned directly
        - Anything else → str() fallback
        """
        if isinstance(raw, str):
            return raw
        if isinstance(raw, dict):
            content = raw.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(block.get("text", ""))
                    elif isinstance(block, str):
                        parts.append(block)
                return "\n".join(parts)
            # Fallback: try errorMessage for error states
            return raw.get("errorMessage", str(raw))
        return str(raw) if raw else ""

    @staticmethod
    def _extract_response_from_events(events_raw: str) -> str | None:
        """Extract the agent's final send_message_to_user from events.jsonl.

        The gaia2-adapter writes AUI.send_message_to_user entries to
        events.jsonl for terminal states (final/error/aborted).  Returns
        the last such message, or None if none found.
        """
        last_response = None
        for line in events_raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                entry.get("app") == "AgentUserInterface"
                and entry.get("fn") == "send_message_to_user"
            ):
                content = entry.get("args", {}).get("content", "")
                if content:
                    last_response = content
        return last_response

    def _read_events_jsonl(self, container_id: str) -> str:
        """Read events.jsonl from the container.

        Tries ``exec cat`` first (fast, works while container is running).
        Falls back to ``podman cp`` if the container has already stopped
        (which happens when the gateway exits after the agent finishes).
        Returns empty string if the file doesn't exist in the container
        (daemon crashed before writing any events).
        """
        events_path = "/var/gaia2/state/events.jsonl"
        try:
            return self.launcher.exec(
                container_id,
                ["cat", events_path],
                user="gaia2",
            )
        except Exception as exc:
            logger.info("exec failed (%s), falling back to copy_from", exc)
            with tempfile.NamedTemporaryFile(
                mode="r",
                suffix=".jsonl",
                prefix="events-",
                delete=False,
            ) as tmp:
                tmp_path = tmp.name
            try:
                self.launcher.copy_from(container_id, events_path, tmp_path)
                with open(tmp_path) as f:
                    return f.read()
            except Exception as cp_exc:
                logger.warning(
                    "copy_from also failed (%s) — events.jsonl may not exist",
                    cp_exc,
                )
                return ""
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _save_artifacts(
        self,
        output_dir: str,
        scenario_id: str,
        events_raw: str,
        agent_response: str | None,
        result: dict[str, Any],
        container_id: str | None,
    ) -> None:
        """Save run artifacts to disk for debugging and analysis.

        Creates ``<output_dir>/<scenario_id>/`` and writes:
        - events.jsonl — raw tool call log from the agent
        - agent_response.txt — agent's final text answer
        - result.json — grading result dict
        - openclaw.log — OpenClaw agent trace (if extractable)

        Failures are logged but never propagate to the caller.
        """
        try:
            artifact_dir = Path(output_dir) / scenario_id
            artifact_dir.mkdir(parents=True, exist_ok=True)

            # events.jsonl
            (artifact_dir / "events.jsonl").write_text(events_raw)

            # agent_response.txt
            (artifact_dir / "agent_response.txt").write_text(agent_response or "")

            # result.json
            (artifact_dir / "result.json").write_text(
                json.dumps(result, indent=2, default=str) + "\n"
            )

            # openclaw.log — find the log filename, then copy it out
            if container_id:
                self._extract_openclaw_log(container_id, artifact_dir)
                self._extract_mini_trajectory(container_id, artifact_dir)
                # daemon logs already extracted before judging

            logger.info("Artifacts saved to %s", artifact_dir)
        except Exception as exc:
            logger.warning("Failed to save artifacts: %s", exc)

    def _extract_openclaw_log(
        self,
        container_id: str,
        artifact_dir: Path,
    ) -> None:
        """Extract the OpenClaw agent log from the container.

        The log lives at ``/tmp/openclaw/openclaw-<date>.log`` inside the
        container.  We list the directory to discover the filename, then
        use ``copy_from`` to extract it.
        """
        try:
            ls_output = self.launcher.exec(
                container_id,
                ["ls", "/tmp/openclaw/"],
            )
            log_files = [
                f
                for f in ls_output.strip().split("\n")
                if f.startswith("openclaw-") and f.endswith(".log")
            ]
            if not log_files:
                logger.debug("No openclaw log found in container")
                return
            log_filename = log_files[0]
            src_path = f"/tmp/openclaw/{log_filename}"
            dst_path = str(artifact_dir / "openclaw.log")
            self.launcher.copy_from(container_id, src_path, dst_path)
        except Exception:
            # exec may fail if container already stopped; try copy_from
            # with a known pattern via a temp dir
            try:
                with tempfile.TemporaryDirectory(prefix="oc-log-") as tmpdir:
                    self.launcher.copy_from(container_id, "/tmp/openclaw/", tmpdir)
                    copied = list(Path(tmpdir).glob("openclaw-*.log"))
                    if copied:
                        shutil.copy2(
                            str(copied[0]),
                            str(artifact_dir / "openclaw.log"),
                        )
            except Exception as exc:
                logger.debug("Could not extract openclaw log: %s", exc)

    def _extract_mini_trajectory(
        self,
        container_id: str,
        artifact_dir: Path,
    ) -> None:
        """Extract mini-swe-agent's native trajectory dump from the container.

        Mini's ``DefaultAgent.save(config.output_path)`` writes a full
        ``mini-swe-agent-1.1`` trajectory file after every step. The
        worker points it at ``/tmp/mini-trajectory.json``. Best-effort
        copy out alongside the GAIA2-format ``trace.jsonl``; useful for
        ``mini-extra inspector`` replay and raw debugging.
        """
        try:
            self.launcher.copy_from(
                container_id,
                "/tmp/mini-trajectory.json",
                str(artifact_dir / "mini-trajectory.json"),
            )
        except Exception as exc:
            logger.debug("Could not extract mini-trajectory.json: %s", exc)

    def _extract_daemon_logs(
        self,
        container_id: str,
        artifact_dir: Path,
    ) -> None:
        """Extract daemon log and in-container judgments for debugging.

        Copies:
        - ``/tmp/gaia2-eventd.log`` → ``eventd.log``
        - ``/tmp/entrypoint.log`` → ``entrypoint.log``
        - ``/var/gaia2/logs/judgments.jsonl`` → ``daemon_judgments.jsonl``
          (``/var/gaia2/state/judgments.jsonl`` on images that predate the
          gaia2-only log dir)
        - ``/var/gaia2/state/user_details.json`` → ``user_details.json``
        - ``/var/gaia2/logs/daemon_status.json`` → ``daemon_status.json``
          (``/var/gaia2/state/daemon_status.json`` on images that predate the
          gaia2-only log dir)
        - ``/var/gaia2/state/notifications.jsonl`` → ``notifications.jsonl``
        - ``/tmp/faketime.rc`` → ``faketime.rc``
        """
        for src, dst in [
            ("/tmp/gaia2-eventd.log", "eventd.log"),
            ("/tmp/entrypoint.log", "entrypoint.log"),
            (_CONTAINER_JUDGMENTS_PATH, "daemon_judgments.jsonl"),
            ("/var/gaia2/state/user_details.json", "user_details.json"),
            (_CONTAINER_DAEMON_STATUS_PATH, "daemon_status.json"),
            ("/var/gaia2/state/notifications.jsonl", "notifications.jsonl"),
            ("/tmp/faketime.rc", "faketime.rc"),
        ]:
            try:
                self.launcher.copy_from(container_id, src, str(artifact_dir / dst))
            except Exception:
                logger.debug("Could not extract %s from container", src)
        if not (artifact_dir / "daemon_judgments.jsonl").exists():
            try:
                self.launcher.copy_from(
                    container_id,
                    _LEGACY_CONTAINER_JUDGMENTS_PATH,
                    str(artifact_dir / "daemon_judgments.jsonl"),
                )
            except Exception:
                logger.debug(
                    "Could not extract %s from container",
                    _LEGACY_CONTAINER_JUDGMENTS_PATH,
                )
        # The verdict copy only falls back to the agent-writable state dir on
        # genuinely old images (no log dir); a missing log-dir copy on a new
        # image must not let the state copy decide the grade.
        if not (artifact_dir / "daemon_status.json").exists() and not (
            self._container_has_logs_dir(container_id)
        ):
            try:
                self.launcher.copy_from(
                    container_id,
                    _LEGACY_CONTAINER_DAEMON_STATUS_PATH,
                    str(artifact_dir / "daemon_status.json"),
                )
            except Exception:
                logger.debug(
                    "Could not extract %s from container",
                    _LEGACY_CONTAINER_DAEMON_STATUS_PATH,
                )
