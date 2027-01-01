# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.


import json
import os
import subprocess
import sys
from dataclasses import field

import pytest

from are.simulation.apps.apartment_listing import ApartmentListingApp
from are.simulation.apps.cab import CabApp
from are.simulation.apps.calendar import CalendarApp
from are.simulation.apps.contacts import Contact, ContactsApp
from are.simulation.apps.email_client import EmailClientApp
from are.simulation.apps.messaging import MessagingApp
from are.simulation.apps.messaging_v2 import MessagingAppV2
from are.simulation.apps.reminder import ReminderApp
from are.simulation.scenarios.scenario import Scenario
from are.simulation.types import (
    EventType,
    HintType,
    OracleEvent,
    ToolAugmentationConfig,
)
from are.simulation.utils import EnumEncoder


def test_initialize_scenario():
    s = init_test_scenario()
    assert s.apps is not None


def init_test_scenario():
    from are.simulation.scenarios.utils.load_utils import load_hf_demo_universes

    scenarios = load_hf_demo_universes()

    assert len(scenarios) > 0
    scenario = list(scenarios.values())[0]
    s = scenario()
    s.init_and_populate_apps()
    return s


def add_user_aui_event(scenario, predecessors, event_id):
    scenario.add_event(
        "AgentUserInterface",
        "send_message_to_agent",
        {"content": {"value": "Hello", "type": "str"}},
        predecessors,
        EventType.USER,
        event_id,
    )


def add_agent_aui_event(scenario, predecessors, event_id):
    scenario.add_event(
        "AgentUserInterface",
        "send_message_to_user",
        {"content": {"value": "How can I help", "type": "str"}},
        predecessors,
        EventType.AGENT,
        event_id,
    )


def add_env_aui_get_all_message_event(scenario, predecessors, event_id):
    scenario.add_event(
        "AgentUserInterface",
        "get_all_messages",
        {},
        predecessors,
        EventType.ENV,
        event_id,
    )


def add_calendar_event(scenario, predecessors, event_id):
    scenario.add_event(
        "CalendarApp",
        "add_calendar_event",
        {
            "title": {"value": "Event", "type": "str"},
            "start_datetime": {"value": "2024-12-11 23:06:38", "type": "str"},
            "end_datetime": {"value": "2024-12-12 00:06:38", "type": "str"},
            "tag": {"value": "", "type": "str | None"},
            "description": {"value": "", "type": "str | None"},
            "location": {"value": "", "type": "str | None"},
            "attendees": {"value": "[]", "type": "list[str]"},
        },
        predecessors,
        EventType.AGENT,
        event_id,
    )


def edit_to_cal_event(scenario, event_id, predecessors):
    scenario.edit_event(
        "CalendarApp",
        "add_calendar_event",
        {
            "title": {"value": "Event", "type": "str"},
            "start_datetime": {"value": "2024-12-11 23:06:38", "type": "str"},
            "end_datetime": {"value": "2024-12-12 00:06:38", "type": "str"},
            "tag": {"value": "", "type": "str | None"},
            "description": {"value": "", "type": "str | None"},
            "location": {"value": "", "type": "str | None"},
            "attendees": {"value": "[]", "type": "list[str]"},
        },
        event_id,
        EventType.AGENT,
        predecessors,
    )


def edit_to_user_event(scenario, event_id, predecessors):
    scenario.edit_event(
        "AgentUserInterface",
        "send_message_to_agent",
        {"content": {"value": "Hello", "type": "str"}},
        event_id,
        EventType.USER,
        predecessors,
    )


def edit_to_agent_event(scenario, event_id, predecessors):
    scenario.edit_event(
        "AgentUserInterface",
        "send_message_to_agent",
        {"content": {"value": "How can I help", "type": "str"}},
        event_id,
        EventType.AGENT,
        predecessors,
    )


def edit_env_aui_get_all_message_event(scenario, predecessors, event_id):
    scenario.edit_event(
        "AgentUserInterface",
        "get_all_messages",
        {},
        event_id,
        EventType.ENV,
        predecessors,
    )


def test_add_event_success():
    s = init_test_scenario()
    assert len(s.events) == 0
    add_user_aui_event(s, [], "to_agent_event")
    assert len(s.events) == 1
    add_agent_aui_event(s, ["to_agent_event"], "to_user_event")
    add_calendar_event(s, ["to_agent_event"], "cal_1")
    assert len(s.events) == 3


def test_add_event_predecessor_not_found():
    s = init_test_scenario()
    with pytest.raises(
        ValueError, match="Predecessor event with id 'non_exist' not found"
    ):
        add_user_aui_event(s, ["non_exist"], "to_agent_event")


def test_add_event_special_rule_violation():
    s = init_test_scenario()
    with pytest.raises(
        ValueError, match="Agent events must have at least one predecessor event"
    ):
        add_agent_aui_event(s, [], "to_user_event")
    with pytest.raises(
        ValueError,
        match="The add_calendar_event event is not allowed to link after send_message_to_user",
    ):
        add_user_aui_event(s, [], "to_agent_event")
        add_agent_aui_event(s, ["to_agent_event"], "to_user_event")
        add_env_aui_get_all_message_event(s, ["to_agent_event"], "get_all_message")
        add_calendar_event(s, ["to_user_event"], "cal_1")


def test_add_aui_event_special_rule_violation():
    s = init_test_scenario()
    with pytest.raises(
        ValueError,
        match="Only one branch of the events graph should contain send_message_to_agent or send_message_to_user events. Found multiple branches with send_message_to_agent or send_message_to_user events.",
    ):
        add_user_aui_event(s, [], "to_agent_event")
        add_agent_aui_event(s, ["to_agent_event"], "to_user_event")
        add_user_aui_event(s, [], "to_agent_event_2")


def test_add_env_event_special_rule_violation():
    s = init_test_scenario()
    add_user_aui_event(s, [], "to_agent_event")
    add_agent_aui_event(s, ["to_agent_event"], "to_user_event")
    add_calendar_event(s, ["to_agent_event"], "cal_1")
    # Test: Adding an env event with no predecessor
    with pytest.raises(
        ValueError,
        match="Env events must have only one predecessor event",
    ):
        add_env_aui_get_all_message_event(s, [], "get_all_message_1")
    # Test: Adding an env event with more than one predecessor
    with pytest.raises(
        ValueError,
        match="Env events must have only one predecessor event",
    ):
        add_env_aui_get_all_message_event(
            s, ["to_user_event", "cal_1"], "get_all_message_2"
        )
    # Test: Adding an env event with an invalid predecessor type
    with pytest.raises(
        ValueError,
        match="Env events can only have a send_message_to_agent or user/env event as a predecessor event.",
    ):
        add_env_aui_get_all_message_event(s, ["cal_1"], "get_all_message_2")
    # Test: Adding an env event with a non-existent predecessor
    with pytest.raises(
        ValueError,
        match="Predecessor event with id 'to_agent_event_2' not found.",
    ):
        add_env_aui_get_all_message_event(s, ["to_agent_event_2"], "get_all_message_2")
    add_env_aui_get_all_message_event(s, ["to_agent_event"], "get_all_message_2")
    add_env_aui_get_all_message_event(s, ["get_all_message_2"], "get_all_message_3")


def test_edit_event_success():
    s = init_test_scenario()
    add_user_aui_event(s, [], "to_agent_event")
    add_calendar_event(s, ["to_agent_event"], "cal_1")
    new_event = s.edit_event(
        "AgentUserInterface",
        "send_message_to_user",
        {"content": {"value": "How can I help", "type": "str"}},
        "cal_1",
        EventType.AGENT,
        ["to_agent_event"],
    )
    assert type(new_event) is OracleEvent
    if new_event.action_desc is not None:
        assert new_event.action_desc.function == "send_message_to_user"


def test_edit_event_not_found():
    s = init_test_scenario()
    with pytest.raises(ValueError, match="Current event with id 'non_exist' not found"):
        s.edit_event(
            "AgentUserInterface",
            "send_message_to_user",
            {"content": {"value": "How can I help", "type": "str"}},
            "non_exist",
            EventType.AGENT,
            [],
        )


def test_edit_event_predecessor_not_found():
    s = init_test_scenario()
    add_user_aui_event(s, [], "to_agent_event")
    with pytest.raises(
        ValueError, match="Predecessor event with id 'non_exist' not found"
    ):
        s.edit_event(
            "AgentUserInterface",
            "send_message_to_user",
            {"content": {"value": "How can I help", "type": "str"}},
            "to_agent_event",
            EventType.AGENT,
            ["non_exist"],
        )


def test_edit_event_special_rule_violation():
    s = init_test_scenario()
    add_user_aui_event(s, [], "to_agent_event")
    with pytest.raises(
        ValueError,
        match="Agent events must have at least one predecessor event",
    ):
        edit_to_cal_event(s, "to_agent_event", [])
    add_agent_aui_event(s, ["to_agent_event"], "to_user_event")
    add_user_aui_event(s, ["to_user_event"], "to_agent_event_2")
    with pytest.raises(
        ValueError,
        match="The add_calendar_event event is not allowed to link after send_message_to_user",
    ):
        edit_to_cal_event(s, "to_agent_event_2", ["to_user_event"])
    edit_env_aui_get_all_message_event(s, ["to_user_event"], "to_agent_event_2")


def test_edit_aui_event_special_rule_violation():
    s = init_test_scenario()
    add_user_aui_event(s, [], "to_agent_event")
    with pytest.raises(
        ValueError,
        match="Only one branch of the events graph should contain send_message_to_agent or send_message_to_user events. Found multiple branches with send_message_to_agent or send_message_to_user events.",
    ):
        add_user_aui_event(s, [], "to_agent_event")
        add_agent_aui_event(s, ["to_agent_event"], "to_user_event")
        add_env_aui_get_all_message_event(s, [], "get_all_message")
        edit_to_user_event(s, "get_all_message", [])


def test_edit_env_event_special_rule_violation():
    s = init_test_scenario()
    add_user_aui_event(s, [], "to_agent_event")
    add_agent_aui_event(s, ["to_agent_event"], "to_user_event_1")
    add_agent_aui_event(s, ["to_agent_event"], "to_user_event_2")
    # Test: Editing an env event with more than one predecessor
    with pytest.raises(
        ValueError,
        match="Env events must have only one predecessor event",
    ):
        edit_env_aui_get_all_message_event(
            s,
            ["to_user_event_1", "to_agent_event"],
            "to_user_event_2",
        )
    # Test: Editing an env event with an invalid predecessor type
    add_calendar_event(s, ["to_agent_event"], "cal_1")
    with pytest.raises(
        ValueError,
        match="Env events can only have a send_message_to_agent or user/env event as a predecessor event.",
    ):
        edit_env_aui_get_all_message_event(
            s,
            ["cal_1"],
            "cal_1",
        )
    # Test: Editing an env event with a non-existent predecessor
    with pytest.raises(
        ValueError,
        match="Predecessor event with id 'non_existent_event' not found.",
    ):
        edit_env_aui_get_all_message_event(
            s,
            ["non_existent_event"],
            "cal_1",
        )
    # Test: Editing an env event with a valid predecessor
    edit_env_aui_get_all_message_event(
        s,
        ["to_user_event_1"],
        "cal_1",
    )


def test_add_event_creates_hint():
    s = init_test_scenario()
    add_user_aui_event(s, [], "to_agent_event")
    assert len(s.hints or []) == 1
    assert s.hints is not None and s.hints[0].associated_event_id == "to_agent_event"
    assert s.hints is not None and s.hints[0].hint_type == HintType.TASK_HINT
    add_env_aui_get_all_message_event(s, ["to_agent_event"], "get_all_message_1")
    assert len(s.hints or []) == 2
    assert s.hints is not None and s.hints[1].associated_event_id == "get_all_message_1"
    assert s.hints is not None and s.hints[1].hint_type == HintType.ENVIRONMENT_HINT
    add_env_aui_get_all_message_event(s, ["to_agent_event"], "get_all_message_2")
    assert len(s.hints or []) == 3
    assert s.hints is not None and s.hints[2].associated_event_id == "get_all_message_2"
    assert s.hints is not None and s.hints[2].hint_type == HintType.ENVIRONMENT_HINT


def test_edit_event_removes_hint():
    s = init_test_scenario()
    add_user_aui_event(s, [], "to_agent_event_1")
    add_agent_aui_event(s, ["to_agent_event_1"], "to_user_event")
    add_user_aui_event(s, ["to_user_event"], "to_agent_event_2")
    assert len(s.hints or []) == 2
    edit_to_cal_event(s, "to_agent_event_2", ["to_agent_event_1"])
    assert len(s.hints or []) == 1
    add_env_aui_get_all_message_event(s, ["to_agent_event_1"], "get_all_message")
    assert len(s.hints or []) == 2
    edit_to_cal_event(s, "get_all_message", ["to_agent_event_1"])
    assert len(s.hints or []) == 1


def test_edit_event_adds_hint():
    s = init_test_scenario()
    add_user_aui_event(s, [], "to_agent_event_1")
    add_calendar_event(s, ["to_agent_event_1"], "cal_1")
    assert len(s.hints or []) == 1
    edit_to_user_event(s, "cal_1", ["to_agent_event_1"])
    assert len(s.hints or []) == 2
    add_calendar_event(s, ["to_agent_event_1"], "cal_2")
    assert len(s.hints or []) == 2
    edit_env_aui_get_all_message_event(s, ["to_agent_event_1"], "cal_2")
    assert len(s.hints or []) == 3


def test_delete_event_removes_hint():
    s = init_test_scenario()
    add_user_aui_event(s, [], "to_agent_event")
    assert len(s.hints or []) == 1
    s.delete_event("to_agent_event")
    assert len(s.hints or []) == 0
    add_user_aui_event(s, [], "to_agent_event")
    add_env_aui_get_all_message_event(s, ["to_agent_event"], "get_all_message")
    assert len(s.hints or []) == 2
    s.delete_event("get_all_message")
    assert len(s.hints or []) == 1


def test_edit_hint_content():
    s = init_test_scenario()
    add_user_aui_event(s, [], "to_agent_event")
    s.edit_hint_content("to_agent_event", "New hint content")
    assert s.hints is not None and s.hints[0].content == "New hint content"


def test_failure_probability():
    s = init_test_scenario()
    s.tool_augmentation_config = ToolAugmentationConfig(tool_failure_probability=0.5)
    s.initialize()

    assert all(tool.failure_probability == 0.5 for tool in s.get_tools())


def test_failure_probability_preserved_after_soft_reset():
    """
    Test that failure probability is preserved after calling soft_reset().
    """
    s = init_test_scenario()
    failure_prob = 0.75
    s.tool_augmentation_config = ToolAugmentationConfig(
        tool_failure_probability=failure_prob
    )
    s.initialize()

    for app in s.apps or []:
        assert app.failure_probability == failure_prob

    s.soft_reset()

    for app in s.apps or []:
        assert app.failure_probability == failure_prob

    for tool in s.get_tools():
        assert tool.failure_probability == failure_prob


def test_modify_event_times_no_errors():
    """Test that modifying event times in a 3-event scenario does not raise errors."""
    s = init_test_scenario()

    s.add_event(
        "AgentUserInterface",
        "send_message_to_agent",
        {"content": {"value": "Hello", "type": "str"}},
        [],
        EventType.USER,
        "event1",
        event_relative_time=0.0,
    )

    s.add_event(
        "CalendarApp",
        "read_today_calendar_events",
        {},
        ["event1"],
        EventType.AGENT,
        "event2",
        event_relative_time=5.0,
    )

    s.add_event(
        "CalendarApp",
        "get_calendar_events",
        {},
        ["event2"],
        EventType.AGENT,
        "event3",
        event_relative_time=10.0,
    )

    s.add_event(
        "CalendarApp",
        "get_calendar_events",
        {},
        ["event3"],
        EventType.AGENT,
        "event4",
        event_relative_time=3.0,
    )

    s.add_event(
        "AgentUserInterface",
        "send_message_to_user",
        {"content": {"value": "How can I help", "type": "str"}},
        ["event4"],
        EventType.AGENT,
        "event5",
        event_relative_time=1.0,
    )

    s.edit_event(
        "CalendarApp",
        "read_today_calendar_events",
        {},
        "event3",
        EventType.AGENT,
        ["event2"],
        event_relative_time=10.0,
    )

    s.edit_event(
        "CalendarApp",
        "read_today_calendar_events",
        {},
        "event3",
        EventType.AGENT,
        ["event2"],
        event_relative_time=20.0,
    )


def add_conversation_v2(app: MessagingAppV2) -> str:
    app.add_users(["Ann", "Bob"])
    return app.create_group_conversation(
        [app.name_to_id["Ann"], app.name_to_id["Bob"]], title="Group"
    )


# For each app: how to add one item
ADD_ITEM = {
    ApartmentListingApp: lambda app, n: app.add_new_apartment(
        f"Flat {n}", "Paris", "75001", 1000.0, 1, 1, 30
    ),
    CabApp: lambda app, n: app.add_new_ride("Default", "Home", "Airport", 10.0),
    CalendarApp: lambda app, n: app.add_calendar_event(f"Event {n}"),
    ContactsApp: lambda app, n: app.add_new_contact(f"First {n}", "Last"),
    EmailClientApp: lambda app, n: app.send_email(["someone@example.com"], f"Mail {n}"),
    MessagingApp: lambda app, n: app.create_conversation(["Ann"], f"Chat {n}"),
    MessagingAppV2: lambda app, n: add_conversation_v2(app),
    ReminderApp: lambda app, n: app.add_reminder(
        f"Title {n}", "2024-10-15 10:00:00", ""
    ),
}


class PopulatedScenario(Scenario):
    """Every app starts with two items, added with its own tools or loaded from a saved state"""

    scenario_id: str = "populated_scenario"
    saved_states: dict | None = None
    populated_ids: dict[str, list[str]] = field(default_factory=dict)

    def init_and_populate_apps(self, *args, **kwargs) -> None:
        self.apps = []
        self.populated_ids = {}
        for app_class, add_item in ADD_ITEM.items():
            app = app_class()
            if app_class is MessagingAppV2:
                app.current_user_id, app.current_user_name = "me", "Me"
                app.id_to_name["me"], app.name_to_id["Me"] = "Me", "me"
            if self.saved_states is None:
                self.populated_ids[app.name] = [add_item(app, 1), add_item(app, 2)]
                if app_class is ContactsApp:
                    # This contact gets its id from uuid4
                    app.add_contact(Contact("Random", "Id"))
            elif self.saved_states[app.name] is not None:
                app.load_state(self.saved_states[app.name])
            self.apps.append(app)

    def build_events_flow(self) -> None:
        self.events = []


def add_item_to_each_app(scenario: Scenario, n: int = 3) -> dict[str, str]:
    return {app.name: ADD_ITEM[type(app)](app, n) for app in scenario.apps or []}


def save_states(scenario: Scenario) -> dict:
    return json.loads(
        json.dumps(
            {app.name: app.get_state() for app in scenario.apps or []}, cls=EnumEncoder
        )
    )


def test_new_items_do_not_replace_populated_items():
    s = PopulatedScenario()
    s.initialize()
    new_ids = add_item_to_each_app(s)
    replaced = [name for name in new_ids if new_ids[name] in s.populated_ids[name]]
    assert replaced == []


def test_new_items_do_not_replace_items_from_saved_state():
    s = PopulatedScenario()
    s.initialize()
    first_ids = add_item_to_each_app(s)

    reloaded = PopulatedScenario()
    reloaded.saved_states = save_states(s)
    reloaded.initialize()
    new_ids = add_item_to_each_app(reloaded, 4)
    # ReminderApp has no get_state, so its items are not in a saved state
    replaced = [
        name
        for name in new_ids
        if name != "ReminderApp"
        and new_ids[name] in [*s.populated_ids[name], first_ids[name]]
    ]
    assert replaced == []


def test_new_items_do_not_replace_items_without_a_scenario():
    calendar = CalendarApp()
    first_id = calendar.add_calendar_event("First")
    reloaded = CalendarApp()
    reloaded.load_state(json.loads(json.dumps(calendar.get_state())))
    assert reloaded.add_calendar_event("Second") != first_id


def test_soft_reset_gives_the_same_ids_again():
    s = PopulatedScenario()
    s.initialize()
    new_ids = add_item_to_each_app(s)
    s.soft_reset()
    new_ids_after_reset = add_item_to_each_app(s)
    assert new_ids_after_reset == new_ids


def test_new_id_does_not_depend_on_deleted_items():
    s = PopulatedScenario()
    s.initialize()
    calendar = s.get_typed_app(CalendarApp)
    new_id = calendar.add_calendar_event("New")
    s.soft_reset()
    for event_id in list(calendar.events):
        calendar.delete_calendar_event(event_id)
    assert calendar.add_calendar_event("New") == new_id


def print_random_values():
    """Run by test_same_seed_gives_same_values_in_every_process in new processes"""
    s = PopulatedScenario()
    s.seed = 42
    s.initialize()
    new_ids = add_item_to_each_app(s)
    price = s.get_typed_app(CabApp).get_quotation("A", "B", "Default").price
    rng = [app.rng.random() for app in s.apps or []]
    print(json.dumps([new_ids, price, rng]))


def test_same_seed_gives_same_values_in_every_process():
    outputs = [
        subprocess.run(
            [sys.executable, "-c", f"import {__name__} as m; m.print_random_values()"],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()[-1]
        for hash_seed in ("1", "2")
    ]
    assert outputs[0] == outputs[1]
