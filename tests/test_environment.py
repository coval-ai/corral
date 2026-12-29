# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from typing import Any

import pytest

from corral.environment import (
    BackendEnvironment,
    BackendFile,
    JsonEnvironment,
    ToolsFile,
    parse_environment,
)

SPEC: dict[str, Any] = {
    "tools": [
        {"name": "find_patient", "description": "Look up.", "parameters": {"name": "string"}},
        {
            "name": "book_appointment",
            "description": "Book.",
            "parameters": {"patient_id": "integer"},
        },
    ],
    "responses": {
        "find_patient": {"patient_id": 123, "next_appointment": None},
        "book_appointment": {"ok": True},
    },
    "test_cases": {
        "book-cleaning": {},
        "already-booked": {"book_appointment": {"ok": False, "error": "already booked"}},
    },
}


async def test_a_json_environment_answers_from_the_defaults_or_the_test_case(
    tmp_path: Path,
) -> None:
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(SPEC))
    environment = JsonEnvironment.load(path)
    find, book = environment.tools
    assert find.schema.name == "find_patient"
    assert find.schema.to_default_dict()["parameters"] == {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }
    await environment.start(None)
    assert await find.handler({"name": "Ana"}) == {"patient_id": 123, "next_appointment": None}
    assert await book.handler({"patient_id": 123}) == {"ok": True}
    await environment.finish()
    await environment.start("already-booked")
    assert await find.handler({"name": "Ana"}) == {"patient_id": 123, "next_appointment": None}
    assert await book.handler({"patient_id": 123}) == {"ok": False, "error": "already booked"}
    await environment.start("book-cleaning")
    assert await book.handler({"patient_id": 123}) == {"ok": True}
    with pytest.raises(ValueError, match="no test case 'book-cleanin' in tools.json; have already"):
        await environment.start("book-cleanin")


def test_a_tools_file_has_a_response_for_every_tool_and_nothing_else() -> None:
    with pytest.raises(ValueError, match="responses must name every tool"):
        ToolsFile.model_validate({**SPEC, "responses": {"find_patient": {}}})
    with pytest.raises(ValueError, match="responses must name every tool"):
        ToolsFile.model_validate({**SPEC, "responses": {**SPEC["responses"], "cancel": {}}})
    with pytest.raises(
        ValueError, match="test case 'x' answers for tools that don't exist: \\['cancel'\\]"
    ):
        ToolsFile.model_validate({**SPEC, "test_cases": {"x": {"cancel": {}}}})
    with pytest.raises(ValueError, match="two tools share a name"):
        ToolsFile.model_validate({**SPEC, "tools": SPEC["tools"] + SPEC["tools"][:1]})
    with pytest.raises(ValueError, match="descripton"):
        ToolsFile.model_validate({**SPEC, "tools": [{"name": "a", "descripton": "x"}]})


def test_a_tool_can_check_an_argument_by_character_error_rate() -> None:
    checked = {**SPEC["tools"][0], "character_error_rate": {"name": "Ana Reyes"}}
    environment = JsonEnvironment(
        ToolsFile.model_validate({**SPEC, "tools": [checked, SPEC["tools"][1]]})
    )
    assert [tool.character_error_rate for tool in environment.tools] == [{"name": "Ana Reyes"}, {}]
    wrong = {**SPEC["tools"][0], "character_error_rate": {"dob": "x"}}
    with pytest.raises(ValueError, match="find_patient checks arguments it doesn't take"):
        ToolsFile.model_validate({**SPEC, "tools": [wrong]})


async def test_a_right_value_can_be_given_per_test_case() -> None:
    per_case = {"name": {"ana": "Ana Reyes", "bo": "Bo Lin"}}
    checked = {**SPEC["tools"][0], "character_error_rate": per_case}
    environment = JsonEnvironment(
        ToolsFile.model_validate({**SPEC, "tools": [checked, SPEC["tools"][1]]})
    )
    assert environment.tools[0].character_error_rate == {}
    await environment.start("bo")
    assert environment.tools[0].character_error_rate == {"name": "Bo Lin"}
    await environment.start("already-booked")
    assert environment.tools[0].character_error_rate == {}
    with pytest.raises(ValueError, match="no test case 'cy'"):
        await environment.start("cy")


def test_a_tool_can_mark_the_end_of_the_call() -> None:
    ending = {**SPEC["tools"][0], "ends_call": True}
    tools = JsonEnvironment(ToolsFile.model_validate({**SPEC, "tools": [ending, SPEC["tools"][1]]}))
    assert [tool.ends_call for tool in tools.tools] == [True, False]


LIBRARY: dict[str, Any] = {
    "tools": [
        {
            "name": "reserve_book",
            "description": "Reserve a book.",
            "parameters": {"title": "string"},
            "fails_first_calls": 1,
            "failure": {"error": "busy"},
        }
    ],
    "responses": {"reserve_book": {"ok": True}},
    "checks": [{"name": "tried_again", "tool": "reserve_book", "calls_at_least": 2}],
}


async def test_a_tool_fails_its_first_calls_and_the_calls_are_counted() -> None:
    environment = JsonEnvironment(ToolsFile.model_validate(LIBRARY))
    await environment.start(None)
    (reserve,) = environment.tools
    assert await reserve.handler({"title": "Dune"}) == {"error": "busy"}
    assert environment.spans() == {"tool_calls": {"tool_calls.tried_again": 0.0}}
    assert await reserve.handler({"title": "Dune"}) == {"ok": True}
    assert environment.spans() == {"tool_calls": {"tool_calls.tried_again": 1.0}}
    await environment.start(None)
    assert environment.spans() == {"tool_calls": {"tool_calls.tried_again": 0.0}}


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"checks": [{"name": "a", "tool": "renew"}]}, "counts calls of a tool that doesn't exist"),
        ({"checks": [LIBRARY["checks"][0], LIBRARY["checks"][0]]}, "two checks share a name"),
    ],
)
def test_a_check_counts_calls_of_a_tool_the_file_has(change: dict[str, Any], problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        ToolsFile.model_validate({**LIBRARY, **change})


def test_a_tool_that_fails_first_needs_a_failure_to_answer() -> None:
    silent = {key: value for key, value in LIBRARY["tools"][0].items() if key != "failure"}
    with pytest.raises(ValueError, match="needs a failure to answer"):
        ToolsFile.model_validate({**LIBRARY, "tools": [silent]})


DESK: dict[str, Any] = {
    "backend": "callbacks",
    "data": {
        "callbacks": [
            {"reference": "R-1", "name": "Bo Lind", "reason": "invoice", "time_window": "morning"}
        ],
        "references": ["R-2"],
    },
    "end_state": {
        "callbacks": [
            {"reference": "R-1", "name": "Bo Lind", "reason": "invoice", "time_window": "morning"},
            {
                "reference": "R-2",
                "name": {"contains": "ruiz"},
                "reason": {"any": True},
                "time_window": "evening",
            },
        ]
    },
    "faults": {"request_callback": {"fails_first_calls": 1, "failure": {"error": "busy"}}},
    "checks": [{"name": "tried_again", "tool": "request_callback", "calls_at_least": 2}],
}
ANA = {"name": "Ana Ruiz", "reason": "a late parcel", "time_window": "evening"}


def _tool(environment: BackendEnvironment, name: str) -> Any:
    return next(tool.handler for tool in environment.tools if tool.schema.name == name)


async def test_a_backend_call_is_scored_on_the_rows_it_ends_with() -> None:
    environment = parse_environment(json.dumps(DESK).encode())
    assert isinstance(environment, BackendEnvironment)
    await environment.start(None)
    assert await _tool(environment, "request_callback")(ANA) == {"error": "busy"}
    assert environment.spans()["end_state"] == {
        "end_state.matches": 0.0,
        "end_state.rows_missing": 1.0,
        "end_state.rows_unexpected": 0.0,
    }
    assert await _tool(environment, "request_callback")(ANA) == {"saved": True, "reference": "R-2"}
    assert environment.spans() == {
        "tool_calls": {"tool_calls.tried_again": 1.0},
        "end_state": {
            "end_state.matches": 1.0,
            "end_state.rows_missing": 0.0,
            "end_state.rows_unexpected": 0.0,
        },
        "task": {"task.passed": 1.0},
    }


async def test_a_call_passes_only_when_its_rows_and_every_check_do() -> None:
    environment = BackendEnvironment(BackendFile.model_validate({**DESK, "faults": {}}))
    await environment.start(None)
    assert environment.spans()["task"] == {"task.passed": 0.0}
    await _tool(environment, "request_callback")(ANA)
    assert environment.spans()["end_state"]["end_state.matches"] == 1.0
    assert environment.spans()["task"] == {"task.passed": 0.0}
    await _tool(environment, "find_callbacks")({"name": "ruiz"})
    assert environment.spans()["task"] == {"task.passed": 0.0}


def test_a_backend_file_with_nothing_to_check_sends_no_verdict() -> None:
    plain = {key: value for key, value in DESK.items() if key not in ("end_state", "checks")}
    environment = BackendEnvironment(BackendFile.model_validate(plain))
    assert "task" not in environment.spans()


async def test_a_change_nobody_asked_for_counts_against_the_call() -> None:
    environment = BackendEnvironment(BackendFile.model_validate({**DESK, "faults": {}}))
    await environment.start(None)
    await _tool(environment, "request_callback")(ANA)
    await _tool(environment, "cancel_callback")({"reference": "R-1"})
    assert environment.spans()["end_state"] == {
        "end_state.matches": 0.0,
        "end_state.rows_missing": 1.0,
        "end_state.rows_unexpected": 0.0,
    }


async def test_every_call_starts_from_the_files_own_rows() -> None:
    environment = BackendEnvironment(BackendFile.model_validate({**DESK, "faults": {}}))
    await environment.start(None)
    await _tool(environment, "request_callback")(ANA)
    await environment.start(None)
    found = await _tool(environment, "find_callbacks")({"name": "ruiz"})
    assert found == {"callbacks": []}
    assert environment.spans()["tool_calls"] == {"tool_calls.tried_again": 0.0}


async def test_a_test_case_brings_its_own_rows_and_end_state() -> None:
    empty = {"data": {"references": ["R-9"]}, "end_state": {"callbacks": []}}
    environment = BackendEnvironment(
        BackendFile.model_validate({**DESK, "faults": {}, "test_cases": {"empty": empty}})
    )
    await environment.start("empty")
    assert environment.spans()["end_state"]["end_state.matches"] == 1.0
    assert await _tool(environment, "request_callback")(ANA) == {"saved": True, "reference": "R-9"}
    assert environment.spans()["end_state"]["end_state.rows_unexpected"] == 1.0
    with pytest.raises(ValueError, match="no test case 'other'"):
        await environment.start("other")


async def test_a_backend_file_sends_only_numbers() -> None:
    environment = BackendEnvironment(BackendFile.model_validate(DESK))
    await environment.start(None)
    await _tool(environment, "request_callback")(ANA)
    await _tool(environment, "request_callback")(ANA)
    for values in environment.spans().values():
        assert all(isinstance(value, float) for value in values.values())


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"backend": "library"}, "no backend 'library'"),
        ({"faults": {"renew": DESK["faults"]["request_callback"]}}, "faults are for tools"),
        ({"checks": [{"name": "a", "tool": "renew"}]}, "counts calls of a tool that doesn't exist"),
        ({"data": {"loans": []}}, "loans"),
        ({"test_cases": {"a": {"data": {"loans": []}}}}, "loans"),
        ({"end_state": {"callback": []}}, "end_state has tables that don't exist"),
        ({"test_cases": {"a": {"end_state": {"loans": []}}}}, "end_state has tables"),
    ],
)
def test_a_backend_file_names_only_what_its_backend_has(
    change: dict[str, Any], problem: str
) -> None:
    with pytest.raises(ValueError, match=problem):
        BackendFile.model_validate({**DESK, **change})


def test_a_bad_backend_file_is_named_by_field_without_its_rows() -> None:
    held = {**DESK, "data": {"callbacks": {"name": "Bo Lind"}}}
    with pytest.raises(ValueError, match="callbacks: list_type") as caught:
        BackendFile.model_validate(held)
    assert "Bo Lind" not in str(caught.value)


def test_a_tool_that_ends_the_call_cannot_fail_first() -> None:
    last = {**LIBRARY["tools"][0], "ends_call": True}
    with pytest.raises(ValueError, match="ends the call"):
        ToolsFile.model_validate({**LIBRARY, "tools": [last]})
