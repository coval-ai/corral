# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""A scenario's fake backend: the tools the agent can call and state that lives for one call.

A scenario gives the agent tools through an environment: a small backend that ``start`` seeds
for the call, the tools act on, and ``finish`` cleans up. The pipeline runs that lifecycle and
doesn't care what's inside. Handlers take the call's arguments and return a result. They never
see Pipecat; the pipeline wraps them, times them and turns an exception into the result the LLM
reads.

``JsonEnvironment`` is the simplest one: canned answers from a ``tools.json``. A tool answers
the same thing however it's called, and a test case swaps in different answers.

``BackendEnvironment`` is for answers that depend on what the agent did: its ``tools.json``
names a backend from ``corral.backends`` and gives it the rows it starts the call with. The
file can also state the rows the call has to end with; see ``corral.end_state``.

A scenario in this package can instead write its own backend in a ``tools.py``.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pydantic import Field, ValidationError, model_validator

from corral.backends import BACKENDS, Backend
from corral.end_state import END_STATE, Tables, compare
from corral.models import JsonModel

Handler = Callable[[dict[str, Any]], Awaitable[Any]]

TOOL_CALLS = "tool_calls"
TASK = "task"


@dataclass(frozen=True)
class Tool:
    """A tool the agent can call, and the right value of each argument its checks cover."""

    schema: FunctionSchema
    handler: Handler
    character_error_rate: dict[str, str] = field(default_factory=dict)
    ends_call: bool = False


class Environment(Protocol):
    tools: list[Tool]

    async def start(self, test_case: str | None) -> None: ...

    async def finish(self) -> None: ...


class ToolSpec(JsonModel):
    """One tool in ``tools.json``. ``parameters`` maps each argument to its JSON type.

    ``character_error_rate`` maps an argument to its right value, so the agent's first
    call is checked against it. The value is one string for every test case, or a map
    from test case to that case's string. See ``corral.tool_checks``.

    ``ends_call`` marks the tool whose answer finishes the call: once it has returned and
    the agent has said its next line, the caller is asked to hang up.

    ``fails_first_calls`` makes that many calls answer ``failure``, before the tool starts
    to work.
    """

    name: str
    description: str
    parameters: dict[str, str] = Field(default_factory=dict)
    character_error_rate: dict[str, str | dict[str, str]] = Field(default_factory=dict)
    ends_call: bool = False
    fails_first_calls: int = Field(default=0, ge=0)
    failure: dict[str, Any] | None = None

    def right_values(self, test_case: str | None) -> dict[str, str]:
        """Each checked argument's right value for this test case; per-case ones need a case."""
        values = {}
        for argument, value in self.character_error_rate.items():
            if isinstance(value, str):
                values[argument] = value
            elif test_case is not None and test_case in value:
                values[argument] = value[test_case]
        return values

    def checked_test_cases(self) -> set[str]:
        return {
            case for v in self.character_error_rate.values() if isinstance(v, dict) for case in v
        }

    @model_validator(mode="after")
    def _checks_known_arguments(self) -> ToolSpec:
        if unknown := set(self.character_error_rate) - set(self.parameters):
            raise ValueError(f"{self.name} checks arguments it doesn't take: {sorted(unknown)}")
        if self.fails_first_calls and self.failure is None:
            raise ValueError(f"{self.name} fails its first calls, so it needs a failure to answer")
        if self.fails_first_calls and self.ends_call:
            raise ValueError(f"{self.name} ends the call, so its first call can't be a failure")
        return self

    def function_schema(self) -> FunctionSchema:
        return FunctionSchema(
            name=self.name,
            description=self.description,
            properties={arg: {"type": kind} for arg, kind in self.parameters.items()},
            required=list(self.parameters),
        )


class Check(JsonModel):
    """The agent called ``tool`` at least ``calls_at_least`` times, failed calls included.

    For what the rows a call leaves behind can't show, like a second try after a failure.
    """

    name: str
    tool: str
    calls_at_least: int = Field(default=1, ge=1)


def _checks_known_tools(checks: list[Check], tools: set[str]) -> None:
    if len({check.name for check in checks}) != len(checks):
        raise ValueError("two checks share a name")
    for check in checks:
        if check.tool not in tools:
            raise ValueError(f"check {check.name!r} counts calls of a tool that doesn't exist")


def _counted(
    name: str, handler: Handler, calls: Counter[str], fails_first_calls: int, failure: object
) -> Handler:
    async def counted(arguments: dict[str, Any]) -> object:
        calls[name] += 1
        if calls[name] <= fails_first_calls:
            return failure
        return await handler(arguments)

    return counted


class ToolsFile(JsonModel):
    """The schemas once, each tool's default response, and per test case only what's different.

    ``checks`` count the calls the agent made of a tool.
    """

    tools: list[ToolSpec] = Field(min_length=1)
    responses: dict[str, Any]
    test_cases: dict[str, dict[str, Any]] = Field(default_factory=dict)
    checks: list[Check] = Field(default_factory=list)

    def known_test_cases(self) -> set[str]:
        """A test case is known if it changes an answer or has a right value to check."""
        return set(self.test_cases).union(*(tool.checked_test_cases() for tool in self.tools))

    @model_validator(mode="after")
    def _responses_match_tools(self) -> ToolsFile:
        names = {tool.name for tool in self.tools}
        if len(names) != len(self.tools):
            raise ValueError("two tools share a name")
        if set(self.responses) != names:
            raise ValueError(
                f"responses must name every tool and nothing else; tools are {sorted(names)}"
            )
        for key, overrides in self.test_cases.items():
            if unknown := set(overrides) - names:
                raise ValueError(
                    f"test case {key!r} answers for tools that don't exist: {sorted(unknown)}"
                )
        return self

    @model_validator(mode="after")
    def _checks_exist(self) -> ToolsFile:
        _checks_known_tools(self.checks, {tool.name for tool in self.tools})
        return self


class JsonEnvironment:
    """Canned answers from a ``tools.json``, swapped per test case."""

    def __init__(self, spec: ToolsFile) -> None:
        self._spec = spec
        self._responses: dict[str, Any] = {}
        self._calls: Counter[str] = Counter()
        self.tools = self._tools(None)

    @classmethod
    def load(cls, path: Path) -> JsonEnvironment:
        return cls.parse(path.read_bytes())

    @classmethod
    def parse(cls, raw: bytes) -> JsonEnvironment:
        return cls(ToolsFile.model_validate(json.loads(raw)))

    async def start(self, test_case: str | None) -> None:
        """The default answers with the test case's own laid over them, or just the defaults."""
        if test_case is not None and test_case not in (known := self._spec.known_test_cases()):
            have = ", ".join(sorted(known)) or "none"
            raise ValueError(f"no test case {test_case!r} in tools.json; have {have}")
        overrides = self._spec.test_cases.get(test_case, {}) if test_case else {}
        self._responses = {**self._spec.responses, **overrides}
        self._calls = Counter()
        self.tools = self._tools(test_case)

    async def finish(self) -> None:
        self._responses = {}

    def spans(self) -> dict[str, dict[str, float]]:
        """What the call has to show for itself so far, by span; read it before ``finish``."""
        return _tool_calls(self._spec.checks, self._calls)

    def _tools(self, test_case: str | None) -> list[Tool]:
        return [
            Tool(
                tool.function_schema(),
                self._answer(tool),
                tool.right_values(test_case),
                tool.ends_call,
            )
            for tool in self._spec.tools
        ]

    def _answer(self, tool: ToolSpec) -> Handler:
        async def handler(_arguments: dict[str, Any]) -> object:
            return self._responses[tool.name]

        return _counted(tool.name, handler, self._calls, tool.fails_first_calls, tool.failure)


def _tool_calls(checks: list[Check], calls: Counter[str]) -> dict[str, dict[str, float]]:
    held = {
        f"{TOOL_CALLS}.{check.name}": float(calls[check.tool] >= check.calls_at_least)
        for check in checks
    }
    return {TOOL_CALLS: held} if held else {}


class Fault(JsonModel):
    """A backend tool's first ``fails_first_calls`` calls answer ``failure`` and do nothing."""

    fails_first_calls: int = Field(ge=1)
    failure: dict[str, Any]


class BackendCase(JsonModel):
    """What one test case starts with and has to end with, in place of the file's own."""

    data: dict[str, Any] | None = None
    end_state: Tables | None = None


class BackendFile(JsonModel):
    """A ``tools.json`` that names a backend, and the rows it starts and has to end with.

    ``data`` is what the backend holds when a call starts, in the backend's own shape.
    ``end_state`` is the rows each table has to hold when the call ends. ``faults`` make a
    tool fail its first calls, and ``checks`` count the calls the agent made of a tool.
    """

    backend: str
    data: dict[str, Any] = Field(default_factory=dict)
    end_state: Tables | None = None
    faults: dict[str, Fault] = Field(default_factory=dict)
    checks: list[Check] = Field(default_factory=list)
    test_cases: dict[str, BackendCase] = Field(default_factory=dict)

    def seed(self, test_case: str | None) -> tuple[dict[str, Any], Tables | None]:
        """The data and end state for this test case, or the file's own."""
        case = self.test_cases.get(test_case) if test_case else None
        data = self.data if case is None or case.data is None else case.data
        end_state = self.end_state if case is None or case.end_state is None else case.end_state
        return data, end_state

    @model_validator(mode="after")
    def _names_what_the_backend_has(self) -> BackendFile:
        if self.backend not in BACKENDS:
            raise ValueError(f"no backend {self.backend!r}; have {', '.join(sorted(BACKENDS))}")
        tools = {tool.name for tool in self._built(self.data).tools()}
        for key in (None, *self.test_cases):
            data, end_state = self.seed(key)
            if unknown := set(end_state or {}) - set(self._built(data).tables()):
                raise ValueError(f"end_state has tables that don't exist: {sorted(unknown)}")
        if unknown := set(self.faults) - tools:
            raise ValueError(f"faults are for tools that don't exist: {sorted(unknown)}")
        _checks_known_tools(self.checks, tools)
        return self

    def _built(self, data: dict[str, Any]) -> Backend:
        try:
            return BACKENDS[self.backend](data)
        except ValidationError as error:
            raise ValueError(f"data isn't what {self.backend} takes: {problems(error)}") from None


def problems(error: ValidationError) -> str:
    """What's wrong by field, without the file's contents, which are private."""
    return "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'file'}: "
        f"{e['msg'] if e['type'] == 'value_error' else e['type']}"
        for e in error.errors(include_input=False, include_url=False)
    )


class BackendEnvironment:
    """A backend from ``corral.backends``, seeded for each call from its ``tools.json``."""

    def __init__(self, spec: BackendFile) -> None:
        self._spec = spec
        self._calls: Counter[str] = Counter()
        self._seed(None)

    async def start(self, test_case: str | None) -> None:
        if test_case is not None and test_case not in self._spec.test_cases:
            have = ", ".join(sorted(self._spec.test_cases)) or "none"
            raise ValueError(f"no test case {test_case!r} in tools.json; have {have}")
        self._seed(test_case)

    async def finish(self) -> None:
        self._seed(None)

    def spans(self) -> dict[str, dict[str, float]]:
        """What the call has to show for itself so far, by span; read it before ``finish``."""
        spans = _tool_calls(self._spec.checks, self._calls)
        if self._expected is not None:
            found = compare(self._expected, self._started_with, self._backend.tables())
            spans[END_STATE] = found.values()
        if spans:
            results = [*spans.get(TOOL_CALLS, {}).values()]
            if END_STATE in spans:
                results.append(spans[END_STATE]["end_state.matches"])
            spans[TASK] = {"task.passed": float(all(results))}
        return spans

    def _seed(self, test_case: str | None) -> None:
        data, self._expected = self._spec.seed(test_case)
        self._backend = BACKENDS[self._spec.backend](data)
        self._started_with = copy.deepcopy(self._backend.tables())
        self._calls = Counter()
        self.tools = [
            Tool(
                FunctionSchema(
                    name=tool.name,
                    description=tool.description,
                    properties=tool.parameters,
                    required=list(tool.parameters),
                ),
                self._answer(tool.name, tool.handler),
            )
            for tool in self._backend.tools()
        ]

    def _answer(self, name: str, act: Callable[[dict[str, Any]], Any]) -> Handler:
        async def handler(arguments: dict[str, Any]) -> object:
            return act(arguments)

        fault = self._spec.faults.get(name)
        return _counted(
            name,
            handler,
            self._calls,
            fault.fails_first_calls if fault else 0,
            fault.failure if fault else None,
        )


def parse_environment(raw: bytes) -> JsonEnvironment | BackendEnvironment:
    """The backend a ``tools.json`` describes: the one it names, or its own canned answers."""
    spec = json.loads(raw)
    if isinstance(spec, dict) and "backend" in spec:
        return BackendEnvironment(BackendFile.model_validate(spec))
    return JsonEnvironment(ToolsFile.model_validate(spec))
