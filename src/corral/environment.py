# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""A scenario's fake backend: the tools the agent can call and state that lives for one call.

A scenario gives the agent tools through an environment: a small backend that ``start`` seeds
for the call, the tools act on, and ``finish`` cleans up. The pipeline runs that lifecycle and
doesn't care what's inside. Handlers take the call's arguments and return a result. They never
see Pipecat; the pipeline wraps them, times them and turns an exception into the result the LLM
reads.

``JsonEnvironment`` is the simplest one: canned answers from a ``tools.json``. A tool answers
the same thing however it's called, and a test case swaps in different answers. The file can
also give the call a small database: tables of rows that start fresh on every call, tools that
add a row, tools that fail their first calls, and checks on what the tables hold at the end.
Answers that depend on the arguments are where a scenario in this package writes its own in
a ``tools.py``.
"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pydantic import Field, model_validator

from corral.models import JsonModel

Handler = Callable[[dict[str, Any]], Awaitable[Any]]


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

    ``adds_row_to`` names a table in the file's ``database``: each call that succeeds adds its
    arguments there as one row. ``fails_first_calls`` makes that many calls answer ``failure``
    and change nothing, before the tool starts to work.
    """

    name: str
    description: str
    parameters: dict[str, str] = Field(default_factory=dict)
    character_error_rate: dict[str, str | dict[str, str]] = Field(default_factory=dict)
    ends_call: bool = False
    adds_row_to: str | None = None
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
        return self

    def function_schema(self) -> FunctionSchema:
        return FunctionSchema(
            name=self.name,
            description=self.description,
            properties={arg: {"type": kind} for arg, kind in self.parameters.items()},
            required=list(self.parameters),
        )


class Check(JsonModel):
    """One thing that has to be true when the call ends, named for its score.

    With ``table``: exactly ``count`` of its rows hold every value in ``where``. A row holds a
    value when its own contains it, whatever the case and spacing, so "afternoon" is held by
    "Afternoon, any day". With ``tool``: the agent called it at least ``calls_at_least`` times,
    failed calls included.
    """

    name: str
    table: str | None = None
    where: dict[str, str] = Field(default_factory=dict)
    count: int = Field(default=1, ge=0)
    tool: str | None = None
    calls_at_least: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _checks_a_table_or_a_tool(self) -> Check:
        if (self.table is None) == (self.tool is None):
            raise ValueError(f"check {self.name!r} needs a table or a tool, not both")
        return self


class ToolsFile(JsonModel):
    """The schemas once, each tool's default response, and per test case only what's different.

    ``database`` is each table's rows at the start of a call, and ``checks`` what has to be true
    of the tables and the tool calls at its end.
    """

    tools: list[ToolSpec] = Field(min_length=1)
    responses: dict[str, Any]
    test_cases: dict[str, dict[str, Any]] = Field(default_factory=dict)
    database: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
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
    def _tables_and_checks_exist(self) -> ToolsFile:
        names = {tool.name for tool in self.tools}
        for tool in self.tools:
            if tool.adds_row_to is not None and tool.adds_row_to not in self.database:
                raise ValueError(f"{tool.name} adds rows to a table the database doesn't have")
        if len({check.name for check in self.checks}) != len(self.checks):
            raise ValueError("two checks share a name")
        for check in self.checks:
            if check.table is not None and check.table not in self.database:
                raise ValueError(f"check {check.name!r} reads a table the database doesn't have")
            if check.tool is not None and check.tool not in names:
                raise ValueError(f"check {check.name!r} counts calls of a tool that doesn't exist")
        return self


class JsonEnvironment:
    """Canned answers from a ``tools.json``, swapped per test case, and its database if any."""

    def __init__(self, spec: ToolsFile) -> None:
        self._spec = spec
        self._responses: dict[str, Any] = {}
        self._rows: dict[str, list[dict[str, Any]]] = {}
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
        self._rows = copy.deepcopy(self._spec.database)
        self._calls = Counter()
        self.tools = self._tools(test_case)

    async def finish(self) -> None:
        self._responses = {}

    def check_results(self) -> dict[str, bool]:
        """Each check by name and whether it holds now; read it before ``finish``."""
        return {check.name: self._holds(check) for check in self._spec.checks}

    def _holds(self, check: Check) -> bool:
        if check.tool is not None:
            return self._calls[check.tool] >= check.calls_at_least
        rows = self._rows.get(check.table or "", [])
        matching = [
            row
            for row in rows
            if all(_plain(value) in _plain(row.get(key, "")) for key, value in check.where.items())
        ]
        return len(matching) == check.count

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
        async def handler(arguments: dict[str, Any]) -> object:
            self._calls[tool.name] += 1
            if self._calls[tool.name] <= tool.fails_first_calls:
                return tool.failure
            if tool.adds_row_to is not None:
                self._rows[tool.adds_row_to].append(dict(arguments))
            return self._responses[tool.name]

        return handler


def _plain(value: object) -> str:
    """Lower case with single spaces, so a check doesn't turn on case or spacing."""
    return re.sub(r"\s+", " ", str(value)).strip().lower()
