# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Scenarios: one directory each with a prompt, a menu line, and a Coval suite if it's benchmarked.

A scenario is the name of a directory here, or the ``Path`` to one kept anywhere else. One at a
path is data only: its tools are the canned answers in a ``tools.json``; see
``corral.environment``. One in this package can ship a ``tools.py`` instead, whose
``environment()`` builds its own backend. With neither the agent has no tools.

In coval.json each test set, persona and metric is either the id of one that already exists
in Coval, or its full definition, which Corral creates in your workspace and keeps in sync.
``workspace`` is the id of the workspace that you'd like to run it. If workspace isn't set,
defaults to CORRAL_WORKSPACE_ID, and if that isn't set, to a workspace named Corral.
Or coval.json names its ``assets``, and the ids come from a manifest; see ``corral.assets``.
"""

from __future__ import annotations

import importlib
import importlib.resources
import json
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from corral.call_settings import CALL_FILE, CallSettings
from corral.environment import Environment, JsonEnvironment
from corral.models import JsonModel

PROMPT_FILE = "system-prompt.txt"
SUMMARY_FILE = "summary.txt"
COVAL_FILE = "coval.json"
TOOLS_FILE = "tools.py"
TOOLS_JSON = "tools.json"
TALK_SCENARIO = "default"
BENCHMARK_SCENARIO = "id_roulette"
ALL_PERSONAS = "all"


Entry = str | dict[str, Any]
Scenario = str | Path


def persona_name(entry: Entry) -> str:
    """What ``--personas`` calls an entry: its name when written out, else the id itself."""
    return entry if isinstance(entry, str) else str(entry.get("name") or "")


class Suite(JsonModel):
    """``sample`` runs that many of the test cases per run, the same ones all day. The first
    persona is the default; the rest are opted into.

    ``assets`` names a ``<scenario>.<version>`` in the manifest at CORRAL_ASSETS_URI instead of
    ids; ``personas`` and ``metrics`` are then names from that entry, all metrics when left out.
    ``test_case_ids`` names the cases of a test set given by id, as the manifest lists them.
    """

    assets: str | None = None
    workspace: str | None = None
    test_set: Entry | None = None
    personas: list[Entry] = Field(default_factory=list)
    metrics: list[Entry] = Field(default_factory=list)
    sample: int | None = Field(default=None, ge=1)
    test_case_ids: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_source(self) -> Suite:
        if self.assets is None:
            if self.test_set is None:
                raise ValueError("coval.json needs a test_set, or assets naming one")
            if not self.personas:
                raise ValueError("coval.json needs at least one persona")
            return self
        if self.workspace is not None or self.test_set is not None:
            raise ValueError(
                "assets brings its own workspace and test set; drop them from coval.json"
            )
        if not all(isinstance(entry, str) for entry in [*self.personas, *self.metrics]):
            raise ValueError("with assets, personas and metrics are names from the manifest")
        return self

    def with_personas(self, wanted: list[str]) -> Suite:
        """The suite on the personas named, on every one for ``all``, on the first alone when
        none are named. An assets suite keeps the names; the manifest resolves them."""
        if self.assets is not None:
            return self.model_copy(update={"personas": list(wanted)})
        if wanted == [ALL_PERSONAS]:
            return self
        if not wanted:
            return self.model_copy(update={"personas": self.personas[:1]})
        by_name = {persona_name(persona): persona for persona in self.personas}
        missing = [name for name in wanted if name not in by_name]
        if missing:
            have = ", ".join(by_name)
            raise ValueError(f"no persona {', '.join(missing)} in {COVAL_FILE}; it has {have}")
        return self.model_copy(update={"personas": [by_name[name] for name in wanted]})

    def keyed_test_cases(self) -> dict[str, str]:
        """Each written-out case's ``test_case``, the seed its backend uses, with its description.
        In file order; empty for a test set id."""
        if not isinstance(self.test_set, dict):
            return {}
        return {
            case["test_case"]: str(case.get("description") or "")
            for case in self.test_set.get("test_cases", [])
            if isinstance(case.get("test_case"), str)
        }


def _folder(scenario: Scenario) -> Traversable:
    if isinstance(scenario, str):
        if Path(scenario).name != scenario or scenario in ("", ".", ".."):
            raise ValueError(f"{scenario!r} isn't a scenario's name; a path goes in as a Path")
        return importlib.resources.files(__name__).joinpath(scenario)
    folder = scenario.expanduser()
    if folder.is_dir():
        entries = sorted(folder.iterdir(), key=lambda entry: entry.name)
        links = [entry.name for entry in entries if entry.is_symlink()]
        if links:
            raise ValueError(f"{scenario} has symlinks, which a scenario can't: {', '.join(links)}")
        if any(entry.name == TOOLS_FILE for entry in entries):
            raise ValueError(
                f"{scenario} has a {TOOLS_FILE}; a scenario at a path is data only, "
                f"so its tools go in {TOOLS_JSON}"
            )
    return folder


def has_prompt(scenario: Scenario) -> bool:
    return _folder(scenario).joinpath(PROMPT_FILE).is_file()


def scenario_names() -> list[str]:
    """Every scenario directory that ships a prompt."""
    return sorted(
        entry.name
        for entry in importlib.resources.files(__name__).iterdir()
        if entry.is_dir() and entry.joinpath(PROMPT_FILE).is_file()
    )


def scenario_summary(scenario: Scenario) -> str:
    path = _folder(scenario).joinpath(SUMMARY_FILE)
    return path.read_text().strip() if path.is_file() else ""


def load_prompt(scenario: Scenario) -> bytes:
    return _folder(scenario).joinpath(PROMPT_FILE).read_bytes()


def behavior_files(scenario: Scenario) -> dict[str, bytes]:
    """Every file that changes what the agent does: the prompt, the tools and their data.

    The menu line and the Coval suite don't change the agent, so they're left out.
    """
    folder = _folder(scenario)
    return {
        entry.name: entry.read_bytes()
        for entry in sorted(folder.iterdir(), key=lambda entry: entry.name)
        if entry.is_file() and entry.name not in (SUMMARY_FILE, COVAL_FILE)
    }


def load_environment(scenario: Scenario) -> Environment | None:
    """A fresh backend for one call, or None when the scenario has no tools.

    The canned answers in tools.json, unless a scenario in this package ships a tools.py to
    build its own.
    """
    if isinstance(scenario, str) and scenario not in scenario_names():
        return None
    folder = _folder(scenario)
    if isinstance(scenario, str) and folder.joinpath(TOOLS_FILE).is_file():
        module = importlib.import_module(f"{__name__}.{scenario}.tools")
        environment: Environment = module.environment()
        return environment
    tools = folder.joinpath(TOOLS_JSON)
    return JsonEnvironment.parse(tools.read_bytes()) if tools.is_file() else None


def load_call_settings(scenario: Scenario) -> CallSettings | None:
    """The conditions in the scenario's call.json, or None when it has none."""
    if isinstance(scenario, str) and scenario not in scenario_names():
        return None
    path = _folder(scenario).joinpath(CALL_FILE)
    return CallSettings.model_validate(json.loads(path.read_bytes())) if path.is_file() else None


async def confirm_test_cases(scenario: Scenario, keys: list[str]) -> None:
    """Every key seeds the scenario's backend, so a typo fails here and not call by call."""
    if not keys:
        return
    environment = load_environment(scenario)
    if environment is None:
        raise ValueError(f"{scenario} has test case keys but no tools to seed")
    for key in keys:
        await environment.start(key)
        await environment.finish()


def load_suite(scenario: Scenario) -> Suite | None:
    path = _folder(scenario).joinpath(COVAL_FILE)
    if not path.is_file():
        return None
    return Suite.model_validate(json.loads(path.read_bytes()))


def require_suite(scenario: Scenario) -> Suite:
    suite = load_suite(scenario)
    if suite is None:
        raise ValueError(f"scenario {scenario!r} has no {COVAL_FILE}; it is for talking to")
    return suite
