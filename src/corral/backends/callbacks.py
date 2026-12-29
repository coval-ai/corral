# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""A callback desk: callers ask to be called back, and a request can be found or cancelled.

One caller has one callback at a time, and a callback is for the morning, the afternoon or
the evening. ``references`` are the codes the desk hands out next, in order.
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import Field

from corral.backends.base import BackendTool
from corral.end_state import Rows, Tables, plain
from corral.models import JsonModel

TIME_WINDOWS = ["morning", "afternoon", "evening"]


class CallbackData(JsonModel):
    callbacks: Rows = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)


class Callbacks:
    def __init__(self, data: dict[str, Any]) -> None:
        seed = CallbackData.model_validate(data)
        self._callbacks = copy.deepcopy(seed.callbacks)
        self._references = list(seed.references)
        self._made_up = 0

    def tables(self) -> Tables:
        return {"callbacks": self._callbacks}

    def tools(self) -> list[BackendTool]:
        text = {"type": "string"}
        return [
            BackendTool(
                "request_callback",
                "Save a request for someone to call the caller back.",
                {"name": text, "reason": text, "time_window": {**text, "enum": TIME_WINDOWS}},
                self._request,
            ),
            BackendTool(
                "find_callbacks",
                "Find the callback requests saved under a caller's name.",
                {"name": text},
                self._find,
            ),
            BackendTool(
                "cancel_callback",
                "Cancel a callback request by its reference.",
                {"reference": text},
                self._cancel,
            ),
        ]

    def _request(self, arguments: dict[str, Any]) -> dict[str, Any]:
        name = str(arguments.get("name", "")).strip()
        window = arguments.get("time_window")
        if not name:
            return {"saved": False, "error": "A name is needed."}
        if window not in TIME_WINDOWS:
            choices = ", ".join(TIME_WINDOWS)
            return {"saved": False, "error": f"time_window has to be one of: {choices}."}
        for row in self._callbacks:
            if plain(row.get("name", "")) == plain(name):
                return {
                    "saved": False,
                    "error": "This caller already has a callback request.",
                    "reference": row.get("reference"),
                }
        reference = self._references.pop(0) if self._references else self._next_reference()
        self._callbacks.append(
            {
                "reference": reference,
                "name": name,
                "reason": str(arguments.get("reason", "")),
                "time_window": window,
            }
        )
        return {"saved": True, "reference": reference}

    def _next_reference(self) -> str:
        taken = {plain(row.get("reference", "")) for row in self._callbacks}
        while True:
            self._made_up += 1
            if plain(reference := f"CB-{self._made_up:04d}") not in taken:
                return reference

    def _find(self, arguments: dict[str, Any]) -> dict[str, Any]:
        name = plain(arguments.get("name", ""))
        found = [row for row in self._callbacks if name and name in plain(row.get("name", ""))]
        return {"callbacks": copy.deepcopy(found)}

    def _cancel(self, arguments: dict[str, Any]) -> dict[str, Any]:
        reference = plain(arguments.get("reference", ""))
        for row in self._callbacks:
            if plain(row.get("reference", "")) == reference:
                self._callbacks.remove(row)
                return {"cancelled": True}
        return {"cancelled": False, "error": "No callback request has that reference."}
