# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Whether the data a call left behind is the data it should have left.

A scenario states the rows each table has to hold when the call ends. Every stated row needs
a row of its own in the table, and the table can't hold any other. A table the scenario
doesn't state has to be as it was when the call started, so a change nobody asked for counts
against the call too.

A stated field is compared whole, whatever the case and spacing. Where the agent writes free
text, the field can be ``{"contains": "..."}`` or ``{"any": true}`` instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

Rows = list[dict[str, Any]]
Tables = dict[str, Rows]

END_STATE = "end_state"


@dataclass(frozen=True)
class EndState:
    """How far the tables are from the stated ones. A changed row is one missing, one unexpected."""

    rows_missing: int
    rows_unexpected: int

    def values(self) -> dict[str, float]:
        return {
            "end_state.matches": float(not (self.rows_missing or self.rows_unexpected)),
            "end_state.rows_missing": float(self.rows_missing),
            "end_state.rows_unexpected": float(self.rows_unexpected),
        }


def compare(expected: Tables, start: Tables, final: Tables) -> EndState:
    missing = unexpected = 0
    for table in {*expected, *start, *final}:
        wanted = expected.get(table, start.get(table, []))
        got = final.get(table, [])
        paired = _paired(wanted, got)
        missing += len(wanted) - paired
        unexpected += len(got) - paired
    return EndState(missing, unexpected)


def plain(value: object) -> str:
    """Lower case with single spaces, so a comparison doesn't turn on case or spacing."""
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def _paired(wanted: Rows, got: Rows) -> int:
    """The most stated rows that can each have a row of their own."""
    owner: dict[int, int] = {}

    def place(stated: int, tried: set[int]) -> bool:
        for index, row in enumerate(got):
            if index in tried or not _row_matches(wanted[stated], row):
                continue
            tried.add(index)
            if index not in owner or place(owner[index], tried):
                owner[index] = stated
                return True
        return False

    return sum(place(stated, set()) for stated in range(len(wanted)))


def _row_matches(stated: dict[str, Any], row: dict[str, Any]) -> bool:
    return set(stated) == set(row) and all(_matches(rule, row[key]) for key, rule in stated.items())


def _matches(rule: object, value: object) -> bool:
    if isinstance(rule, dict) and set(rule) == {"any"}:
        return True
    if isinstance(rule, dict) and set(rule) == {"contains"}:
        return plain(rule["contains"]) in plain(value)
    return plain(rule) == plain(value)
