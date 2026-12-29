# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import pytest

from corral.end_state import EndState, compare

LOANS: dict[str, Any] = {
    "loans": [{"title": "Dune", "member": "Ana"}],
    "members": [{"member": "Ana"}, {"member": "Bo"}],
}


def test_stated_rows_and_untouched_tables_match() -> None:
    final = {**LOANS, "loans": [{"title": " DUNE ", "member": "ana"}]}
    assert compare({"loans": LOANS["loans"]}, LOANS, final) == EndState(0, 0)


@pytest.mark.parametrize(
    ("final", "found"),
    [
        ({"loans": [], "members": LOANS["members"]}, EndState(1, 0)),
        ({"loans": LOANS["loans"] * 2, "members": LOANS["members"]}, EndState(0, 1)),
        ({"loans": [{"title": "Emma", "member": "Ana"}], **LOANS | {"loans": []}}, EndState(1, 0)),
        ({"loans": LOANS["loans"], "members": [{"member": "Ana"}]}, EndState(1, 0)),
        ({"loans": [{"title": "Dune"}], "members": LOANS["members"]}, EndState(1, 1)),
        ({**LOANS, "fines": [{"member": "Bo"}]}, EndState(0, 1)),
    ],
)
def test_a_row_that_is_missing_extra_or_changed_is_counted(
    final: dict[str, Any], found: EndState
) -> None:
    assert compare({"loans": LOANS["loans"]}, LOANS, final) == found


def test_a_changed_row_is_one_missing_and_one_unexpected() -> None:
    final = {**LOANS, "loans": [{"title": "Emma", "member": "Ana"}]}
    assert compare({"loans": LOANS["loans"]}, LOANS, final) == EndState(1, 1)


def test_a_field_can_be_held_or_left_open() -> None:
    stated = {"loans": [{"title": {"contains": "dune"}, "member": {"any": True}}]}
    final = {**LOANS, "loans": [{"title": "Dune (1965)", "member": "Bo"}]}
    assert compare(stated, LOANS, final) == EndState(0, 0)
    assert compare(stated, LOANS, {**LOANS, "loans": [{"title": "Emma", "member": "Bo"}]}) == (
        EndState(1, 1)
    )


def test_each_stated_row_needs_a_row_of_its_own() -> None:
    stated = {
        "loans": [{"title": {"any": True}, "member": "Ana"}, {"title": "Dune", "member": "Ana"}]
    }
    final = {
        **LOANS,
        "loans": [{"title": "Dune", "member": "Ana"}, {"title": "Emma", "member": "Ana"}],
    }
    assert compare(stated, LOANS, final) == EndState(0, 0)
    assert compare(stated, LOANS, {**LOANS, "loans": [{"title": "Dune", "member": "Ana"}]}) == (
        EndState(1, 0)
    )


def test_the_values_sent_say_whether_it_matched_and_by_how_much() -> None:
    assert EndState(2, 1).values() == {
        "end_state.matches": 0.0,
        "end_state.rows_missing": 2.0,
        "end_state.rows_unexpected": 1.0,
    }
