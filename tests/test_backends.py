# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import pytest

from corral.backends import BACKENDS
from corral.backends.callbacks import Callbacks

ANA = {"name": "Ana Ruiz", "reason": "a late parcel", "time_window": "evening"}


def _call(desk: Callbacks, name: str, arguments: dict[str, Any]) -> Any:
    return next(tool.handler for tool in desk.tools() if tool.name == name)(arguments)


@pytest.mark.parametrize("name", sorted(BACKENDS))
def test_a_backend_holds_only_the_rows_it_is_given(name: str) -> None:
    assert all(rows == [] for rows in BACKENDS[name]({}).tables().values())


def test_a_callback_is_saved_under_the_next_reference() -> None:
    desk = Callbacks({"references": ["R-7"]})
    assert _call(desk, "request_callback", ANA) == {"saved": True, "reference": "R-7"}
    assert desk.tables() == {"callbacks": [{"reference": "R-7", **ANA}]}
    assert _call(desk, "find_callbacks", {"name": "ruiz"}) == {
        "callbacks": [{"reference": "R-7", **ANA}]
    }


def test_a_caller_has_one_callback_at_a_time() -> None:
    desk = Callbacks({"references": ["R-7", "R-8"]})
    _call(desk, "request_callback", ANA)
    again = _call(desk, "request_callback", {**ANA, "name": " ana  RUIZ"})
    assert again["saved"] is False
    assert again["reference"] == "R-7"
    assert len(desk.tables()["callbacks"]) == 1


@pytest.mark.parametrize(
    "arguments",
    [{**ANA, "time_window": "any afternoon this week"}, {**ANA, "name": " "}],
)
def test_a_request_the_desk_cannot_take_changes_nothing(arguments: dict[str, Any]) -> None:
    desk = Callbacks({})
    assert _call(desk, "request_callback", arguments)["saved"] is False
    assert desk.tables() == {"callbacks": []}


def test_a_callback_is_cancelled_by_its_reference() -> None:
    desk = Callbacks({"references": ["R-7"]})
    _call(desk, "request_callback", ANA)
    assert _call(desk, "cancel_callback", {"reference": "R-0"})["cancelled"] is False
    assert _call(desk, "cancel_callback", {"reference": "r-7"}) == {"cancelled": True}
    assert desk.tables() == {"callbacks": []}


def test_a_backend_does_not_change_the_rows_it_was_given() -> None:
    given: dict[str, Any] = {"callbacks": [{"reference": "R-1", **ANA}]}
    desk = Callbacks(given)
    _call(desk, "cancel_callback", {"reference": "R-1"})
    assert len(given["callbacks"]) == 1


def test_a_reference_is_never_handed_out_twice() -> None:
    desk = Callbacks({})
    first = _call(desk, "request_callback", ANA)["reference"]
    second = _call(desk, "request_callback", {**ANA, "name": "Bo Lind"})["reference"]
    _call(desk, "cancel_callback", {"reference": first})
    third = _call(desk, "request_callback", {**ANA, "name": "Cy Wren"})["reference"]
    assert len({first, second, third}) == 3
