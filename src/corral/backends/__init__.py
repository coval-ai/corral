# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Backends a scenario can name in its ``tools.json``, each a small working system.

A backend is the rules of one kind of system and nothing else. It starts with only the rows
its scenario gives it, so what a scenario holds and what counts as right stay with the
scenario.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from corral.backends.base import Backend, BackendTool
from corral.backends.callbacks import Callbacks

BACKENDS: dict[str, Callable[[dict[str, Any]], Backend]] = {"callbacks": Callbacks}

__all__ = ["BACKENDS", "Backend", "BackendTool"]
