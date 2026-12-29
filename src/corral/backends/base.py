# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""What every backend gives Corral: its tools, and the rows its tables hold now."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from corral.end_state import Tables


@dataclass(frozen=True)
class BackendTool:
    """One tool. ``parameters`` maps each argument to its JSON schema; all are required."""

    name: str
    description: str
    parameters: dict[str, dict[str, Any]]
    handler: Callable[[dict[str, Any]], Any]


class Backend(Protocol):
    def tools(self) -> list[BackendTool]: ...

    def tables(self) -> Tables: ...
