# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Rime Prism runs through Rime's own client, which Pipecat's service takes in place of a
key. This builds that client from the key Corral resolved and closes it with the call."""

from __future__ import annotations

from typing import Any

from pipecat.services.rime.realtime.llm import RimeRealtimeLLMService, RimeRealtimeSettings
from rimelabs_sdk import Rime


class RimePrismLLMService(RimeRealtimeLLMService):
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
        settings: RimeRealtimeSettings | None = None,
    ) -> None:
        self._corral_client = Rime(api_key=api_key)
        super().__init__(client=self._corral_client, endpoint=base_url, settings=settings)

    async def cleanup(self) -> None:
        parent: Any = super()
        try:
            await parent.cleanup()
        finally:
            await self._corral_client.close()
