# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace
from typing import cast

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    FunctionCallResultFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.observers.base_observer import FramePushed

from corral.watchers import AgentGoodbyeWatch


def _returned(tool: str) -> FunctionCallResultFrame:
    return FunctionCallResultFrame(
        function_name=tool, tool_call_id="1", arguments={}, result={"received": True}
    )


async def test_the_call_is_over_once_the_agent_has_said_its_line_after_the_ending_tool() -> None:
    async def over_after(*frames: Frame) -> bool:
        over = asyncio.Event()
        watch = AgentGoodbyeWatch(frozenset({"lookup"}), over)
        for frame in frames:
            pushed = SimpleNamespace(frame=frame, first_push=True)
            await watch.on_push_frame(cast(FramePushed, pushed))
        return over.is_set()

    returned = _returned("lookup")
    answering, answered = LLMFullResponseStartFrame(), LLMFullResponseEndFrame()
    started, stopped = BotStartedSpeakingFrame(), BotStoppedSpeakingFrame()
    assert await over_after(returned, answering, started, answered, stopped)
    assert await over_after(returned, answering, answered, started, stopped)
    assert await over_after(returned, answering, started, stopped, started, answered, stopped)
    assert not await over_after(returned, answering, started, stopped)
    assert not await over_after(returned, answering, started, stopped, started, answered)
    assert not await over_after(returned, answered, started, stopped)
    assert not await over_after(returned, answering, started, answered)
    assert not await over_after(answering, started, returned, answered, stopped)
    assert not await over_after(answering, started, answered, stopped, returned)
    assert not await over_after(_returned("other"), answering, started, answered, stopped)
