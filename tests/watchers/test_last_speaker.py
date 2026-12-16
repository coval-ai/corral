# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from typing import cast

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed

from corral.watchers import LastSpeakerWatch


async def test_the_last_speaker_is_whoever_finished_speaking_last() -> None:
    async def last_after(*frames: Frame) -> str | None:
        watch = LastSpeakerWatch()
        for frame in frames:
            pushed = SimpleNamespace(frame=frame, first_push=True)
            await watch.on_push_frame(cast(FramePushed, pushed))
        return watch.last

    agent_on, agent_off = BotStartedSpeakingFrame(), BotStoppedSpeakingFrame()
    caller_on, caller_off = VADUserStartedSpeakingFrame(), VADUserStoppedSpeakingFrame()
    assert await last_after() is None
    assert await last_after(agent_on, caller_on) is None
    assert await last_after(agent_on, agent_off, caller_on, caller_off) == "caller"
    assert await last_after(caller_on, caller_off, agent_on, agent_off) == "agent"
    assert await last_after(agent_on, caller_on, caller_off, agent_off) == "agent"
    assert await last_after(agent_on, caller_on, agent_off, caller_off) == "caller"


async def test_a_frame_seen_again_further_down_the_pipeline_is_not_counted_twice() -> None:
    watch = LastSpeakerWatch()
    pushed = SimpleNamespace(frame=BotStoppedSpeakingFrame(), first_push=False)
    await watch.on_push_frame(cast(FramePushed, pushed))
    assert watch.last is None
