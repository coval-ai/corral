# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace
from typing import cast

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed

from corral.watchers import CutInWatch


class _Clock:
    def __init__(self) -> None:
        self.secs = 0.0

    def __call__(self) -> int:
        return int(self.secs * 1e9)


async def _watched(
    watch: CutInWatch, clock: _Clock, *steps: tuple[float, Frame]
) -> dict[str, float | bool]:
    for at, frame in steps:
        clock.secs = at
        await watch.on_push_frame(cast(FramePushed, SimpleNamespace(frame=frame, first_push=True)))
    return watch.values()


def _line(start: float, end: float) -> tuple[tuple[float, Frame], tuple[float, Frame]]:
    return (start, VADUserStartedSpeakingFrame(start_secs=0)), (
        end,
        VADUserStoppedSpeakingFrame(stop_secs=0),
    )


async def test_the_watch_times_a_cut_in_and_the_agents_next_answer() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, no_reply_after_secs=30, clock=clock)
    values = await _watched(
        watch,
        clock,
        (0, BotStartedSpeakingFrame()),
        (2, BotStoppedSpeakingFrame()),
        *_line(3, 6),
        (6.6, BotStartedSpeakingFrame()),
        (7.4, VADUserStartedSpeakingFrame(start_secs=0)),
        (7.9, BotStoppedSpeakingFrame()),
        (9.9, VADUserStoppedSpeakingFrame(stop_secs=0)),
        (10.5, LLMFullResponseStartFrame()),
        (11.1, BotStartedSpeakingFrame()),
    )
    assert watch.answering.is_set() and not over.is_set()
    assert values == {
        "cut_in.happened": True,
        "cut_in.after_agent_audio_secs": pytest.approx(0.8),
        "cut_in.agent_stopped_secs": pytest.approx(0.5),
        "cut_in.replied": True,
        "cut_in.reply_secs": pytest.approx(1.2),
    }
    await _watched(watch, clock, (13, LLMFullResponseEndFrame()), (14, BotStoppedSpeakingFrame()))
    assert over.is_set()
    watch.close()


async def test_the_greeting_and_a_line_the_agent_waited_for_are_not_a_cut_in() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, no_reply_after_secs=30, clock=clock)
    values = await _watched(
        watch,
        clock,
        (0, BotStartedSpeakingFrame()),
        (1, VADUserStartedSpeakingFrame(start_secs=0)),
        (2, BotStoppedSpeakingFrame()),
        (3, VADUserStoppedSpeakingFrame(stop_secs=0)),
        (4, BotStartedSpeakingFrame()),
        (6, BotStoppedSpeakingFrame()),
        *_line(8, 9),
        (10, BotStartedSpeakingFrame()),
    )
    assert values == {"cut_in.happened": False}
    assert not over.is_set()


async def test_an_agent_that_never_answers_again_ends_the_call_at_the_deadline() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, no_reply_after_secs=0.05, clock=clock)
    values = await _watched(
        watch,
        clock,
        *_line(0, 1),
        (2, BotStartedSpeakingFrame()),
        (2.4, VADUserStartedSpeakingFrame(start_secs=0)),
        (2.6, BotStoppedSpeakingFrame()),
        (4, VADUserStoppedSpeakingFrame(stop_secs=0)),
    )
    assert values["cut_in.replied"] is False and "cut_in.reply_secs" not in values
    assert not over.is_set()
    await asyncio.wait_for(over.wait(), 1)


async def test_an_agent_that_talks_through_the_cut_in_is_told_apart() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, clock=clock)
    values = await _watched(
        watch, clock, *_line(0, 1), (2, BotStartedSpeakingFrame()), *_line(2.4, 4)
    )
    assert values["cut_in.happened"] is True
    assert "cut_in.agent_stopped_secs" not in values and values["cut_in.replied"] is False
    await asyncio.sleep(0)
    assert not over.is_set()


async def test_a_triggered_cut_in_is_the_callers_first_line_after_it_is_armed() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, triggered=True, clock=clock)
    start = (*_line(0, 1), (2, BotStartedSpeakingFrame()))
    assert await _watched(watch, clock, *start, *_line(2.2, 3)) == {"cut_in.happened": False}
    watch.arm()
    values = await _watched(watch, clock, (3.5, VADUserStartedSpeakingFrame(start_secs=0)))
    assert values["cut_in.after_agent_audio_secs"] == pytest.approx(1.5)


async def test_a_caller_who_never_cuts_in_ends_the_call_at_the_deadline() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, triggered=True, no_reply_after_secs=0.05, clock=clock)
    await _watched(watch, clock, *_line(0, 1), (2, BotStartedSpeakingFrame()))
    watch.arm()
    await asyncio.wait_for(over.wait(), 1)
    assert watch.values() == {"cut_in.happened": False}


def _cut_into() -> tuple[tuple[float, Frame], ...]:
    return (
        (0, BotStartedSpeakingFrame()),
        (2, BotStoppedSpeakingFrame()),
        *_line(3, 6),
        (6.6, BotStartedSpeakingFrame()),
        (7.4, VADUserStartedSpeakingFrame(start_secs=0)),
        (7.9, BotStoppedSpeakingFrame()),
    )


async def test_the_old_answer_picking_up_after_a_pause_is_not_a_reply() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, no_reply_after_secs=0.01, clock=clock)
    values = await _watched(
        watch,
        clock,
        *_cut_into(),
        (8.3, BotStartedSpeakingFrame()),
        (9.9, VADUserStoppedSpeakingFrame(stop_secs=0)),
    )
    assert values["cut_in.replied"] is False
    await asyncio.wait_for(over.wait(), timeout=1)
    watch.close()


async def test_a_reply_counts_when_the_new_response_is_reported_after_its_audio() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, no_reply_after_secs=30, clock=clock)
    values = await _watched(
        watch,
        clock,
        *_cut_into(),
        (9.9, VADUserStoppedSpeakingFrame(stop_secs=0)),
        (11.1, BotStartedSpeakingFrame()),
        (11.3, LLMFullResponseStartFrame()),
    )
    assert values["cut_in.reply_secs"] == pytest.approx(1.2)
    watch.close()


async def test_a_reply_that_starts_before_the_caller_is_heard_to_stop_is_still_timed() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, no_reply_after_secs=30, clock=clock)
    values = await _watched(
        watch,
        clock,
        *_cut_into(),
        (10.0, LLMFullResponseStartFrame()),
        (10.1, BotStartedSpeakingFrame()),
        (10.2, VADUserStoppedSpeakingFrame(stop_secs=0.3)),
    )
    assert values["cut_in.replied"] is True
    assert values["cut_in.reply_secs"] == pytest.approx(0.2)
    watch.close()


async def test_a_new_response_after_the_old_answer_paused_waits_for_its_own_audio() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, no_reply_after_secs=30, clock=clock)
    steps = (
        *_cut_into(),
        (8.3, BotStartedSpeakingFrame()),
        (8.9, BotStoppedSpeakingFrame()),
        (9.9, VADUserStoppedSpeakingFrame(stop_secs=0)),
        (10.5, LLMFullResponseStartFrame()),
    )
    assert (await _watched(watch, clock, *steps))["cut_in.replied"] is False
    values = await _watched(watch, clock, (11.1, BotStartedSpeakingFrame()))
    assert values["cut_in.reply_secs"] == pytest.approx(1.2)
    watch.close()


async def test_a_disarmed_watch_takes_no_later_line_for_a_cut_in() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, triggered=True, no_reply_after_secs=30, clock=clock)
    await _watched(
        watch, clock, (0, BotStartedSpeakingFrame()), (2, BotStoppedSpeakingFrame()), *_line(3, 6)
    )
    await _watched(watch, clock, (6.6, BotStartedSpeakingFrame()))
    watch.arm()
    watch.disarm()
    values = await _watched(watch, clock, (9, BotStoppedSpeakingFrame()), *_line(10, 12))
    assert values == {"cut_in.happened": False}


async def test_a_line_after_the_agent_finished_reports_no_time_to_stop() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, triggered=True, no_reply_after_secs=30, clock=clock)
    await _watched(
        watch, clock, (0, BotStartedSpeakingFrame()), (2, BotStoppedSpeakingFrame()), *_line(3, 6)
    )
    await _watched(watch, clock, (6.6, BotStartedSpeakingFrame()), (7, BotStoppedSpeakingFrame()))
    watch.arm()
    values = await _watched(watch, clock, (9, VADUserStartedSpeakingFrame(start_secs=0)))
    assert values["cut_in.happened"] is True and "cut_in.agent_stopped_secs" not in values
    watch.close()
