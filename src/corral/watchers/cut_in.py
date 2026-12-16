# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""A caller's line that cuts into the agent's answer, and what the agent does next."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed

CUT_IN_SPAN_NAME = "cut_in"


class CutInWatch(BaseObserver):
    """Times a caller's line that cuts into the agent's first answer, and what the agent
    does next. It only watches: nothing here stops the agent or asks it to answer.

    The first answer is the agent's first audio after the caller has said a line, so the
    greeting doesn't count. ``answering`` is set when it starts. The cut-in is the caller's
    next line after ``arm``, or, when nobody arms it, their first line that starts while
    the agent is speaking. A reply is the agent's audio after it has stopped for the cut-in,
    once the model has started a new response: the old answer picking up after a pause isn't
    one.

    With ``no_reply_after_secs``, ``over`` is set once the reply has finished, or that long
    after the caller's line when no reply has started, or that long after ``arm`` when the
    caller never cut in.
    """

    def __init__(
        self,
        over: asyncio.Event,
        *,
        triggered: bool = False,
        no_reply_after_secs: float | None = None,
        clock: Callable[[], int] = time.time_ns,
    ) -> None:
        super().__init__()
        self.answering = asyncio.Event()
        self._over = over
        self._armed = not triggered
        self._needs_overlap = not triggered
        self._no_reply_after_secs = no_reply_after_secs
        self._clock = clock
        self._caller_lines = 0
        self._speaking = False
        self._last_stop: int | None = None
        self._answer_start: int | None = None
        self._cut_in_start: int | None = None
        self._cut_in_end: int | None = None
        self._agent_stopped: int | None = None
        self._resumed: int | None = None
        self._reply_start: int | None = None
        self._generating = False
        self._answered = False
        self._deadline: asyncio.TimerHandle | None = None

    def arm(self) -> None:
        self._armed = True
        self._wait_for_reply(self._no_reply_after_secs)

    def disarm(self) -> None:
        """The caller wasn't asked to cut in after all, so no later line is one."""
        self._armed = False
        self.close()

    def _wait_for_reply(self, secs: float | None) -> None:
        self.close()
        if secs is not None:
            self._deadline = asyncio.get_running_loop().call_later(max(0.0, secs), self._no_reply)

    def close(self) -> None:
        if self._deadline is not None:
            self._deadline.cancel()
            self._deadline = None

    async def on_push_frame(self, data: FramePushed) -> None:
        if not data.first_push:
            return
        now = self._clock()
        match data.frame:
            case VADUserStartedSpeakingFrame(start_secs=secs):
                self._caller_started(now - int(secs * 1e9))
            case VADUserStoppedSpeakingFrame(stop_secs=secs):
                self._caller_stopped(now - int(secs * 1e9), secs)
            case BotStartedSpeakingFrame():
                self._speaking = True
                if self._answer_start is None and self._caller_lines:
                    self._answer_start = now
                    self.answering.set()
                elif self._agent_stopped is not None and self._reply_start is None:
                    self._resumed = now
                    self._confirm_reply()
            case BotStoppedSpeakingFrame():
                self._speaking = False
                self._last_stop = now
                if self._reply_start is None:
                    self._resumed = None
                if self._cut_in_start is not None and self._agent_stopped is None:
                    self._agent_stopped = now
            case LLMFullResponseStartFrame() if self._cut_in_start is not None:
                self._generating = True
                self._confirm_reply()
            case LLMFullResponseEndFrame() if self._generating:
                self._answered = True
        replied = self._reply_start is not None and self._answered and not self._speaking
        if replied and self._no_reply_after_secs is not None:
            self._over.set()

    def _confirm_reply(self) -> None:
        if self._reply_start is None and self._generating and self._resumed is not None:
            self._reply_start = self._resumed
            self.close()
            logger.info("The agent answered again after the cut-in")

    def _caller_started(self, at: int) -> None:
        if self._cut_in_start is not None:
            if self._reply_start is None:
                self._cut_in_end = None
                self.close()
            return
        over_the_agent = self._speaking or (self._last_stop is not None and self._last_stop >= at)
        if self._answer_start is None or not self._armed:
            return
        if over_the_agent or not self._needs_overlap:
            self._cut_in_start = at
            self.close()
            if not self._speaking:
                self._agent_stopped = self._last_stop
            into = (at - self._answer_start) / 1e9
            logger.info(f"The caller cut in {into:.1f} s into the agent's answer")

    def _caller_stopped(self, at: int, heard_after_secs: float) -> None:
        if self._cut_in_start is None:
            self._caller_lines += 1
            return
        if self._cut_in_end is not None:
            return
        self._cut_in_end = at
        if self._reply_start is None and self._no_reply_after_secs is not None:
            self._wait_for_reply(self._no_reply_after_secs - heard_after_secs)

    def _no_reply(self) -> None:
        self._deadline = None
        if self._reply_start is None:
            what = "no answer after the cut-in" if self._cut_in_start else "the caller never cut in"
            logger.info(f"Ending the call: {what}")
            self._over.set()

    def values(self) -> dict[str, float | bool]:
        """What happened, for the ``cut_in`` span: whether the caller cut in and how far into
        the answer, how long the agent took to stop, and whether and when it answered again,
        counted from the end of the caller's line."""
        if self._cut_in_start is None or self._answer_start is None:
            return {"cut_in.happened": False}
        values: dict[str, float | bool] = {
            "cut_in.happened": True,
            "cut_in.after_agent_audio_secs": (self._cut_in_start - self._answer_start) / 1e9,
            "cut_in.replied": self._reply_start is not None,
        }
        if self._agent_stopped is not None and self._agent_stopped >= self._cut_in_start:
            values["cut_in.agent_stopped_secs"] = (self._agent_stopped - self._cut_in_start) / 1e9
        if self._reply_start is not None and self._cut_in_end is not None:
            values["cut_in.reply_secs"] = (self._reply_start - self._cut_in_end) / 1e9
        return values
