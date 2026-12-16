# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""The agent's goodbye after a tool that ends the call."""

from __future__ import annotations

import asyncio

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    FunctionCallResultFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed


class AgentGoodbyeWatch(BaseObserver):
    """Sets ``over`` once a tool that ends the call has returned and the agent has said
    its next line, start to finish: the model has finished the answer it began after the
    tool returned, and that answer has stopped playing. A pause in the audio isn't the end
    of the line while the model is still answering."""

    def __init__(self, ending_tools: frozenset[str], over: asyncio.Event) -> None:
        super().__init__()
        self._ending_tools = ending_tools
        self._over = over
        self._returned = False
        self._answering = False
        self._answered = False
        self._spoke = False
        self._speaking = False

    async def on_push_frame(self, data: FramePushed) -> None:
        if not data.first_push:
            return
        match data.frame:
            case FunctionCallResultFrame(function_name=name) if name in self._ending_tools:
                self._returned = True
            case LLMFullResponseStartFrame() if self._returned:
                self._answering = True
            case LLMFullResponseEndFrame() if self._answering:
                self._answered = True
            case BotStartedSpeakingFrame() if self._returned:
                self._spoke = self._speaking = True
            case BotStoppedSpeakingFrame():
                self._speaking = False
        if self._answered and self._spoke and not self._speaking:
            self._over.set()
