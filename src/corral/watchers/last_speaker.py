# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Who finished speaking last, the caller or the agent."""

from __future__ import annotations

from typing import Literal

from pipecat.frames.frames import BotStoppedSpeakingFrame, VADUserStoppedSpeakingFrame
from pipecat.observers.base_observer import BaseObserver, FramePushed

Speaker = Literal["caller", "agent"]


class LastSpeakerWatch(BaseObserver):
    """Remembers who finished speaking last, so a call that goes silent can say whose turn
    it was: the one who didn't speak last. ``last`` is None until somebody has spoken."""

    def __init__(self) -> None:
        super().__init__()
        self.last: Speaker | None = None

    async def on_push_frame(self, data: FramePushed) -> None:
        if not data.first_push:
            return
        match data.frame:
            case VADUserStoppedSpeakingFrame():
                self.last = "caller"
            case BotStoppedSpeakingFrame():
                self.last = "agent"
