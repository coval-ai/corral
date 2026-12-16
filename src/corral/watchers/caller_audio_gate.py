# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""The caller's audio held back once they have gone quiet."""

from __future__ import annotations

from collections import deque

from pipecat.audio.vad.vad_analyzer import VADAnalyzer
from pipecat.audio.vad.vad_controller import VADController
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
)
from pipecat.processors.frame_processor import (
    FrameDirection,
)

from corral.watchers.caller_speech import CallerSpeechTimer

ONSET_PADDING_SECS = 0.3


class CallerAudioGate(CallerSpeechTimer):
    """A CallerSpeechTimer that stops passing the caller's audio on once they have been quiet for
    ``stop_after_secs``, the way an app that only sends speech does, so the model gets no
    more silence to wait in. Quiet is counted in audio, not on the clock.

    The audio passes again when the caller speaks. Silero takes a moment to hear that, so
    the last stretch held back goes first and the line keeps its first word.
    """

    def __init__(self, analyzer: VADAnalyzer, stop_after_secs: float) -> None:
        super().__init__(analyzer)
        self._stop_after_secs = stop_after_secs
        self._kept_secs = analyzer.params.start_secs + ONSET_PADDING_SECS
        self._quiet_secs: float | None = None
        self._held: deque[InputAudioRawFrame] = deque()
        self._held_secs = 0.0

    async def _pass_on(self, frame: Frame, direction: FrameDirection) -> None:
        if not isinstance(frame, InputAudioRawFrame) or self._quiet_secs is None:
            await self.push_frame(frame, direction)
            return
        if self._quiet_secs < self._stop_after_secs:
            await self.push_frame(frame, direction)
        else:
            self._held.append(frame)
            self._held_secs += _secs(frame)
            while self._held_secs - _secs(self._held[0]) >= self._kept_secs:
                self._held_secs -= _secs(self._held.popleft())
        self._quiet_secs += _secs(frame)

    async def _started(self, _controller: VADController) -> None:
        self._quiet_secs = None
        held, self._held, self._held_secs = self._held, deque(), 0.0
        for frame in held:
            await self.push_frame(frame)
        await super()._started(_controller)

    async def _stopped(self, _controller: VADController) -> None:
        self._quiet_secs = self._analyzer.params.stop_secs
        await super()._stopped(_controller)


def _secs(frame: InputAudioRawFrame) -> float:
    return len(frame.audio) / (2 * frame.num_channels * frame.sample_rate)
