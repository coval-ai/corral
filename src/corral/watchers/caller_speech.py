# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""When the caller starts and stops speaking, on our clock."""

from __future__ import annotations

from pipecat.audio.vad.vad_analyzer import VADAnalyzer
from pipecat.audio.vad.vad_controller import VADController
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessor,
    FrameProcessorSetup,
)


class CallerSpeechTimer(FrameProcessor):
    """Silero on the caller's audio as a stopwatch, not a switch.

    A native model does its own turn-taking, but the observer still wants the
    caller's last word on our clock, the same guess the cascade makes. The VAD
    frames go upstream, where no turn strategy can act on them.
    """

    def __init__(self, analyzer: VADAnalyzer) -> None:
        super().__init__()
        self._analyzer = analyzer
        self._vad = VADController(analyzer, audio_idle_timeout=0)
        self._vad.add_event_handler("on_speech_started", self._started)
        self._vad.add_event_handler("on_speech_stopped", self._stopped)

    async def setup(self, setup: FrameProcessorSetup) -> None:
        await super().setup(setup)
        await self._vad.setup(setup)

    async def cleanup(self) -> None:
        await self._vad.cleanup()
        await super().cleanup()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self._pass_on(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            await self._vad.process_frame(frame)

    async def _pass_on(self, frame: Frame, direction: FrameDirection) -> None:
        await self.push_frame(frame, direction)

    async def _started(self, _controller: VADController) -> None:
        frame = VADUserStartedSpeakingFrame(start_secs=self._analyzer.params.start_secs)
        await self.push_frame(frame, FrameDirection.UPSTREAM)

    async def _stopped(self, _controller: VADController) -> None:
        frame = VADUserStoppedSpeakingFrame(stop_secs=self._analyzer.params.stop_secs)
        await self.push_frame(frame, FrameDirection.UPSTREAM)
