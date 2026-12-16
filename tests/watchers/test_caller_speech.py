# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0


from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    InputAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.tests.utils import run_test

from corral.watchers import CallerSpeechTimer
from tests.watchers import Loud


async def test_the_watch_times_the_last_word_upstream_and_passes_the_audio_on() -> None:
    watch = CallerSpeechTimer(Loud(params=VADParams(start_secs=0.05, stop_secs=0.2, min_volume=0)))
    loud = InputAudioRawFrame(audio=b"\x00\x40" * 160, sample_rate=16000, num_channels=1)
    quiet = InputAudioRawFrame(audio=b"\x00\x00" * 160, sample_rate=16000, num_channels=1)
    chunks = [loud] * 20 + [quiet] * 40
    down, up = await run_test(
        watch,
        frames_to_send=chunks,
        expected_down_frames=[InputAudioRawFrame] * len(chunks),
        expected_up_frames=[VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame],
    )
    assert len(down) == len(chunks) and len(up) == 2
    assert isinstance(up[1], VADUserStoppedSpeakingFrame) and up[1].stop_secs == 0.2
