# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0


from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    InputAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.tests.utils import run_test

from corral.watchers import CallerAudioGate
from tests.watchers import Loud


async def test_the_gate_stops_the_callers_audio_after_their_line_and_keeps_their_next_word() -> (
    None
):
    params = VADParams(start_secs=0.05, stop_secs=0.2, min_volume=0)
    gate = CallerAudioGate(Loud(params=params), stop_after_secs=0.3)
    loud = InputAudioRawFrame(audio=b"\x00\x40" * 160, sample_rate=16000, num_channels=1)
    quiet = InputAudioRawFrame(audio=b"\x00\x00" * 160, sample_rate=16000, num_channels=1)
    down, up = await run_test(gate, frames_to_send=[loud] * 20 + [quiet] * 200 + [loud] * 20)
    passed = [frame for frame in down if isinstance(frame, InputAudioRawFrame)]
    silence = [frame for frame in passed if not any(frame.audio)]
    assert len(passed) - len(silence) == 40
    assert 20 <= len(silence) <= 70
    assert all(any(frame.audio) for frame in passed[-20:])
    assert [type(frame) for frame in up] == [
        VADUserStartedSpeakingFrame,
        VADUserStoppedSpeakingFrame,
        VADUserStartedSpeakingFrame,
    ]


async def test_a_gate_passes_everything_until_the_caller_has_said_a_line() -> None:
    gate = CallerAudioGate(Loud(params=VADParams(min_volume=0)), stop_after_secs=0.3)
    quiet = InputAudioRawFrame(audio=b"\x00\x00" * 160, sample_rate=16000, num_channels=1)
    down, _ = await run_test(gate, frames_to_send=[quiet] * 100)
    assert len(down) == 100
