# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""What watches a call as it runs: frame processors in the audio path, observers beside it."""

from corral.watchers.agent_goodbye import AgentGoodbyeWatch
from corral.watchers.caller_audio_gate import CallerAudioGate
from corral.watchers.caller_speech import CallerSpeechTimer
from corral.watchers.cut_in import CUT_IN_SPAN_NAME, CutInWatch
from corral.watchers.last_speaker import LastSpeakerWatch

__all__ = [
    "CUT_IN_SPAN_NAME",
    "AgentGoodbyeWatch",
    "CallerAudioGate",
    "CallerSpeechTimer",
    "CutInWatch",
    "LastSpeakerWatch",
]
