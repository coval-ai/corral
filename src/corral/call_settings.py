# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""A scenario's ``call.json``: the conditions a call runs under, apart from the agent itself.

Each block is optional and sets up one thing around the agent; none of them tells the agent
what to do.

- ``caller_audio.stop_after_caller_secs``: stop passing the caller's audio to a native model
  once the caller has been quiet this long, the way an app that only sends speech does.
- ``cut_in``: once the agent has started its first answer, ask Coval's caller to say ``line``
  after ``after_agent_audio_secs`` of it.
- ``end_call.no_reply_after_secs``: after a cut-in, hang up once the agent's next answer has
  finished, or this long after the caller's line when no answer came.
"""

from __future__ import annotations

from pydantic import Field

from corral.config import VAD_STOP_SECS
from corral.models import JsonModel

CALL_FILE = "call.json"


class CallerAudio(JsonModel):
    stop_after_caller_secs: float = Field(ge=VAD_STOP_SECS)


class CutIn(JsonModel):
    after_agent_audio_secs: float = Field(ge=0)
    line: str = Field(min_length=1)


class EndCall(JsonModel):
    no_reply_after_secs: float = Field(gt=0)


class CallSettings(JsonModel):
    caller_audio: CallerAudio | None = None
    cut_in: CutIn | None = None
    end_call: EndCall | None = None
