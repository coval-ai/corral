# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Qwen Omni Realtime speaks the OpenAI Realtime protocol as it was in beta: a flat
``session.update``, tools wrapped in a ``function`` object, and the event names OpenAI has
since renamed. Its running transcript of the caller comes as ``text`` plus ``stash`` where
OpenAI sends a ``delta``. It takes caller audio at 16 kHz, has no ``conversation.item.truncate``
and no ``tool_choice``, and refuses to open a call on the session's instructions alone, so the
first ``response.create`` repeats them."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from typing import Any

from pipecat.frames.frames import InputAudioRawFrame
from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pydantic import BaseModel
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.client import connect as websocket_connect

INPUT_SAMPLE_RATE_HZ = 16000

CURRENT_NAMES = {
    "conversation.item.created": "conversation.item.added",
    "response.audio.delta": "response.output_audio.delta",
    "response.audio.done": "response.output_audio.done",
    "response.audio_transcript.delta": "response.output_audio_transcript.delta",
    "response.audio_transcript.done": "response.output_audio_transcript.done",
    "response.text.delta": "response.output_text.delta",
    "response.text.done": "response.output_text.done",
}
CALLER_TRANSCRIPT_SO_FAR = "conversation.item.input_audio_transcription.delta"


class _CurrentNames:
    """Qwen's socket, with each event it sends under the name OpenAI gives it now."""

    def __init__(self, socket: ClientConnection) -> None:
        self._socket = socket

    async def send(self, message: str) -> None:
        await self._socket.send(message)

    async def close(self) -> None:
        await self._socket.close()

    async def __aiter__(self) -> AsyncIterator[str]:
        async for message in self._socket:
            event = json.loads(message)
            kind = event.get("type")
            if kind == CALLER_TRANSCRIPT_SO_FAR:
                event["delta"] = event.get("text", "") + event.get("stash", "")
            elif kind in CURRENT_NAMES:
                event["type"] = CURRENT_NAMES[kind]
            else:
                yield str(message)
                continue
            yield json.dumps(event)


def beta_session(session: events.SessionProperties) -> dict[str, Any]:
    """The session the way Qwen reads it."""
    update: dict[str, Any] = {
        "modalities": ["text", "audio"],
        "input_audio_format": "pcm16",
        "output_audio_format": "pcm24",
    }
    if session.instructions is not None:
        update["instructions"] = session.instructions
    audio = session.audio
    if audio and audio.output and audio.output.voice:
        update["voice"] = audio.output.voice
    turn_detection = audio.input.turn_detection if audio and audio.input else None
    if isinstance(turn_detection, BaseModel):
        update["turn_detection"] = turn_detection.model_dump(exclude_none=True)
    if isinstance(session.tools, list):
        update["tools"] = [_wrapped(tool) for tool in session.tools]
    return update


def _wrapped(tool: object) -> dict[str, Any]:
    if not isinstance(tool, dict) or tool.get("type") != "function" or "function" in tool:
        raise TypeError("Qwen takes function tools only")
    return {"type": "function", "function": {k: v for k, v in tool.items() if k != "type"}}


class QwenRealtimeLLMService(OpenAIRealtimeLLMService):
    _opened = False

    async def _connect(self) -> None:
        service: Any = self
        if service._websocket:
            return
        self._opened = False
        try:
            socket = await websocket_connect(
                uri=self.base_url, additional_headers={"Authorization": f"Bearer {self.api_key}"}
            )
            service._websocket = _CurrentNames(socket)
            service._receive_task = service.create_task(service._receive_task_handler())
        except Exception as error:  # noqa: BLE001
            await self.push_error(error_msg=f"Error connecting: {error}", exception=error)
            service._websocket = None

    async def send_client_event(self, event: events.ClientEvent) -> None:
        if isinstance(event, events.ConversationItemTruncateEvent):
            return
        service: Any = self
        if isinstance(event, events.SessionUpdateEvent):
            await service._ws_send(
                {"type": "session.update", "session": beta_session(event.session)}
            )
            return
        if isinstance(event, events.ResponseCreateEvent):
            create: dict[str, Any] = {"type": "response.create"}
            if not self._opened:
                create["response"] = {"instructions": service._settings.system_instruction}
            self._opened = True
            await service._ws_send(create)
            return
        await super().send_client_event(event)

    async def _send_user_audio(self, frame: InputAudioRawFrame) -> None:
        service: Any = self
        audio = frame.audio
        if frame.sample_rate != INPUT_SAMPLE_RATE_HZ:
            audio = await service._resampler.resample(
                audio, frame.sample_rate, INPUT_SAMPLE_RATE_HZ
            )
        if not audio:
            return
        payload = base64.b64encode(audio).decode("utf-8")
        await self.send_client_event(events.InputAudioBufferAppendEvent(audio=payload))
