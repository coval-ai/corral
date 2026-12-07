# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""Phonic speaks its own protocol on one socket: a ``config`` message first, then audio both
ways as base64 PCM. It opens the call itself when asked for a welcome message, keeps the
conversation on its side, and says when the caller and the agent start and stop speaking.
It sends audio the whole time, silence included, so only what falls inside an agent's turn
is played. A model's options go into ``config`` as they are."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallFromLLM,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMServiceMetadataFrame,
    LLMTextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.utils.time import time_now_iso8601
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.client import connect as websocket_connect

from corral.config import IN_SAMPLE_RATE_HZ, OUT_SAMPLE_RATE_HZ

MAX_CHUNK_BYTES = IN_SAMPLE_RATE_HZ * 2 * 40 // 1000


def websocket_tool(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """A tool Phonic asks us to run over the socket, without speaking first."""
    return {
        "type": "custom_websocket",
        "tool_schema": {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {**parameters, "additionalProperties": False},
                "strict": True,
            },
        },
        "execution_mode": "sync",
        "require_speech_before_tool_call": False,
    }


class PhonicLLMService(LLMService):
    Settings = LLMSettings

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "wss://api.phonic.ai/v1/sts/ws",
        settings: LLMSettings | None = None,
    ) -> None:
        defaults = LLMSettings(
            model=None,
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
        )
        if settings is not None:
            defaults.apply_update(settings)
            defaults.extra = dict(settings.extra)
        super().__init__(settings=defaults)
        self._api_key = api_key
        self._base_url = base_url
        self._socket: ClientConnection | None = None
        self._receive_task: asyncio.Task[None] | None = None
        self._context: LLMContext | None = None
        self._ready = False
        self._speaking = False
        self._closing = False

    def can_generate_metrics(self) -> bool:
        return True

    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        return LLMServiceMetadataFrame(
            service_name=self.name,
            is_realtime_service=True,
            user_turn_strategies=ExternalUserTurnStrategies(),
        )

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        try:
            self._socket = await websocket_connect(
                self._base_url, additional_headers={"Authorization": f"Bearer {self._api_key}"}
            )
            self._receive_task = self.create_task(self._receive())
        except Exception as error:  # noqa: BLE001
            await self.push_error(
                error_msg=f"Error connecting: {error}",
                exception=error,
                force_treat_as_permanent=True,
            )

    async def stop(self, frame: EndFrame) -> None:
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame) -> None:
        await super().cancel(frame)
        await self._disconnect()

    async def _disconnect(self) -> None:
        self._closing = True
        self._ready = False
        if self._socket:
            await self._socket.close()
            self._socket = None
        if self._receive_task:
            await self.cancel_task(self._receive_task, timeout=1.0)
            self._receive_task = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            await self._configure(frame.context)
        elif isinstance(frame, InputAudioRawFrame):
            await self._send_audio(frame)
        elif isinstance(frame, InterruptionFrame):
            metrics: Any = self
            await metrics.stop_all_metrics()
        await self.push_frame(frame, direction)

    async def push_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, FunctionCallResultFrame):
            await self._send(
                {
                    "type": "tool_call_output",
                    "tool_call_id": frame.tool_call_id,
                    "output": frame.result,
                }
            )
        await super().push_frame(frame, direction)

    async def _configure(self, context: LLMContext) -> None:
        """The first context opens the conversation. Phonic keeps it from there."""
        if self._context is not None:
            return
        self._context = context
        config: dict[str, Any] = {
            "type": "config",
            "model": self._settings.model,
            "system_prompt": self._settings.system_instruction,
            "input_format": f"pcm_{IN_SAMPLE_RATE_HZ}",
            "output_format": f"pcm_{OUT_SAMPLE_RATE_HZ}",
            "generate_welcome_message": True,
            **self._settings.extra,
        }
        if isinstance(context.tools, ToolsSchema):
            config["tools"] = [
                websocket_tool(
                    tool.name,
                    tool.description,
                    {"type": "object", "properties": tool.properties, "required": tool.required},
                )
                for tool in context.tools.standard_tools
            ]
        await self._send(config)

    async def _send_audio(self, frame: InputAudioRawFrame) -> None:
        if not self._ready:
            return
        for start in range(0, len(frame.audio), MAX_CHUNK_BYTES):
            chunk = frame.audio[start : start + MAX_CHUNK_BYTES]
            await self._send(
                {"type": "audio_chunk", "audio": base64.b64encode(chunk).decode("utf-8")}
            )

    async def _send(self, message: dict[str, Any]) -> None:
        if self._socket is None or self._closing:
            return
        try:
            await self._socket.send(json.dumps(message))
        except Exception as error:  # noqa: BLE001
            if not self._closing:
                await self.push_error(error_msg=f"Error sending: {error}", exception=error)

    async def _receive(self) -> None:
        if self._socket is None:
            return
        try:
            async for message in self._socket:
                await self._handle(json.loads(message))
        except Exception as error:  # noqa: BLE001
            if not self._closing:
                await self.push_error(
                    error_msg=f"Phonic connection failed: {error}",
                    exception=error,
                    force_treat_as_permanent=True,
                )
            return
        if not self._closing:
            await self.push_error(
                error_msg="Phonic closed the connection", force_treat_as_permanent=True
            )

    async def _handle(self, event: dict[str, Any]) -> None:
        match event.get("type"):
            case "ready_to_start_conversation":
                self._ready = True
            case "user_started_speaking":
                await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
            case "user_finished_speaking":
                await self.start_ttfb_metrics()
                await self.start_processing_metrics()
                await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)
            case "input_text":
                await self.push_frame(
                    TranscriptionFrame(event["text"], "", time_now_iso8601(), result=event),
                    FrameDirection.UPSTREAM,
                )
            case "assistant_started_speaking":
                self._speaking = True
                await self.stop_ttfb_metrics()
                await self.push_frame(LLMFullResponseStartFrame())
                await self.push_frame(TTSStartedFrame())
            case "audio_chunk" if self._speaking:
                await self._speak(event)
            case "assistant_finished_speaking" | "interrupted_response" if self._speaking:
                self._speaking = False
                await self.stop_processing_metrics()
                await self.push_frame(TTSStoppedFrame())
                await self.push_frame(LLMFullResponseEndFrame())
            case "tool_call":
                call = FunctionCallFromLLM(
                    function_name=event["tool_name"],
                    tool_call_id=event["tool_call_id"],
                    arguments=event["parameters"],
                    context=self._context,
                )
                await self.run_function_calls([call])
            case "error":
                await self.push_error(error_msg=f"Phonic error: {event.get('error')}")

    async def _speak(self, event: dict[str, Any]) -> None:
        if event.get("text"):
            said = LLMTextFrame(event["text"])
            said.append_to_context = False
            await self.push_frame(said)
            words = TTSTextFrame(event["text"], text_type=TextType.SENTENCE)
            words.includes_inter_frame_spaces = True
            await self.push_frame(words)
        audio = base64.b64decode(event["audio"])
        if audio:
            await self.push_frame(TTSAudioRawFrame(audio, OUT_SAMPLE_RATE_HZ, 1))
