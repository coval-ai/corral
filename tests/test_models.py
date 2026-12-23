# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from google.genai.types import ThinkingLevel
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import InputAudioRawFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.openai.live.llm import OpenAILiveLLMService, ResponsesDelegation
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.services.openai.responses.llm import OpenAIResponsesReasoningConfig
from pipecat.services.soniox.stt import SonioxSTTService
from pipecat.services.soniox.tts import SonioxTTSService
from pipecat.services.xai.llm import GrokLLMService
from pipecat.services.xai.realtime.llm import GrokRealtimeLLMService
from pipecat.services.xai.stt import XAISTTService
from pipecat.services.xai.tts import XAITTSService

from corral import models
from corral.agent import load_cascade_agent, load_native_agent
from corral.config import STT_FINALIZE_FALLBACK_SECS, Settings
from corral.models import qwen as qwen_module
from corral.models.access_probes import OPENAI_REALTIME_PROTOCOL
from corral.models.eleven import ElevenRealtimeLLMService
from corral.models.phonic import PhonicLLMService
from corral.models.qwen import QwenRealtimeLLMService
from corral.models.resia import ResiaLiveLLMService
from corral.models.rime import RimePrismLLMService

REFERENCE = ("deepgram/nova-3", "openai/gpt-4.1", "elevenlabs/eleven_flash_v2")
SONIOX_GEMINI = ("soniox/stt-rt-v6", "google/gemini-2.5-flash", "soniox/tts-rt-v2")
XAI = ("xai/grok-voice-transcribe-2.0", "xai/grok-4.20-non-reasoning", "xai/grok-tts")
KEYS: dict[str, Any] = {
    "deepgram_api_key": "dg",
    "openai_api_key": "oa",
    "elevenlabs_api_key": "el",
    "soniox_api_key": "sx",
    "gemini_api_key": "gm",
    "xai_api_key": "xa",
    "resia_api_key": "rs",
    "rime_api_key": "rm",
    "alibaba_api_key": "al",
    "phonic_api_key": "ph",
    "polyai_api_key": "pa",
}


def test_each_stack_resolves_to_its_vendors_with_our_endpointing() -> None:
    settings = Settings(_env_file=None, **KEYS)
    agent = load_cascade_agent("default", *REFERENCE)
    reference = models.resolve(agent.stack, agent.system_prompt, settings)
    assert isinstance(reference, models.CascadeServices)
    assert isinstance(reference.stt, DeepgramSTTService)
    assert isinstance(reference.llm, OpenAILLMService)
    assert isinstance(reference.tts, ElevenLabsTTSService)
    assert vars(reference.stt._settings)["endpointing"] is False
    assert reference.stt._stt_ttfb_timeout == STT_FINALIZE_FALLBACK_SECS
    assert reference.tts._pause_frame_processing is True
    assert vars(reference.llm._settings)["system_instruction"] == agent.system_prompt
    mixed = load_cascade_agent("default", *SONIOX_GEMINI)
    soniox = models.resolve(mixed.stack, mixed.system_prompt, settings)
    assert isinstance(soniox, models.CascadeServices)
    assert isinstance(soniox.stt, SonioxSTTService)
    assert isinstance(soniox.llm, GoogleLLMService)
    assert isinstance(soniox.tts, SonioxTTSService)
    assert soniox.stt._vad_force_turn_endpoint is True
    assert soniox.stt._agent_text_input_enabled() is False
    assert vars(soniox.llm._settings)["thinking"].thinking_budget == 0


def test_no_soniox_stt_row_sends_the_bots_replies_to_soniox() -> None:
    rows = [row for row in models.catalog().stt if row.provider == "soniox"]
    assert rows
    assert all(row.options.get("enable_agent_text_input") is False for row in rows)


def test_the_xai_cascade_runs_on_xai_alone_with_our_silence_window() -> None:
    agent = load_cascade_agent("default", *XAI)
    services = models.resolve(agent.stack, agent.system_prompt, Settings(_env_file=None, **KEYS))
    assert isinstance(services, models.CascadeServices)
    assert isinstance(services.stt, XAISTTService)
    assert isinstance(services.llm, GrokLLMService)
    assert isinstance(services.tts, XAITTSService)
    assert vars(services.stt._settings)["model"] == "grok-voice-transcribe-2.0"
    assert vars(services.stt._settings)["endpointing"] == 300
    assert vars(services.llm._settings)["model"] == "grok-4.20-non-reasoning"
    assert vars(services.tts._settings)["voice"] == "ara"


def test_a_native_model_resolves_to_one_service_with_the_prompt_on_it() -> None:
    settings = Settings(_env_file=None, **KEYS)
    agent = load_native_agent("default", "openai/gpt-realtime-2.1")
    native = models.resolve(agent.stack, agent.system_prompt, settings)
    assert isinstance(native, models.NativeService)
    assert isinstance(native.model, OpenAIRealtimeLLMService)
    assert native.reports_turn_end
    session = vars(native.model._settings)["session_properties"]
    assert vars(native.model._settings)["model"] == "gpt-realtime-2.1"
    assert session.instructions == agent.system_prompt
    assert session.audio.output.voice == "marin"
    assert session.audio.input.transcription.model == "gpt-4o-mini-transcribe"
    assert session.audio.input.turn_detection is None
    assert isinstance(agent.stack, models.Native)
    eager = agent.stack.s2s.model_copy(
        update={"options": {"audio": {"input": {"turn_detection": {"type": "semantic_vad"}}}}}
    )
    service = models.resolve(models.Native(eager), agent.system_prompt, settings)
    assert isinstance(service, models.NativeService)
    session = vars(cast(Any, service.model)._settings)["session_properties"]
    assert session.audio.input.turn_detection.type == "semantic_vad"


def test_a_live_model_delegates_to_a_responses_model_on_the_same_prompt() -> None:
    agent = load_native_agent("default", "openai/gpt-live-1")
    native = models.resolve(agent.stack, agent.system_prompt, Settings(_env_file=None, **KEYS))
    assert isinstance(native, models.NativeService) and not native.reports_turn_end
    assert isinstance(native.model, OpenAILiveLLMService)
    live = vars(native.model._settings)
    assert (live["model"], live["voice"]) == ("gpt-live-1", "alloy")
    assert live["system_instruction"] == agent.system_prompt
    delegation: Any = native.model._delegation
    assert isinstance(delegation, ResponsesDelegation)
    assert delegation.service_tier == "priority"
    backend = delegation.settings
    assert backend.model == "gpt-5.6-terra"
    assert backend.system_instruction == agent.system_prompt
    assert backend.max_completion_tokens == 2048
    assert backend.reasoning == OpenAIResponsesReasoningConfig(effort="medium", summary="auto")
    assert backend.extra == {"text": {"verbosity": "low"}}


RESIA = models.S2sModel(
    provider="resia",
    name="resia-fullplex-1",
    api="live",
    delegation={
        "model": "gpt-5.6-terra",
        "max_completion_tokens": 2048,
        "reasoning": {"effort": "medium", "summary": "auto"},
        "text": {"verbosity": "low"},
    },
)


def test_resia_runs_the_live_protocol_on_its_own_socket() -> None:
    native = models.resolve(models.Native(RESIA), "prompt", Settings(_env_file=None, **KEYS))
    assert isinstance(native, models.NativeService) and not native.reports_turn_end
    assert native.waits_for_cue and isinstance(native.model, ResiaLiveLLMService)
    assert native.model.base_url == "wss://api.resia.ai/v1/live/sessions"
    assert native.model.api_key == "rs"
    live = vars(native.model._settings)
    assert (live["model"], live["voice"]) == ("resia-fullplex-1", None)
    delegation: Any = native.model._delegation
    assert isinstance(delegation, ResponsesDelegation)
    assert delegation.service_tier is None
    assert delegation.settings.model == "gpt-5.6-terra"
    assert delegation.settings.system_instruction == "prompt"


async def test_resia_gets_only_its_opening_cue_as_an_instruction() -> None:
    native = models.resolve(models.Native(RESIA), "prompt", Settings(_env_file=None, **KEYS))
    assert isinstance(native, models.NativeService)
    service = cast(Any, native.model)
    service._opening_instruction = "open the call"
    started = MagicMock(session=MagicMock(id="s1"))
    with (
        patch.object(service, "send_client_event", AsyncMock()) as send,
        patch.object(service, "_maybe_send_tools_update", AsyncMock()),
        patch.object(service, "_call_event_handler", AsyncMock()),
    ):
        await service._handle_evt_session_started(started)
        await service._send_context_append(None, "a result", spoken=True)
        await service._send_context_append(None, "a fact", spoken=False)
    sent = [call.args[0] for call in send.call_args_list]
    assert [event.type for event in sent] == [
        "session.instructions.append",
        "session.commentary.append",
        "session.thinking.append",
    ]
    assert (sent[0].delegation_id, sent[0].content) == (None, "open the call")
    assert service._opening_instruction is None


def test_gemini_3_8_live_runs_on_its_coval_agents_session_settings() -> None:
    agent = load_native_agent("default", "google/gemini-3.8-live")
    gemini = models.resolve(agent.stack, "x", Settings(_env_file=None, **KEYS))
    assert isinstance(gemini, models.NativeService) and not gemini.reports_turn_end
    assert isinstance(gemini.model, GeminiLiveLLMService)
    live = vars(gemini.model._settings)
    assert (live["voice"], live["temperature"]) == ("Charon", 0.8)
    assert gemini.model._resolved_thinking_config() is None


def test_gemini_live_is_told_to_open_the_call() -> None:
    for name in ("gemini-3.8-live", "gemini-3.8-live-extended-thinking"):
        agent = load_native_agent("default", f"google/{name}")
        gemini = models.resolve(agent.stack, "x", Settings(_env_file=None, **KEYS))
        assert isinstance(gemini, models.NativeService) and gemini.waits_for_cue


def test_gemini_3_8_live_extended_thinking_thinks_at_medium() -> None:
    agent = load_native_agent("default", "google/gemini-3.8-live-extended-thinking")
    gemini = models.resolve(agent.stack, "x", Settings(_env_file=None, **KEYS))
    assert isinstance(gemini, models.NativeService) and not gemini.reports_turn_end
    assert isinstance(gemini.model, GeminiLiveLLMService)
    live = vars(gemini.model._settings)
    assert (live["voice"], live["temperature"]) == ("Charon", 0.8)
    thinking = gemini.model._resolved_thinking_config()
    assert thinking is not None and thinking.thinking_level == ThinkingLevel.MEDIUM


def test_grok_voice_3_runs_on_its_coval_agents_session_settings() -> None:
    agent = load_native_agent("default", "xai/grok-voice-3.0")
    grok = models.resolve(agent.stack, "x", Settings(_env_file=None, **KEYS))
    assert isinstance(grok, models.NativeService) and grok.reports_turn_end
    assert isinstance(grok.model, GrokRealtimeLLMService)
    session = vars(grok.model._settings)["session_properties"]
    assert session.voice == "ara"
    assert session.turn_detection.silence_duration_ms == 500


def test_eleven_realtime_runs_on_its_coval_agents_session_settings() -> None:
    settings = Settings(_env_file=None, **KEYS)
    for name in ("eleven_realtime_v1_mini", "eleven_realtime_v1_max"):
        agent = load_native_agent("default", f"elevenlabs/{name}")
        eleven = models.resolve(agent.stack, "x", settings)
        assert isinstance(eleven, models.NativeService)
        assert isinstance(eleven.model, ElevenRealtimeLLMService)
        assert eleven.model.base_url == f"wss://api.elevenlabs.io/v1/convai/realtime?model={name}"
        session = vars(eleven.model._settings)["session_properties"]
        assert session.audio.output.voice == "brian"
        assert session.audio.input.format.rate == 24000
        assert session.audio.input.turn_detection.eagerness == "medium"


async def test_eleven_sends_its_key_in_xi_api_key_not_bearer() -> None:
    agent = load_native_agent("default", "elevenlabs/eleven_realtime_v1_mini")
    eleven = models.resolve(agent.stack, "x", Settings(_env_file=None, **KEYS))
    assert isinstance(eleven, models.NativeService)
    service = cast(Any, eleven.model)
    with (
        patch("corral.models.eleven.websocket_connect", AsyncMock()) as connect,
        patch.object(service, "create_task"),
        patch.object(service, "_receive_task_handler", MagicMock()),
    ):
        await service._connect()
    assert connect.call_args.kwargs["additional_headers"] == {"xi-api-key": "el"}


async def test_qwen_gets_its_session_flat_and_its_events_under_todays_names() -> None:
    agent = load_native_agent("default", "alibaba/qwen3.8-omni-flash-realtime")
    qwen = models.resolve(agent.stack, "x", Settings(_env_file=None, **KEYS))
    assert isinstance(qwen, models.NativeService) and qwen.reports_turn_end
    assert isinstance(qwen.model, QwenRealtimeLLMService)
    service = cast(Any, qwen.model)
    assert service.base_url == (
        "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime?model=qwen3.8-omni-flash-realtime"
    )

    async def events_from_qwen() -> Any:
        yield json.dumps({"type": "response.audio.delta", "delta": "AA=="})
        yield json.dumps(
            {"type": qwen_module.CALLER_TRANSCRIPT_SO_FAR, "text": "My ", "stash": "na"}
        )
        yield json.dumps({"type": "response.done", "response": {}})

    socket = MagicMock(send=AsyncMock(), __aiter__=lambda _self: events_from_qwen())
    with (
        patch("corral.models.qwen.websocket_connect", AsyncMock(return_value=socket)) as connect,
        patch.object(service, "create_task"),
        patch.object(service, "_receive_task_handler", MagicMock()),
    ):
        await service._connect()
    assert connect.call_args.kwargs["additional_headers"] == {"Authorization": "Bearer al"}
    received = [json.loads(event) async for event in service._websocket]
    assert [event["type"] for event in received] == [
        "response.output_audio.delta",
        qwen_module.CALLER_TRANSCRIPT_SO_FAR,
        "response.done",
    ]
    assert received[1]["delta"] == "My na"

    tool = {"type": "function", "name": "lookup", "description": "d", "parameters": {}}
    session = vars(service._settings)["session_properties"].model_copy(update={"tools": [tool]})
    await service.send_client_event(events.SessionUpdateEvent(session=session))
    await service.send_client_event(
        events.ConversationItemTruncateEvent(item_id="i", content_index=0, audio_end_ms=1)
    )
    await service._send_user_audio(
        InputAudioRawFrame(audio=b"\x00\x00", sample_rate=16000, num_channels=1)
    )
    await service.send_client_event(events.ResponseCreateEvent())
    await service.send_client_event(events.ResponseCreateEvent())
    update, audio, opening, later = (
        json.loads(call.args[0]) for call in socket.send.call_args_list
    )
    assert opening == {"type": "response.create", "response": {"instructions": "x"}}
    assert later == {"type": "response.create"}
    assert (audio["type"], audio["audio"]) == ("input_audio_buffer.append", "AAA=")
    assert update == {
        "type": "session.update",
        "session": {
            "modalities": ["text", "audio"],
            "input_audio_format": "pcm",
            "output_audio_format": "pcm",
            "instructions": "x",
            "voice": "Jennifer",
            "turn_detection": {
                "type": "server_vad",
                "threshold": 0.5,
                "prefix_padding_ms": 300,
                "silence_duration_ms": 500,
            },
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "lookup", "description": "d", "parameters": {}},
                }
            ],
        },
    }


async def test_phonic_is_configured_like_its_coval_agent_and_plays_only_the_agents_turns() -> None:
    agent = load_native_agent("default", "phonic/phonic-1")
    phonic = models.resolve(agent.stack, "x", Settings(_env_file=None, **KEYS))
    assert isinstance(phonic, models.NativeService) and phonic.reports_turn_end
    assert isinstance(phonic.model, PhonicLLMService)
    service = cast(Any, phonic.model)
    service._socket = MagicMock(send=AsyncMock())
    lookup = FunctionSchema(
        name="lookup", description="d", properties={"detail": {"type": "string"}}, required=[]
    )
    await service._configure(LLMContext(tools=ToolsSchema(standard_tools=[lookup])))
    await service._configure(LLMContext())
    (config,) = (json.loads(call.args[0]) for call in service._socket.send.call_args_list)
    tool = config.pop("tools")[0]
    assert config == {
        "type": "config",
        "model": "phonic-1",
        "system_prompt": "x",
        "input_format": "pcm_16000",
        "output_format": "pcm_24000",
        "generate_welcome_message": True,
        "voice_id": "grant",
        "intelligence_level": "high",
    }
    assert tool["type"] == "custom_websocket" and not tool["require_speech_before_tool_call"]
    assert tool["tool_schema"]["function"]["name"] == "lookup"

    pushed: list[Any] = []
    forty_ms = InputAudioRawFrame(audio=bytes(3200), sample_rate=16000, num_channels=1)
    with patch.object(service, "push_frame", AsyncMock(side_effect=pushed.append)):
        await service._send_audio(forty_ms)
        await service._handle({"type": "ready_to_start_conversation"})
        await service._send_audio(forty_ms)
        await service._handle({"type": "audio_chunk", "audio": "AAAA", "text": ""})
        await service._handle({"type": "assistant_started_speaking"})
        await service._handle({"type": "audio_chunk", "audio": "AAAA", "text": "Hi"})
        await service._handle({"type": "assistant_finished_speaking"})
        await service._handle({"type": "audio_chunk", "audio": "AAAA", "text": ""})
    sent = [json.loads(call.args[0])["type"] for call in service._socket.send.call_args_list]
    assert sent == ["config", "audio_chunk", "audio_chunk", "audio_chunk"]
    assert [type(frame).__name__ for frame in pushed] == [
        "LLMFullResponseStartFrame",
        "TTSStartedFrame",
        "LLMTextFrame",
        "TTSTextFrame",
        "TTSAudioRawFrame",
        "TTSStoppedFrame",
        "LLMFullResponseEndFrame",
    ]


def test_polyai_runs_on_the_openai_realtime_service_at_polyais_address() -> None:
    agent = load_native_agent("default", "polyai/dialog-rsn-1")
    polyai = models.resolve(agent.stack, "x", Settings(_env_file=None, **KEYS))
    assert isinstance(polyai, models.NativeService)
    assert isinstance(polyai.model, OpenAIRealtimeLLMService)
    assert polyai.model.base_url == "wss://api.us.poly.ai/v1/realtime?model=dialog-rsn-1"
    assert polyai.model.api_key == "pa"


async def test_rime_prism_runs_on_rimes_client_with_our_key_and_closes_it() -> None:
    agent = load_native_agent("default", "rime/prism")
    prism = models.resolve(agent.stack, "x", Settings(_env_file=None, **KEYS))
    assert isinstance(prism, models.NativeService) and prism.reports_turn_end
    assert isinstance(prism.model, RimePrismLLMService)
    assert prism.model._client is prism.model._corral_client
    assert prism.model._endpoint == "wss://prism.api.rime.ai/v1/realtime"
    settings = vars(prism.model._settings)
    assert (settings["model"], settings["voice"]) == ("prism", "astra")
    assert settings["system_instruction"] == "x"
    await prism.model.cleanup()
    assert prism.model._corral_client._closed


def test_turn_ends_and_delegation_come_from_the_vendors_api_not_its_name() -> None:
    settings = Settings(_env_file=None, **KEYS)
    delegating = models.S2sModel(provider="openai", name="x", delegation={"model": "y"})
    with pytest.raises(ValueError, match="its realtime API doesn't take"):
        models.resolve(models.Native(delegating), "x", settings)
    odd = models.S2sModel(provider="openai", name="x", api="nope")
    with pytest.raises(ValueError, match="no 'nope' s2s for 'openai'; have realtime, live"):
        models.resolve(models.Native(odd), "x", settings)
    plain = models.S2sApi(
        "pipecat.services.openai.live.llm:OpenAILiveLLMService", OPENAI_REALTIME_PROTOCOL
    )
    vendor = dataclasses.replace(models.VENDORS["openai"], s2s={"live": plain})
    live = models.S2sModel(provider="openai", name="gpt-live-1", api="live")
    with patch.dict(models.VENDORS, {"openai": vendor}):
        service = models.resolve(models.Native(live), "x", settings)
    assert isinstance(service, models.NativeService) and service.reports_turn_end


def test_a_bad_provider_or_a_missing_key_fails_before_anything_connects() -> None:
    agent = load_cascade_agent("default", *REFERENCE)
    assert isinstance(agent.stack, models.Cascade)
    nope = agent.stack.tts.model_copy(update={"provider": "nope"})
    bad = dataclasses.replace(agent.stack, tts=nope)
    with pytest.raises(ValueError, match="no tts for 'nope'; have elevenlabs, soniox, xai"):
        models.resolve(bad, agent.system_prompt, Settings(_env_file=None, **KEYS))
    values: dict[str, Any] = {**KEYS, "soniox_api_key": None}
    unpaid = Settings(_env_file=None, **values)
    with pytest.raises(RuntimeError, match="SONIOX_API_KEY is unset"):
        models.resolve(load_cascade_agent("default", *SONIOX_GEMINI).stack, "x", unpaid)
    values: dict[str, Any] = {**KEYS, "openai_api_key": None}
    no_openai = Settings(_env_file=None, **values)
    native = load_native_agent("default", "openai/gpt-realtime-2.1")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is unset"):
        models.resolve(native.stack, "x", no_openai)
    assert models.supported("s2s") == [
        "alibaba",
        "elevenlabs",
        "google",
        "openai",
        "phonic",
        "polyai",
        "resia",
        "rime",
        "xai",
    ]


def test_every_vendor_check_sends_its_key_the_way_that_vendor_wants() -> None:
    seen: dict[str, httpx.Request] = {}

    def record(request: httpx.Request) -> httpx.Response:
        seen[request.url.host] = request
        if request.url.host == "api.us.poly.ai":
            return httpx.Response(404)
        taken = request.url.host in ("api.resia.ai", "prism.api.rime.ai")
        return httpx.Response(400 if taken else 200)

    settings = Settings(_env_file=None, **KEYS)
    for provider in models.VENDORS:
        assert models.vendor_problem(provider, settings, httpx.MockTransport(record)) is None
    assert seen["api.deepgram.com"].headers["Authorization"] == "Token dg"
    assert seen["api.openai.com"].headers["Authorization"] == "Bearer oa"
    assert seen["api.elevenlabs.io"].headers["xi-api-key"] == "el"
    assert seen["api.soniox.com"].headers["Authorization"] == "Bearer sx"
    assert seen["generativelanguage.googleapis.com"].headers["x-goog-api-key"] == "gm"
    assert seen["api.x.ai"].headers["Authorization"] == "Bearer xa"
    assert seen["api.resia.ai"].headers["Authorization"] == "Bearer rs"
    assert seen["prism.api.rime.ai"].headers["Authorization"] == "Bearer rm"
    assert seen["api.us.poly.ai"].headers["Authorization"] == "Bearer pa"
    assert all(request.method == "GET" and not request.url.query for request in seen.values())


def test_a_vendor_problem_is_the_status_the_unset_key_or_the_network() -> None:
    settings = Settings(_env_file=None, **KEYS)
    denied = httpx.MockTransport(lambda _request: httpx.Response(401))
    assert models.vendor_problem("soniox", settings, denied) == "soniox returned 401"

    def down(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    unreachable = models.vendor_problem("openai", settings, httpx.MockTransport(down))
    assert unreachable == "openai is unreachable: no route"
    values: dict[str, Any] = {**KEYS, "gemini_api_key": ""}
    unpaid = Settings(_env_file=None, **values)
    assert models.vendor_problem("google", unpaid, denied) == "GEMINI_API_KEY is unset"


async def test_eleven_leaves_model_out_of_session_updates() -> None:
    from pipecat.services.openai.realtime import events

    agent = load_native_agent("default", "elevenlabs/eleven_realtime_v1_mini")
    eleven = models.resolve(agent.stack, "x", Settings(_env_file=None, **KEYS))
    assert isinstance(eleven, models.NativeService)
    service = cast(Any, eleven.model)
    sent: list[dict[str, Any]] = []
    with patch.object(service, "_ws_send", AsyncMock(side_effect=sent.append)):
        for _ in range(2):
            session = events.SessionProperties(model="eleven_realtime_v1_mini")
            await service.send_client_event(events.SessionUpdateEvent(session=session))
    assert len(sent) == 2 and all("model" not in message["session"] for message in sent)


async def test_eleven_sends_the_voice_in_the_first_session_update_only() -> None:
    from pipecat.services.openai.realtime import events

    agent = load_native_agent("default", "elevenlabs/eleven_realtime_v1_mini")
    eleven = models.resolve(agent.stack, "x", Settings(_env_file=None, **KEYS))
    assert isinstance(eleven, models.NativeService)
    service = cast(Any, eleven.model)
    sent: list[dict[str, Any]] = []
    with patch.object(service, "_ws_send", AsyncMock(side_effect=sent.append)):
        for _ in range(3):
            audio = events.AudioConfiguration(output=events.AudioOutput(voice="brian"))
            session = events.SessionProperties(audio=audio)
            await service.send_client_event(events.SessionUpdateEvent(session=session))
    voices = [message["session"]["audio"]["output"].get("voice") for message in sent]
    assert voices == ["brian", None, None]


async def test_eleven_holds_caller_audio_until_the_first_session_update_is_sent() -> None:
    from pipecat.frames.frames import InputAudioRawFrame
    from pipecat.services.openai.realtime import events

    agent = load_native_agent("default", "elevenlabs/eleven_realtime_v1_mini")
    eleven = models.resolve(agent.stack, "x", Settings(_env_file=None, **KEYS))
    assert isinstance(eleven, models.NativeService)
    service = cast(Any, eleven.model)
    frame = InputAudioRawFrame(audio=b"\x01\x00" * 240, sample_rate=24000, num_channels=1)
    sent: list[dict[str, Any]] = []
    with patch.object(service, "_ws_send", AsyncMock(side_effect=sent.append)):
        await service._send_user_audio(frame)
        assert sent == []
        session = events.SessionProperties()
        await service.send_client_event(events.SessionUpdateEvent(session=session))
        await service._send_user_audio(frame)
    assert [message["type"] for message in sent] == ["session.update", "input_audio_buffer.append"]


async def test_eleven_response_done_without_usage_still_ends_the_turn() -> None:
    from pipecat.services.openai.realtime import events

    agent = load_native_agent("default", "elevenlabs/eleven_realtime_v1_mini")
    eleven = models.resolve(agent.stack, "x", Settings(_env_file=None, **KEYS))
    assert isinstance(eleven, models.NativeService)
    service = cast(Any, eleven.model)
    response: dict[str, Any] = {"id": "r1", "object": "realtime.response", "status": "completed"}
    response |= {"status_details": None, "output": []}
    evt = events.ResponseDone.model_validate(
        {"type": "response.done", "event_id": "e1", "response": response}
    )
    usage = AsyncMock()
    with (
        patch.object(service, "start_llm_usage_metrics", usage),
        patch.object(service, "stop_processing_metrics", AsyncMock()),
        patch.object(service, "push_frame", AsyncMock()) as pushed,
    ):
        await service._handle_evt_response_done(evt)
    assert usage.call_args.args[0].prompt_tokens == 0
    assert pushed.called


async def test_eleven_dropping_the_socket_makes_the_service_unusable() -> None:
    class Dead:
        def __init__(self, error: Exception | None = None) -> None:
            self.error = error

        def __aiter__(self) -> Dead:
            return self

        async def __anext__(self) -> str:
            if self.error:
                raise self.error
            raise StopAsyncIteration

    agent = load_native_agent("default", "elevenlabs/eleven_realtime_v1_mini")
    eleven = models.resolve(agent.stack, "x", Settings(_env_file=None, **KEYS))
    assert isinstance(eleven, models.NativeService)
    service = cast(Any, eleven.model)
    for socket in (Dead(), Dead(ConnectionError("gone"))):
        service._websocket = socket
        service._disconnecting = False
        with patch.object(service, "push_error", AsyncMock()) as error:
            await service._receive_task_handler()
        assert error.call_args.kwargs["force_treat_as_permanent"] is True
        service._disconnecting = True
        with patch.object(service, "push_error", AsyncMock()) as error:
            await service._receive_task_handler()
        error.assert_not_called()


def test_eleven_webrtc_only_events_parse_as_plain_server_events() -> None:
    import json

    from pipecat.services.openai.realtime import events

    message = {"type": "output_audio_buffer.cleared", "event_id": "e1", "response_id": "r1"}
    evt = cast(Any, events).parse_server_event(json.dumps(message))
    assert type(evt) is events.ServerEvent and evt.type == "output_audio_buffer.cleared"
