# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import (
    Frame,
    LLMMessagesAppendFrame,
    LLMRunFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

from corral import pipeline
from corral.agent import load_asset_agent, load_cascade_agent, load_native_agent
from corral.config import Settings
from corral.environment import BackendEnvironment, BackendFile, JsonEnvironment, Tool, ToolsFile
from corral.models import CascadeServices, NativeService
from corral.pipeline import (
    ToolCall,
    build_call,
    cascade_processors,
    context_aggregators,
    tool_handler,
)
from corral.watchers import AgentGoodbyeWatch

REFERENCE = ("deepgram/nova-3", "openai/gpt-4.1", "elevenlabs/eleven_flash_v2")
SETTINGS = Settings(_env_file=None)


class _Transport(BaseTransport):
    def input(self) -> FrameProcessor:
        return FrameProcessor()

    def output(self) -> FrameProcessor:
        return FrameProcessor()


def _params(arguments: dict[str, Any], results: list[Any]) -> FunctionCallParams:
    async def deliver(result: Any, **_: Any) -> None:
        results.append(result)

    return cast(FunctionCallParams, SimpleNamespace(arguments=arguments, result_callback=deliver))


def test_cascade_runs_transcribe_accumulate_generate_synthesize() -> None:
    aggregators = context_aggregators()
    stt, llm, tts = FrameProcessor(), FrameProcessor(), FrameProcessor()
    assert cascade_processors(stt, llm, tts, aggregators) == [
        stt,
        aggregators.user(),
        llm,
        tts,
    ]


def test_a_native_aggregator_has_no_turn_taking_of_ours() -> None:
    assert context_aggregators(native=True).user()._vad_controller is None
    assert context_aggregators().user()._vad_controller is not None


def test_a_model_without_turn_ends_proposes_them_and_is_never_interrupted() -> None:
    user = context_aggregators(native=True, reports_turn_end=False).user()
    assert user._vad_controller is None
    strategies = user._params.user_turn_strategies
    assert isinstance(strategies, ExternalUserTurnStrategies)
    assert strategies.enable_interruptions is False


def test_the_context_offers_the_tools_on_every_request() -> None:
    schema = FunctionSchema("find_patient", "Look up.", {}, [])
    assert context_aggregators([schema]).user().context.tools.standard_tools == [schema]
    assert context_aggregators([schema], native=True).user().context.tools.standard_tools == [
        schema
    ]
    assert not context_aggregators().user().context.tools


async def test_a_handler_that_raises_answers_the_llm_with_the_error() -> None:
    async def flaky(arguments: dict[str, Any]) -> Any:
        if arguments["name"] == "Ana":
            return {"patient_id": 1}
        raise LookupError("no such patient")

    log: list[ToolCall] = []
    handle = tool_handler(Tool(FunctionSchema("find_patient", "Look up.", {}, []), flaky), log)
    results: list[Any] = []
    await handle(_params({"name": "Ana"}, results))
    await handle(_params({"name": "Bo"}, results))
    assert results == [{"patient_id": 1}, {"error": "LookupError: no such patient"}]
    assert log == [
        ToolCall("find_patient", {"name": "Ana"}, {"patient_id": 1}),
        ToolCall("find_patient", {"name": "Bo"}, {"error": "LookupError: no such patient"}),
    ]


def _booking() -> JsonEnvironment:
    """One tool, one answer, one test case that changes it."""
    spec = ToolsFile(
        tools=[{"name": "book", "description": "Book it."}],
        responses={"book": {"ok": True}},
        test_cases={"already-booked": {"book": {"ok": False}}},
    )
    return JsonEnvironment(spec)


def _cascade(llm: LLMService) -> CascadeServices:
    return CascadeServices(stt=FrameProcessor(), llm=llm, tts=FrameProcessor())


async def test_a_call_seeds_the_backend_and_puts_its_tools_on_the_llm() -> None:
    llm = LLMService()
    with (
        patch.object(pipeline, "resolve", return_value=_cascade(llm)),
        patch.object(pipeline, "load_environment", return_value=_booking()),
    ):
        agent = load_cascade_agent("default", *REFERENCE)
        call = await build_call(agent, _Transport(), SETTINGS, test_case="already-booked")
    assert call.tool_calls == []
    assert llm.has_function("book")
    results: list[Any] = []
    registered = cast(Any, llm._functions["book"]).handler
    await registered(_params({"date": "2026-10-21"}, results))
    assert results == [{"ok": False}]
    assert call.tool_calls == [ToolCall("book", {"date": "2026-10-21"}, {"ok": False})]


async def test_a_test_case_the_backend_cannot_seed_is_refused() -> None:
    with (
        patch.object(pipeline, "resolve", return_value=_cascade(LLMService())),
        patch.object(pipeline, "load_environment", return_value=_booking()),
        pytest.raises(ValueError, match="no test case 'nope'"),
    ):
        await build_call(
            load_cascade_agent("default", *REFERENCE), _Transport(), SETTINGS, test_case="nope"
        )


async def test_a_test_case_on_a_scenario_without_tools_is_refused() -> None:
    with (
        patch.object(pipeline, "resolve", return_value=_cascade(LLMService())),
        pytest.raises(ValueError, match="default has no tools"),
    ):
        await build_call(
            load_cascade_agent("default", *REFERENCE), _Transport(), SETTINGS, test_case="x"
        )


async def test_a_call_without_tools_logs_no_tool_calls() -> None:
    with patch.object(pipeline, "resolve", return_value=_cascade(LLMService())):
        call = await build_call(load_cascade_agent("default", *REFERENCE), _Transport(), SETTINGS)
    assert call.tool_calls is None


async def test_a_native_call_puts_the_tools_on_the_one_model_and_watches_the_last_word() -> None:
    model = LLMService()
    agent = load_native_agent("default", "openai/gpt-realtime-2.1")
    with (
        patch.object(pipeline, "resolve", return_value=NativeService(model)),
        patch.object(pipeline, "load_environment", return_value=_booking()),
    ):
        call = await build_call(agent, _Transport(), SETTINGS, test_case="already-booked")
    assert model.has_function("book")
    assert call.observer._native is True and call.observer._llm is model
    assert call.observer._stt is None and call.observer._tts is None
    inner = next(p for p in call.worker._pipeline._processors if isinstance(p, Pipeline))
    kinds = [type(p).__name__ for p in inner._processors]
    order = [kinds.index(k) for k in ("CallerSpeechTimer", "LLMUserAggregator", "LLMService")]
    assert order == sorted(order)


async def test_a_model_that_waits_for_a_cue_is_told_to_open_the_call() -> None:
    greetings: dict[bool, list[Frame]] = {}
    for waits in (False, True):
        agent = load_native_agent("default", "openai/gpt-realtime-2.1")
        service = NativeService(LLMService(), waits_for_cue=waits)
        with patch.object(pipeline, "resolve", return_value=service):
            call = await build_call(agent, _Transport(), SETTINGS)
        queued: list[Frame] = []

        async def queue(frame: Frame, queued: list[Frame] = queued) -> None:
            queued.append(frame)

        for handler in call.worker._event_handlers["on_pipeline_started"].handlers:
            await handler(SimpleNamespace(queue_frame=queue), None)
        greetings[waits] = queued
    assert [type(frame) for frame in greetings[False]] == [LLMRunFrame]
    (cue,) = greetings[True]
    assert isinstance(cue, LLMMessagesAppendFrame) and cue.run_llm
    assert cue.messages == [{"role": "developer", "content": pipeline.OPENING_CUE}]


async def test_the_backend_is_cleaned_up_when_the_pipeline_finishes() -> None:
    class _Environment:
        def __init__(self) -> None:
            self.tools: list[Tool] = []
            self.events: list[str] = []

        async def start(self, test_case: str | None) -> None:
            self.events.append(f"start {test_case}")

        async def finish(self) -> None:
            self.events.append("finish")

    environment = _Environment()
    fakes = CascadeServices(stt=FrameProcessor(), llm=LLMService(), tts=FrameProcessor())
    with (
        patch.object(pipeline, "resolve", return_value=fakes),
        patch.object(pipeline, "load_environment", return_value=environment),
    ):
        call = await build_call(
            load_cascade_agent("default", *REFERENCE), _Transport(), SETTINGS, test_case="x"
        )
    assert environment.events == ["start x"]
    await call.worker._call_event_handler("on_pipeline_finished", None)
    await call.worker.cleanup()
    assert environment.events == ["start x", "finish"]


async def test_a_finished_call_sends_each_checked_arguments_character_error_rate() -> None:
    spec = ToolsFile(
        tools=[
            {
                "name": "lookup",
                "description": "Look it up.",
                "parameters": {"id": "string"},
                "character_error_rate": {"id": "AB12"},
            }
        ],
        responses={"lookup": {"received": True}},
    )
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    llm = LLMService()
    with (
        patch.object(pipeline, "resolve", return_value=_cascade(llm)),
        patch.object(pipeline, "load_environment", return_value=JsonEnvironment(spec)),
    ):
        call = await build_call(
            load_cascade_agent("default", *REFERENCE),
            _Transport(),
            SETTINGS,
            tracer=provider.get_tracer(__name__),
        )
    await cast(Any, llm._functions["lookup"]).handler(_params({"id": "ab-1"}, []))
    assert call.character_error_rates() == {"lookup.id": 0.25}
    await call.worker._call_event_handler("on_pipeline_finished", None)
    await call.worker.cleanup()
    (rates,) = [s for s in exporter.get_finished_spans() if s.name == "character_error_rate"]
    assert rates.attributes is not None and rates.attributes["lookup.id"] == 0.25
    assert rates.attributes["lookup.id.expected"] != rates.attributes["lookup.id.heard"] == "ab-1"
    assert rates.attributes["agent"] == call.observer._attributes["agent"]


async def test_a_finished_call_sends_what_its_backend_found() -> None:
    spec = BackendFile.model_validate(
        {
            "backend": "callbacks",
            "end_state": {
                "callbacks": [
                    {
                        "reference": {"any": True},
                        "name": "Ana Ruiz",
                        "reason": {"any": True},
                        "time_window": "evening",
                    }
                ]
            },
            "checks": [{"name": "tried_again", "tool": "request_callback", "calls_at_least": 2}],
        }
    )
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    llm = LLMService()
    with (
        patch.object(pipeline, "resolve", return_value=_cascade(llm)),
        patch.object(pipeline, "load_environment", return_value=BackendEnvironment(spec)),
    ):
        call = await build_call(
            load_cascade_agent("default", *REFERENCE),
            _Transport(),
            SETTINGS,
            tracer=provider.get_tracer(__name__),
        )
    asked = {"name": "Ana Ruiz", "reason": "a late parcel", "time_window": "evening"}
    await cast(Any, llm._functions["request_callback"]).handler(_params(asked, []))
    await call.worker._call_event_handler("on_pipeline_finished", None)
    await call.worker.cleanup()
    spans = {span.name: span.attributes or {} for span in exporter.get_finished_spans()}
    assert spans["end_state"]["end_state.matches"] == 1.0
    assert spans["tool_calls"]["tool_calls.tried_again"] == 0.0
    assert spans["task"]["task.passed"] == 0.0
    assert spans["end_state"]["agent"] == call.observer._attributes["agent"]


async def test_a_finished_call_sends_a_span_from_start_to_finish() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with patch.object(pipeline, "resolve", return_value=_cascade(LLMService())):
        call = await build_call(
            load_cascade_agent("default", *REFERENCE),
            _Transport(),
            SETTINGS,
            tracer=provider.get_tracer(__name__),
        )

    async def queue(_frame: Frame) -> None:
        pass

    with patch.object(time, "time_ns", return_value=1_000):
        for handler in call.worker._event_handlers["on_pipeline_started"].handlers:
            await handler(SimpleNamespace(queue_frame=queue), None)
    await call.worker._call_event_handler("on_pipeline_finished", None)
    await call.worker.cleanup()
    (span,) = [s for s in exporter.get_finished_spans() if s.name == pipeline.CALL_SPAN_NAME]
    assert span.start_time == 1_000
    assert span.attributes is not None
    assert span.attributes["agent"] == call.observer._attributes["agent"]


async def test_a_model_that_can_no_longer_do_its_job_or_goes_quiet_ends_the_call() -> None:
    from pipecat.pipeline.worker import ProcessorUnusablePolicy

    llm = LLMService()
    with (
        patch.object(pipeline, "resolve", return_value=_cascade(llm)),
        patch.object(pipeline, "load_environment", return_value=_booking()),
    ):
        agent = load_cascade_agent("default", *REFERENCE)
        call = await build_call(agent, _Transport(), SETTINGS, test_case="already-booked")
    assert call.worker._processor_unusable_policy is ProcessorUnusablePolicy.CANCEL
    assert call.worker._idle_timeout_secs == 120
    assert call.worker._cancel_on_idle_timeout


async def test_an_asset_agent_gets_its_tools_from_the_assets_and_scores_the_lookup() -> None:
    tools = (Path(__file__).parents[1] / "src/corral/scenarios/id_roulette/tools.json").read_bytes()
    llm = LLMService()
    agent = load_asset_agent("id-roulette.v1", "Look it up.", None, *REFERENCE, tools_file=tools)
    with patch.object(pipeline, "resolve", return_value=_cascade(llm)):
        call = await build_call(agent, _Transport(), SETTINGS, test_case="postcode-1")
    results: list[Any] = []
    await cast(Any, llm._functions["lookup"]).handler(_params({"value": "K1A 0B1"}, results))
    assert results == [{"received": True}]
    assert call.character_error_rates() == {"lookup.value": 0.0}


async def test_only_a_scenario_with_an_ending_tool_is_watched_for_its_last_line() -> None:
    tools = (Path(__file__).parents[1] / "src/corral/scenarios/id_roulette/tools.json").read_bytes()
    roulette = load_asset_agent("id-roulette.v1", "Look it up.", None, *REFERENCE, tools_file=tools)
    with (
        patch.object(pipeline, "resolve", return_value=_cascade(LLMService())),
        patch.object(pipeline, "AgentGoodbyeWatch", wraps=AgentGoodbyeWatch) as watch,
    ):
        call = await build_call(roulette, _Transport(), SETTINGS, test_case="postcode-1")
    watch.assert_called_once_with(frozenset({"lookup"}), call.over)
    with (
        patch.object(pipeline, "resolve", return_value=_cascade(LLMService())),
        patch.object(pipeline, "load_environment", return_value=_booking()),
        patch.object(pipeline, "AgentGoodbyeWatch", wraps=AgentGoodbyeWatch) as watch,
    ):
        await build_call(load_cascade_agent("default", *REFERENCE), _Transport(), SETTINGS)
    watch.assert_not_called()


async def test_a_scenario_with_call_settings_gets_the_gate_and_the_watch(tmp_path: Path) -> None:
    (tmp_path / "system-prompt.txt").write_text("Help the caller.")
    (tmp_path / "call.json").write_text(
        '{"caller_audio": {"stop_after_caller_secs": 2.5},'
        ' "cut_in": {"after_agent_audio_secs": 1.5, "line": "Sorry, what was that?"},'
        ' "end_call": {"no_reply_after_secs": 30}}'
    )
    agent = load_native_agent(tmp_path, "openai/gpt-realtime-2.1")
    with patch.object(pipeline, "resolve", return_value=NativeService(LLMService())):
        call = await build_call(agent, _Transport(), SETTINGS, triggers_cut_in=True)
    inner = next(p for p in call.worker._pipeline._processors if isinstance(p, Pipeline))
    kinds = [type(p).__name__ for p in inner._processors]
    assert "CallerAudioGate" in kinds and "CallerSpeechTimer" not in kinds
    assert call.cut_in is not None and call.cut_in.line == "Sorry, what was that?"
    assert call.cut_in_watch is not None

    plain = load_native_agent("default", "openai/gpt-realtime-2.1")
    with patch.object(pipeline, "resolve", return_value=NativeService(LLMService())):
        call = await build_call(plain, _Transport(), SETTINGS)
    assert call.cut_in is None and call.cut_in_watch is None

    cascade = load_cascade_agent(tmp_path, *REFERENCE)
    with (
        patch.object(pipeline, "resolve", return_value=_cascade(LLMService())),
        pytest.raises(ValueError, match="native model"),
    ):
        await build_call(cascade, _Transport(), SETTINGS)


async def test_an_asset_agent_without_tools_takes_its_call_settings_and_any_test_case() -> None:
    settings = b'{"caller_audio": {"stop_after_caller_secs": 1.1}}'
    agent = load_asset_agent(
        "quiet-line.v1", "Help.", "openai/gpt-realtime-2.1", call_file=settings
    )
    with patch.object(pipeline, "resolve", return_value=NativeService(LLMService())):
        call = await build_call(agent, _Transport(), SETTINGS, test_case="case-1")
    inner = next(p for p in call.worker._pipeline._processors if isinstance(p, Pipeline))
    assert "CallerAudioGate" in [type(p).__name__ for p in inner._processors]
    assert call.tool_calls is None and call.cut_in_watch is None
