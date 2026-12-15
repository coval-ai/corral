# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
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
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMRunFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.tests.utils import run_test
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

from corral import pipeline
from corral.agent import load_asset_agent, load_cascade_agent, load_native_agent
from corral.config import Settings
from corral.environment import JsonEnvironment, Tool, ToolsFile
from corral.models import CascadeServices, NativeService
from corral.pipeline import (
    CallerAudioGate,
    CutInWatch,
    LastLineWatch,
    LastWordWatch,
    ToolCall,
    build_call,
    cascade_processors,
    context_aggregators,
    tool_handler,
)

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


class _Loud(VADAnalyzer):
    """Hears speech in any chunk that isn't silence, ten milliseconds at a time."""

    def num_frames_required(self) -> int:
        return 160

    def voice_confidence(self, buffer: bytes) -> float:
        return 1.0 if any(buffer) else 0.0


async def test_the_watch_times_the_last_word_upstream_and_passes_the_audio_on() -> None:
    watch = LastWordWatch(_Loud(params=VADParams(start_secs=0.05, stop_secs=0.2, min_volume=0)))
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
    order = [kinds.index(k) for k in ("LastWordWatch", "LLMUserAggregator", "LLMService")]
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


def _returned(tool: str) -> FunctionCallResultFrame:
    return FunctionCallResultFrame(
        function_name=tool, tool_call_id="1", arguments={}, result={"received": True}
    )


async def test_the_call_is_over_once_the_agent_has_said_its_line_after_the_ending_tool() -> None:
    async def over_after(*frames: Frame) -> bool:
        over = asyncio.Event()
        watch = LastLineWatch(frozenset({"lookup"}), over)
        for frame in frames:
            pushed = SimpleNamespace(frame=frame, first_push=True)
            await watch.on_push_frame(cast(FramePushed, pushed))
        return over.is_set()

    returned = _returned("lookup")
    answering, answered = LLMFullResponseStartFrame(), LLMFullResponseEndFrame()
    started, stopped = BotStartedSpeakingFrame(), BotStoppedSpeakingFrame()
    assert await over_after(returned, answering, started, answered, stopped)
    assert await over_after(returned, answering, answered, started, stopped)
    assert await over_after(returned, answering, started, stopped, started, answered, stopped)
    assert not await over_after(returned, answering, started, stopped)
    assert not await over_after(returned, answering, started, stopped, started, answered)
    assert not await over_after(returned, answered, started, stopped)
    assert not await over_after(returned, answering, started, answered)
    assert not await over_after(answering, started, returned, answered, stopped)
    assert not await over_after(answering, started, answered, stopped, returned)
    assert not await over_after(_returned("other"), answering, started, answered, stopped)


async def test_only_a_scenario_with_an_ending_tool_is_watched_for_its_last_line() -> None:
    tools = (Path(__file__).parents[1] / "src/corral/scenarios/id_roulette/tools.json").read_bytes()
    roulette = load_asset_agent("id-roulette.v1", "Look it up.", None, *REFERENCE, tools_file=tools)
    with (
        patch.object(pipeline, "resolve", return_value=_cascade(LLMService())),
        patch.object(pipeline, "LastLineWatch", wraps=LastLineWatch) as watch,
    ):
        call = await build_call(roulette, _Transport(), SETTINGS, test_case="postcode-1")
    watch.assert_called_once_with(frozenset({"lookup"}), call.over)
    with (
        patch.object(pipeline, "resolve", return_value=_cascade(LLMService())),
        patch.object(pipeline, "load_environment", return_value=_booking()),
        patch.object(pipeline, "LastLineWatch", wraps=LastLineWatch) as watch,
    ):
        await build_call(load_cascade_agent("default", *REFERENCE), _Transport(), SETTINGS)
    watch.assert_not_called()


async def test_the_gate_stops_the_callers_audio_after_their_line_and_keeps_their_next_word() -> (
    None
):
    params = VADParams(start_secs=0.05, stop_secs=0.2, min_volume=0)
    gate = CallerAudioGate(_Loud(params=params), stop_after_secs=0.3)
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
    gate = CallerAudioGate(_Loud(params=VADParams(min_volume=0)), stop_after_secs=0.3)
    quiet = InputAudioRawFrame(audio=b"\x00\x00" * 160, sample_rate=16000, num_channels=1)
    down, _ = await run_test(gate, frames_to_send=[quiet] * 100)
    assert len(down) == 100


class _Clock:
    def __init__(self) -> None:
        self.secs = 0.0

    def __call__(self) -> int:
        return int(self.secs * 1e9)


async def _watched(
    watch: CutInWatch, clock: _Clock, *steps: tuple[float, Frame]
) -> dict[str, float | bool]:
    for at, frame in steps:
        clock.secs = at
        await watch.on_push_frame(cast(FramePushed, SimpleNamespace(frame=frame, first_push=True)))
    return watch.values()


def _line(start: float, end: float) -> tuple[tuple[float, Frame], tuple[float, Frame]]:
    return (start, VADUserStartedSpeakingFrame(start_secs=0)), (
        end,
        VADUserStoppedSpeakingFrame(stop_secs=0),
    )


async def test_the_watch_times_a_cut_in_and_the_agents_next_answer() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, no_reply_after_secs=30, clock=clock)
    values = await _watched(
        watch,
        clock,
        (0, BotStartedSpeakingFrame()),
        (2, BotStoppedSpeakingFrame()),
        *_line(3, 6),
        (6.6, BotStartedSpeakingFrame()),
        (7.4, VADUserStartedSpeakingFrame(start_secs=0)),
        (7.9, BotStoppedSpeakingFrame()),
        (9.9, VADUserStoppedSpeakingFrame(stop_secs=0)),
        (10.5, LLMFullResponseStartFrame()),
        (11.1, BotStartedSpeakingFrame()),
    )
    assert watch.answering.is_set() and not over.is_set()
    assert values == {
        "cut_in.happened": True,
        "cut_in.after_agent_audio_secs": pytest.approx(0.8),
        "cut_in.agent_stopped_secs": pytest.approx(0.5),
        "cut_in.replied": True,
        "cut_in.reply_secs": pytest.approx(1.2),
    }
    await _watched(watch, clock, (13, LLMFullResponseEndFrame()), (14, BotStoppedSpeakingFrame()))
    assert over.is_set()
    watch.close()


async def test_the_greeting_and_a_line_the_agent_waited_for_are_not_a_cut_in() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, no_reply_after_secs=30, clock=clock)
    values = await _watched(
        watch,
        clock,
        (0, BotStartedSpeakingFrame()),
        (1, VADUserStartedSpeakingFrame(start_secs=0)),
        (2, BotStoppedSpeakingFrame()),
        (3, VADUserStoppedSpeakingFrame(stop_secs=0)),
        (4, BotStartedSpeakingFrame()),
        (6, BotStoppedSpeakingFrame()),
        *_line(8, 9),
        (10, BotStartedSpeakingFrame()),
    )
    assert values == {"cut_in.happened": False}
    assert not over.is_set()


async def test_an_agent_that_never_answers_again_ends_the_call_at_the_deadline() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, no_reply_after_secs=0.05, clock=clock)
    values = await _watched(
        watch,
        clock,
        *_line(0, 1),
        (2, BotStartedSpeakingFrame()),
        (2.4, VADUserStartedSpeakingFrame(start_secs=0)),
        (2.6, BotStoppedSpeakingFrame()),
        (4, VADUserStoppedSpeakingFrame(stop_secs=0)),
    )
    assert values["cut_in.replied"] is False and "cut_in.reply_secs" not in values
    assert not over.is_set()
    await asyncio.wait_for(over.wait(), 1)


async def test_an_agent_that_talks_through_the_cut_in_is_told_apart() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, clock=clock)
    values = await _watched(
        watch, clock, *_line(0, 1), (2, BotStartedSpeakingFrame()), *_line(2.4, 4)
    )
    assert values["cut_in.happened"] is True
    assert "cut_in.agent_stopped_secs" not in values and values["cut_in.replied"] is False
    await asyncio.sleep(0)
    assert not over.is_set()


async def test_a_triggered_cut_in_is_the_callers_first_line_after_it_is_armed() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, triggered=True, clock=clock)
    start = (*_line(0, 1), (2, BotStartedSpeakingFrame()))
    assert await _watched(watch, clock, *start, *_line(2.2, 3)) == {"cut_in.happened": False}
    watch.arm()
    values = await _watched(watch, clock, (3.5, VADUserStartedSpeakingFrame(start_secs=0)))
    assert values["cut_in.after_agent_audio_secs"] == pytest.approx(1.5)


async def test_a_caller_who_never_cuts_in_ends_the_call_at_the_deadline() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, triggered=True, no_reply_after_secs=0.05, clock=clock)
    await _watched(watch, clock, *_line(0, 1), (2, BotStartedSpeakingFrame()))
    watch.arm()
    await asyncio.wait_for(over.wait(), 1)
    assert watch.values() == {"cut_in.happened": False}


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
    assert "CallerAudioGate" in kinds and "LastWordWatch" not in kinds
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


def _cut_into() -> tuple[tuple[float, Frame], ...]:
    return (
        (0, BotStartedSpeakingFrame()),
        (2, BotStoppedSpeakingFrame()),
        *_line(3, 6),
        (6.6, BotStartedSpeakingFrame()),
        (7.4, VADUserStartedSpeakingFrame(start_secs=0)),
        (7.9, BotStoppedSpeakingFrame()),
    )


async def test_the_old_answer_picking_up_after_a_pause_is_not_a_reply() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, no_reply_after_secs=0.01, clock=clock)
    values = await _watched(
        watch,
        clock,
        *_cut_into(),
        (8.3, BotStartedSpeakingFrame()),
        (9.9, VADUserStoppedSpeakingFrame(stop_secs=0)),
    )
    assert values["cut_in.replied"] is False
    await asyncio.wait_for(over.wait(), timeout=1)
    watch.close()


async def test_a_reply_counts_when_the_new_response_is_reported_after_its_audio() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, no_reply_after_secs=30, clock=clock)
    values = await _watched(
        watch,
        clock,
        *_cut_into(),
        (9.9, VADUserStoppedSpeakingFrame(stop_secs=0)),
        (11.1, BotStartedSpeakingFrame()),
        (11.3, LLMFullResponseStartFrame()),
    )
    assert values["cut_in.reply_secs"] == pytest.approx(1.2)
    watch.close()


async def test_a_reply_that_starts_before_the_caller_is_heard_to_stop_is_still_timed() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, no_reply_after_secs=30, clock=clock)
    values = await _watched(
        watch,
        clock,
        *_cut_into(),
        (10.0, LLMFullResponseStartFrame()),
        (10.1, BotStartedSpeakingFrame()),
        (10.2, VADUserStoppedSpeakingFrame(stop_secs=0.3)),
    )
    assert values["cut_in.replied"] is True
    assert values["cut_in.reply_secs"] == pytest.approx(0.2)
    watch.close()


async def test_a_new_response_after_the_old_answer_paused_waits_for_its_own_audio() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, no_reply_after_secs=30, clock=clock)
    steps = (
        *_cut_into(),
        (8.3, BotStartedSpeakingFrame()),
        (8.9, BotStoppedSpeakingFrame()),
        (9.9, VADUserStoppedSpeakingFrame(stop_secs=0)),
        (10.5, LLMFullResponseStartFrame()),
    )
    assert (await _watched(watch, clock, *steps))["cut_in.replied"] is False
    values = await _watched(watch, clock, (11.1, BotStartedSpeakingFrame()))
    assert values["cut_in.reply_secs"] == pytest.approx(1.2)
    watch.close()


async def test_a_disarmed_watch_takes_no_later_line_for_a_cut_in() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, triggered=True, no_reply_after_secs=30, clock=clock)
    await _watched(
        watch, clock, (0, BotStartedSpeakingFrame()), (2, BotStoppedSpeakingFrame()), *_line(3, 6)
    )
    await _watched(watch, clock, (6.6, BotStartedSpeakingFrame()))
    watch.arm()
    watch.disarm()
    values = await _watched(watch, clock, (9, BotStoppedSpeakingFrame()), *_line(10, 12))
    assert values == {"cut_in.happened": False}


async def test_a_line_after_the_agent_finished_reports_no_time_to_stop() -> None:
    clock, over = _Clock(), asyncio.Event()
    watch = CutInWatch(over, triggered=True, no_reply_after_secs=30, clock=clock)
    await _watched(
        watch, clock, (0, BotStartedSpeakingFrame()), (2, BotStoppedSpeakingFrame()), *_line(3, 6)
    )
    await _watched(watch, clock, (6.6, BotStartedSpeakingFrame()), (7, BotStoppedSpeakingFrame()))
    watch.arm()
    values = await _watched(watch, clock, (9, VADUserStartedSpeakingFrame(start_secs=0)))
    assert values["cut_in.happened"] is True and "cut_in.agent_stopped_secs" not in values
    watch.close()
