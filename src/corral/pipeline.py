# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""What sits between the transport's input and output, in order."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from loguru import logger
from openai.types.chat import ChatCompletionDeveloperMessageParam
from opentelemetry.trace import Tracer
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams
from pipecat.audio.vad.vad_controller import VADController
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
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessor,
    FrameProcessorSetup,
)
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_start.min_words_user_turn_start_strategy import (
    MinWordsUserTurnStartStrategy,
)
from pipecat.turns.user_stop.turn_analyzer_user_turn_stop_strategy import (
    TurnAnalyzerUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies, UserTurnStrategies

from corral.agent import Agent
from corral.call_settings import CallSettings, CutIn
from corral.config import (
    IDLE_TIMEOUT_SECS,
    IN_SAMPLE_RATE_HZ,
    INTERRUPT_MIN_WORDS,
    OUT_SAMPLE_RATE_HZ,
    VAD_STOP_SECS,
    Settings,
)
from corral.environment import JsonEnvironment, Tool
from corral.models import CascadeServices, NativeService, resolve
from corral.observer import TurnLatencyObserver, models_by_modality
from corral.scenarios import load_call_settings, load_environment, scenario_names
from corral.tool_checks import CHARACTER_ERROR_RATE, character_error_rates, shown_values
from corral.transcript import Heard, TranscriptRecorder

OPENING_CUE = "The caller is on the line. Open the call the way your instructions say."
CALL_SPAN_NAME = "call"
CUT_IN_SPAN_NAME = "cut_in"
ONSET_PADDING_SECS = 0.3


def silero() -> SileroVADAnalyzer:
    return SileroVADAnalyzer(params=VADParams(stop_secs=VAD_STOP_SECS))


def context_aggregators(
    tools: Sequence[FunctionSchema] = (), *, native: bool = False, reports_turn_end: bool = True
) -> LLMContextAggregatorPair:
    """The conversation context and, for a cascade, the turn-taking the agent pins around it.

    The system prompt is not here; it rides on the LLM service's Settings so
    Pipecat composes it with its own instructions. The tools are, so every
    request offers them. Silero decides when the caller is speaking; smart-turn
    decides when a pause is the end of the turn rather than a breath. Both are
    local models shipped with Pipecat, so the cascade's endpointing is the same
    on every machine. While the agent is speaking, the caller has to say
    ``interrupt_min_words`` before it yields, so a backchannel does not cut it off.

    A native model does its own turn-taking, so its aggregator has none of ours. One that
    doesn't report turn ends proposes them from its transcript and is never interrupted.
    """
    context = LLMContext(tools=list(tools)) if tools else LLMContext()
    if native and not reports_turn_end:
        external = ExternalUserTurnStrategies(enable_interruptions=False)
        return LLMContextAggregatorPair(
            context, user_params=LLMUserAggregatorParams(user_turn_strategies=external)
        )
    if native:
        return LLMContextAggregatorPair(context)
    return LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=silero(),
            user_turn_strategies=UserTurnStrategies(
                start=[MinWordsUserTurnStartStrategy(min_words=INTERRUPT_MIN_WORDS)],
                stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())],
            ),
        ),
    )


def cascade_processors(
    stt: FrameProcessor,
    llm: FrameProcessor,
    tts: FrameProcessor,
    aggregators: LLMContextAggregatorPair,
) -> list[FrameProcessor]:
    """Between transport input and output: transcribe, accumulate, generate, synthesize.

    The assistant-side aggregator is not here; it belongs after the transport's
    output so it records what was actually said, and the caller places it.
    """
    return [stt, aggregators.user(), llm, tts]


class LastWordWatch(FrameProcessor):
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


class CallerAudioGate(LastWordWatch):
    """A LastWordWatch that stops passing the caller's audio on once they have been quiet for
    ``stop_after_secs``, the way an app that only sends speech does, so the model gets no
    more silence to wait in. Quiet is counted in audio, not on the clock.

    The audio passes again when the caller speaks. Silero takes a moment to hear that, so
    the last stretch held back goes first and the line keeps its first word.
    """

    def __init__(self, analyzer: VADAnalyzer, stop_after_secs: float) -> None:
        super().__init__(analyzer)
        self._stop_after_secs = stop_after_secs
        self._kept_secs = analyzer.params.start_secs + ONSET_PADDING_SECS
        self._quiet_secs: float | None = None
        self._held: deque[InputAudioRawFrame] = deque()
        self._held_secs = 0.0

    async def _pass_on(self, frame: Frame, direction: FrameDirection) -> None:
        if not isinstance(frame, InputAudioRawFrame) or self._quiet_secs is None:
            await self.push_frame(frame, direction)
            return
        if self._quiet_secs < self._stop_after_secs:
            await self.push_frame(frame, direction)
        else:
            self._held.append(frame)
            self._held_secs += _secs(frame)
            while self._held_secs - _secs(self._held[0]) >= self._kept_secs:
                self._held_secs -= _secs(self._held.popleft())
        self._quiet_secs += _secs(frame)

    async def _started(self, _controller: VADController) -> None:
        self._quiet_secs = None
        held, self._held, self._held_secs = self._held, deque(), 0.0
        for frame in held:
            await self.push_frame(frame)
        await super()._started(_controller)

    async def _stopped(self, _controller: VADController) -> None:
        self._quiet_secs = self._analyzer.params.stop_secs
        await super()._stopped(_controller)


def _secs(frame: InputAudioRawFrame) -> float:
    return len(frame.audio) / (2 * frame.num_channels * frame.sample_rate)


class LastLineWatch(BaseObserver):
    """Sets ``over`` once a tool that ends the call has returned and the agent has said
    its next line, start to finish: the model has finished the answer it began after the
    tool returned, and that answer has stopped playing. A pause in the audio isn't the end
    of the line while the model is still answering."""

    def __init__(self, ending_tools: frozenset[str], over: asyncio.Event) -> None:
        super().__init__()
        self._ending_tools = ending_tools
        self._over = over
        self._returned = False
        self._answering = False
        self._answered = False
        self._spoke = False
        self._speaking = False

    async def on_push_frame(self, data: FramePushed) -> None:
        if not data.first_push:
            return
        match data.frame:
            case FunctionCallResultFrame(function_name=name) if name in self._ending_tools:
                self._returned = True
            case LLMFullResponseStartFrame() if self._returned:
                self._answering = True
            case LLMFullResponseEndFrame() if self._answering:
                self._answered = True
            case BotStartedSpeakingFrame() if self._returned:
                self._spoke = self._speaking = True
            case BotStoppedSpeakingFrame():
                self._speaking = False
        if self._answered and self._spoke and not self._speaking:
            self._over.set()


class CutInWatch(BaseObserver):
    """Times a caller's line that cuts into the agent's first answer, and what the agent
    does next. It only watches: nothing here stops the agent or asks it to answer.

    The first answer is the agent's first audio after the caller has said a line, so the
    greeting doesn't count. ``answering`` is set when it starts. The cut-in is the caller's
    next line after ``arm``, or, when nobody arms it, their first line that starts while
    the agent is speaking. A reply is the agent's audio after it has stopped for the cut-in,
    once the model has started a new response: the old answer picking up after a pause isn't
    one.

    With ``no_reply_after_secs``, ``over`` is set once the reply has finished, or that long
    after the caller's line when no reply has started, or that long after ``arm`` when the
    caller never cut in.
    """

    def __init__(
        self,
        over: asyncio.Event,
        *,
        triggered: bool = False,
        no_reply_after_secs: float | None = None,
        clock: Callable[[], int] = time.time_ns,
    ) -> None:
        super().__init__()
        self.answering = asyncio.Event()
        self._over = over
        self._armed = not triggered
        self._needs_overlap = not triggered
        self._no_reply_after_secs = no_reply_after_secs
        self._clock = clock
        self._caller_lines = 0
        self._speaking = False
        self._last_stop: int | None = None
        self._answer_start: int | None = None
        self._cut_in_start: int | None = None
        self._cut_in_end: int | None = None
        self._agent_stopped: int | None = None
        self._resumed: int | None = None
        self._reply_start: int | None = None
        self._generating = False
        self._answered = False
        self._deadline: asyncio.TimerHandle | None = None

    def arm(self) -> None:
        self._armed = True
        self._wait_for_reply(self._no_reply_after_secs)

    def disarm(self) -> None:
        """The caller wasn't asked to cut in after all, so no later line is one."""
        self._armed = False
        self.close()

    def _wait_for_reply(self, secs: float | None) -> None:
        self.close()
        if secs is not None:
            self._deadline = asyncio.get_running_loop().call_later(max(0.0, secs), self._no_reply)

    def close(self) -> None:
        if self._deadline is not None:
            self._deadline.cancel()
            self._deadline = None

    async def on_push_frame(self, data: FramePushed) -> None:
        if not data.first_push:
            return
        now = self._clock()
        match data.frame:
            case VADUserStartedSpeakingFrame(start_secs=secs):
                self._caller_started(now - int(secs * 1e9))
            case VADUserStoppedSpeakingFrame(stop_secs=secs):
                self._caller_stopped(now - int(secs * 1e9), secs)
            case BotStartedSpeakingFrame():
                self._speaking = True
                if self._answer_start is None and self._caller_lines:
                    self._answer_start = now
                    self.answering.set()
                elif self._agent_stopped is not None and self._reply_start is None:
                    self._resumed = now
                    self._confirm_reply()
            case BotStoppedSpeakingFrame():
                self._speaking = False
                self._last_stop = now
                if self._reply_start is None:
                    self._resumed = None
                if self._cut_in_start is not None and self._agent_stopped is None:
                    self._agent_stopped = now
            case LLMFullResponseStartFrame() if self._cut_in_start is not None:
                self._generating = True
                self._confirm_reply()
            case LLMFullResponseEndFrame() if self._generating:
                self._answered = True
        replied = self._reply_start is not None and self._answered and not self._speaking
        if replied and self._no_reply_after_secs is not None:
            self._over.set()

    def _confirm_reply(self) -> None:
        if self._reply_start is None and self._generating and self._resumed is not None:
            self._reply_start = self._resumed
            self.close()
            logger.info("The agent answered again after the cut-in")

    def _caller_started(self, at: int) -> None:
        if self._cut_in_start is not None:
            if self._reply_start is None:
                self._cut_in_end = None
                self.close()
            return
        over_the_agent = self._speaking or (self._last_stop is not None and self._last_stop >= at)
        if self._answer_start is None or not self._armed:
            return
        if over_the_agent or not self._needs_overlap:
            self._cut_in_start = at
            self.close()
            if not self._speaking:
                self._agent_stopped = self._last_stop
            into = (at - self._answer_start) / 1e9
            logger.info(f"The caller cut in {into:.1f} s into the agent's answer")

    def _caller_stopped(self, at: int, heard_after_secs: float) -> None:
        if self._cut_in_start is None:
            self._caller_lines += 1
            return
        if self._cut_in_end is not None:
            return
        self._cut_in_end = at
        if self._reply_start is None and self._no_reply_after_secs is not None:
            self._wait_for_reply(self._no_reply_after_secs - heard_after_secs)

    def _no_reply(self) -> None:
        self._deadline = None
        if self._reply_start is None:
            what = "no answer after the cut-in" if self._cut_in_start else "the caller never cut in"
            logger.info(f"Ending the call: {what}")
            self._over.set()

    def values(self) -> dict[str, float | bool]:
        """What happened, for the ``cut_in`` span: whether the caller cut in and how far into
        the answer, how long the agent took to stop, and whether and when it answered again,
        counted from the end of the caller's line."""
        if self._cut_in_start is None or self._answer_start is None:
            return {"cut_in.happened": False}
        values: dict[str, float | bool] = {
            "cut_in.happened": True,
            "cut_in.after_agent_audio_secs": (self._cut_in_start - self._answer_start) / 1e9,
            "cut_in.replied": self._reply_start is not None,
        }
        if self._agent_stopped is not None and self._agent_stopped >= self._cut_in_start:
            values["cut_in.agent_stopped_secs"] = (self._agent_stopped - self._cut_in_start) / 1e9
        if self._reply_start is not None and self._cut_in_end is not None:
            values["cut_in.reply_secs"] = (self._reply_start - self._cut_in_end) / 1e9
        return values


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: Any


@dataclass(frozen=True)
class Call:
    worker: PipelineWorker
    observer: TurnLatencyObserver
    tool_calls: list[ToolCall] | None
    expected: dict[str, dict[str, str]] = field(default_factory=dict)
    over: asyncio.Event = field(default_factory=asyncio.Event)
    cut_in: CutIn | None = None
    cut_in_watch: CutInWatch | None = None

    def character_error_rates(self) -> dict[str, float]:
        """``<tool>.<argument>`` to its character error rate so far; empty with no checks."""
        return character_error_rates(self.expected, self.tool_calls or [])

    def shown_values(self) -> dict[str, str]:
        """``<tool>.<argument>.expected`` and ``.heard`` for each rate; empty with no checks."""
        return shown_values(self.expected, self.tool_calls or [])


def tool_handler(
    tool: Tool, log: list[ToolCall]
) -> Callable[[FunctionCallParams], Awaitable[None]]:
    """What Pipecat calls. Runs the scenario's handler and hands the LLM the result.

    A handler that raises doesn't end the call: the LLM gets the error as the
    result, the way a real backend would answer, and carries on.
    """

    async def handle(params: FunctionCallParams) -> None:
        arguments = dict(params.arguments)
        try:
            result = await tool.handler(arguments)
        except Exception as error:  # noqa: BLE001
            logger.warning(f"{tool.schema.name} failed: {error!r}")
            result = {"error": f"{type(error).__name__}: {error}"}
        log.append(ToolCall(tool.schema.name, arguments, result))
        await params.result_callback(result)

    return handle


def _register(processor: FrameProcessor, tools: Sequence[Tool], log: list[ToolCall]) -> None:
    """Put the scenario's tools on the service that answers, which has to be an LLM service."""
    if not tools:
        return
    if not isinstance(processor, LLMService):
        raise TypeError(f"{processor} is not an LLM service, so it can't take tools")
    for tool in tools:
        processor.register_function(tool.schema.name, tool_handler(tool, log))


async def build_call(
    agent: Agent,
    transport: BaseTransport,
    settings: Settings,
    *,
    test_case: str | None = None,
    attributes: Mapping[str, Any] | None = None,
    tracer: Tracer | None = None,
    conversation_id: str | None = None,
    heard: Heard | None = None,
    triggers_cut_in: bool = False,
) -> Call:
    """One call on any transport: services, backend, pipeline, observer and the greeting.

    Talk and benchmark both build their call here, so a change to how a call works
    reaches both and their latency numbers stay comparable. A scenario with
    tools gets a fresh backend seeded for the test case. An agent from the assets
    has its test cases named by the manifest, so one without tools has nothing to
    seed and takes whichever is on the line. The tools go on the
    LLM, or on the native model, which is one. The backend is cleaned up when the
    pipeline finishes.

    A scenario's call.json sets conditions around the agent; see ``corral.call_settings``.
    ``triggers_cut_in`` says the caller will be asked to cut in, so the watch waits for that.
    """
    services = resolve(agent.stack, agent.system_prompt, settings)
    conditions = (
        CallSettings.model_validate_json(agent.call_file)
        if agent.call_file is not None
        else load_call_settings(agent.scenario)
    )
    caller_audio = conditions.caller_audio if conditions else None
    if caller_audio is not None and not isinstance(services, NativeService):
        raise ValueError(f"{agent.scenario}'s caller_audio is for a native model, not a cascade")
    environment = (
        JsonEnvironment.parse(agent.tools_file)
        if agent.tools_file is not None
        else load_environment(agent.scenario)
    )
    log: list[ToolCall] = []
    if environment is None:
        if test_case is not None and agent.scenario in scenario_names():
            raise ValueError(f"{agent.scenario} has no tools, so there is no test case to seed")
        handlers: list[Tool] = []
    else:
        await environment.start(test_case)
        handlers = list(environment.tools)
    reports_turn_end = not isinstance(services, NativeService) or services.reports_turn_end
    aggregators = context_aggregators(
        [tool.schema for tool in handlers],
        native=isinstance(services, NativeService),
        reports_turn_end=reports_turn_end,
    )
    tags = {**(attributes or {}), "agent": agent.slug, "digest": agent.digest}
    stages = models_by_modality(agent)
    match services:
        case CascadeServices(stt, llm, tts):
            _register(llm, handlers, log)
            middle = cascade_processors(stt, llm, tts, aggregators)
            observer = TurnLatencyObserver(
                attributes=tags, models=stages, stt=stt, llm=llm, tts=tts, tracer=tracer
            )
        case NativeService(model):
            _register(model, handlers, log)
            last_word = (
                CallerAudioGate(silero(), caller_audio.stop_after_caller_secs)
                if caller_audio is not None
                else LastWordWatch(silero())
            )
            middle = [last_word, aggregators.user(), model]
            observer = TurnLatencyObserver(
                attributes=tags,
                models=stages,
                llm=model,
                tracer=tracer,
                native=True,
                reports_turn_end=reports_turn_end,
            )
    transcript = (
        TranscriptRecorder(tracer, heard=heard) if tracer is not None or heard is not None else None
    )
    over = asyncio.Event()
    ending_tools = frozenset(tool.schema.name for tool in handlers if tool.ends_call)
    last_line = [LastLineWatch(ending_tools, over)] if ending_tools else []
    cut_in = conditions.cut_in if conditions else None
    end_call = conditions.end_call if conditions else None
    cut_in_watch = (
        CutInWatch(
            over,
            triggered=triggers_cut_in,
            no_reply_after_secs=end_call.no_reply_after_secs if end_call else None,
        )
        if cut_in is not None
        else None
    )
    worker = PipelineWorker(
        Pipeline([transport.input(), *middle, transport.output(), aggregators.assistant()]),
        params=PipelineParams(
            audio_in_sample_rate=IN_SAMPLE_RATE_HZ,
            audio_out_sample_rate=OUT_SAMPLE_RATE_HZ,
            enable_metrics=True,
        ),
        conversation_id=conversation_id,
        enable_rtvi=False,
        observers=[
            observer,
            *([transcript] if transcript else []),
            *last_line,
            *([cut_in_watch] if cut_in_watch else []),
        ],
        processor_unusable_policy=ProcessorUnusablePolicy.CANCEL,
        idle_timeout_secs=IDLE_TIMEOUT_SECS,
    )

    @worker.event_handler("on_pipeline_started")
    async def _greet(started: PipelineWorker, _frame: Frame) -> None:
        if isinstance(services, NativeService) and services.waits_for_cue:
            cue: ChatCompletionDeveloperMessageParam = {"role": "developer", "content": OPENING_CUE}
            await started.queue_frame(LLMMessagesAppendFrame([cue], run_llm=True))
        else:
            await started.queue_frame(LLMRunFrame())

    opened_ns: int | None = None

    @worker.event_handler("on_pipeline_started")
    async def _open(_worker: PipelineWorker, _frame: Frame) -> None:
        nonlocal opened_ns
        opened_ns = time.time_ns()

    expected = {t.schema.name: t.character_error_rate for t in handlers if t.character_error_rate}
    call = Call(
        worker, observer, log if environment else None, expected, over, cut_in, cut_in_watch
    )

    @worker.event_handler("on_pipeline_finished")
    async def _finish(_worker: PipelineWorker, _frame: Frame) -> None:
        if transcript is not None:
            transcript.finish()
        if environment is not None:
            await environment.finish()
        if tracer is not None and expected:
            values: dict[str, float | str] = {**call.character_error_rates(), **call.shown_values()}
            tracer.start_span(CHARACTER_ERROR_RATE, attributes={**tags, **values}).end()
        if cut_in_watch is not None:
            cut_in_watch.close()
            if tracer is not None:
                timed = {**tags, **cut_in_watch.values()}
                tracer.start_span(CUT_IN_SPAN_NAME, attributes=timed).end()
        if tracer is not None and opened_ns is not None:
            tracer.start_span(CALL_SPAN_NAME, start_time=opened_ns, attributes=tags).end()

    return call
