# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""One ``turn_latency`` span per answered turn, with ``stt_latency``, ``llm`` and ``tts`` under it.

We grab the time at these moments:

- ``vad_stop``: Silero hears enough silence and Pipecat asks the STT to finalize
- ``stt_done``: the STT confirms the transcript is final
- ``vad_done``: smart-turn agrees the caller is done
- ``llm_start``: the LLM request goes out
- ``llm_first_token``: the model says its first word
- ``tts_start``: the first text goes to the TTS
- ``tts_first_audio``: we have the first bit of synthesized audio
- ``audio_start``: we send the first audio chunk back to Coval

Latency is from when the caller stopped to ``tts_first_audio``. The caller stopped at
``vad_stop`` minus Silero's silence window, on our clock, the same locally and on Coval.
When Silero never hears the caller at all, smart-turn's stop stands in and the turn is
flagged ``silero_missed``. Nothing asked the STT to finalize, so there is no ``stt`` stage.

Each stage is measured at its own request boundary, so it's the provider's time and
nothing else: ``stt`` is ``vad_stop`` to ``stt_done``, ``llm`` is ``llm_start`` to
``llm_first_token``, ``tts`` is ``tts_start`` to ``tts_first_audio``. Pipecat times the
LLM and TTS requests itself and reports them in a metrics frame; the start moments are
worked back from those. The stages don't add up to the latency. What's left over is
turn-taking and plumbing, which is ours.

A turn where the model calls a tool makes two LLM requests with the tool in between, so
its LLM time is split: ``llm`` ends at the tool call, ``tool`` is the handler running,
and ``llm_second`` is the request after the result up to its first token. Each tool call
is also an ``llm_tool_call`` span with the name, arguments and result, exported when the
result lands. A call the model makes after it has started answering is still a span,
but it falls outside the turn and is not in its stages or its ``tool_calls`` count.

A native model does its own turn-taking, so its turn has ``endpointing``, the caller's
last word to the moment the vendor said the caller was done, and ``model``, that moment
to the first audio. Endpointing is negative when the model answered before Silero
thought the caller was done, and missing when the vendor never says.
A model that streams silence has its first audio at its first frame that isn't silent.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from typing import Any

from loguru import logger
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Tracer
from pipecat.audio.turn.smart_turn.base_smart_turn import STOP_SECS as SMART_TURN_STOP_SECS
from pipecat.audio.utils import is_silence
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InterruptionFrame,
    LLMTextFrame,
    MetricsFrame,
    SpeechOutputAudioRawFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from corral.agent import Agent
from corral.config import Settings
from corral.models import Model, Native

SPAN_NAME = "turn_latency"
TOOL_SPAN_NAME = "llm_tool_call"
# Coval reads a span named ``stt`` as a line of the transcript, so the STT stage goes by another.
STAGE_SPAN_NAMES = {"stt": "stt_latency"}
SERVICE_NAME = "coval-bench-s2s-agent"
EXPORT_TIMEOUT_SECS = 30

ModelsByModality = Mapping[str, Mapping[str, str]]


def _ms(later: int, earlier: int) -> float:
    """Milliseconds from one unix-ns moment to another."""
    return (later - earlier) / 1e6


def _ttfb_ns(reports: list[Any]) -> int | None:
    """How long Pipecat says the request took, if this metrics frame carries that."""
    for report in reports:
        if isinstance(report, TTFBMetricsData):
            return int(report.value * 1e9)
    return None


@dataclasses.dataclass
class ToolCallSpan:
    """One tool call the model made this turn: what it asked, what it got, and when."""

    name: str
    arguments: Any
    start: int
    end: int | None = None
    result: Any = None
    error: str | None = None

    def attributes(self) -> dict[str, Any]:
        attributes = {
            "function.name": self.name,
            "function.arguments": json.dumps(self.arguments, default=str),
            "function.result": json.dumps(self.result, default=str),
        }
        if self.error is not None:
            attributes["function.error"] = self.error
        return attributes


@dataclasses.dataclass
class Moments:
    """When each moment happened this turn, in unix ns."""

    vad_stop: int | None = None
    stt_done: int | None = None
    vad_done: int | None = None
    llm_start: int | None = None
    llm_first_token: int | None = None
    llm_second_start: int | None = None
    llm_second_first_token: int | None = None
    tts_start: int | None = None
    tts_first_audio: int | None = None
    audio_start: int | None = None
    vad_stop_secs: float = 0.0
    tools: dict[str, ToolCallSpan] = dataclasses.field(default_factory=dict)
    native: bool = False

    @property
    def tools_done(self) -> bool:
        """The model called at least one tool and every one has answered."""
        return bool(self.tools) and all(tool.end is not None for tool in self.tools.values())

    @property
    def caller_stopped(self) -> int | None:
        """Silero firing minus its silence window, or smart-turn if Silero never fired."""
        if self.vad_stop is not None:
            return self.vad_stop - int(self.vad_stop_secs * 1e9)
        return self.vad_done

    def unix_ms_attributes(self) -> dict[str, float]:
        """``s2s.<moment>.unix_ms`` for each moment we saw."""
        return {
            f"s2s.{field.name}.unix_ms": value / 1e6
            for field in dataclasses.fields(self)
            if isinstance(value := getattr(self, field.name), int)
        }

    def stages(self) -> dict[str, tuple[int, int]]:
        """Start and end of each stage we have both ends of, in unix ns."""
        tools = list(self.tools.values())
        tool = (tools[0].start, tools[-1].end) if self.tools_done else (None, None)
        pairs: dict[str, tuple[int | None, int | None]]
        if self.native:
            # The model stage ends at the first audio, or at the tool call if that came first.
            first_answer = self.tts_first_audio
            if tools and (first_answer is None or first_answer > tools[0].start):
                first_answer = tools[0].start
            silero_heard = self.caller_stopped if self.vad_stop is not None else None
            vendor_heard = self.vad_done
            pairs = {
                "endpointing": (silero_heard, vendor_heard),
                "model": (vendor_heard or silero_heard, first_answer),
                "tool": tool,
                "model_second": (self.llm_second_start, self.llm_second_first_token),
            }
        else:
            pairs = {
                "stt": (self.vad_stop, self.stt_done),
                "llm": (self.llm_start, self.llm_first_token or (tool[0] if tools else None)),
                "tool": tool,
                "llm_second": (self.llm_second_start, self.llm_second_first_token),
                "tts": (self.tts_start, self.tts_first_audio),
            }
        return {
            name: (start, end)
            for name, (start, end) in pairs.items()
            if start is not None and end is not None
        }

    def step_attributes(self) -> dict[str, float]:
        """The headline, transport and each stage as ``s2s.turn_latency.*_ms``."""
        stopped, tts, out = self.caller_stopped, self.tts_first_audio, self.audio_start
        if stopped is None or tts is None or out is None:
            return {}
        steps = {
            "s2s.turn_latency_ms": _ms(tts, stopped),
            "s2s.turn_latency.transport_ms": _ms(out, tts),
        }
        for name, (start, end) in self.stages().items():
            steps[f"s2s.turn_latency.{name}_ms"] = _ms(end, start)
        return steps

    @property
    def silero_missed(self) -> bool:
        """Silero never heard the caller, so the turn starts where the endpointer stopped it:
        smart-turn's stop for a cascade, the vendor's for a native model."""
        return self.vad_stop is None

    @property
    def stt_timed_out(self) -> bool:
        """We asked the STT to finalize and it never confirmed. A native model has no STT."""
        return not self.native and self.vad_stop is not None and self.stt_done is None

    @property
    def smart_turn_timed_out(self) -> bool:
        """Smart-turn never said the caller was done; its silence fallback ended the turn."""
        if self.native or self.vad_stop is None or self.vad_done is None:
            return False
        return self.vad_done - self.vad_stop >= (SMART_TURN_STOP_SECS - self.vad_stop_secs) * 1e9


def _describe(number: int, moment: Moments, attributes: dict[str, Any]) -> str:
    """One line per turn in Pipecat's log, e.g. ``Turn 3: 1047 ms (stt 80, llm 539, tts 164)``."""
    parts = [f"{stage} {_ms(end, start):.0f}" for stage, (start, end) in moment.stages().items()]
    if moment.silero_missed:
        parts.insert(0, "silero missed")
    elif moment.stt_timed_out:
        parts.insert(0, "stt timed out")
    if moment.smart_turn_timed_out:
        parts.append("smart-turn timed out")
    latency = attributes["s2s.turn_latency_ms"]
    return f"Turn {number}: {latency:.0f} ms ({', '.join(parts)})"


def _tag(model: Model) -> dict[str, str]:
    return {"provider": model.provider, "model": model.name}


def models_by_modality(agent: Agent) -> dict[str, dict[str, str]]:
    """Provider and model per stage, for the child spans."""
    stack = agent.stack
    if isinstance(stack, Native):
        return {stage: _tag(stack.s2s) for stage in ("endpointing", "model", "model_second")}
    return {
        "stt": _tag(stack.stt),
        "llm": _tag(stack.llm),
        "llm_second": _tag(stack.llm),
        "tts": _tag(stack.tts),
    }


@contextlib.asynccontextmanager
async def tracing(settings: Settings, simulation_id: str) -> AsyncGenerator[Tracer | None]:
    """A tracer whose spans go to Coval under the simulation, flushed on the way out.
    None without a Coval key, since there is nothing to send them under."""
    key = settings.coval_api_key.get_secret_value() if settings.coval_api_key else ""
    if not key:
        yield None
        return
    provider = coval_trace_provider(key, settings.coval_api_base, simulation_id)
    try:
        yield provider.get_tracer(__name__)
    finally:
        await asyncio.to_thread(provider.shutdown)


def coval_trace_provider(api_key: str, api_base: str, simulation_id: str) -> TracerProvider:
    """Sends every span to one simulation. Shut it down after the call to flush."""
    exporter = OTLPSpanExporter(
        endpoint=f"{api_base}/traces",
        headers={"X-API-Key": api_key, "X-Simulation-Id": simulation_id},
        timeout=EXPORT_TIMEOUT_SECS,
    )
    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider


class TurnLatencyObserver(BaseObserver):
    def __init__(
        self,
        *,
        attributes: dict[str, Any],
        models: ModelsByModality | None = None,
        stt: FrameProcessor | None = None,
        llm: FrameProcessor | None = None,
        tts: FrameProcessor | None = None,
        tracer: Tracer | None = None,
        clock: Callable[[], int] = time.time_ns,
        native: bool = False,
        reports_turn_end: bool = True,
    ) -> None:
        """``native`` means one speech-to-speech service, handed in as ``llm``."""
        super().__init__()
        self._attributes = attributes
        self._models = models or {}
        self._stt, self._llm, self._tts = stt, llm, tts
        self._tracer = tracer
        self._clock = clock
        self._native = native
        self._reports_turn_end = reports_turn_end
        self._turn = 0
        self._moment = Moments(native=native)
        self._calls: dict[str, ToolCallSpan] = {}
        self.turns: list[dict[str, Any]] = []

    async def on_push_frame(self, data: FramePushed) -> None:
        """Stamp the clock as each frame first leaves the processor that made it."""
        if not data.first_push:
            return
        now = self._clock()
        moment = self._moment
        match data.frame:
            case VADUserStoppedSpeakingFrame(stop_secs=secs) if (
                moment.llm_first_token is None and moment.tts_first_audio is None
            ):
                moment.vad_stop = now
                moment.vad_stop_secs = secs
                moment.stt_done = None
                moment.llm_start = None
                moment.tts_start = None
                moment.tts_first_audio = None
            case UserStoppedSpeakingFrame() if self._reports_turn_end:
                moment.vad_done = now
            case MetricsFrame(data=reports) if moment.caller_stopped is not None:
                self._record_request(data.source, now, _ttfb_ns(reports))
            # The model only runs once the caller has stopped, so text or audio before
            # that is the previous answer still streaming. Ignore it.
            case LLMTextFrame() if moment.caller_stopped is not None:
                if moment.tools_done and moment.llm_second_start is not None:
                    if moment.llm_second_first_token is None:
                        moment.llm_second_first_token = now
                elif moment.llm_first_token is None and not moment.tools:
                    moment.llm_first_token = now
            # A tool call is its own span whenever it lands. It only shapes the turn's stages
            # when it came before the agent started answering; after that the turn is closed.
            case FunctionCallInProgressFrame(tool_call_id=call_id) if (
                data.direction == FrameDirection.DOWNSTREAM
            ):
                frame = data.frame
                tool = ToolCallSpan(frame.function_name, frame.arguments, now)
                self._calls[call_id] = tool
                if moment.caller_stopped is not None:
                    moment.tools[call_id] = tool
            case FunctionCallResultFrame(tool_call_id=call_id) if (
                call_id in self._calls and data.direction == FrameDirection.DOWNSTREAM
            ):
                tool = self._calls.pop(call_id)
                tool.end, tool.result, tool.error = now, data.frame.result, data.frame.error
                if self._tracer is not None:
                    span = self._tracer.start_span(
                        TOOL_SPAN_NAME, start_time=tool.start, attributes=tool.attributes()
                    )
                    span.end(end_time=now)
            case TTSAudioRawFrame() if (
                moment.caller_stopped is not None and moment.tts_first_audio is None
            ):
                moment.tts_first_audio = now
            case SpeechOutputAudioRawFrame(audio=audio) if (
                moment.caller_stopped is not None
                and moment.tts_first_audio is None
                and not is_silence(audio)
            ):
                moment.tts_first_audio = now
            case InterruptionFrame():
                self._moment = Moments(native=self._native)
            case BotStartedSpeakingFrame():
                moment.audio_start = now
                if moment.caller_stopped is not None and moment.tts_first_audio is not None:
                    self._emit(moment, start=moment.caller_stopped, end=now)
                self._moment = Moments(native=self._native)

    def _record_request(self, source: FrameProcessor, now: int, ttfb_ns: int | None) -> None:
        """A service just got its first byte back; Pipecat says how long the request took."""
        moment = self._moment
        if ttfb_ns is None:
            return
        if source is self._stt and moment.stt_done is None:
            moment.stt_done = now
        elif source is self._llm and moment.tools_done:
            # Checked first: a native model may call a tool before reporting any request.
            moment.llm_second_start = now - ttfb_ns
        elif source is self._llm and moment.llm_start is None:
            moment.llm_start = now - ttfb_ns
        elif source is self._tts and moment.tts_start is None:
            moment.tts_start = now - ttfb_ns

    def _emit(self, moment: Moments, *, start: int, end: int) -> None:
        """One answered turn: log it, keep it for the summary, and export it if we're tracing."""
        self._turn += 1
        attributes: dict[str, Any] = {
            **self._attributes,
            "s2s.turn.number": self._turn,
            "s2s.turn.tool_calls": len(moment.tools),
            "s2s.turn_latency.silero_missed": moment.silero_missed,
            **moment.unix_ms_attributes(),
            **moment.step_attributes(),
        }
        if not moment.native:
            attributes["s2s.turn_latency.stt_timed_out"] = moment.stt_timed_out
            attributes["s2s.turn_latency.smart_turn_timed_out"] = moment.smart_turn_timed_out
        self.turns.append(attributes)
        level = "WARNING" if moment.silero_missed or moment.stt_timed_out else "INFO"
        label = f"Turn {self._turn}:"
        detail = _describe(self._turn, moment, attributes).removeprefix(label)
        logger.opt(colors=True).log(level, f"<magenta>{label}</magenta>{detail}")
        if self._tracer is not None:
            self._export(self._tracer, moment, attributes, start=start, end=end)

    def _export(
        self, tracer: Tracer, moment: Moments, attributes: dict[str, Any], *, start: int, end: int
    ) -> None:
        """The turn span with a child per stage we have both ends of."""
        turn = tracer.start_span(SPAN_NAME, start_time=start, attributes=attributes)
        inside = trace.set_span_in_context(turn)
        for stage, (stage_start, stage_end) in moment.stages().items():
            child = tracer.start_span(
                STAGE_SPAN_NAMES.get(stage, stage),
                context=inside,
                start_time=stage_start,
                attributes=self._models.get(stage),
            )
            child.end(end_time=stage_end)
        turn.end(end_time=end)
