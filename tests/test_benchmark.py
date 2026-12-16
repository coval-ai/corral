# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import date, datetime
from functools import partial
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import httpx
import pytest
from coval_agent_sdk import AudioConnection, CovalVoiceClient
from coval_agent_sdk.errors import CovalError
from pipecat.frames.frames import Frame, InputAudioRawFrame, OutputAudioRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from corral import benchmark
from corral.agent import Agent, load_cascade_agent, load_native_agent
from corral.assets import resolve
from corral.call_settings import CutIn
from corral.config import Settings
from corral.coval_api import CovalClient
from corral.coval_sdk import SDK_SAMPLE_RATE_HZ, CovalSdkTransport
from corral.pipeline import Call
from corral.scenarios import Suite, require_suite
from corral.suite import SuiteIds, WorkspaceChoice
from corral.watchers import CutInWatch

REFERENCE = ("deepgram/nova-3", "openai/gpt-4.1", "elevenlabs/eleven_flash_v2")
CHUNK = SDK_SAMPLE_RATE_HZ * 2 * 40 // 1000


class _Echo(FrameProcessor):
    """Stands in for the whole cascade: sends the caller's audio straight back out."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            frame = OutputAudioRawFrame(
                audio=frame.audio, sample_rate=frame.sample_rate, num_channels=frame.num_channels
            )
        await self.push_frame(frame, direction)


class _Connection:
    """Stands in for the SDK's connection: two chunks of caller audio, then the call ends."""

    simulation_id = "S1"

    def __init__(
        self, hangs_up: bool = True, takes_hangups: bool = True, hangs_up_when_asked: bool = False
    ) -> None:
        self.closed = False
        self.asked = asyncio.Event()
        self.hangs_up_when_asked = hangs_up_when_asked
        self.hangups: list[str | None] = []
        self.spoken: list[str | None] = []
        self.takes_hangups = takes_hangups
        self.sent = bytearray()
        self.enough = asyncio.Event()
        self.hangs_up = hangs_up

    async def wait_closed(self) -> None:
        if self.hangs_up_when_asked:
            await self.asked.wait()
        else:
            await self.enough.wait()
            if not self.hangs_up:
                await asyncio.Event().wait()
        self.closed = True

    async def receive_audio(self) -> AsyncIterator[bytes]:
        yield bytes(range(256)) * (CHUNK // 256)
        yield bytes(reversed(range(256))) * (CHUNK // 256)

    async def send_audio(self, audio: bytes) -> bool:
        self.sent += audio
        if len(self.sent) >= 2 * CHUNK:
            self.enough.set()
        return True

    async def trigger_persona_speech(self, text: str | None = None) -> bool:
        self.spoken.append(text)
        if not self.takes_hangups:
            raise CovalError("the session does not advertise persona_speak")
        return True

    async def trigger_persona_end_conversation(self, reason: str | None = None) -> bool:
        self.hangups.append(reason)
        if not self.takes_hangups:
            raise CovalError("the session does not advertise persona_end_conversation")
        self.asked.set()
        return True


async def test_the_sdk_transport_carries_audio_both_ways_until_coval_hangs_up() -> None:
    connection = cast(AudioConnection, _Connection())
    transport = CovalSdkTransport()
    transport.attach(connection)
    worker = PipelineWorker(
        Pipeline([transport.input(), _Echo(), transport.output()]),
        params=PipelineParams(
            audio_in_sample_rate=SDK_SAMPLE_RATE_HZ, audio_out_sample_rate=SDK_SAMPLE_RATE_HZ
        ),
    )
    await asyncio.wait_for(benchmark.run_until_hangup(worker, connection), 10)
    expected = bytes(range(256)) * (CHUNK // 256) + bytes(reversed(range(256))) * (CHUNK // 256)
    assert bytes(cast(_Connection, connection).sent[: 2 * CHUNK]) == expected


async def test_a_pipeline_that_goes_first_says_whether_it_went_silent() -> None:
    async def leave(idle_timeout_secs: float | None) -> benchmark.CallFailure | None:
        connection = _Connection(hangs_up=False)
        transport = CovalSdkTransport()
        transport.attach(cast(AudioConnection, connection))
        worker = PipelineWorker(
            Pipeline([transport.input(), transport.output()]),
            params=PipelineParams(
                audio_in_sample_rate=SDK_SAMPLE_RATE_HZ, audio_out_sample_rate=SDK_SAMPLE_RATE_HZ
            ),
            idle_timeout_secs=idle_timeout_secs,
        )
        handling = asyncio.create_task(
            benchmark.run_until_hangup(worker, cast(AudioConnection, connection))
        )
        if idle_timeout_secs is None:
            await asyncio.sleep(0.2)
            await worker.cancel()
        return await asyncio.wait_for(handling, 10)

    assert await leave(0.2) is benchmark.CallFailure.WENT_SILENT
    assert await leave(None) is benchmark.CallFailure.AGENT_LEFT_MID_CALL


async def test_a_silent_call_asks_the_caller_to_hang_up_and_leaves_if_they_do_not() -> None:
    async def silent_call(hangs_up_when_asked: bool) -> tuple[Any, list[str | None], bool]:
        connection = _Connection(hangs_up=False, hangs_up_when_asked=hangs_up_when_asked)
        transport = CovalSdkTransport()
        transport.attach(cast(AudioConnection, connection))
        worker = PipelineWorker(
            Pipeline([transport.input(), transport.output()]),
            params=PipelineParams(
                audio_in_sample_rate=SDK_SAMPLE_RATE_HZ, audio_out_sample_rate=SDK_SAMPLE_RATE_HZ
            ),
            idle_timeout_secs=0.2,
            cancel_on_idle_timeout=False,
        )
        with patch.object(benchmark, "HANG_UP_WAIT_SECS", 0.2):
            left = await asyncio.wait_for(
                benchmark.run_until_hangup(worker, cast(AudioConnection, connection)), 10
            )
        return left, connection.hangups, connection.closed

    silent = benchmark.CallFailure.WENT_SILENT
    assert await silent_call(True) == (silent, [benchmark.CALL_OVER], True)
    assert await silent_call(False) == (silent, [benchmark.CALL_OVER], False)


async def test_who_went_silent_is_decided_when_the_silence_is_noticed_not_after() -> None:
    last_speaker = SimpleNamespace(last="agent")

    class _SaysGoodbye(_Connection):
        async def trigger_persona_end_conversation(self, reason: str | None = None) -> bool:
            last_speaker.last = "caller"
            return await super().trigger_persona_end_conversation(reason)

    connection = _SaysGoodbye(hangs_up=False, hangs_up_when_asked=True)
    transport = CovalSdkTransport()
    transport.attach(cast(AudioConnection, connection))
    worker = PipelineWorker(
        Pipeline([transport.input(), transport.output()]),
        params=PipelineParams(
            audio_in_sample_rate=SDK_SAMPLE_RATE_HZ, audio_out_sample_rate=SDK_SAMPLE_RATE_HZ
        ),
        idle_timeout_secs=0.2,
        cancel_on_idle_timeout=False,
    )
    call = SimpleNamespace(last_speaker=last_speaker, cut_in=None, cut_in_watch=None)
    left = await asyncio.wait_for(
        benchmark.run_until_hangup(
            worker, cast(AudioConnection, connection), None, cast(Call, call)
        ),
        10,
    )
    assert last_speaker.last == "caller"
    assert left is benchmark.CallFailure.CALLER_WENT_SILENT


def test_the_side_that_went_silent_is_the_one_who_did_not_speak_last() -> None:
    def went_silent(last: str | None) -> benchmark.CallFailure:
        call = SimpleNamespace(last_speaker=SimpleNamespace(last=last))
        return benchmark.who_went_silent(cast(Call, call))

    assert went_silent("caller") is benchmark.CallFailure.AGENT_WENT_SILENT
    assert went_silent("agent") is benchmark.CallFailure.CALLER_WENT_SILENT
    assert went_silent(None) is benchmark.CallFailure.WENT_SILENT
    assert benchmark.who_went_silent(None) is benchmark.CallFailure.WENT_SILENT


async def test_a_silent_call_the_caller_hung_up_is_still_reported_as_failed() -> None:
    posted: list[benchmark.CallFailure] = []

    class _Sdk:
        @asynccontextmanager
        async def connect(self, simulation_id: str) -> AsyncGenerator[_Connection]:
            yield _Connection()

    @asynccontextmanager
    async def no_tracing(*_: Any) -> AsyncGenerator[None]:
        yield None

    async def built(*_: Any, **__: Any) -> SimpleNamespace:
        return SimpleNamespace(worker=None, over=asyncio.Event())

    async def went_silent(*_: Any) -> benchmark.CallFailure:
        return benchmark.CallFailure.AGENT_WENT_SILENT

    async def post_failure(*args: Any) -> None:
        posted.append(args[-1])

    async def post_simulation(*_: Any) -> None:
        return None

    agent = load_native_agent("default", "openai/gpt-realtime-2.1")
    with (
        patch.object(benchmark, "tracing", no_tracing),
        patch.object(benchmark, "build_call", built),
        patch.object(benchmark, "run_until_hangup", went_silent),
        patch.object(benchmark, "post_failure", post_failure),
        patch.object(benchmark, "post_simulation", post_simulation),
        pytest.raises(benchmark.CallFailed) as failed,
    ):
        await benchmark.handle_simulation(
            cast(CovalVoiceClient, _Sdk()),
            cast(CovalClient, _Repeats()),
            agent,
            COLLECTING,
            _assets_request(),
            "calm",
            "R1-S1",
        )
    assert failed.value.failure is benchmark.CallFailure.AGENT_WENT_SILENT
    assert posted == [benchmark.CallFailure.AGENT_WENT_SILENT]


async def test_the_caller_is_asked_to_hang_up_once_the_call_is_over() -> None:
    async def hangups(over: asyncio.Event | None, takes_hangups: bool = True) -> list[str | None]:
        connection = _Connection(takes_hangups=takes_hangups)
        transport = CovalSdkTransport()
        transport.attach(cast(AudioConnection, connection))
        worker = PipelineWorker(
            Pipeline([transport.input(), _Echo(), transport.output()]),
            params=PipelineParams(
                audio_in_sample_rate=SDK_SAMPLE_RATE_HZ, audio_out_sample_rate=SDK_SAMPLE_RATE_HZ
            ),
        )
        left = await asyncio.wait_for(
            benchmark.run_until_hangup(worker, cast(AudioConnection, connection), over), 10
        )
        assert left is None
        return connection.hangups

    over = asyncio.Event()
    over.set()
    assert await hangups(over) == [benchmark.CALL_OVER]
    assert await hangups(over, takes_hangups=False) == [benchmark.CALL_OVER]
    assert await hangups(asyncio.Event()) == []
    assert await hangups(None) == []


async def test_a_failed_call_is_reported_with_what_went_wrong() -> None:
    async def handler(simulation_id: str) -> None:
        raise benchmark.CallFailed(benchmark.CallFailure.WENT_SILENT, "left before the hangup")

    run = {"run_id": "R1", "status": "PENDING"}
    with patch.object(benchmark, "POLL_SECS", 0):
        outcome = await benchmark.await_run(cast(CovalClient, _Coval()), run, handler)
    assert outcome.failed_calls == {"R1-S1": "left before the hangup"}
    assert outcome.failures == {"R1-S1": benchmark.CallFailure.WENT_SILENT}


async def test_cancelling_the_handler_brings_the_pipeline_down_with_it() -> None:
    connection = _Connection(hangs_up=False)
    transport = CovalSdkTransport()
    transport.attach(cast(AudioConnection, connection))
    worker = PipelineWorker(
        Pipeline([transport.input(), _Echo(), transport.output()]),
        params=PipelineParams(
            audio_in_sample_rate=SDK_SAMPLE_RATE_HZ, audio_out_sample_rate=SDK_SAMPLE_RATE_HZ
        ),
    )
    handling = asyncio.create_task(
        benchmark.run_until_hangup(worker, cast(AudioConnection, connection))
    )
    await asyncio.wait_for(connection.enough.wait(), 10)
    handling.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(handling, 10)
    assert worker.has_finished()


def test_a_call_cannot_start_before_the_sdk_connection_is_attached() -> None:
    with pytest.raises(RuntimeError, match="before an SDK connection"):
        print(CovalSdkTransport().connection)


class _Coval:
    """Launches runs whose one simulation starts on the first poll; the run finishes on the
    second poll."""

    def __init__(self) -> None:
        self.launched: list[dict[str, Any]] = []
        self.polls: dict[str, int] = {}
        self.listed: list[str] = []

    def launch_run(self, body: dict[str, Any]) -> dict[str, Any]:
        assert all(self.polls.get(f"R{n}", 0) > 1 for n in range(1, len(self.launched) + 1))
        self.launched.append(body)
        return {"run_id": f"R{len(self.launched)}", "status": "PENDING"}

    def get_test_set(self, test_set_id: str) -> dict[str, Any]:
        return {"id": test_set_id, "display_name": "Name Recognition"}

    def get_run(self, run_id: str) -> dict[str, Any]:
        self.polls[run_id] = self.polls.get(run_id, 0) + 1
        return {"run_id": run_id, "status": "COMPLETED" if self.polls[run_id] > 1 else "RUNNING"}

    def list_simulations(self, run_id: str) -> list[dict[str, Any]]:
        self.listed.append(run_id)
        status = "PENDING" if self.polls.get(run_id, 0) == 0 else "RUNNING"
        return [
            {"simulation_id": f"{run_id}-S1", "status": status},
            {"simulation_id": f"{run_id}-S2", "status": "SKIPPED"},
        ]


async def test_each_persona_gets_its_own_run_and_each_simulation_is_handled_once() -> None:
    coval = _Coval()
    handled: list[tuple[str, str]] = []

    async def handler(persona: str, simulation_id: str) -> None:
        handled.append((persona, simulation_id))

    ids = SuiteIds("TS", ["P1", "P2"], ["M1"])
    request = benchmark.RunRequest(Suite(test_set="TS", personas=["P1", "P2"]), None, sample=1)
    with (
        patch.object(benchmark, "sync_suite", return_value=ids),
        patch.object(benchmark, "sync_target", return_value="A"),
        patch.object(benchmark, "POLL_SECS", 0),
    ):
        agent = load_cascade_agent("default", *REFERENCE)
        outcomes = await benchmark.run_suite(
            cast(CovalClient, coval), agent, request, "W1", handler
        )
    assert [body["persona_id"] for body in coval.launched] == ["P1", "P2"]
    assert all(
        body["test_set_id"] == "TS" and body["metric_ids"] == ["M1"] for body in coval.launched
    )
    assert all(body["metadata"]["test_set"] == "Name Recognition" for body in coval.launched)
    assert handled == [("P1", "R1-S1"), ("P2", "R2-S1")]
    assert [outcome.run["status"] for outcome in outcomes] == ["COMPLETED", "COMPLETED"]
    assert all(outcome.succeeded for outcome in outcomes)


async def test_a_run_from_the_assets_hands_each_call_its_persona_by_name() -> None:
    handled: list[tuple[str, str]] = []

    async def handler(persona: str, simulation_id: str) -> None:
        handled.append((persona, simulation_id))

    request = benchmark.RunRequest(
        Suite(test_set="TS", personas=["P-low", "P-clean"]),
        None,
        sample=1,
        assets="workflow-bank.v1",
        persona_names=("low", "clean"),
    )
    with (
        patch.object(
            benchmark, "sync_suite", return_value=SuiteIds("TS", ["P-low", "P-clean"], [])
        ),
        patch.object(benchmark, "sync_target", return_value="A"),
        patch.object(benchmark, "POLL_SECS", 0),
    ):
        agent = load_cascade_agent("default", *REFERENCE)
        outcomes = await benchmark.run_suite(
            cast(CovalClient, _Coval()), agent, request, "W1", handler
        )
    assert handled == [("low", "R1-S1"), ("clean", "R2-S1")]
    assert [outcome.persona for outcome in outcomes] == ["P-low", "P-clean"]


class _Known(_Coval):
    """Has every test set, persona and metric it is asked about."""

    def exists(self, path: str, item_id: str) -> bool:
        return True


async def test_a_test_case_named_from_the_manifest_is_the_one_launched() -> None:
    manifest = {
        "workflow-bank": {
            "v1": {
                "workspace_id": "W1",
                "test_set_id": "TS1",
                "personas": {"clean": {"id": "P-clean"}},
                "metric_ids": {"judge": "M-judge"},
                "test_case_ids": {"wire-1": "TC1", "wire-2": "TC2"},
            }
        }
    }
    suite = resolve(Suite(assets="workflow-bank.v1"), manifest, "map.json")
    request = benchmark.run_request(
        suite,
        suite.workspace,
        smoke=False,
        today=date(2026, 10, 22),
        wait=False,
        test_cases=["wire-2"],
    )
    coval = _Known()

    async def handler(persona: str, simulation_id: str) -> None:
        pass

    with (
        patch.object(benchmark, "sync_target", return_value="A"),
        patch.object(benchmark, "POLL_SECS", 0),
    ):
        agent = load_cascade_agent("default", *REFERENCE)
        await benchmark.run_suite(cast(CovalClient, coval), agent, request, "W1", handler)

    (body,) = coval.launched
    assert (body["test_set_id"], body["persona_id"], body["metric_ids"]) == (
        "TS1",
        "P-clean",
        ["M-judge"],
    )
    assert body["options"] == {"iteration_count": 1, "concurrency": 1, "test_case_ids": ["TC2"]}


class _Repeats(_Coval):
    """One run of two test cases, the first placed twice; the second call is dropped."""

    def list_simulations(self, run_id: str) -> list[dict[str, Any]]:
        status = "PENDING" if self.polls.get(run_id, 0) == 0 else "RUNNING"
        return [
            {"simulation_id": "R1-S1", "status": status},
            {"simulation_id": "R1-S2", "status": status},
            {"simulation_id": "R1-S3", "status": status},
            {"simulation_id": "R1-S4", "status": "SKIPPED"},
        ]

    def test_case_key(self, simulation_id: str) -> str | None:
        return {"R1-S1": "email-1", "R1-S2": "email-1", "R1-S3": "zip-2"}[simulation_id]


async def test_named_test_cases_are_the_ones_launched_and_the_report_says_what_each_call_was() -> (
    None
):
    coval = _Repeats()

    async def handler(persona: str, simulation_id: str) -> None:
        if simulation_id == "R1-S2":
            raise CovalError("relay closed")

    ids = SuiteIds("TS", ["P1"], ["M1"], {"email-1": "TC1", "zip-2": "TC2", "card-3": "TC3"})
    suite = Suite(test_set="TS", personas=[{"name": "Quiet room"}])
    request = benchmark.run_request(
        suite,
        None,
        smoke=False,
        today=date(2026, 10, 22),
        wait=False,
        test_cases=["zip-2", "email-1"],
        repeats=2,
    )
    with (
        patch.object(benchmark, "sync_suite", return_value=ids),
        patch.object(benchmark, "sync_target", return_value="A"),
        patch.object(benchmark, "POLL_SECS", 0),
    ):
        agent = load_cascade_agent("default", *REFERENCE)
        client = cast(CovalClient, coval)
        outcomes = await benchmark.run_suite(client, agent, request, "W1", handler)
        document = await benchmark.report(client, agent, outcomes)
        missing = replace(request, test_cases=("email-1", "nope"))
        with pytest.raises(ValueError, match="no test case nope in the suite; it has email-1"):
            await benchmark.run_suite(client, agent, missing, "W1", handler)

    (body,) = coval.launched
    assert body["options"] == {
        "iteration_count": 2,
        "concurrency": 1,
        "test_case_ids": ["TC2", "TC1"],
    }
    assert document == {
        "agent": agent.slug,
        "digest": agent.digest,
        "runs": [
            {
                "run_id": "R1",
                "persona": "Quiet room",
                "simulations": [
                    {
                        "simulation_id": "R1-S1",
                        "test_case": "email-1",
                        "repeat": 1,
                        "status": "completed",
                        "error": None,
                    },
                    {
                        "simulation_id": "R1-S2",
                        "test_case": "email-1",
                        "repeat": 2,
                        "status": "failed",
                        "error": "relay closed",
                    },
                    {
                        "simulation_id": "R1-S3",
                        "test_case": "zip-2",
                        "repeat": 1,
                        "status": "completed",
                        "error": None,
                    },
                ],
            }
        ],
    }


class _SlowScorer(_Coval):
    """Coval that never finishes scoring: the one simulation runs, then the run sits RUNNING."""

    def get_run(self, run_id: str) -> dict[str, Any]:
        self.polls[run_id] = self.polls.get(run_id, 0) + 1
        return {"run_id": run_id, "status": "RUNNING", "progress": {"total_test_cases": 2}}


async def test_not_waiting_leaves_once_every_call_is_over_and_coval_is_still_scoring() -> None:
    handled: list[str] = []

    async def handler(simulation_id: str) -> None:
        handled.append(simulation_id)

    run = {"run_id": "R1", "status": "PENDING"}
    with patch.object(benchmark, "POLL_SECS", 0):
        outcome = await benchmark.await_run(
            cast(CovalClient, _SlowScorer()), run, handler, wait=False
        )
    assert handled == ["R1-S1"]
    assert outcome.run["status"] == "RUNNING" and not outcome.scored
    assert outcome.succeeded
    assert outcome.lines() == ["run R1: calls done, Coval is scoring it"]


async def test_not_waiting_still_waits_for_calls_coval_has_not_started() -> None:
    run = {"run_id": "R1", "status": "PENDING"}
    seen = {"R1-S1": "PENDING", "R1-S2": "SKIPPED"}
    assert not benchmark._calls_over({**run, "progress": {"total_test_cases": 2}}, seen, {})
    assert not benchmark._calls_over({**run, "progress": {"total_test_cases": 3}}, seen, {})
    assert not benchmark._calls_over(run, seen, {})
    done: asyncio.Task[None] = asyncio.get_running_loop().create_task(asyncio.sleep(0))
    await done
    seen["R1-S1"] = "RUNNING"
    assert benchmark._calls_over(
        {**run, "progress": {"total_test_cases": 2}}, seen, {"R1-S1": done}
    )


async def test_a_bug_in_a_call_stops_the_run() -> None:
    async def handler(simulation_id: str) -> None:
        raise ValueError(f"{simulation_id} has no backend to seed")

    run = {"run_id": "R1", "status": "PENDING"}
    with patch.object(benchmark, "POLL_SECS", 0), pytest.raises(ValueError, match="R1-S1"):
        await benchmark.await_run(cast(CovalClient, _Coval()), run, handler)


async def test_a_call_the_relay_drops_is_reported_and_the_run_goes_on() -> None:
    async def handler(simulation_id: str) -> None:
        raise CovalError("relay closed without completion (code 1013)")

    run = {"run_id": "R1", "status": "PENDING"}
    with patch.object(benchmark, "POLL_SECS", 0):
        outcome = await benchmark.await_run(cast(CovalClient, _Coval()), run, handler)
    assert outcome.run["status"] == "COMPLETED"
    assert not outcome.succeeded
    assert outcome.lines() == [
        "run R1 COMPLETED",
        "  call R1-S1 failed: relay closed without completion (code 1013)",
    ]


class _FailsEarly(_SlowScorer):
    """Coval that fails the one simulation before it's ever live."""

    def list_simulations(self, run_id: str) -> list[dict[str, Any]]:
        return [
            {"simulation_id": f"{run_id}-S1", "status": "FAILED"},
            {"simulation_id": f"{run_id}-S2", "status": "SKIPPED"},
        ]


async def test_a_call_coval_fails_before_we_join_is_reported() -> None:
    handled: list[str] = []

    async def handler(simulation_id: str) -> None:
        handled.append(simulation_id)

    run = {"run_id": "R1", "status": "PENDING"}
    with patch.object(benchmark, "POLL_SECS", 0):
        outcome = await benchmark.await_run(
            cast(CovalClient, _FailsEarly()), run, handler, wait=False
        )
    assert handled == []
    assert not outcome.succeeded
    assert outcome.lines() == [
        "run R1: calls done, Coval is scoring it",
        f"  call R1-S1 failed: {benchmark.NEVER_STARTED}",
    ]


async def test_a_workspace_found_by_name_is_pinned_for_next_time() -> None:
    class _Client:
        def use_workspace(self, workspace_id: str) -> None:
            self.workspace_id = workspace_id

    client = _Client()
    with (
        patch.object(benchmark, "choose_workspace", return_value=WorkspaceChoice("W1", True)),
        patch.object(benchmark, "remember", return_value=True) as remembered,
    ):
        assert await benchmark.pick_workspace(cast(CovalClient, client), None) == "W1"
    assert client.workspace_id == "W1"
    remembered.assert_called_once_with("CORRAL_WORKSPACE_ID", "W1")


def test_a_sampled_suite_runs_the_same_test_cases_all_day_and_a_smoke_runs_one_at_random() -> None:
    sampled = require_suite("id_roulette")
    assert sampled.sample == 1
    day = benchmark.run_request(sampled, "W", smoke=False, today=date(2026, 10, 22))
    assert (day.sample, day.seed) == (1, 20261022)
    smoke = benchmark.run_request(sampled, "W", smoke=True, today=date(2026, 10, 22))
    assert (smoke.sample, smoke.seed) == (1, None)
    every = benchmark.run_request(
        Suite(test_set="TS", personas=["P1"]), None, smoke=False, today=date(2026, 10, 22)
    )
    assert (every.sample, every.seed) == (0, None)
    full = benchmark.run_request(sampled, "W", smoke=False, today=date(2026, 10, 22), full=True)
    assert (full.sample, full.seed) == (0, None)
    asked = benchmark.run_request(sampled, "W", smoke=False, today=date(2026, 10, 22), sample=5)
    assert (asked.sample, asked.seed) == (5, 20261022)
    unsampled = Suite(test_set="TS", personas=["P1"])
    asked = benchmark.run_request(unsampled, None, smoke=False, today=date(2026, 10, 22), sample=3)
    assert (asked.sample, asked.seed) == (3, 20261022)
    assert asked.wait
    quick = benchmark.run_request(sampled, "W", smoke=True, today=date(2026, 10, 22), wait=False)
    assert not quick.wait


COLLECTING = Settings(
    _env_file=None,
    corral_simulations_url="https://collect.test/simulations",
    corral_simulations_key="key-1",
)


def _collector(requests: list[httpx.Request], status: int) -> Any:
    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status)

    return patch.object(
        httpx,
        "AsyncClient",
        partial(httpx.AsyncClient, transport=httpx.MockTransport(respond)),
    )


class _Simulations:
    def get_simulation(self, simulation_id: str) -> dict[str, Any]:
        return {"simulation_id": simulation_id, "test_case_id": "TC2"}


def _assets_request(assets: str | None = "bank.v1") -> benchmark.RunRequest:
    suite = Suite(test_set="TS", personas=["P1"], test_case_ids={"email-1": "TC1", "wire-2": "TC2"})
    return benchmark.RunRequest(suite, None, sample=1, assets=assets)


async def _post(
    agent: Agent, simulation_id: str, test_case: str | None, assets: str | None = "bank.v1"
) -> None:
    await benchmark.post_simulation(
        COLLECTING,
        cast(CovalClient, _Simulations()),
        agent,
        _assets_request(assets),
        "calm",
        simulation_id,
        test_case,
    )


async def test_a_native_call_from_the_assets_is_posted_for_collection() -> None:
    requests: list[httpx.Request] = []
    agent = load_native_agent("default", "openai/gpt-realtime-2.1")

    with _collector(requests, 204):
        await _post(agent, "S1", "email-1")
        await _post(agent, "S2", None)

    bodies = [json.loads(request.content) for request in requests]
    for body in bodies:
        assert datetime.fromisoformat(body.pop("started_at")).utcoffset() is not None
    posted = {
        "provider": "openai",
        "model": "gpt-realtime-2.1",
        "test_set": "bank.v1",
        "persona": "calm",
    }
    assert [(str(r.url), r.headers["authorization"]) for r in requests] == [
        ("https://collect.test/simulations", "Bearer key-1")
    ] * 2
    assert bodies == [
        {"simulation_id": "S1", "test_case": "email-1", **posted},
        {"simulation_id": "S2", "test_case": "wire-2", **posted},
    ]


async def test_a_refused_post_does_not_fail_the_call_and_only_native_assets_calls_post() -> None:
    requests: list[httpx.Request] = []
    cascade = load_cascade_agent("default", *REFERENCE)
    native = load_native_agent("default", "openai/gpt-realtime-2.1")

    with _collector(requests, 503):
        await _post(native, "S1", "email-1")
        await _post(cascade, "S2", "email-1")
        await _post(native, "S3", "email-1", assets=None)

    assert [json.loads(request.content)["simulation_id"] for request in requests] == ["S1"]


async def test_a_failed_native_assets_call_posts_what_went_wrong() -> None:
    requests: list[httpx.Request] = []
    cascade = load_cascade_agent("default", *REFERENCE)
    native = load_native_agent("default", "openai/gpt-realtime-2.1")
    silent = benchmark.CallFailure.WENT_SILENT

    with _collector(requests, 503):
        await benchmark.post_failure(COLLECTING, native, _assets_request(), "S1", silent)
        await benchmark.post_failure(COLLECTING, cascade, _assets_request(), "S2", silent)
        await benchmark.post_failure(COLLECTING, native, _assets_request(None), "S3", silent)

    assert [(str(r.url), r.headers["authorization"], json.loads(r.content)) for r in requests] == [
        ("https://collect.test/simulations/S1/failure", "Bearer key-1", {"failure": "went_silent"})
    ]


def test_a_run_is_usable_when_a_call_we_joined_got_through() -> None:
    run = {"run_id": "R1", "status": "COMPLETED"}
    statuses = {"S1": "COMPLETED", "S2": "COMPLETED", "S3": "SKIPPED"}
    joined = frozenset({"S1", "S2"})

    some = benchmark.Outcome(run, {"S1": "relay closed"}, statuses=statuses, joined=joined)
    assert not some.succeeded
    assert some.usable

    none = benchmark.Outcome(run, {"S1": "a", "S2": "b"}, statuses=statuses, joined=joined)
    assert not none.usable
    ended = benchmark.Outcome(run, {}, statuses={"S1": "FAILED"}, joined=frozenset({"S1"}))
    assert not ended.usable
    assert not benchmark.Outcome(run, {}, statuses={"S1": "PENDING", "S2": "IN QUEUE"}).usable


async def test_await_run_reports_the_calls_it_joined() -> None:
    async def handler(simulation_id: str) -> None:
        return None

    run = {"run_id": "R1", "status": "PENDING"}
    with patch.object(benchmark, "POLL_SECS", 0):
        outcome = await benchmark.await_run(cast(CovalClient, _Coval()), run, handler)
    assert outcome.joined == frozenset({"R1-S1"})
    assert outcome.usable


async def test_the_caller_is_asked_to_cut_in_once_the_agent_is_answering() -> None:
    cut_in = CutIn(after_agent_audio_secs=0.01, line="Sorry, what was that?")
    for takes in (True, False):
        connection = _Connection(takes_hangups=takes)
        watch = CutInWatch(asyncio.Event(), triggered=True)
        asking = asyncio.create_task(
            benchmark.cut_in_on_the_answer(watch, cut_in, cast(AudioConnection, connection))
        )
        await asyncio.sleep(0.05)
        assert connection.spoken == [] and not asking.done()
        watch.answering.set()
        await asyncio.wait_for(asking, 1)
        assert connection.spoken == ["Sorry, what was that?"]
        assert watch._armed is takes
