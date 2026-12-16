# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""One benchmark: launch the suite on Coval, dial in to each call as it starts, print results."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from enum import StrEnum
from functools import partial
from typing import Any

import httpx
from coval_agent_sdk import AudioConnection, CovalVoiceClient
from coval_agent_sdk.errors import CovalError
from loguru import logger
from pipecat.pipeline.worker import PipelineWorker
from pipecat.workers.runner import WorkerRunner

from corral.agent import Agent
from corral.call_settings import CutIn
from corral.config import HANG_UP_WAIT_SECS, Settings, get_settings, remember
from corral.coval_api import (
    TERMINAL_STATUSES,
    CovalClient,
    CovalTarget,
    SyncError,
    is_terminal,
    launch_body,
    results_lines,
    run_id_of,
    run_succeeded,
    sync_target,
)
from corral.coval_sdk import CovalSdkTransport
from corral.models import Native
from corral.observer import tracing
from corral.pipeline import Call, build_call
from corral.scenarios import Suite, confirm_test_cases, persona_name
from corral.suite import choose_workspace, sync_suite
from corral.watchers import CutInWatch

POLL_SECS = 2
NOT_LIVE = frozenset({"PENDING", "IN QUEUE", "SKIPPED"})
NEVER_STARTED = "Coval failed the simulation before we could join it"
CALL_OVER = "The agent said its last line"
SILENT_CALL = "The call went silent, so the caller was asked to hang up"


class CallFailure(StrEnum):
    """What went wrong with a failed call."""

    NEVER_STARTED = "never_started"
    WENT_SILENT = "went_silent"
    AGENT_WENT_SILENT = "agent_went_silent"
    CALLER_WENT_SILENT = "caller_went_silent"
    AGENT_LEFT_MID_CALL = "agent_left_mid_call"
    RELAY_BROKE = "relay_broke"


class CallFailed(CovalError):
    """A call that failed, with what went wrong."""

    def __init__(self, failure: CallFailure, why: str) -> None:
        super().__init__(why)
        self.failure = failure


SimulationHandler = Callable[[str], Coroutine[Any, Any, None]]
"""Handles one simulation, by id, until Coval hangs up."""


@dataclass(frozen=True)
class RunRequest:
    """``sample`` test cases per run, all of them at 0, picked by ``seed`` when one is given.
    ``workspace_source`` names where the workspace came from when it wasn't coval.json or .env.
    ``wait`` keeps the process up until Coval has scored the run; off, it exits once the
    calls are over and leaves the scoring to Coval. ``test_cases`` runs just the ones named,
    in place of a sample, and each test case that runs does so ``repeats`` times. A run from
    the assets says which in ``assets`` and names the suite's personas in ``persona_names``."""

    suite: Suite
    workspace_id: str | None
    sample: int
    seed: int | None = None
    workspace_source: str | None = None
    wait: bool = True
    test_cases: tuple[str, ...] = ()
    repeats: int = 1
    assets: str | None = None
    persona_names: tuple[str, ...] = ()


def run_request(
    suite: Suite,
    workspace_id: str | None,
    *,
    smoke: bool,
    today: date,
    sample: int | None = None,
    full: bool = False,
    wait: bool = True,
    test_cases: list[str] | None = None,
    repeats: int = 1,
) -> RunRequest:
    """A smoke runs one test case at random. ``sample``, or failing that the suite's own, runs
    that many seeded by the UTC date, so every agent and persona benchmarked the same day gets
    the same ones. ``full`` ignores the suite's own and runs every test case, as a suite
    without one does. ``test_cases`` names the ones to run and nothing is sampled."""
    if test_cases:
        named = tuple(test_cases)
        return RunRequest(suite, workspace_id, 0, wait=wait, test_cases=named, repeats=repeats)
    if smoke:
        return RunRequest(suite, workspace_id, sample=1, wait=wait, repeats=repeats)
    size = None if full else sample or suite.sample
    seed = int(f"{today:%Y%m%d}") if size else None
    return RunRequest(suite, workspace_id, sample=size or 0, seed=seed, wait=wait, repeats=repeats)


@dataclass(frozen=True)
class Outcome:
    """A run we're done with and the calls that failed, by simulation id, with why.
    ``scored`` is whether we stayed for Coval's results or left after the last call.
    ``statuses`` is every simulation Coval made for the run and where we last saw it.
    ``joined`` is the simulations we took the call for. ``failures`` is what went wrong
    with each failed call."""

    run: dict[str, Any]
    failed_calls: dict[str, str]
    scored: bool = True
    statuses: dict[str, str] = field(default_factory=dict)
    persona: str = ""
    joined: frozenset[str] = frozenset()
    failures: dict[str, CallFailure] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        if not self.scored:
            return not self.failed_calls
        return run_succeeded(self.run) and not self.failed_calls

    @property
    def usable(self) -> bool:
        """Whether any call got through, so the run left something worth keeping."""
        return any(
            simulation_id not in self.failed_calls
            and self.statuses.get(simulation_id) not in ("FAILED", "CANCELLED")
            for simulation_id in self.joined
        )

    def lines(self) -> list[str]:
        failed = [
            f"  call {simulation_id} failed: {why}"
            for simulation_id, why in self.failed_calls.items()
        ]
        if not self.scored:
            return [f"run {run_id_of(self.run)}: calls done, Coval is scoring it", *failed]
        return results_lines(self.run) + failed


def _secret(settings: Settings, name: str) -> str:
    value = getattr(settings, name)
    if value is None or not value.get_secret_value():
        raise RuntimeError(f"{name.upper()} is unset")
    secret: str = value.get_secret_value()
    return secret


async def pick_workspace(
    coval: CovalClient, wanted: str | None, source: str = "CORRAL_WORKSPACE_ID"
) -> str:
    """Choose the workspace, use it, and pin it in .env when it had to be found by name.

    The Coval client is synchronous, so every call goes through a thread: this
    loop is also running the calls, and a blocked loop is a stalled call.
    """
    choice = await asyncio.to_thread(choose_workspace, coval, wanted, source)
    coval.use_workspace(choice.workspace_id)
    logger.info(f"Using Coval workspace {choice.workspace_id}")
    if choice.found_by_name:
        if remember("CORRAL_WORKSPACE_ID", choice.workspace_id):
            logger.info("Saved CORRAL_WORKSPACE_ID to .env; later runs use it")
        else:
            logger.info(f"Set CORRAL_WORKSPACE_ID={choice.workspace_id} to pin this workspace")
    return choice.workspace_id


async def post_simulation(
    settings: Settings,
    coval: CovalClient,
    agent: Agent,
    request: RunRequest,
    persona: str,
    simulation_id: str,
    test_case: str | None,
) -> None:
    """Tell CORRAL_SIMULATIONS_URL a call has started, so its scores can be collected later.

    Only a native model run from the assets is posted, and a failed post never fails the call.
    A test case with no name of its own is named from the assets.
    """
    url = settings.corral_simulations_url
    key = settings.corral_simulations_key
    if not (url and key and request.assets and isinstance(agent.stack, Native)):
        return
    try:
        if test_case is None:
            simulation = await asyncio.to_thread(coval.get_simulation, simulation_id)
            names = {case_id: name for name, case_id in request.suite.test_case_ids.items()}
            test_case = names.get(str(simulation.get("test_case_id")))
        if test_case is None:
            logger.warning(f"Call {simulation_id} wasn't posted for collection: no test case name")
            return
        body = {
            "simulation_id": simulation_id,
            "provider": agent.stack.s2s.provider,
            "model": agent.stack.s2s.name,
            "test_set": request.assets,
            "test_case": test_case,
            "persona": persona,
            "started_at": datetime.now(UTC).isoformat(),
        }
        headers = {"Authorization": f"Bearer {key.get_secret_value()}"}
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.post(url, json=body, headers=headers)
            response.raise_for_status()
    except (httpx.HTTPError, httpx.InvalidURL, SyncError, ValueError) as error:
        logger.warning(f"Call {simulation_id} wasn't posted for collection: {error}")


async def post_failure(
    settings: Settings,
    agent: Agent,
    request: RunRequest,
    simulation_id: str,
    failure: CallFailure,
) -> None:
    """Tell CORRAL_SIMULATIONS_URL what went wrong with a call it was told had started.

    Posted for the same calls as ``post_simulation``, and a failed post changes nothing.
    """
    url = settings.corral_simulations_url
    key = settings.corral_simulations_key
    if not (url and key and request.assets and isinstance(agent.stack, Native)):
        return
    try:
        headers = {"Authorization": f"Bearer {key.get_secret_value()}"}
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.post(
                f"{url.rstrip('/')}/{simulation_id}/failure",
                json={"failure": failure},
                headers=headers,
            )
            response.raise_for_status()
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        logger.warning(f"Call {simulation_id}'s failure wasn't posted: {error}")


async def handle_simulation(
    sdk: CovalVoiceClient,
    coval: CovalClient,
    agent: Agent,
    settings: Settings,
    request: RunRequest,
    persona: str,
    simulation_id: str,
) -> None:
    """One call: build the pipeline, join the relay, run until Coval hangs up.

    The relay counts unread caller audio from the moment it is ready, so the slow
    part, loading the turn-taking models and seeding the scenario's backend, comes
    before joining.
    """
    test_case = await asyncio.to_thread(coval.test_case_key, simulation_id)
    logger.info(f"Call {simulation_id} started on {agent.slug}, test case {test_case}")
    await post_simulation(settings, coval, agent, request, persona, simulation_id, test_case)
    transport = CovalSdkTransport()
    async with tracing(settings, simulation_id) as tracer:
        call = await build_call(
            agent,
            transport,
            settings,
            test_case=test_case,
            attributes={"simulation.id": simulation_id},
            tracer=tracer,
            conversation_id=simulation_id,
            triggers_cut_in=True,
            stays_up_when_silent=True,
        )
        left: CallFailure | None = None
        try:
            async with sdk.connect(simulation_id) as connection:
                transport.attach(connection)
                left = await run_until_hangup(call.worker, connection, call.over, call)
        except CovalError as error:
            failure = left or CallFailure.RELAY_BROKE
            await post_failure(settings, agent, request, simulation_id, failure)
            raise CallFailed(failure, str(error)) from error
    if left is not None:
        await post_failure(settings, agent, request, simulation_id, left)
        raise CallFailed(left, SILENT_CALL)
    logger.info(f"Call {simulation_id} ended")


async def hang_up_when_over(over: asyncio.Event, connection: AudioConnection) -> None:
    """Ask Coval's caller to hang up once the agent has said its last line. The caller
    doesn't always hang up by itself, and then both sides wait out the idle timeout.

    A Coval that can't take the request leaves the call as it was."""
    await over.wait()
    try:
        await connection.trigger_persona_end_conversation(CALL_OVER)
    except CovalError as error:
        logger.warning(f"Call {connection.simulation_id} wasn't hung up from here: {error}")
    else:
        logger.info(f"Call {connection.simulation_id}: asked the caller to hang up")


def who_went_silent(call: Call | None) -> CallFailure:
    """The side whose turn it was: the one who didn't speak last."""
    last = call.last_speaker.last if call is not None and call.last_speaker is not None else None
    if last == "caller":
        return CallFailure.AGENT_WENT_SILENT
    if last == "agent":
        return CallFailure.CALLER_WENT_SILENT
    return CallFailure.WENT_SILENT


async def end_a_silent_call(
    silent: asyncio.Event, over: asyncio.Event, worker: PipelineWorker
) -> None:
    """Once the call has gone silent, have the caller asked to hang up, so Coval ends the
    call and keeps its recording. A call still up a while later is left the old way."""
    await silent.wait()
    over.set()
    await asyncio.sleep(HANG_UP_WAIT_SECS)
    await worker.cancel()


async def cut_in_on_the_answer(
    watch: CutInWatch, cut_in: CutIn, connection: AudioConnection
) -> None:
    """Ask Coval's caller to say its line a set time into the agent's first answer.

    A Coval that can't take the request leaves the call as it was."""
    await watch.answering.wait()
    await asyncio.sleep(cut_in.after_agent_audio_secs)
    watch.arm()
    try:
        asked = await connection.trigger_persona_speech(cut_in.line)
    except CovalError as error:
        watch.disarm()
        logger.warning(f"Call {connection.simulation_id}: the caller wasn't cut in: {error}")
        return
    if asked:
        logger.info(f"Call {connection.simulation_id}: asked the caller to cut in")
    else:
        watch.disarm()


async def run_until_hangup(
    worker: PipelineWorker,
    connection: AudioConnection,
    over: asyncio.Event | None = None,
    call: Call | None = None,
) -> CallFailure | None:
    """Run the pipeline until Coval hangs up, or until the pipeline dies. Returns who went
    silent when the call sat past the idle timeout, whoever hung up in the end, or that the
    pipeline left mid-call.

    Leaving the relay before Coval ends the call is a failure the SDK raises, so
    a pipeline that dies mid-call fails the run rather than passing as a short
    conversation. A relay failure is raised here too, once the pipeline is down.
    """
    silent = asyncio.Event()
    silent_side: CallFailure | None = None
    over = over or asyncio.Event()

    @worker.event_handler("on_idle_timeout")
    async def _went_silent(_worker: PipelineWorker) -> None:
        nonlocal silent_side
        silent_side = silent_side or who_went_silent(call)
        silent.set()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run(), name=f"call-{connection.simulation_id}")
    closing = asyncio.create_task(
        connection.wait_closed(), name=f"relay-{connection.simulation_id}"
    )
    ending = asyncio.create_task(
        hang_up_when_over(over, connection),
        name=f"ending-{connection.simulation_id}",
    )
    silence = asyncio.create_task(
        end_a_silent_call(silent, over, worker), name=f"silence-{connection.simulation_id}"
    )
    asides = [ending, silence]
    if call is not None and call.cut_in is not None and call.cut_in_watch is not None:
        cutting_in = cut_in_on_the_answer(call.cut_in_watch, call.cut_in, connection)
        asides.append(asyncio.create_task(cutting_in, name=f"cut-in-{connection.simulation_id}"))
    try:
        done, _ = await asyncio.wait({running, closing}, return_when=asyncio.FIRST_COMPLETED)
        if running in done:
            await running
        else:
            await worker.cancel()
        if closing in done:
            await closing
            return silent_side
        return silent_side or CallFailure.AGENT_LEFT_MID_CALL
    finally:
        # Reached on cancellation too: the pipeline has to come down with the handler,
        # or its provider connections stay open and shutdown hangs on them.
        if not running.done():
            await worker.cancel()
        closing.cancel()
        for aside in asides:
            aside.cancel()
        await asyncio.gather(running, closing, *asides, return_exceptions=True)


async def await_run(
    coval: CovalClient, run: dict[str, Any], handler: SimulationHandler, *, wait: bool = True
) -> Outcome:
    """Poll the run, joining each simulation as Coval starts it, until the run is over
    and every call has ended; or, not waiting, until every call has ended, since Coval
    scores the run on its own and the results are there whether or not we watch.

    A call the relay drops, or one Coval fails before we can join it, is logged and
    reported, and the run goes on: Coval keeps going regardless, and the other calls are
    still worth having. Any other failure in a call is a bug here, and stops the run.
    """
    calls: dict[str, asyncio.Task[None]] = {}
    failed: dict[str, str] = {}
    failures: dict[str, CallFailure] = {}
    seen: dict[str, Any] = {}
    status = None
    try:
        while True:
            for simulation in await asyncio.to_thread(coval.list_simulations, run_id_of(run)):
                simulation_id = str(simulation.get("simulation_id") or simulation.get("id"))
                if seen.get(simulation_id) != simulation.get("status"):
                    seen[simulation_id] = simulation.get("status")
                    logger.debug(f"Simulation {simulation_id}: {simulation.get('status')}")
                if simulation_id in calls or simulation.get("status") in NOT_LIVE:
                    continue
                if is_terminal(simulation):
                    if simulation.get("status") == "FAILED" and simulation_id not in failed:
                        failed[simulation_id] = NEVER_STARTED
                        failures[simulation_id] = CallFailure.NEVER_STARTED
                        logger.error(
                            f"Call {simulation_id} failed ({CallFailure.NEVER_STARTED}): "
                            f"{NEVER_STARTED}"
                        )
                    continue
                calls[simulation_id] = asyncio.create_task(handler(simulation_id))
            for simulation_id, task in calls.items():
                if not task.done() or simulation_id in failed:
                    continue
                error = task.exception()
                if isinstance(error, CovalError):
                    failed[simulation_id] = str(error)
                    failure = (
                        error.failure if isinstance(error, CallFailed) else CallFailure.RELAY_BROKE
                    )
                    failures[simulation_id] = failure
                    logger.error(f"Call {simulation_id} failed ({failure}): {error}")
                elif error is not None:
                    raise error
            if run.get("status") != status:
                status = run.get("status")
                logger.info(f"Run {run_id_of(run)}: {status} {run.get('progress') or ''}".rstrip())
            if is_terminal(run) and all(task.done() for task in calls.values()):
                return Outcome(
                    run, failed, statuses=dict(seen), joined=frozenset(calls), failures=failures
                )
            if not wait and _calls_over(run, seen, calls):
                logger.info(f"Run {run_id_of(run)}: every call has ended; leaving it to Coval")
                return Outcome(
                    run,
                    failed,
                    scored=False,
                    statuses=dict(seen),
                    joined=frozenset(calls),
                    failures=failures,
                )
            await asyncio.sleep(POLL_SECS)
            run = await asyncio.to_thread(coval.get_run, run_id_of(run))
    finally:
        for task in calls.values():
            task.cancel()
        await asyncio.gather(*calls.values(), return_exceptions=True)


def _calls_over(
    run: dict[str, Any], seen: dict[str, Any], calls: dict[str, asyncio.Task[None]]
) -> bool:
    """Every test case Coval means to run has a simulation, and each is skipped, over, or a
    call we've hung up on."""
    total = (run.get("progress") or {}).get("total_test_cases") or 0
    if not total or len(seen) < total:
        return False
    return all(
        status == "SKIPPED"
        or status in TERMINAL_STATUSES
        or (simulation_id in calls and calls[simulation_id].done())
        for simulation_id, status in seen.items()
    )


async def run_suite(
    coval: CovalClient,
    agent: Agent,
    request: RunRequest,
    workspace_id: str,
    handler: Callable[[str, str], Coroutine[Any, Any, None]],
) -> list[Outcome]:
    """Sync the suite and the agent record, then run each persona in turn. ``handler`` takes
    the persona calling, then the simulation id."""
    await confirm_test_cases(agent.scenario, list(request.suite.keyed_test_cases()))
    ids = await asyncio.to_thread(sync_suite, coval, request.suite)
    definition = CovalTarget(agent.slug, ids.test_set_id, workspace_id)
    agent_id = await asyncio.to_thread(sync_target, coval, definition)
    # One persona at a time, like one test case at a time, so no two calls share the machine.
    unknown = [name for name in request.test_cases if name not in ids.test_case_ids]
    if unknown:
        have = ", ".join(ids.test_case_ids) or "none it names"
        raise ValueError(f"no test case {', '.join(unknown)} in the suite; it has {have}")
    test_set = await asyncio.to_thread(coval.get_test_set, ids.test_set_id)
    outcomes = []
    names = request.persona_names or [persona_name(p) for p in request.suite.personas]
    for persona, persona_id, name in zip(
        request.suite.personas, ids.persona_ids, names, strict=True
    ):
        body = launch_body(
            agent_id,
            persona_id,
            ids.test_set_id,
            ids.metric_ids,
            sample=request.sample,
            display_name=definition.display_name,
            test_set_name=test_set.get("display_name"),
            seed=request.seed,
            test_case_ids=[ids.test_case_ids[name] for name in request.test_cases],
            repeats=request.repeats,
        )
        run = await asyncio.to_thread(coval.launch_run, body)
        logger.info(f"Run {run_id_of(run)} launched on agent {agent_id}: {run.get('status')}")
        outcome = await await_run(coval, run, partial(handler, name), wait=request.wait)
        outcomes.append(replace(outcome, persona=persona_name(persona)))
    return outcomes


async def report(coval: CovalClient, agent: Agent, outcomes: list[Outcome]) -> dict[str, Any]:
    """What ran, as data: each run with its persona, and every call in it with the test case
    it placed and which repeat of that test case it was.

    A call's ``status`` is whether the call happened, not how the agent did; Coval scores that.
    """
    runs = []
    for outcome in outcomes:
        repeats: Counter[str | None] = Counter()
        simulations = []
        for simulation_id, status in outcome.statuses.items():
            if status == "SKIPPED":
                continue
            test_case = await asyncio.to_thread(coval.test_case_key, simulation_id)
            repeats[test_case] += 1
            error = outcome.failed_calls.get(simulation_id)
            if error is None and status in ("FAILED", "CANCELLED"):
                error = f"Coval ended the simulation as {status}"
            simulations.append(
                {
                    "simulation_id": simulation_id,
                    "test_case": test_case,
                    "repeat": repeats[test_case],
                    "status": "failed" if error else "completed",
                    "error": error,
                }
            )
        runs.append(
            {
                "run_id": run_id_of(outcome.run),
                "persona": outcome.persona,
                "simulations": simulations,
            }
        )
    return {"agent": agent.slug, "digest": agent.digest, "runs": runs}


async def run(agent: Agent, request: RunRequest, *, as_json: bool = False) -> int:
    """Run the suite and print what happened: a summary to read, or with ``as_json`` one JSON
    document on stdout, for a program to read. A JSON run exits 0 once it has printed, failed
    calls included, since they're in the document. A summary run exits 1 only when no call
    got through; failed calls next to ones that did are logged and listed."""
    settings = get_settings()
    api_key = _secret(settings, "coval_api_key")
    with CovalClient(api_key, settings.coval_api_base) as coval:
        source = request.workspace_source or (
            "coval.json" if request.suite.workspace else "CORRAL_WORKSPACE_ID"
        )
        workspace_id = await pick_workspace(coval, request.workspace_id, source)
        sdk = CovalVoiceClient(
            api_key=api_key, api_base_url=settings.coval_api_base, workspace_id=workspace_id
        )
        handler = partial(handle_simulation, sdk, coval, agent, settings, request)
        outcomes = await run_suite(coval, agent, request, workspace_id, handler)
        document = await report(coval, agent, outcomes) if as_json else None
    if document is not None:
        print(json.dumps(document), flush=True)
        return 0
    for outcome in outcomes:
        level = "INFO" if outcome.succeeded else "WARNING"
        ending = f"finished: {outcome.run.get('status')}" if outcome.scored else "left to Coval"
        logger.log(level, f"Run {run_id_of(outcome.run)} {ending}")
        print("\n".join(outcome.lines()), flush=True)
    return 0 if any(outcome.usable for outcome in outcomes) else 1
