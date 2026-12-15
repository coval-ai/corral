# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

"""One command. No arguments opens the menu; a mode and flags make it a script."""

from __future__ import annotations

import _colorize
import argparse
import asyncio
import importlib.util
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn

from corral import benchmark, talk
from corral.agent import Agent, load_asset_agent, load_cascade_agent, load_native_agent
from corral.assets import (
    AssetRun,
    AssetsError,
    collected,
    load_asset_run,
    load_private_models,
    resolve_assets,
)
from corral.check_access import run as run_check_access
from corral.config import Settings, get_settings
from corral.coval_api import CovalClient, SyncError, coval_problem
from corral.logging import configure_logging
from corral.models import (
    CASCADE,
    MODALITIES,
    Modality,
    Model,
    Native,
    Stack,
    api_key,
    catalog,
    key_name,
    vendor_problem,
)
from corral.scenarios import (
    BENCHMARK_SCENARIO,
    PROMPT_FILE,
    TALK_SCENARIO,
    Scenario,
    has_prompt,
    load_suite,
    require_suite,
    scenario_names,
    scenario_summary,
)

Reader = Callable[[str], str]
Checker = Callable[[str], str | None]


@dataclass(frozen=True)
class Mode:
    name: str
    summary: str


TALK = Mode("talk", "talk to the agent through your mic and speakers")
BENCHMARK = Mode("benchmark", "run the scenario's Coval suite against the agent")
CHECK_ACCESS = Mode("check-access", "probe every key in .env and every model it pays for")
MODES = (TALK, BENCHMARK, CHECK_ACCESS)


def missing_for(mode: Mode, settings: Settings) -> str | None:
    """What this machine still needs before the mode can run, or None."""
    if mode is TALK and importlib.util.find_spec("miniaudio") is None:
        return "uv sync"
    if mode is BENCHMARK and not has_coval_key(settings):
        return "COVAL_API_KEY in .env"
    return None


def pick(options: list[str], prompt: str, read: Reader, default: int = 0) -> int:
    """A heading, numbered options and a question; Enter takes the default. Returns the index.
    Each option is a name, then two spaces and a summary, colored the way --help colors them.
    At a terminal, once answered, all of it collapses to the heading and the pick."""
    theme = _colorize.get_theme().argparse
    print(f"{theme.heading}{prompt}{theme.reset}")
    for index, option in enumerate(options, start=1):
        name, gap, summary = option.partition("  ")
        print(f"{index}. {theme.action}{name}{theme.reset}{gap}{summary}")
    lines = len(options) + 1
    while True:
        try:
            answer = read(f"[1-{len(options)}, default {default + 1}]: ").strip()
        except KeyboardInterrupt, EOFError:
            print()
            raise SystemExit(130) from None
        lines += 1
        if not answer:
            chosen = default
        elif answer.isdigit() and 1 <= int(answer) <= len(options):
            chosen = int(answer) - 1
        else:
            print(f"pick a number from 1 to {len(options)}, or Enter for {default + 1}")
            lines += 1
            continue
        if at_a_terminal():
            name = options[chosen].partition("  ")[0]
            print(f"\x1b[{lines}A\x1b[J{theme.heading}{prompt}{theme.reset}: {name}")
        return chosen


def choose_mode(read: Reader = input, settings: Settings | None = None) -> Mode:
    settings = settings or get_settings()
    width = max(len(mode.name) for mode in MODES)
    options = []
    for mode in MODES:
        line = f"{mode.name:<{width}}  {mode.summary}"
        needs = missing_for(mode, settings)
        options.append(f"{line}  (needs: {needs})" if needs else line)
    return MODES[pick(options, "Mode", read)]


def scenarios_for(mode: Mode) -> list[str]:
    """Every scenario to talk to; only those with Coval ids to benchmark. Default first."""
    names = sorted(scenario_names(), key=lambda name: (name != TALK_SCENARIO, name))
    if mode is BENCHMARK:
        names = [name for name in names if load_suite(name) is not None]
    return names


def known_scenario(name: str) -> str:
    """The name back, or why it isn't a scenario."""
    names = scenario_names()
    if name not in names:
        raise ValueError(f"no scenario {name!r}; have {', '.join(names)}")
    return name


def scenario_at(path: str) -> Path:
    """The folder back, or why it isn't a scenario."""
    folder = Path(path)
    if not has_prompt(folder):
        raise ValueError(f"no scenario at {path}; it needs a {PROMPT_FILE}")
    return folder


def choose_scenario(mode: Mode, read: Reader = input) -> str:
    names = scenarios_for(mode)
    width = max(len(name) for name in names)
    options = [f"{name:<{width}}  {scenario_summary(name)}" for name in names]
    return names[pick(options, "Scenario", read)]


def choose_test_case(scenario: Scenario, read: Reader = input) -> str | None:
    """Which test case to talk to, when the scenario's suite names some; Enter takes the first."""
    suite = load_suite(scenario)
    cases = suite.keyed_test_cases() if suite else {}
    if not cases:
        return None
    width = max(len(name) for name in cases)
    options = [f"{name:<{width}}  {description}".rstrip() for name, description in cases.items()]
    return list(cases)[pick(options, "Test case", read)]


def checker(settings: Settings) -> Checker:
    """Each provider's problem, or None, asked of the vendor once and remembered."""
    answers: dict[str, str | None] = {}

    def check(provider: str) -> str | None:
        if provider not in answers:
            answers[provider] = vendor_problem(provider, settings)
        return answers[provider]

    return check


def offered_models(modality: Modality, settings: Settings) -> list[Model]:
    """The models whose vendor has a key in .env; the first is the default.

    A cascade needs one of each, so a modality with no key is fatal. A native
    model is optional, so no key just means the menu doesn't offer one.
    """
    offered: list[Model] = getattr(catalog(), modality)
    keyed = [model for model in offered if api_key(model.provider, settings) is not None]
    if not keyed and modality != "s2s":
        names = sorted({key_name(model.provider) for model in offered})
        raise SystemExit(f"no {modality} model has a key; set one of {', '.join(names)} in .env")
    return keyed


def choose_agent(
    scenario: Scenario,
    read: Reader = input,
    settings: Settings | None = None,
    check: Checker | None = None,
) -> Agent:
    """Cascade or native when there's a native model to offer, then a model per modality."""
    settings = settings or get_settings()
    check = check or checker(settings)
    native = False
    if offered_models("s2s", settings):
        options = ["cascade  an STT, an LLM and a TTS", "native   one speech-to-speech model"]
        native = pick(options, "Stack", read) == 1
    if native:
        return load_native_agent(scenario, choose_model("s2s", read, settings, check))
    picks = (choose_model(modality, read, settings, check) for modality in CASCADE)
    return load_cascade_agent(scenario, *picks)


def scripted(mode: Mode, scenario: Scenario, stack: Stack, test_case: str | None = None) -> str:
    """The command that runs what the menu picked, without the menu."""
    flag = "--scenario" if isinstance(scenario, str) else "--scenario-path"
    words = ["uv run corral", mode.name, flag, str(scenario)]
    if isinstance(stack, Native):
        words += ["--s2s", stack.s2s.id]
    else:
        words += ["--stt", stack.stt.id, "--llm", stack.llm.id, "--tts", stack.tts.id]
    if test_case:
        words += ["--test-case", test_case]
    return " ".join(words)


def flagged_agent(scenario: Scenario, args: argparse.Namespace) -> Agent:
    """The stack the flags name: one native model, else the cascade."""
    if args.s2s:
        return load_native_agent(scenario, args.s2s)
    return load_cascade_agent(scenario, args.stt, args.llm, args.tts)


def choose_model(
    modality: Modality,
    read: Reader = input,
    settings: Settings | None = None,
    check: Checker | None = None,
) -> str:
    """Pick a model whose vendor answers; Enter takes the first offered.

    A pick whose vendor fails its check says why and asks again.
    """
    settings = settings or get_settings()
    check = check or checker(settings)
    offered = offered_models(modality, settings)
    problems: dict[str, str] = {}
    while True:
        options = [
            f"{model.id}  ({problems[model.provider]})" if model.provider in problems else model.id
            for model in offered
        ]
        model = offered[pick(options, modality.upper(), read)]
        problem = check(model.provider)
        if problem is None:
            return model.id
        problems[model.provider] = problem
        print(problem)


def needs_assets(args: argparse.Namespace) -> str | None:
    """A selector that only means something with --assets, so it would be silently ignored."""
    for dest in ("metrics", "prompt_from"):
        if getattr(args, dest) and not args.assets:
            return f"--{dest.replace('_', '-')} needs --assets"
    return None


def at_a_terminal() -> bool:
    """Whether someone is watching: a benchmark then stays for Coval's scores and prints them.
    In a runner nobody is, the results are in Coval, and the process shouldn't bill for the wait."""
    return sys.stdout.isatty()


def has_coval_key(settings: Settings) -> bool:
    return settings.coval_api_key is not None and bool(settings.coval_api_key.get_secret_value())


def fail(parser: argparse.ArgumentParser, interactive: bool, message: str) -> NoReturn:
    """A plain line when someone is at the menu; usage plus the line when scripted."""
    if interactive:
        raise SystemExit(message)
    parser.error(message)


class _Parser(argparse.ArgumentParser):
    """The top-level parser. Its help also lists every mode's flags, a section per mode, laid
    out and colored by argparse like the sections above them, without accepting them itself."""

    shown: dict[str, list[argparse.Action]]

    def format_help(self) -> str:
        flags = self._get_formatter()
        for heading, actions in self.shown.items():
            flags.start_section(heading)
            flags.add_arguments(actions)
            flags.end_section()
        return super().format_help() + "\n" + flags.format_help()


def build_parser(settings: Settings | None = None) -> argparse.ArgumentParser:
    """``corral`` alone is the menu. A mode makes it a script, and each mode has its own help."""
    settings = settings or get_settings()
    offered = {m: [model.id for model in offered_models(m, settings)] for m in MODALITIES}
    models = "\n".join(f"  {m}  {', '.join(ids)}" for m, ids in offered.items() if ids)
    parser = _Parser(
        prog="corral",
        description="Wrangle a voice agent: talk to it, benchmark it on Coval, or check its keys."
        " Run it with no mode for an interactive menu.",
    )
    modes = parser.add_subparsers(
        dest="mode", metavar="mode", title="modes", parser_class=argparse.ArgumentParser
    )
    defaults: dict[str, Any] = {
        "mode": None,
        "scenario": os.environ.get("S2S_SCENARIO"),
        "test_case": None,
        "smoke": False,
        "sample": None,
        "full": False,
        "test_cases": [],
        "repeats": 1,
        "json": False,
        "assets": os.environ.get("S2S_ASSETS"),
        "personas": [],
        "metrics": [],
        "prompt_from": None,
        "collected_in": None,
        "scenario_path": None,
    }
    agent = argparse.ArgumentParser(add_help=False)
    for modality, ids in offered.items():
        native = modality == "s2s"
        default = os.environ.get(f"S2S_{modality.upper()}", None if native or not ids else ids[0])
        defaults[modality] = default
        if not ids:
            continue
        agent.add_argument(
            f"--{modality}",
            choices=ids,
            metavar="MODEL",
            default=default,
            help="one native model in place of the three"
            if native
            else f"the cascade's {modality.upper()}",
        )
    agent.add_argument(
        "--scenario",
        default=defaults["scenario"],
        help="the scenario directory",
    )
    agent.add_argument(
        "--scenario-path",
        metavar="DIR",
        help="a scenario directory kept outside corral, in place of --scenario",
    )
    parser.set_defaults(**defaults)
    epilog = f"models with a key in .env:\n{models}"
    talk = modes.add_parser(
        TALK.name,
        help=TALK.summary,
        description=TALK.summary.capitalize() + ".",
        parents=[agent],
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    talk.add_argument("--test-case", help="seed the scenario's tools for this test case")
    benchmark = modes.add_parser(
        BENCHMARK.name,
        allow_abbrev=False,
        help=BENCHMARK.summary,
        description=BENCHMARK.summary.capitalize() + ".",
        parents=[agent],
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    size = benchmark.add_mutually_exclusive_group()
    size.add_argument("--smoke", action="store_true", help="one test case, to check the wiring")
    size.add_argument(
        "--full", action="store_true", help="every test case, even when the suite samples"
    )
    size.add_argument(
        "--sample",
        type=positive,
        metavar="N",
        help="N test cases, the same ones all day",
    )
    size.add_argument(
        "--test-cases",
        type=names,
        default=[],
        metavar="NAMES",
        help="just these test cases, by the names the suite gives them",
    )
    benchmark.add_argument(
        "--repeats",
        type=positive,
        default=1,
        metavar="N",
        help="run each test case N times",
    )
    benchmark.add_argument(
        "--json",
        action="store_true",
        help="print the run ids and simulation ids as JSON on stdout, and don't wait for scores",
    )
    benchmark.add_argument(
        "--assets",
        default=defaults["assets"],
        metavar="SCENARIO.VERSION",
        help="run a scenario from the manifest at CORRAL_ASSETS_URI instead of --scenario",
    )
    benchmark.add_argument(
        "--personas",
        type=names,
        default=[],
        help="personas to run: names from the suite, or all",
    )
    benchmark.add_argument(
        "--metrics", type=names, default=[], help="with --assets: metrics to score"
    )
    benchmark.add_argument(
        "--collected-in",
        metavar="SCENARIO.VERSION",
        help="run only if the benchmarks registry collects this model on that scenario",
    )
    benchmark.add_argument(
        "--prompt-from",
        metavar="MODEL",
        help="with --assets: the agent whose prompt to use when the model isn't one of them",
    )

    def own(mode: argparse.ArgumentParser) -> list[argparse.Action]:
        return [a for a in mode._actions if a not in agent._actions and a.dest != "help"]

    parser.shown = {
        "talk and benchmark flags": agent._actions,
        "talk flags": own(talk),
        "benchmark flags": own(benchmark),
    }
    modes.add_parser(
        CHECK_ACCESS.name,
        help=CHECK_ACCESS.summary,
        description=CHECK_ACCESS.summary.capitalize()
        + ". One line per vendor and model; exits 1 when anything with a key fails.",
    )
    return parser


def names(value: str) -> list[str]:
    """A comma-separated flag as its names."""
    return [name.strip() for name in value.split(",") if name.strip()]


def positive(value: str) -> int:
    """A flag that counts something: a whole number of at least one."""
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError(f"{value!r} isn't a whole number of at least 1")
    return int(value)


def asset_run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> AssetRun:
    """The suite and prompt ``--assets`` names; Coval is asked for the agent's prompt."""
    settings = get_settings()
    api_key = settings.coval_api_key.get_secret_value() if settings.coval_api_key else ""
    try:
        with CovalClient(api_key, settings.coval_api_base) as coval:
            return load_asset_run(
                args.assets,
                personas=args.personas,
                metrics=args.metrics,
                model_id=args.s2s or args.llm,
                prompt_from=args.prompt_from,
                settings=settings,
                client=coval,
            )
    except (SyncError, ValueError) as error:
        fail(parser, False, str(error))


def not_collected(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str | None:
    """Why ``--collected-in`` stops this run, or None when the model is on the roster."""
    if not args.s2s:
        fail(parser, False, "--collected-in is for a native model; pass --s2s")
    settings = get_settings()
    api_key = settings.coval_api_key.get_secret_value() if settings.coval_api_key else ""
    try:
        with CovalClient(api_key, settings.coval_api_base) as coval:
            on_roster = collected(args.collected_in, args.s2s, settings=settings, client=coval)
    except (SyncError, ValueError) as error:
        fail(parser, False, str(error))
    return None if on_roster else f"{args.s2s} isn't collected in {args.collected_in}"


def main() -> None:
    settings = get_settings()
    try:
        load_private_models(settings)
    except AssetsError as error:
        raise SystemExit(str(error)) from None
    parser = build_parser(settings)
    args = parser.parse_args()
    interactive = args.mode is None
    if interactive:
        mode = choose_mode(settings=settings)
    else:
        mode = next(m for m in MODES if m.name == args.mode)
    needs = missing_for(mode, settings)
    if needs:
        fail(parser, interactive, f"{mode.name} needs: {needs}")
    if mode is CHECK_ACCESS:
        raise SystemExit(asyncio.run(run_check_access(settings)))
    misplaced = needs_assets(args)
    if misplaced:
        fail(parser, interactive, misplaced)
    if mode is BENCHMARK:
        # Coval answers for its key here, the way each vendor does for a model pick.
        problem = coval_problem(settings)
        if problem:
            fail(parser, interactive, problem)
        if args.collected_in:
            skipped = not_collected(parser, args)
            if skipped:
                print(f"skipped: {skipped}")
                return

    assets = None
    scenario: Scenario
    if args.assets:
        if args.scenario or args.scenario_path:
            fail(parser, interactive, "--assets names the scenario; drop --scenario")
        if interactive:
            fail(parser, interactive, "--assets runs from flags: corral benchmark --assets ...")
        assets = asset_run(parser, args)
        scenario = args.assets
    elif args.scenario_path:
        if args.scenario:
            fail(parser, interactive, "--scenario-path names the scenario; drop --scenario")
        try:
            scenario = scenario_at(args.scenario_path)
        except ValueError as error:
            fail(parser, interactive, str(error))
    elif args.scenario:
        try:
            scenario = known_scenario(args.scenario)
        except ValueError as error:
            fail(parser, interactive, str(error))
    elif interactive:
        scenario = choose_scenario(mode)
    else:
        scenario = TALK_SCENARIO if mode is TALK else BENCHMARK_SCENARIO
    request = None
    if assets:
        request = benchmark.run_request(
            assets.suite,
            assets.suite.workspace,
            smoke=args.smoke,
            today=datetime.now(UTC).date(),
            sample=args.sample,
            full=args.full,
            wait=at_a_terminal() and not args.json,
            test_cases=args.test_cases,
            repeats=args.repeats,
        )
        request = replace(
            request,
            workspace_source=assets.source,
            assets=args.assets,
            persona_names=assets.persona_names,
        )
    elif mode is BENCHMARK:
        try:
            named = require_suite(scenario).with_personas(args.personas)
            suite = resolve_assets(named, get_settings())
        except ValueError as error:
            fail(parser, interactive, str(error))
        workspace_id = suite.workspace or get_settings().corral_workspace_id
        request = benchmark.run_request(
            suite,
            workspace_id,
            smoke=args.smoke,
            today=datetime.now(UTC).date(),
            sample=args.sample,
            full=args.full,
            wait=at_a_terminal() and not args.json,
            test_cases=args.test_cases,
            repeats=args.repeats,
        )
        if named.assets:
            source = f"{get_settings().corral_assets_uri} ({named.assets})"
            request = replace(request, workspace_source=source)

    if request is not None:
        known = request.suite.keyed_test_cases() or request.suite.test_case_ids
        unknown = [name for name in args.test_cases if name not in known]
        if unknown:
            have = ", ".join(known) or "none it names"
            fail(
                parser,
                interactive,
                f"no test case {', '.join(unknown)} in the suite; it has {have}",
            )
    test_case = args.test_case
    if interactive and mode is TALK:
        test_case = choose_test_case(scenario)
    check = checker(settings)
    if assets:
        try:
            agent = load_asset_agent(
                args.assets,
                assets.system_prompt,
                args.s2s,
                args.stt,
                args.llm,
                args.tts,
                tools_file=assets.tools_file,
                call_file=assets.call_file,
            )
        except ValueError as error:
            fail(parser, interactive, str(error))
    elif interactive:
        agent = choose_agent(scenario, settings=settings, check=check)
    else:
        # argparse checks a flag against its choices, but not a default from the environment.
        try:
            agent = flagged_agent(scenario, args)
        except ValueError as error:
            fail(parser, interactive, str(error))
    # The menu checked each pick as it was made; a scripted run checks them all here.
    for model in agent.stack.rows:
        problem = check(model.provider)
        if problem:
            fail(parser, interactive, f"{model.id}: {problem}")
    configure_logging()
    try:
        code = run_mode(mode, agent, request, test_case, as_json=args.json)
    finally:
        if interactive:
            rerun = scripted(mode, scenario, agent.stack, test_case)
            print(f"\nTo rerun with the same options:\n{rerun}")
    raise SystemExit(code)


def run_mode(
    mode: Mode,
    agent: Agent,
    request: benchmark.RunRequest | None,
    test_case: str | None,
    *,
    as_json: bool = False,
) -> int:
    """Talk or benchmark through to the exit code. Ctrl+C ends either one cleanly."""
    try:
        if mode is TALK:
            asyncio.run(talk.run(agent, test_case))
            return 0
        assert request is not None  # noqa: S101
        return asyncio.run(benchmark.run(agent, request, as_json=as_json))
    except KeyboardInterrupt:
        return 0
    except (SyncError, ValueError) as error:
        raise SystemExit(f"corral: {error}") from None


if __name__ == "__main__":
    main()
