# Copyright 2026 The Coval Benchmarks Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import importlib.util
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from corral import cli
from corral.cli import (
    BENCHMARK,
    CHECK_ACCESS,
    TALK,
    build_parser,
    checker,
    choose_agent,
    choose_mode,
    choose_model,
    choose_scenario,
    choose_test_case,
    flagged_agent,
    known_scenario,
    needs_assets,
    offered_models,
    scenario_at,
    scripted,
)
from corral.config import Settings
from corral.scenarios import Suite

KEYS: dict[str, Any] = {
    "coval_api_key": "ck",
    "deepgram_api_key": "dg",
    "openai_api_key": "oa",
    "elevenlabs_api_key": "el",
    "soniox_api_key": "sx",
    "gemini_api_key": "gm",
}
ALL_KEYS = Settings(_env_file=None, **KEYS)


def answers_fine(_provider: str) -> str | None:
    return None


def test_each_role_lists_its_models_and_enter_takes_the_first(
    capsys: pytest.CaptureFixture[str],
) -> None:
    answers = iter(["zero", "9", "2"])
    chosen = choose_model(
        "llm", read=lambda _prompt: next(answers), settings=ALL_KEYS, check=answers_fine
    )
    assert chosen == "google/gemini-2.5-flash"
    out = capsys.readouterr().out
    assert "1. openai/gpt-4.1\n2. google/gemini-2.5-flash\n" in out
    assert out.count("pick a number from 1 to 2, or Enter for 1") == 2
    stt = choose_model("stt", read=lambda _prompt: "  ", settings=ALL_KEYS, check=answers_fine)
    assert stt == "deepgram/nova-3"


def test_only_models_with_a_key_are_offered(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    values: dict[str, Any] = {**KEYS, "deepgram_api_key": None}
    no_deepgram = Settings(_env_file=None, **values)
    prompts: list[str] = []

    def read(prompt: str) -> str:
        prompts.append(prompt)
        return ""

    assert choose_model("stt", read, no_deepgram, answers_fine) == "soniox/stt-rt-v6"
    out = capsys.readouterr().out
    assert "1. soniox/stt-rt-v6\n" in out and "deepgram" not in out
    assert prompts == ["[1-1, default 1]: "]
    assert [m.id for m in offered_models("stt", no_deepgram)] == ["soniox/stt-rt-v6"]
    monkeypatch.delenv("S2S_STT", raising=False)
    parser = build_parser(no_deepgram)
    assert parser.parse_args(["benchmark"]).stt == "soniox/stt-rt-v6"
    assert (
        parser.parse_args(["talk", "--test-case", "already-booked"]).test_case == "already-booked"
    )
    assert parser.parse_args(["talk"]).test_case is None
    assert "  stt  soniox/stt-rt-v6\n" in mode_help(parser, "talk")
    with pytest.raises(SystemExit):
        parser.parse_args(["benchmark", "--stt", "deepgram/nova-3"])
    monkeypatch.setenv("S2S_STT", "deepgram/nova-3")
    assert build_parser(no_deepgram).parse_args(["benchmark"]).stt == "deepgram/nova-3"


def test_no_key_for_a_modality_says_which_to_set() -> None:
    unset: dict[str, Any] = {"openai_api_key": None, "gemini_api_key": None, "xai_api_key": None}
    none = Settings(_env_file=None, **{**KEYS, **unset})
    with pytest.raises(SystemExit, match="set one of GEMINI_API_KEY, OPENAI_API_KEY, XAI_API_KEY"):
        choose_model("llm", read=lambda _prompt: "", settings=none, check=answers_fine)
    with pytest.raises(SystemExit, match="no llm model has a key"):
        build_parser(none)


def test_a_vendor_that_does_not_answer_is_asked_again(capsys: pytest.CaptureFixture[str]) -> None:
    asked: list[str] = []

    def check(provider: str) -> str | None:
        asked.append(provider)
        return "openai returned 401" if provider == "openai" else None

    answers = iter(["1", "2"])
    chosen = choose_model("llm", read=lambda _prompt: next(answers), settings=ALL_KEYS, check=check)
    assert chosen == "google/gemini-2.5-flash"
    out = capsys.readouterr().out
    assert (
        "openai returned 401\nLLM\n1. openai/gpt-4.1  (openai returned 401)\n2. google/gemini"
        in out
    )
    assert asked == ["openai", "google"]


def test_the_checker_asks_each_vendor_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def probe(provider: str, _settings: Settings) -> str | None:
        calls.append(provider)
        return None

    monkeypatch.setattr("corral.cli.vendor_problem", probe)
    check = checker(ALL_KEYS)
    assert check("soniox") is None and check("soniox") is None and check("google") is None
    assert calls == ["soniox", "google"]


def test_the_mode_menu_says_what_each_mode_still_needs(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    assert choose_mode(read=lambda _prompt: "2", settings=ALL_KEYS).name == "benchmark"
    heading, talk, benchmark, check_access, *rest = capsys.readouterr().out.splitlines()
    assert heading == "Mode"
    assert talk.startswith("1. talk") and "(needs: uv sync)" in talk
    assert benchmark.startswith("2. benchmark") and "(needs" not in benchmark
    assert check_access.startswith("3. check-access") and "(needs" not in check_access
    assert "4." not in "\n".join(rest)
    values: dict[str, Any] = {**KEYS, "coval_api_key": None}
    no_coval = Settings(_env_file=None, **values)
    choose_mode(read=lambda _prompt: "1", settings=no_coval)
    _, _, benchmark, *_ = capsys.readouterr().out.splitlines()
    assert benchmark.endswith("(needs: COVAL_API_KEY in .env)")


def test_talk_asks_which_seed_when_the_suite_names_test_cases(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cases = [
        {"test_case": "book-cleaning", "description": "The slot is free"},
        {"test_case": "already-booked", "description": "The patient already has one"},
    ]
    suite = Suite(test_set={"test_cases": cases}, personas=["p1"])
    with patch.object(cli, "load_suite", return_value=suite):
        assert choose_test_case("dental", read=lambda _prompt: "2") == "already-booked"
        out = capsys.readouterr().out.splitlines()
        assert out[0] == "Test case"
        assert out[1].startswith("1. book-cleaning   The slot is free")
        assert out[2].startswith("2. already-booked  The patient already has one")
        assert choose_test_case("dental", read=lambda _prompt: "") == "book-cleaning"


def test_talk_asks_nothing_when_the_suite_has_no_test_case_keys(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert choose_test_case("default", read=lambda _prompt: "9") is None
    assert capsys.readouterr().out == ""


def test_a_scenario_that_does_not_exist_says_which_do() -> None:
    assert known_scenario("id_roulette") == "id_roulette"
    have = "have default, id_roulette"
    with pytest.raises(ValueError, match=f"no scenario 'dental'; {have}"):
        known_scenario("dental")


def test_a_scenario_path_is_a_folder_with_a_prompt(tmp_path: Path) -> None:
    (tmp_path / "system-prompt.txt").write_text("Be brief.")
    assert scenario_at(str(tmp_path)) == tmp_path
    with pytest.raises(ValueError, match="no scenario at .*/nope; it needs a system-prompt.txt"):
        scenario_at(f"{tmp_path}/nope")


def test_the_rerun_command_names_a_scenario_the_way_it_was_given(tmp_path: Path) -> None:
    stack = choose_agent("default", lambda _prompt: "", ALL_KEYS, answers_fine).stack
    assert "--scenario default " in scripted(TALK, "default", stack)
    assert f"--scenario-path {tmp_path} " in scripted(TALK, tmp_path, stack)


def test_benchmark_offers_only_scenarios_with_coval_ids(capsys: pytest.CaptureFixture[str]) -> None:
    assert choose_scenario(TALK, read=lambda _prompt: "2") == "id_roulette"
    out = capsys.readouterr().out
    assert "1. default      helpful assistant\n" in out
    assert "2. id_roulette  does the agent hear spelled-out details right the first time\n" in out
    assert choose_scenario(BENCHMARK, read=lambda _prompt: "1") == "id_roulette"
    out = capsys.readouterr().out
    assert "default" not in out and out.startswith("Scenario\n1. id_roulette")


@pytest.mark.parametrize("key", [KeyboardInterrupt, EOFError])
def test_ctrl_c_or_ctrl_d_at_a_menu_exits_without_a_traceback(key: type[BaseException]) -> None:
    def read(_prompt: str) -> str:
        raise key

    with pytest.raises(SystemExit) as exited:
        choose_scenario(TALK, read=read)
    assert exited.value.code == 130


def mode_help(parser: Any, mode: str) -> str:
    subparsers = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    text: str = subparsers.choices[mode].format_help()
    return text


def test_each_mode_only_takes_its_own_flags(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser(ALL_KEYS)
    for argv in (
        ["benchmark", "--test-case", "x"],
        ["talk", "--smoke"],
        ["check-access", "--smoke"],
        ["check-access", "--s2s", "openai/gpt-realtime-2.1"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(argv)
        assert "unrecognized arguments" in capsys.readouterr().err
    assert parser.parse_args(["benchmark", "--smoke"]).smoke is True
    picked = parser.parse_args(["benchmark", "--test-cases", "email-1, zip-2", "--repeats", "3"])
    assert (picked.test_cases, picked.repeats, picked.json) == (["email-1", "zip-2"], 3, False)
    with pytest.raises(SystemExit):
        parser.parse_args(["benchmark", "--test-cases", "email-1", "--smoke"])
    assert "not allowed with" in capsys.readouterr().err
    assert parser.parse_args(["check-access"]).mode == "check-access"
    menu = parser.parse_args([])
    assert menu.mode is None and menu.smoke is False and menu.stt == "deepgram/nova-3"
    assert menu.scenario_path is None


def test_the_help_lists_the_modes_then_every_flag_and_model() -> None:
    parser = build_parser(ALL_KEYS)
    top = parser.format_help()
    for mode in (TALK, BENCHMARK, CHECK_ACCESS):
        assert any(
            line.split()[:1] == [mode.name] and mode.summary in line for line in top.splitlines()
        )
    assert "--smoke" in top and "--prompt-from" in top
    assert "models with a key" not in top and "soniox/stt-rt-v6" not in top
    assert "--smoke" in mode_help(parser, "benchmark") and "--test-case " not in mode_help(
        parser, "benchmark"
    )
    assert "models with a key in .env" in mode_help(parser, "talk")
    assert "--stt" not in mode_help(parser, "check-access")


def test_a_native_model_is_a_stack_of_its_own_at_the_menu_and_on_the_flags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    answers = iter(["2", "2"])
    native = choose_agent("default", lambda _prompt: next(answers), ALL_KEYS, answers_fine)
    assert native.slug == "openai-gpt-realtime-2.1-mini"
    out = capsys.readouterr().out
    assert "1. cascade  an STT, an LLM and a TTS\n2. native   one speech-to-speech model\n" in out
    answers = iter(["", "", "2", ""])
    cascade = choose_agent("default", lambda _prompt: next(answers), ALL_KEYS, answers_fine)
    assert cascade.slug == "deepgram-nova-3--google-gemini-2.5-flash--elevenlabs-eleven-flash-v2"
    values: dict[str, Any] = {**KEYS, "openai_api_key": None}
    no_openai = Settings(_env_file=None, **values)
    answers = iter(["2", ""])
    other = choose_agent("default", lambda _prompt: next(answers), no_openai, answers_fine)
    assert other.slug == "google-gemini-3.8-live"
    no_native: dict[str, Any] = {
        "openai_api_key": None,
        "gemini_api_key": None,
        "elevenlabs_api_key": None,
    }
    assert offered_models("s2s", Settings(_env_file=None, **{**KEYS, **no_native})) == []

    parser = build_parser(ALL_KEYS)
    offered = "  s2s  openai/gpt-realtime-2.1, openai/gpt-realtime-2.1-mini, openai/gpt-live-1, "
    assert offered in mode_help(parser, "talk")
    args = parser.parse_args(["talk", "--s2s", "openai/gpt-realtime-2.1"])
    assert flagged_agent("default", args).slug == "openai-gpt-realtime-2.1"
    assert flagged_agent("default", parser.parse_args(["talk"])).slug.startswith("deepgram-")
    assert "openai/gpt-live-1" not in mode_help(build_parser(no_openai), "talk")


def test_the_assets_flags_belong_to_benchmark_and_split_on_commas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("S2S_ASSETS", raising=False)
    flags = ["--assets", "workflow-bank.v1", "--personas", "clean, hard", "--metrics", "judge"]
    args = build_parser(ALL_KEYS).parse_args(["benchmark", *flags])
    assert (args.assets, args.personas, args.metrics) == (
        "workflow-bank.v1",
        ["clean", "hard"],
        ["judge"],
    )
    assert needs_assets(args) is None
    with pytest.raises(SystemExit):
        build_parser(ALL_KEYS).parse_args(["talk", "--assets", "workflow-bank.v1"])


def test_collected_in_is_a_benchmark_flag_that_names_a_roster_scenario() -> None:
    flags = ["--assets", "workflow-bank.v1", "--collected-in", "workflow-bank.v1"]
    args = build_parser(ALL_KEYS).parse_args(["benchmark", *flags])
    assert args.collected_in == "workflow-bank.v1"
    assert build_parser(ALL_KEYS).parse_args(["benchmark"]).collected_in is None
    with pytest.raises(SystemExit):
        build_parser(ALL_KEYS).parse_args(["talk", "--collected-in", "workflow-bank.v1"])


def test_the_asset_selectors_need_assets_but_personas_do_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("S2S_ASSETS", raising=False)
    flags = ["--scenario", "id_roulette", "--personas", "ID Roulette: quiet room"]
    args = build_parser(ALL_KEYS).parse_args(["benchmark", *flags])
    assert needs_assets(args) is None
    flags = ["--metrics", "judge"]
    args = build_parser(ALL_KEYS).parse_args(["benchmark", *flags])
    assert needs_assets(args) == "--metrics needs --assets"
    flags = ["--prompt-from", "openai/gpt-realtime-2"]
    args = build_parser(ALL_KEYS).parse_args(["benchmark", *flags])
    assert needs_assets(args) == "--prompt-from needs --assets"


def test_sample_is_a_count_and_excludes_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser(ALL_KEYS)
    assert parser.parse_args(["benchmark", "--sample", "5"]).sample == 5
    assert parser.parse_args(["benchmark"]).sample is None
    for argv in (["--sample", "0"], ["--sample", "two"], ["--sample", "2", "--smoke"]):
        with pytest.raises(SystemExit):
            parser.parse_args(["benchmark", *argv])
        err = capsys.readouterr().err
        assert "at least 1" in err or "not allowed with" in err


def test_the_menu_ends_with_the_command_that_skips_it() -> None:
    cascade = choose_agent("default", lambda _prompt: "", ALL_KEYS, answers_fine)
    assert scripted(TALK, "default", cascade.stack, "book-cleaning") == (
        "uv run corral talk --scenario default --stt deepgram/nova-3 --llm openai/gpt-4.1"
        " --tts elevenlabs/eleven_flash_v2 --test-case book-cleaning"
    )
    answers = iter(["2", "1"])
    native = choose_agent("default", lambda _prompt: next(answers), ALL_KEYS, answers_fine)
    assert scripted(BENCHMARK, "id_roulette", native.stack) == (
        "uv run corral benchmark --scenario id_roulette --s2s openai/gpt-realtime-2.1"
    )
