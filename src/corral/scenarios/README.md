# Scenarios

A scenario is a directory here with:

- `system-prompt.txt`: the prompt the agent runs
- `summary.txt`: its one line in the menu
- `coval.json`: the Coval suite it's benchmarked with. Leave this out for a
  talk-only scenario.
- `tools.json`: the tools the agent can call, if it has any. Leave this out and
  the agent just talks.

`default` is a plain assistant for trying models by voice.
`id_roulette` is one short call: the caller reads out a detail once and the
agent looks it up as it heard it. The details are account ids, emails, card
numbers, postal codes and spelled surnames, three of each. Its personas are a
quiet room and a landline with an air conditioner, so it shows which details
and which caller conditions make agents mishear.

## tools.json

`tools.json` is canned answers, like `id_roulette` has: each tool answers the
same thing however it's called, and a test case swaps in different answers.
Every call gets its own fake backend from it, so calls can't see each other.

A tool can fail before it works: `"fails_first_calls": 1` with a `"failure"` to
answer makes its first call answer the failure. And `tools.json` can count the
calls the agent made of a tool:

```json
"checks": [{"name": "tried_again", "tool": "reserve_book", "calls_at_least": 2}]
```

When the call ends each check goes to Coval on a span named `tool_calls`, as
`tool_calls.<name>`, 1 when the agent called the tool that often and 0 when it
didn't. Failed calls count.

## A backend

When the answers depend on what the agent did, `tools.json` names a backend
instead of listing tools. A backend is a small working system in
`corral/backends`: it has its own tools and rules, and it starts each call
holding only the rows the file gives it.

```json
{
  "backend": "callbacks",
  "data": {
    "callbacks": [
      {"reference": "R-1", "name": "Bo Lind", "reason": "invoice", "time_window": "morning"}
    ],
    "references": ["R-2"]
  },
  "end_state": {
    "callbacks": [
      {"reference": "R-1", "name": "Bo Lind", "reason": "invoice", "time_window": "morning"},
      {"reference": "R-2", "name": {"contains": "ruiz"}, "reason": {"any": true}, "time_window": "evening"}
    ]
  },
  "faults": {
    "request_callback": {"fails_first_calls": 1, "failure": {"error": "The desk is busy."}}
  },
  "checks": [{"name": "tried_again", "tool": "request_callback", "calls_at_least": 2}]
}
```

- `data` is what the backend holds when a call starts, in the backend's own
  shape. Every call starts from it again.
- `end_state` is the rows each table has to hold when the call ends. Every
  stated row needs a row of its own, and the table can't hold any other. A
  table you leave out has to be as it started, so a change nobody asked for
  counts against the call.
- A stated field is compared whole, whatever the case and spacing. Where the
  agent writes free text, use `{"contains": "..."}` or `{"any": true}`.
- `faults` make a tool's first calls answer a failure and do nothing.
- `test_cases` can give a case its own `data` and `end_state`.

When the call ends the comparison goes to Coval on a span named `end_state`:
`end_state.matches` is 1 when the tables are the stated ones, and
`end_state.rows_missing` and `end_state.rows_unexpected` count how far off they
are. A changed row is one of each. This span carries only these numbers, never
the stated rows. Each tool call's arguments and result still go to Coval with
the rest of the call, as they do for every scenario. Read the numbers with
custom trace metrics in `coval.json`.

A third span, `task`, carries `task.passed`: 1 when the tables are the stated
ones and every check held, 0 otherwise. A file with no `end_state` and no
`checks` sends none.

`callbacks` is a callback desk. `request_callback` saves a request for the
morning, the afternoon or the evening, and won't save a second one for the same
caller. `find_callbacks` finds a caller's requests and `cancel_callback` removes
one by its reference. `references` are the codes it hands out next.

To add a backend, write its rules in `corral/backends` and list it in
`BACKENDS`. Keep rows and names out of it: they belong to the scenario.

A scenario in this directory can also ship its own backend in a `tools.py`. It
has one function, `environment()`, that returns the backend for one call: a
list of tools, `start(test_case)` to seed it, `finish()` to clean up. Handlers
take the arguments as a dict and return the result. They never see Pipecat.

A tool in `tools.json` can also check what the agent passed it. List the check
by name with the right value for each argument: one string for every test case,
or a map from test case to its string, the way `id_roulette`'s `lookup` has
`"character_error_rate": {"value": {"email-1": "j.okafor_88@example.com", ...}}`.
When the call ends, the agent's first call of that tool is checked against the
test case's value. Case and spaces don't count, and punctuation only counts
where the right value has it, so an email's dots and @ matter but dashes in a
card number don't. The result goes to Coval on a span named after the check,
with one attribute per `<tool>.<argument>`, so `lookup.value` on a
`character_error_rate` span. Read it with a custom trace metric in `coval.json`,
the way `id_roulette` does.

A tool can also mark the end of the call with `"ends_call": true`, the way
`id_roulette`'s `lookup` does. Once that tool has returned and the agent has
said its next line, Corral asks Coval's caller to hang up, so the call doesn't
depend on the caller deciding to. Only use it where the prompt makes that line
the agent's last.

To seed the backend differently per test case, give each case in `coval.json`
a `test_case` naming the seed. When Coval calls, the agent asks Coval which
test case is on the line and seeds the backend for it, so the Coval key needs
`simulations:read`. A name the backend doesn't know fails before the run
starts.

## coval.json

**With IDs**
```json
{
  "workspace": "EXAMPLE_WORKSPACE_ID_123",
  "test_set": "EXAMPLE_TESTSET_ID_123",
  "personas": ["EXAMPLE_PERSONA_ID_123", "EXAMPLE_PERSONA_ID_456"],
  "metrics": ["EXAMPLE_METRIC_ID_123", "EXAMPLE_METRIC_ID_456"]
}
```

**With Full Spec**
```json
{
  "workspace": "EXAMPLE_WORKSPACE_ID_123",
  "test_set": {
    "display_name": "My suite",
    "test_cases": [
      {
        "input_str": "Ask for a dinner idea.",
        "expected_behaviors": ["Suggests a dish"]
      }
    ]
  },
  "personas": [
    {
      "name": "Easy caller",
      "persona_prompt": "Speak clearly and stay on task.",
      "voice_name": "aria",
      "language_code": "en-US"
    }
  ],
  "metrics": [
    {
      "metric_name": "Answered the request",
      "description": "Did the agent give the caller what they asked for?",
      "metric_type": "METRIC_LLM_BINARY",
      "prompt": "Did the agent answer every request the caller made?"
    }
  ]
}
```

You can mix the two. Use an id for anything you've already built in Coval,
and write out the rest. A written-out one is just what you'd send Coval's API
to create it, plus `test_cases` on the test set.

Corral makes the written-out ones in your workspace on the first run. After
that it keeps them in sync with the file, so edit the file, not Coval. It
finds them by name, and test cases by `input_str`, so anything in the
workspace with the same name gets updated to match. Delete a test case from
the file and it's gone from Coval too.

Every persona gets its own run.

To keep many test cases but place only some per run, set `sample` to how many.
Corral asks Coval for that many, picked by the UTC date, so every agent and
persona benchmarked the same day gets the same ones, and the set rotates from
day to day. `id_roulette` uses `"sample": 1`. `--smoke` still picks one at
random.

`workspace` is where all of it lives. If you leave it out, Corral uses
`CORRAL_WORKSPACE_ID` from your `.env`. If that's empty too, it finds the
workspace called Corral, or makes it, and saves the id to your `.env`.

**With assets**
```json
{ "assets": "workflow-bank.v1", "personas": ["clean"], "metrics": ["judge", "latency"] }
```
Instead of ids, name a `<scenario>.<version>` in a manifest shaped like the
scenario map `benchmark-infra/assets` publishes, and set `CORRAL_ASSETS_URI`
to it: `gs://coval-bench-asset-versions/coval-benchmarking/scenario_map.json`
for the production assets, or a local file with the same shape for another
org. The workspace, test set, personas and metrics come from that entry.
`personas` are its conditions and `metrics` its metric names; leave either out
for all of them. A gs:// manifest is read with your Google login
(`gcloud auth application-default login`) and needs
`roles/storage.objectViewer` on the bucket.

To benchmark your own agent, add a directory with a prompt, a summary and
a `coval.json`. It shows up in the menu on its own.

A scenario doesn't have to live here. Pass `--scenario-path` a directory with
the same files, like `--scenario-path ./my-scenario`. One kept outside Corral
is data only: Corral reads its files and never runs code from it, so a
`tools.py` or a symlink in it is refused.

Its `coval.json` still writes to Coval like any other. Whatever in the
workspace shares a name with its test set, personas or metrics gets updated to
match, and test cases it doesn't list are deleted. Read the `coval.json` of a
scenario you didn't write before you run it, and give it its own workspace if
the names might clash.
