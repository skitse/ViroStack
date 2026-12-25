"""The versioned ``status --json`` contract: one table drives the validator and the generated docs.

``docs/usage/status-schema.md`` is generated from this module (``scripts/generate_status_schema.py``)
and ``tests/test_status_monitoring.py`` checks it is current and that real reports validate.
Within ``virostack.status/1`` fields are only added; removing or renaming one, or changing what a
value means, needs ``virostack.status/2``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path, PurePosixPath

from lib.producer_states import PRODUCER_WORDS, producer_state
from lib.states import PUBLIC

SCHEMA = "virostack.status/1"
DOCS_PATH = "docs/usage/status-schema.md"
REPO = Path(__file__).resolve().parents[3]
ACTIVE_PHASES = ("running", "failing")

PHASES = {
    "not_started": "No attempt is recorded and no controller holds the run.",
    "running": "A controller holds the run and is alive (pid checked on its host, or the scheduler "
    "reports the controller's Slurm job active), and no job has failed so far.",
    "failing": "Running, but at least one job already failed; with keep-going unrelated jobs continue.",
    "failed": "The latest attempt ended with a failure.",
    "interrupted": "The controller stopped without finishing: its guard is stale (same host, dead pid), "
    "its Slurm job has ended, or an attempt record says running while no guard exists.",
    "stage_complete": "The latest attempt stopped on purpose at a stage (`--stage`, recorded as "
    "Snakemake --until) and everything up to there succeeded; the rest of the run has not run yet.",
    "succeeded": "The latest attempt finished successfully. Module states are recorded, not "
    "scientific acceptance.",
    "unknown": "Status cannot decide: the guard owner record is unreadable, or the controller is on "
    "another host and the scheduler cannot be asked about it.",
}

EXIT_CLASSES = {
    "oom": "Scheduler state OUT_OF_MEMORY, or a tail line such as `out of memory`, `oom-kill`, "
    "`MemoryError`, `std::bad_alloc`, `Cannot allocate memory`.",
    "timeout": "Scheduler state TIMEOUT/DEADLINE, or `DUE TO TIME LIMIT` in a tail.",
    "disk": "`No space left on device`, `Errno 28`, `Disk quota exceeded` and similar in a tail.",
    "node_failure": "Scheduler state NODE_FAIL/BOOT_FAIL.",
    "cancelled": "Scheduler state CANCELLED/PREEMPTED/REVOKED, or `CANCELLED` in a tail.",
    "scheduler_config": "The Slurm generic log for this job reports an invalid or unsafe watchdog "
    "configuration before the rule ran.",
    "tool_error": "None of the above, but the job's logs contain output: the tool itself reported the "
    "error (read `log_tails`).",
    "unknown": "No evidence: no scheduler state and no log output.",
}

NEXT_RULES = (
    "not_started",
    "running",
    "failing",
    "interrupted",
    "stale_guard",
    "guard_other_host",
    "guard_unreadable",
    "release_not_verified",
    "modules_added",
    "config_changed",
    "failed",
    "stage_complete",
    "succeeded",
    "unknown",
)

SUGGESTION_LIMIT = 2
QUIET_NEXT_RULES = (
    "running",
    "failing",
    "guard_other_host",
    "guard_unreadable",
    "unknown",
    "release_not_verified",
)
SUGGESTION_RULES = {
    "methods_draft": "`next.rule` is `succeeded`. Command: `python scripts/pipeline.py methods --run RUN` "
    "(plus `--output DIR` when the run is not under `PROJECT/runs/`). Writes a methods draft, software "
    "table and citations; not read-only.",
    "extend_reuse": "`next.rule` is `config_changed`, the latest attempt finished the whole run, and the "
    "configuration enables modules the run did not have (`config_drift.newly_enabled`). Command: "
    "`python scripts/pipeline.py extend --from-run RUN --config CONFIG --output NEW.yaml --run NEW_RUN "
    "--dry-run`, which writes nothing; the user chooses `NEW.yaml` and `NEW_RUN`. Read-only.",
    "resume_frozen_release": "`next.command` is a `resume`, the run's release verifies, its code equals the "
    "code the run recorded, and this checkout's code does not (resume from here would refuse with "
    "`IDN002`). Command: the same resume started as `python RELEASE/scripts/pipeline.py`, RELEASE being "
    "`identity.release.path`. Not read-only.",
}

ENUMS = {
    "phase": tuple(PHASES),
    "next.rule": NEXT_RULES,
    "suggestions[].rule": tuple(SUGGESTION_RULES),
    "progress.source": ("snakemake_log", "none"),
    "failed_jobs[].exit_class": tuple(EXIT_CLASSES),
    "guard.liveness": ("alive", "dead", "unknown_other_host", "unreadable"),
}

# Paths whose object keys are not fixed by this contract (described, but free to grow).
OPEN = {"guard.owner", "attempts.latest", "attempts.all[]", "identity", "config_drift", "reuse", "controller"}


def module_states_description(example: str = "") -> str:
    return (
        "Module name -> public state of its `status.json` (`unknown` if none, `unreadable` if it has no "
        "known word): its `state`; for a record from an earlier run that has only `status`, that word "
        "translated as in Module states. A module without `results/MODULE/status.json` shows the states "
        "of its per-sample or per-step records (`status.json`, `*.status.json`, `*_status.json` at any "
        f"depth below `results/MODULE/`{example}), as `mixed: a=1, b=2` when they differ."
    )


R, OPTIONAL = True, False  # required / optional key
FIELDS: list[tuple[str, str, bool, str]] = [
    ("schema", "string", R, f"Always `{SCHEMA}` for this contract. Compare the whole string."),
    ("generated", "string", R, "When the report was made (ISO 8601, UTC)."),
    ("run", "string", R, "Absolute run directory."),
    ("phase", "string", R, "Where the run stands; one of the phase values above."),
    ("brief", "string", R, "The one-line summary that `--brief` prints. Paste it unchanged."),
    ("next", "object", R, "The single safe next step."),
    (
        "next.rule",
        "string",
        R,
        "Decision row that matched (docs/usage/recovery.md): " + ", ".join(NEXT_RULES),
    ),
    (
        "next.command",
        "string",
        R,
        "A `python scripts/pipeline.py ...` command, or one action word: `wait`, `inspect_failures`, "
        "`verify_on_other_host`, `inspect_manually`. `CONFIG` stands for the configuration when "
        "`--config` was not given. A `resume` or `add` carries the `--profile`, `--cores` and "
        "`--conda-prefix` the latest attempt was started with (`attempts.latest.execution`); when that "
        "attempt recorded none, or its profile no longer exists, `next.why` says what to pass by hand.",
    ),
    (
        "next.read_only",
        "boolean",
        R,
        "False when the command starts computation or changes the run or project (`run`, `resume`, `add`, "
        "`extend`, ...): an assistant offers it to the user as a question and does not run it itself, also "
        'when the user asked to "restart" or "continue" the run. The text report marks it '
        "`# not read-only, ask the user first`.",
    ),
    ("next.why", "string", R, "One sentence explaining the row."),
    (
        "suggestions",
        "array",
        R,
        f"Optional extra steps beside `next`, at most {SUGGESTION_LIMIT}; empty when none apply and always "
        "empty when `next` says wait, stop or ask (see Suggestions).",
    ),
    ("suggestions[]", "object", R, ""),
    ("suggestions[].rule", "string", R, "Which suggestion rule matched: " + ", ".join(SUGGESTION_RULES)),
    (
        "suggestions[].command",
        "string",
        R,
        "A `pipeline.py` command. Capitalised words (`CONFIG`, `NEW.yaml`, `NEW_RUN`, `DIR`) are for "
        "the user to fill in.",
    ),
    ("suggestions[].why", "string", R, "One sentence: why this is offered and what it does."),
    (
        "suggestions[].read_only",
        "boolean",
        R,
        "True when the command writes nothing. Anything else needs the user's go-ahead first.",
    ),
    ("progress", "object", R, "Step counts of the latest attempt (see Progress source)."),
    ("progress.source", "string", R, "`snakemake_log` or `none` (counts unknown, all values null)."),
    ("progress.done", "integer|null", R, "Steps done, from Snakemake's own `N of M steps` line."),
    ("progress.total", "integer|null", R, "Steps this attempt has to run (grows after a checkpoint)."),
    ("progress.percent", "number|null", R, "100 x done / total, one decimal."),
    ("progress.by_rule", "array", R, "One entry per rule, in Snakemake's `Job stats` order."),
    ("progress.by_rule[]", "object", R, ""),
    ("progress.by_rule[].rule", "string", R, "Rule name."),
    ("progress.by_rule[].done", "integer", R, "Jobs of this rule that finished (`Finished jobid` lines)."),
    ("progress.by_rule[].total", "integer", R, "Jobs of this rule in `Job stats` (at least `done`)."),
    ("progress.snakemake_log", "string|null", R, "The Snakemake log the counts come from."),
    ("running_jobs", "object", R, "Jobs started (on Slurm: submitted) and neither finished nor failed."),
    ("running_jobs.count", "integer", R, "How many such jobs there are."),
    ("running_jobs.listed", "integer", R, "How many are listed in `jobs` (at most 50)."),
    (
        "running_jobs.jobs",
        "array",
        R,
        "The jobs. When `phase` is not running/failing these were in flight when the controller "
        "stopped; on Slurm they may still be queued or running.",
    ),
    ("running_jobs.jobs[]", "object", R, ""),
    ("running_jobs.jobs[].rule", "string", R, "Rule name."),
    ("running_jobs.jobs[].jobid", "string", R, "Snakemake job id within this attempt's log."),
    ("running_jobs.jobs[].wildcards", "object", R, "Wildcard name -> value (often the sample)."),
    ("running_jobs.jobs[].wildcards.*", "string", R, ""),
    ("running_jobs.jobs[].since", "string|null", R, "Snakemake's timestamp of the start, as printed."),
    ("running_jobs.jobs[].scheduler_job_id", "string|null", R, "Slurm (or cluster) job id when submitted."),
    ("running_jobs.jobs[].scheduler_log", "string|null", R, "Slurm executor log file of the job."),
    ("failed_jobs", "array", R, "Failed jobs of the latest attempt; empty when none."),
    ("failed_jobs[]", "object", R, ""),
    ("failed_jobs[].rule", "string", R, "Rule name."),
    ("failed_jobs[].jobid", "string", R, "Snakemake job id within this attempt's log."),
    ("failed_jobs[].wildcards", "object", R, "Wildcard name -> value (often the sample)."),
    ("failed_jobs[].wildcards.*", "string", R, ""),
    ("failed_jobs[].logs", "array", R, "Declared log files, then the scheduler log when known."),
    ("failed_jobs[].logs[]", "string", R, ""),
    ("failed_jobs[].log_tails", "object", R, "Log path -> its last 20 lines (redacted), or null if absent."),
    ("failed_jobs[].log_tails.*", "array|null", R, ""),
    ("failed_jobs[].log_tails.*[]", "string", R, ""),
    ("failed_jobs[].output", "string|null", R, "Output files as Snakemake printed them."),
    ("failed_jobs[].message", "string|null", R, "Snakemake's `message:` (Slurm: the job state text)."),
    ("failed_jobs[].scheduler_job_id", "string|null", R, "Slurm (or cluster) job id when known."),
    ("failed_jobs[].scheduler_state", "string|null", R, "Scheduler state from `sacct` or the message."),
    ("failed_jobs[].exit_class", "string", R, "Why it failed; one of the exit classes above."),
    ("failed_jobs[].exit_evidence", "string|null", R, "The state or log line that decided `exit_class`."),
    ("failed_jobs[].hint", "string", R, "What that class usually needs."),
    ("failed_jobs[].snakemake_log", "string", R, "The Snakemake log the job was found in."),
    ("timing", "object", R, "Times of the latest attempt."),
    ("timing.started", "string|null", R, "Attempt start (ISO 8601)."),
    ("timing.ended", "string|null", R, "Attempt end (ISO 8601); null while it runs."),
    ("timing.elapsed_seconds", "integer|null", R, "Seconds from start to end, or to now while running."),
    (
        "timing.eta_seconds",
        "integer|null",
        R,
        "Estimated seconds left; only while running/failing with at least one step done. An estimate.",
    ),
    ("timing.eta_basis", "string|null", R, "How `eta_seconds` was estimated; null when there is none."),
    ("guard", "object", R, "The writer guard `RUN/.writer` (docs/usage/recovery.md#writer-guard)."),
    ("guard.present", "boolean", R, "Whether a guard exists."),
    ("guard.owner", "object|null", OPTIONAL, "Owner record: attempt, pid, hostname, slurm_job_id, started."),
    ("guard.liveness", "string", OPTIONAL, "`alive`, `dead`, `unknown_other_host` or `unreadable`."),
    ("guard.checked_on", "string", OPTIONAL, "Host where liveness was checked."),
    (
        "guard.scheduler_state",
        "string|null",
        OPTIONAL,
        "Controller job state from `sacct` (other host only).",
    ),
    ("attempts", "object", R, "Every attempt of the run, failed ones included."),
    ("attempts.count", "integer", R, "Number of attempts."),
    ("attempts.latest", "object|null", R, "The newest attempt (same keys as an entry of `all`)."),
    ("attempts.all", "array", R, "Oldest first."),
    (
        "attempts.all[]",
        "object",
        R,
        "attempt, state (`running`, `succeeded`, `failed`, `interrupted`), interrupted, started, "
        "ended, release, appended_modules, until (Snakemake --until targets; empty for a full attempt), "
        "execution (`profile`: the resolved `--profile` path, `cores`: an explicit `--cores`, "
        "`conda_prefix`: an explicit `--conda-prefix`, each null when not given; the whole value is null "
        "for an attempt that did not record them, such as one started before this field existed).",
    ),
    ("modules", "object", R, module_states_description()),
    ("modules.*", "string", R, ""),
    ("identity", "object", R, "Project, creation time, release and frozen configuration checks."),
    (
        "config_drift",
        "object",
        R,
        "Differences between `--config` and the run (`checked: false` without it). `added_modules` lists "
        "newly enabled modules only when nothing else changed (then `add` applies); `newly_enabled` lists "
        "them regardless.",
    ),
    ("reuse", "object|null", R, "Products reused from another run (`extend`), or null."),
    ("controller", "object|null", R, "The last detached controller (`run --detach`), or null."),
    (
        "accepted_stages",
        "array",
        R,
        "Stage acceptance records under `RUN/stages/` (`scripts/acceptance.py --run RUN --stage NAME`), "
        "oldest first; empty when none. A record says a person checked the stage's module states and "
        "files; the workflow never reads it.",
    ),
    ("accepted_stages[]", "object", R, ""),
    ("accepted_stages[].stage", "string", R, "Stage name (config/stages.yaml)."),
    (
        "accepted_stages[].accepted_at",
        "string|null",
        R,
        "When it was accepted (ISO 8601); null if unreadable.",
    ),
    ("accepted_stages[].accepted_by", "string|null", R, "User who accepted it; null if unreadable."),
    ("accepted_stages[].record", "string", R, "Path of the record file."),
]

TYPES = {path: kind for path, kind, _, _ in FIELDS}
TYPES[""] = "object"


def type_ok(value: object, kind: str) -> bool:
    checks = {
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "null": lambda v: v is None,
    }
    return any(checks[name](value) for name in kind.split("|"))


def child(path: str, key: str) -> str:
    named = f"{path}.{key}" if path else key
    return f"{path}.*" if named not in TYPES and f"{path}.*" in TYPES else named


def required_children(path: str) -> list[str]:
    """Required keys directly below an object path."""
    prefix = f"{path}." if path else ""
    found = []
    for name, _, required, _ in FIELDS:
        rest = name[len(prefix) :] if name.startswith(prefix) else None
        if required and rest and "." not in rest and "[" not in rest and rest != "*":
            found.append(name)
    return found


def validate(report: dict) -> list[str]:
    """Problems of one report against the contract; an empty list means it conforms."""
    problems = list(_problems(report, ""))
    if report.get("schema") != SCHEMA:
        problems.append(f"schema: expected {SCHEMA}")
    return problems


def _problems(value: object, path: str) -> Iterator[str]:
    """Problems of one value and of everything below it that the contract describes."""
    kind = TYPES.get(path)
    if kind is None:
        yield f"{path}: not in the contract"
        return
    if not type_ok(value, kind):
        yield f"{path}: expected {kind}, got {type(value).__name__}"
        return
    if path in ENUMS and value not in ENUMS[path]:
        yield f"{path}: {value!r} is not one of {', '.join(ENUMS[path])}"
    if path in OPEN:
        return
    if isinstance(value, dict):
        absent = [key for key in required_children(path) if key.rsplit(".", 1)[-1] not in value]
        yield from (f"{key}: missing" for key in absent)
    for item, below in _items(value, path):
        yield from _problems(item, below)


def _items(value: object, path: str) -> list[tuple[object, str]]:
    """(value, its contract path) of everything directly inside a map or array."""
    if isinstance(value, dict):
        return [(item, child(path, key)) for key, item in value.items()]
    if isinstance(value, list):
        return [(item, f"{path}[]") for item in value]
    return []


BRIEF_FORMAT = (
    "NAME: PHASE | DONE/TOTAL steps (PERCENT%) | running N | failed N[: RULE WILDCARDS (CLASS)[, +K more]]"
    " | elapsed TIME | eta ~TIME | NEXT: COMMAND"
)


def module_status_docs(repo: Path = REPO) -> tuple[dict[str, str], str]:
    """Read producer descriptions and path examples without affecting runtime status."""
    from control.modules import discover

    meanings: dict[str, str] = {}
    examples = []
    for module in discover(repo):
        name = module["name"]
        section = module.get("status_docs", {})
        if not isinstance(section, dict) or set(section) - {"words", "nested_example"}:
            raise ValueError(f"{name}: status_docs must map words and nested_example")
        words = section.get("words", {})
        if not isinstance(words, dict):
            raise ValueError(f"{name}: status_docs.words must be a mapping")
        for word, description in words.items():
            if word not in PRODUCER_WORDS or word in meanings:
                raise ValueError(f"{name}: unknown or duplicate producer status word {word!r}")
            if not _one_line(description):
                raise ValueError(f"{name}: invalid description of status word {word!r}")
            meanings[word] = f"{name}: {description}"
        paths = section.get("nested_example", [])
        if not isinstance(paths, list) or not all(_nested_path(path) for path in paths):
            raise ValueError(f"{name}: status_docs.nested_example must list relative nested paths")
        if paths:
            examples.append(f"{name}' " + " and ".join(f"`{path}`" for path in paths))
    example = ", for example " + "; ".join(examples) if examples else ""
    return meanings, example


def _one_line(text: object) -> bool:
    """A non-empty text that fits one cell of a Markdown table."""
    return isinstance(text, str) and bool(text.strip()) and not any(mark in text for mark in "|\r\n")


def _nested_path(path: object) -> bool:
    """A relative path of at least two parts that can be shown as code."""
    if not isinstance(path, str) or any(mark in path for mark in "`|\\\r\n"):
        return False
    parts = PurePosixPath(path)
    return len(parts.parts) >= 2 and not parts.is_absolute() and ".." not in parts.parts


DOCS_INTRODUCTION = (
    f"# Status report schema (`{SCHEMA}`)",
    "",
    "Generated by `python scripts/generate_status_schema.py` from",
    "`workflow/scripts/control/status_schema.py`; do not edit by hand. A test validates real",
    "reports against this table and fails when this page is out of date.",
    "",
    "```bash",
    "python scripts/pipeline.py status --run RUN --json            # this schema",
    "python scripts/pipeline.py status --run RUN --brief           # one line for a chat update",
    "python scripts/pipeline.py status --run RUN --watch --interval 60   # live line for a terminal",
    "```",
    "",
    "`status` is read-only. Exit code 0 means a report was produced; 2 means `--run` is not a run",
    "directory (`IDN001`). `--watch` returns when the phase is no longer running/failing: 0 if it",
    "succeeded, 1 for any other end state, 130 when you press Ctrl-C.",
    "",
    "## Versioning",
    "",
    f"`schema` is `{SCHEMA}`. Within version 1 fields are only added. Removing or renaming a field, or",
    "changing what a value means, makes a new version. Read only the fields below; anything else is",
    "not part of the contract.",
    "",
)

PROGRESS_SECTION = (
    "## Progress source",
    "",
    "Counts come from the newest Snakemake log of the latest attempt",
    "(`RUN/.snakemake/log/*.snakemake.log`), written by Snakemake itself: `done` and `total` from",
    "its last `N of M steps (P%) done` line, per-rule totals from its `Job stats` table and per-rule",
    "`done` from `Finished jobid: N (Rule: NAME)` lines. Before the first finished step `done` is 0",
    "and `total` is the `Job stats` sum. Scheduler ids come from the executor's own submission line",
    "(`Job N has been submitted with SLURM jobid S (log: L).` or",
    "`Submitted job N with external jobid 'S'.`).",
    "",
    "The counts cover the jobs this attempt had to run: after `resume`, finished jobs of earlier",
    "attempts are not counted again. When there is no Snakemake log for the attempt yet (the",
    "controller is still building the job graph) or it holds neither table nor counter,",
    "`progress.source` is `none` and the counts are null; the brief line says `steps unknown`.",
    "",
)

BRIEF_SECTION = (
    "## Brief line",
    "",
    "`--brief` prints exactly one line, the same text as the `brief` field:",
    "",
    "```text",
    BRIEF_FORMAT,
    "```",
    "",
    "Unknown values print as `steps unknown`, `elapsed -` and `eta -`. `eta` is a linear estimate",
    "(elapsed / steps done x steps left) and only appears while the run is running or failing.",
    "",
)


def _phase_section() -> list[str]:
    return [
        "## Phase values",
        "",
        "| `phase` | Meaning |",
        "|---|---|",
        *[f"| `{name}` | {meaning} |" for name, meaning in PHASES.items()],
        "",
        "`next.rule` refines the phase for the decision (for example `interrupted` with a stale guard is",
        "`stale_guard`; `failed` with a changed configuration is `config_changed`).",
        "",
    ]


def _module_state_section(meanings: dict[str, str]) -> list[str]:
    return [
        "## Module states",
        "",
        "`modules.*` uses the public result states of `docs/usage/results.md`: "
        + ", ".join(f"`{n}`" for n in sorted(PUBLIC))
        + ".",
        "Every producer writes `state` in that vocabulary. A few producers also keep their own word in",
        "`status` because it says more than the public state; `state` is what `status`, `acceptance.py`,",
        "stage acceptance and the HTML report read first. Records written before this rule have only the",
        "word, and `status` translates it with the same table (`workflow/scripts/lib/producer_states.py`,",
        "`PRODUCER_WORDS`); an unknown word is `unreadable`, never guessed.",
        "",
        "| Word in `status` | Public `state` | Producer and meaning |",
        "|---|---|---|",
        *[f"| `{word}` | `{producer_state(word)}` | {meanings[word]} |" for word in PRODUCER_WORDS],
        "",
    ]


def _suggestion_section() -> list[str]:
    return [
        "## Suggestions",
        "",
        "`next` is the single safe step; `suggestions` are optional steps to offer the user beside it.",
        "In the text report each one is a `SUGGEST:` line after `NEXT:`, written as",
        "`SUGGEST: COMMAND  # read-only; WHY` or",
        "`SUGGEST: COMMAND  # not read-only, ask the user first; WHY`.",
        "`--brief` does not show them. They never replace or contradict `next`, and there are none when",
        "`next.rule` is " + ", ".join(f"`{name}`" for name in QUIET_NEXT_RULES) + ".",
        "",
        "| `suggestions[].rule` | When, and the command |",
        "|---|---|",
        *[f"| `{name}` | {when} |" for name, when in SUGGESTION_RULES.items()],
        "",
    ]


def _exit_class_section() -> list[str]:
    return [
        "## Exit classes of failed jobs",
        "",
        "Checked in this order; the first match wins. A scheduler state comes from `sacct` (queried",
        "read-only when it is installed and the job has a Slurm id) or from the state the Slurm",
        "executor printed into the Snakemake error block.",
        "",
        "| `exit_class` | Evidence |",
        "|---|---|",
        *[f"| `{name}` | {evidence} |" for name, evidence in EXIT_CLASSES.items()],
        "",
    ]


def _field_section(example: str) -> list[str]:
    lines = [
        "## Fields",
        "",
        "Every listed field is present (optional ones are marked) and has the listed type. `x[]` is an",
        "element of array `x`; `x.*` is any value of the map `x`.",
        "",
        "| Field | Type | Meaning |",
        "|---|---|---|",
    ]
    for path, kind, required, meaning in FIELDS:
        flag = "" if required else " (optional)"
        if path == "modules":
            meaning = module_states_description(example)
        lines.append(f"| `{path}` | {kind}{flag} | {meaning} |")
    return lines


def render_markdown(repo: Path = REPO) -> str:
    """Render this contract or return an earlier checkout's frozen status documentation."""
    repo = Path(repo).resolve()
    meanings, example = module_status_docs(repo)
    previous = repo / DOCS_PATH
    if repo != REPO and not meanings and not example and previous.is_file():
        return previous.read_bytes().decode("utf-8")
    if missing := PRODUCER_WORDS.keys() - meanings.keys():
        raise ValueError(f"Missing descriptions of producer status words: {', '.join(sorted(missing))}")
    lines = [
        *DOCS_INTRODUCTION,
        *_phase_section(),
        *_module_state_section(meanings),
        *_suggestion_section(),
        *_exit_class_section(),
        *PROGRESS_SECTION,
        *BRIEF_SECTION,
        *_field_section(example),
    ]
    return "\n".join(lines) + "\n"
