# Verification toolbox

Read this when: you changed anything under `workflow/`, `modules/`, `config/` or `scripts/` and must
show what it does or does not change, or you are about to write a new checker (one probably exists).

You need: the controller Python with Snakemake on `PATH` (as for [testing](testing.md)) and a clean
`git status` apart from your change.

## Which check after which change

| You changed | Run | It proves | It does not prove |
|---|---|---|---|
| Anything | `python scripts/check.py --quick` while working, `python scripts/check.py` before committing | Formatting, generated files, documentation links, conformance, the test suite, fingerprints, evidence digests, the demo project: what CI runs | That a real tool produces correct results |
| A rule, script, environment or template (any refactor) | `python scripts/plan_fingerprint.py check` (or `--scenario alone/NAME`) | For every fixture scenario (`plan_fingerprint.py list`), the jobs, full commands, environments and the content of every file the commands name are the same as the recorded baseline; files that only moved are listed as moves | That outputs are equal (it is a dry run), or anything about scenarios it does not cover |
| Only moved rule text (a whole rule file, or a block cut out of a shared file) | `python scripts/rule_text.py check` (whole files) or `python scripts/rule_text.py check --ignore-headers` (cuts that copy a docstring and imports) | The rule text Snakemake reads is byte-identical to `HEAD` (or another commit with `--against REV`), apart from copied headers with the flag | Anything about scripts or environments: run the fingerprint too |
| A module with a verified level (L3 or above) | `python scripts/evidence_digest.py check` | Each bound row of the [evidence table](../../../docs/development/evidence.md) still has the execution content it was verified with | That the verification itself was right; an unbound row is not checked |
| A rule or module directory | `python scripts/module_conformance.py` | Module directories follow the rules in `workflow/scripts/control/module_checks.py` (`check_module`); each module's `requires` matches what its planned jobs read from other modules, except the reads listed in `tests/module-reads-open.json` | Behaviour; reads that no plan scenario covers |
| Rules, scripts or tests | `python scripts/module_map.py` | Rewrites [the module map](../../../docs/development/module-map.md): which files each module owns, its tests | Correctness |
| Error codes | `python scripts/generate_error_docs.py` | Rewrites `docs/usage/errors.md` from the registry | |
| The status report | `python scripts/generate_status_schema.py` | Rewrites `docs/usage/status-schema.md` | |
| The README module table | `python scripts/module_levels.py` | Copies each module's level from the evidence table | |

When a fingerprint differs, read every line it prints. A changed command or environment is a method or
interface change unless you can say why it is not; a changed hash of a `control/` file that the
scenario's commands name is expected when you edited that file: record it with
`python scripts/plan_fingerprint.py update --scenario NAME` and say so in the commit. Read the printed
difference before you update, update only the scenarios that really changed (never a bare `update` to make
`check` pass), and give a changed command or environment its own `CHANGELOG.md` line and commit. Editing a
script, or a rule's `log:`/`benchmark:` line, also changes the fingerprint.

## A refactor in one commit

1. Make the change. Keep a method change (tool, version, threshold, database, identifier, column meaning)
   out of a refactoring commit: it is reported in `CHANGELOG.md` on its own.
2. `python scripts/check.py --quick`, then the targeted tests and the fingerprint of the touched scenarios.
3. For moves: `python scripts/rule_text.py check` (or `--ignore-headers`).
4. `python scripts/check.py`. Commit with what you ran and its counts in the message.

## Reuse, adoption and upgrades

Users rely on three comparisons between releases; a refactor should keep them quiet:

- `pipeline.py extend --from-run` reuses a finished run's products when nothing that made them changed.
  Scripts, helpers, environments and pins are compared file by file, and a file that only moved counts as
  unchanged. Rule files are compared per module: the module's own blocks (under its guard) by text, and
  the shared blocks next to them or whose guard names the module must exist unchanged
  (`module_map.rule_code`, `control/reuse_equiv.py`). The `Context` methods and rule-file functions a
  module's rules call, and what those call, are compared by syntax tree (`control/reuse_routing.py`):
  comments, docstrings and moves stay quiet, any other edit refuses reuse across releases. Details:
  [recovery](../../../docs/usage/recovery.md).
- `pipeline.py resume --adopt-release` continues an unfinished run with newer code only when the changed
  files belong to modules without products; moved files do not count as changes. The continued run must
  pass `-- --rerun-triggers mtime software-env code` (release files carry the fixed mtime 1980-01-01, so
  an mtime-only dry run would plan reruns; [CHANGELOG](../../../CHANGELOG.md)); keep that mtime when you
  change release building.
- `pipeline.py upgrade --config CONFIG` lists what changes for a locked project, with moved files listed once.

## Records to keep current

- [CHANGELOG](../../../CHANGELOG.md): method changes apart from refactoring.
- [Work plan](../../../docs/development/roadmap/work-plan.md) and the open goal in `docs/development/roadmap/`.
- [Evidence table](../../../docs/development/evidence.md): a module's row when a real run promotes it.
- [Risk register](../../../docs/development/roadmap/risks.md): add a row for a new risk, close one with
  the record that closed it.

## If you see

- `rule text differs`: the move changed bytes; diff the files, or use `--ignore-headers` for a cut.
- `N only because files moved`: the fingerprint passed; run `update` to record the new paths.
- `uses __file__`: a moved script finds files relative to itself; check it still finds them.
- `CFG017`: check for a missing or duplicate rule file, or a missing or invalid rule order declaration.
