# Adding a module (or a module parameter)

Read this when: you add a new module, move code into a module's directory, or add, remove or change a key
or default value in a module template. Both change the defaults new runs get.

You need: a clear statement of the method (tool, inputs, outputs, states) from the user or an owner
document; the conventions in [snakemake-rule-conventions](snakemake-rule-conventions.md); the checks in
[verification-toolbox](verification-toolbox.md); the test patterns in [testing](testing.md). Use `NAME` for
the module name (lowercase, `_`).

## Where a module lives

Every module is a directory `modules/NAME/` (found by `workflow/scripts/control/modules.py`, checked by `module_checks.py` beside it):

| File | Holds | Required |
|---|---|---|
| `module.yaml` | Module name, stage and evidence. Contributed modules include `summary` and `methods`. Ranked modules declare `rule_order`. Add `provides` for versioned products, `requires` for the product types it reads from other modules (`{optional: TYPE}` when an import can replace them) and `deliver` for supplementary export files. | yes |
| `config.yaml` | Parameter template: every setting the code reads, with its default and a comment | yes |
| `rules.smk` | Rules under `if CTX.enabled("NAME"):` | yes |
| `skill.md` | What an assistant needs to know to use the module | yes for an added module |
| `envs/NAME.yaml` + `envs/NAME.PLATFORM.pin.txt` | The module's own Conda environments (`CTX.env("NAME")`); names are unique across the repository | no |
| `scripts/` | Its scripts, named by a literal path (`str(REPO / "modules/NAME/scripts/x.py")`) | no |
| `hooks.py` | Module-owned settings and input-routing functions where needed | no |
| `methods.py` | Optional methods paragraph, tool list and reference hooks | no |
| `claims.yaml` | What its products may and may not be taken to mean (ids start with `NAME.`) | no |
| `databases.yaml` | Preparation recipes in the format of `resources/databases/registry.yaml` | no |
| `smoke.yaml` | Smoke commands for its own environments | no |
| `tests/test_NAME*.py` | Its tests, collected by `pytest` | no |

Built-in modules live in `modules/`; their parameter templates stay in
`modules/NAME/config.yaml`, their stage and evidence in `module.yaml`, and their methods hooks in
`methods.py`. Built-in and added modules use the same hooks: `tools(settings, run)`,
`paragraph(settings, named, run, source_run)`, and optionally `references(settings, run)`.
Declare local bibliography keys under `citations` in `module.yaml`. The recorded methods sentence
and citations remain available when rendering a run from another release. For custom hooks,
invoke the workflow from the run's installed frozen release.
For a fixed methods sentence, `manifest_paragraph(__file__)` from
`control.method_registry` uses the manifest text as the installed paragraph hook.
That methods paragraph restates the thresholds and choices of the module's rules and scripts, so a method
change updates it and its test in `tests/test_methods.py` in the same change. `workflow/rules/` keeps only shared code. Two worked examples: `examples/modules/contig_stats/` (claims, tests) and
`examples/modules/contig_gc/` (a step that may run in chunks).

## Add a new module

1. Copy `examples/modules/contig_stats/` to `modules/NAME/` and rename everything. Discovery loads
   its unranked `rules.smk` after the ranked files.
2. `config.yaml`: every setting with its default; code reads `settings["key"]`, never `.get`. A slow step
   that may be split: `chunks: {STEP: 1}` ([chunking](chunking.md)).
3. `rules.smk`: everything under the guard; every rule has `log:`, `benchmark:` (the log path with
   `.benchmark.tsv`) and a pinned `conda:` environment; every output in `ensure()` (`directory()` outputs
   are exempt), with `non_empty=True` only where a correct run can never leave the file empty; output, log
   and benchmark paths from `CTX.result`, `CTX.work`, `CTX.log`; final outputs appended to `CTX.targets`.
4. Scripts: shared helpers in `workflow/scripts/lib/` (`lib.tables`, `lib.fasta`, `lib.states`,
   `lib.chunks`). Write `status.json` with a public state; a genuine empty result has its own state;
   never write an empty file to hide a failure.
5. Environment: reuse one in `workflow/envs/` when it has the tool; otherwise add `envs/` with pins.
6. Databases: `CTX.db("id")`; a new resource goes in `databases.yaml` of the module.
7. `module.yaml` with `evidence.level: <=L2` until a real run promotes it; `claims.yaml` for any product
   a reader could over-interpret.
8. Tests in `modules/NAME/tests/test_NAME*.py`: script unit tests on hand-computed fixtures, a DAG dry-run
   with the module on and off, and `equal_when_split` for a chunked step.
9. `python scripts/module_conformance.py`, `python scripts/module_map.py`, then `python scripts/check.py`.
   A new module has no fingerprint baseline: record `python scripts/plan_fingerprint.py update --scenario alone/NAME`
   and the `wiring/` scenarios, and, for a level above L2, `python scripts/evidence_digest.py`. The conformance
   check then compares `requires` with what the planned jobs read.
10. `CHANGELOG.md`: what was added, and any method difference from a source script.

## Replace a module with an external one

1. `python scripts/module_conformance.py --impact OLD`: the modules a replacement reaches, and the
   untouched ones. A module that reads files of `OLD` listed under `no_product_type` in
   `tests/module-reads-open.json` needs those files by name; a product type alone does not replace them.
2. Write the new module in its own directory with a `provides` of the same product type.
3. `python scripts/pipeline.py release --output DIR --module-dir PATH`, then in the project turn `OLD` off and
   the new module on.
4. Compare the plans before and after, as `tests/test_module_swap.py` does: only the modules of step 1 may differ.

## Registering a module error

Declare module-specific errors in `module.yaml`. Each entry has a globally unique `code` of three
uppercase letters followed by three digits, a one-line `title` and a one-line `next_step`.
The CLI substitutes the known paths for `CONFIG` and `RUN` in the next step.

```yaml
errors:
  - code: XYZ001
    title: An expected table is missing
    next_step: Check the path in CONFIG, then rerun the command.
```

New codes are appended in module and declaration order. An optional `after` code places an entry
after an existing code when migrating its documentation. Regenerate the error docs with
`python scripts/generate_error_docs.py`.

## Move existing code into a module directory

A move is a refactor: no other edit in the same commit, proven unchanged.

1. A whole rule file: move it to `modules/NAME/rules.smk` and transfer its `rule_order` from the
   shared sidecar to `modules/NAME/module.yaml`. Check with `python scripts/rule_text.py check`.
2. A block of a shared file: cut the module's block, starting at its guard, into `modules/NAME/rules.smk`
   behind a verbatim copy of the file's docstring and imports. Assign a unique `rule_order` immediately
   before the shared file for its first block or after it for its last block to preserve definition
   order. Check with `python scripts/rule_text.py check --ignore-headers`. Shared helpers stay in the
   shared file.
3. Then `python scripts/plan_fingerprint.py check` (every scenario identical) and the targeted tests.
   Finished runs stay reusable: reuse compares a module's own rule blocks wherever they live.

## Adding one parameter to an existing module

Edit the template, add a `CHANGELOG.md` line naming the new default (a method change unless it only splits
work: then it belongs under `chunks:` or in `config/operational_parameters.yaml`), change the code, add
tests, and note it in `docs/modules/README.md`. Read the value with `settings["key"]`.

## If you see

- `CFG002`: a built-in template is missing at `modules/NAME/config.yaml`.
- `CFG014` unknown module: misspelled in the guard, or the directory has no `module.yaml`.
- `CFG017`: check for a missing or duplicate rule file, or a missing or invalid rule order declaration.
- `ENV004`: an environment name is defined twice, or a module used `controller` or `smoke`.
- A conformance line naming `ensure()`, `benchmark:` or `CTX.result`: fix the rule as step 3 says.
- `test_checked_in_map_is_current` fails: run `python scripts/module_map.py` and commit the result.
- The DAG dry-run shows your rule while the module is disabled: something is outside the guard.

## Worked example

`examples/modules/fixture_observations/` reads an existing table and declares a
`votu_features@1` product. The module manifest declares its input, columns, methods
and supplementary deliverable. Its rule binds the files to one entry in `scripts/`.
Place the configuration template beside the manifest and keep environments, database
recipes and tests with the module.

Freeze the example with `release --module-dir` and plan it with the module enabled.
The example test follows the product through `result_summary`, `methods`, `export`
and `extend`.
