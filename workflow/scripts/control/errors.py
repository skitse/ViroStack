"""Stable codes and next steps for control-plane errors.

Every ``ConfigError``/``IdentityError`` raised by the control plane names a registry code.
``scripts/pipeline.py`` prints ``ERROR [CODE]``, a concrete ``NEXT:`` line and the docs anchor.
``docs/usage/errors.md`` is generated from this registry (``scripts/generate_error_docs.py``).
Placeholders ``CONFIG`` and ``RUN`` in a next step are replaced by the actual paths when known.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

DOCS_PATH = "docs/usage/errors.md"
STATUS = "python scripts/pipeline.py status --run RUN"
CHECK = "python scripts/pipeline.py check --config CONFIG"
NEW_RUN = "set a new run.directory in CONFIG"
FALLBACK_NEXT = (
    "ask the user: this error has no registered recovery; show them the message above and the "
    "output of `python scripts/pipeline.py status --run RUN` before changing anything"
)


@dataclass(frozen=True)
class ErrorInfo:
    title: str
    next_step: str


def _info(title: str, *next_step: str) -> ErrorInfo:
    return ErrorInfo(title, " ".join(next_step))


_CORE_REGISTRY: dict[str, ErrorInfo] = {
    # Configuration files and the checkout's defaults
    "CFG001": _info(
        "Configuration file is unreadable",
        "Open the file named in the message, fix the YAML syntax or path, then rerun",
        f"`{CHECK}`.",
    ),
    "CFG002": _info(
        "Module defaults templates are missing or unreadable",
        "Check the template path in the message and reinstall the recorded release if it is missing.",
    ),
    "CFG003": _info(
        "Snakemake is missing or has the wrong version",
        "Activate the controller environment (Snakemake 9, at least 9.23.1; see workflow/envs/README.md)",
        "and rerun the same command. Ask the user for the environment path if none is known.",
    ),
    "CFG004": _info(
        "Snakemake config overrides are not supported",
        "Remove --config/--configfile style overrides from the command; edit CONFIG instead and",
        "rerun `python scripts/pipeline.py run --config CONFIG`.",
    ),
    "CFG005": _info(
        "Unknown or malformed configuration field",
        "Edit CONFIG: remove or rename the field named in the message. Valid module fields are in",
        f"modules/NAME/config.yaml. Then rerun `{CHECK}`.",
    ),
    "CFG006": _info(
        "Configuration value has the wrong type or form",
        "Edit CONFIG so the field named in the message has the documented type (see config/README.md),",
        f"then rerun `{CHECK}`.",
    ),
    "CFG007": _info(
        "Unsupported schema_version",
        "This release reads only `schema_version: 1`. Ask the user which release wrote CONFIG; create",
        "a new configuration with `python scripts/pipeline.py init --project DIR` and copy the",
        "intended settings across, rather than editing the old file in place.",
    ),
    "CFG010": _info(
        "run.directory or an input is in a forbidden place",
        f"{NEW_RUN} outside the project root, the source repository and the editable config,",
        "and keep external inputs outside every run directory. Then rerun",
        f"`{CHECK}`.",
    ),
    "CFG011": _info(
        "Samples table is invalid or unreadable",
        "Fix the samples table named by `samples:` in CONFIG: a unique `sample` column, safe sample",
        f"IDs (letters, digits, `_`, `.`, `-`), no duplicate columns or extra fields. Rerun `{CHECK}`.",
    ),
    "CFG012": _info(
        "Enabled modules need at least one sample",
        "Add rows to the samples table, or disable the listed modules in CONFIG. For a global-input-only",
        "analysis use `samples: null`; never invent a placeholder sample.",
    ),
    "CFG014": _info(
        "Unknown module name",
        "Use a module declared by this release in CONFIG. See the available names in config/config.yaml.",
    ),
    "CFG015": _info(
        "A required input is not provided",
        "Fill the column or `inputs:` entry named in the message with an existing file, or enable the",
        "module that produces it in CONFIG. Never create placeholder files.",
    ),
    "CFG017": _info(
        "A rule file is missing, or a built-in module's rules are in two places",
        "Check the module directory and its rule_order declaration for a missing or duplicate rule",
        "file. For a historical checkout, check the Snakefile's recorded rule inventory. Then rerun",
        "`python scripts/module_conformance.py`.",
    ),
    "CFG023": _info(
        "More than one abundance_set@1 source is available and CONFIG does not say which one the run reads",
        "Every module of a run reads abundance from one source. The message lists the sources found:",
        "imports (`import.NAME`, from `inputs.products`) and enabled modules that produce",
        "abundance_set@1. Ask the user which one the study reports, then edit CONFIG: set",
        "`inputs.abundance_set` to that source, or remove the other imports or disable the other",
        "producing modules. A module setting that names an abundance set must name one of the chosen",
        f"source. Then rerun `{CHECK}`.",
    ),
    # Resources, databases and external inputs
    "RES001": _info(
        "Database path or version is not configured",
        "Add `path` and `version` for the named database to the file referenced by `databases:` in",
        "CONFIG; see docs/usage/databases.md and docs/usage/resource-acquisition.md.",
    ),
    "RES002": _info(
        "Configured database does not exist on disk",
        "Check the path in databases.yaml. If the database is absent, ask the user whether to fetch it:",
        "see docs/usage/resource-acquisition.md; do not download without their approval.",
    ),
    "RES003": _info(
        "Database receipt is missing, stale or not a complete-directory receipt",
        "Register the database again to a NEW receipt path: `python workflow/scripts/databases/manage.py",
        "register --registry REGISTRY --resource NAME --source PATH --receipt NEW_RECEIPT.json`, then",
        "point databases.yaml at it (docs/usage/databases.md).",
    ),
    "RES004": _info(
        "Database content changed or cannot be verified",
        "The files no longer match their receipt (run start compares file list, sizes and mtimes; "
        "`manage.py verify --receipt R --full` re-hashes every byte). Restore the original files, "
        "or register the changed",
        "database to a new receipt and start a new run (docs/usage/databases.md); never edit the receipt.",
    ),
    "RES005": _info(
        "Configured input or resource paths do not exist",
        "Provide or register the listed paths (docs/usage/resource-acquisition.md), then rerun",
        f"`{CHECK}`.",
    ),
    "RES006": _info(
        "Input is missing, empty or not a stable file/directory",
        "Point the config entry at an existing regular file, or a non-empty directory without symlinks;",
        f"copy or resolve linked files first. Then rerun `{CHECK}`.",
    ),
    # Run identity, attempts and the writer guard
    "IDN001": _info(
        "Not a run directory",
        "Check the --run path; a run directory contains provenance/run.json. Use the run.directory",
        "value from CONFIG (relative paths resolve against project.root).",
    ),
    "IDN002": _info(
        "Scientific identity changed since this run began",
        "The run identity covers the workflow code and module defaults as well as CONFIG, inputs",
        "and databases, so updating this checkout is enough to change it. (1) Nothing was meant to",
        "change, only the checkout was updated: continue with the code this run started with by",
        "starting the run's own frozen release, `python RELEASE/scripts/pipeline.py resume --config",
        f"CONFIG`, where RELEASE is `identity.release.path` in `{STATUS} --json`. That release",
        "keeps its own code, defaults and known defects; if it also refuses with IDN002, CONFIG, an",
        "input or a database changed, so go to (2). (2) The new code, CONFIG, inputs or databases",
        f"are wanted: do not resume this run. Either {NEW_RUN} and run it, or reuse the finished",
        "products with `python scripts/pipeline.py extend --from-run RUN --config CONFIG --output",
        "NEW.yaml --run NEW_RUN`. If the only change is newly enabled modules on a finished run,",
        "use `python scripts/pipeline.py add --config CONFIG`.",
    ),
    "IDN003": _info(
        "Run directory contains files this workflow did not create",
        f"{NEW_RUN} pointing at an empty or non-existing directory; do not delete the existing one.",
    ),
    "IDN004": _info(
        "A writer guard is held on this run",
        f"Run `{STATUS}` and follow its NEXT line. `resume` clears the guard itself when status says it",
        "is stale; never delete .writer by hand.",
    ),
    "IDN005": _info(
        "Writer guard cannot be released",
        f"Run `{STATUS}`. If the guard is live or from another host, wait or check that process or",
        "Slurm job; ask the user before any further action.",
    ),
    "IDN006": _info(
        "Slurm submission evidence is unresolved",
        "Check `squeue`/`sacct` for the job named in the receipt and keep the evidence files. Ask the",
        "user: this needs the maintenance recovery procedure in docs/usage/recovery.md.",
    ),
    "IDN007": _info(
        "Attempt record or ownership conflict",
        f"Do not retry or delete anything. Run `{STATUS}` and ask the user before touching",
        "provenance/ or .writer.",
    ),
    "IDN008": _info(
        "Installed Conda environment differs from the one used by the run",
        f"Do not resume. Restore the original environment, or {NEW_RUN} and run",
        "again with `--conda-prefix NEW_DIR`.",
    ),
    "IDN009": _info(
        "Conda environment contains content that cannot be identified",
        "Recreate it without external installs: `python scripts/pipeline.py prepare",
        "--config CONFIG --execute --conda-prefix NEW_DIR`, using a fresh prefix.",
    ),
    "IDN010": _info(
        "Imported result is incomplete, changed or still being written",
        "Check the source run with `python scripts/pipeline.py status --run SOURCE_RUN`. Re-import",
        "only a completed run, or remove the import from CONFIG and enable the producing module.",
    ),
    "IDN012": _info(
        "Jobs submitted by the previous attempt are still running",
        "Wait until they end (`python scripts/pipeline.py status --run RUN` lists them), then rerun",
        "the same command. To stop them instead, ask the user before running `scancel` on the ids",
        "in the message.",
    ),
    "IDN011": _info(
        "The support case cannot be created as requested",
        "Run `python scripts/pipeline.py diagnose --run RUN`. Add `--project DIR` when the run records",
        "no project root (RUN must lie inside DIR), and `--case NAME` only with a new name made of",
        "letters, digits, `_`, `.` and `-`; an existing case is never overwritten.",
    ),
    # Frozen releases
    "REL001": _info(
        "User data, symlinks or foreign files in the source tree",
        "Remove or move the file named in the message out of the checkout (keep data outside it), then",
        "rerun the command. Ask the user before deleting anything.",
    ),
    "REL002": _info(
        "Release destination is inside the source repository",
        "Choose an `--output` directory outside the checkout, for example",
        "`python scripts/pipeline.py release --output /path/outside/repo/releases`.",
    ),
    "REL003": _info(
        "Release source is missing or changed while freezing",
        "Do not edit the checkout during freezing. Restore the file named in the message with",
        "`git checkout -- FILE` (ask the user if it is a deliberate change) and rerun the command.",
    ),
    "REL004": _info(
        "Frozen release does not verify",
        "Never edit a release. Create a new one with `python scripts/pipeline.py release --output",
        "DIR` and start a new run from it; ask the user before replacing a release in use.",
    ),
    # Adopting a newer release into an unfinished run (pipeline.py resume --adopt-release)
    "ADP001": _info(
        "Adoption does not apply to this run",
        "Adoption only continues an unfinished run whose recorded release is readable and differs from",
        "the code resume uses now. For a finished run use `python scripts/pipeline.py extend --from-run",
        "RUN ...`; with unchanged code use `resume` without --adopt-release.",
    ),
    "ADP002": _info(
        "Adoption refused: an environment or pin file changed",
        "Environments are part of what a product means. Keep the run on its release (resume from",
        "`identity.release.path` in `status --json`) or start a new run with `extend --from-run`.",
    ),
    "ADP003": _info(
        "Adoption refused: shared code changed",
        "The changed files belong to no single module (Snakefile, control code, shared helpers), so they",
        "can change any product. Keep the run on its release or start a new run with `extend --from-run`.",
    ),
    "ADP004": _info(
        "Adoption refused: changed modules already have products in this run",
        "Their products would mix two code versions. Keep the run on its release or start a new run with",
        "`extend --from-run`, which reuses the products that still apply.",
    ),
    "ADP005": _info(
        "Adoption refused when the attempt started",
        "Either the run changed after the request was written (run `resume --adopt-release` again) or more",
        "than the code differs (configuration, inputs, databases or environments). Run `status` and keep",
        "the run on its release or start a new run with `extend --from-run`.",
    ),
    "SEN001": _info(
        "Sensitivity variant cannot be written",
        "Give `--set MODULE.KEY=VALUE` for a module enabled in the configuration, and a label whose file",
        "(CONFIG.LABEL.yaml) does not exist yet; an unknown key or a wrong type is reported with its",
        "own code.",
    ),
    "SEN002": _info(
        "A run's result table holds a value `compare` cannot read",
        "The message names the table and cell. Values are numbers, or `NA` for a missing value; check",
        "that the run finished (`status --run RUN`) and that its tables were not edited by hand.",
    ),
    "SEN004": _info(
        "A table `compare` reads is missing",
        "The message names the run and the file. A missing file is not an empty result (an empty catalog",
        "still writes header-only tables), so nothing is compared: check that the run finished with",
        "`python scripts/pipeline.py status --run RUN`, finish it with `resume` if it did not, and compare",
        "again. Do not create the file by hand.",
    ),
    # Submission package (pipeline.py export)
    "EXP001": _info(
        "The export folder holds files that are not an earlier, unchanged ViroStack package",
        "`export` writes into an empty folder, or replaces an earlier package only when the folder holds",
        "exactly the files its `export_manifest.tsv` lists, unchanged. The message names the other or",
        "edited files. Give a new `--output` folder, or ask the user before moving those files away; an",
        "edited `data-availability.md` is the user's work.",
    ),
    "EXP002": _info(
        "A product table does not match the run's completed-product record",
        "The message names each table whose receipt in `provenance/products.json` is missing or no",
        "longer matches the file (the check `verify_import` applies to imports), or a writer that is",
        f"still active. Nothing was written. Run `{STATUS}`: finish an unfinished run with `resume`; a",
        "table changed by hand after the run is not exported, so ask the user how it was changed.",
    ),
    # Project lock (PROJECT/virostack.lock)
    "LCK001": _info(
        "Project lock is unreadable or malformed",
        "Do not edit the lock by hand. If the project is under version control, restore it there",
        "(`git checkout -- virostack.lock` in the project); otherwise ask the user which release the",
        "project used before writing a new one with `python scripts/pipeline.py lock --config CONFIG`.",
    ),
    "LCK002": _info(
        "A lock can only be written from a clean git checkout",
        "The message names the uncommitted files under the release roots. Ask the user whether to",
        "commit them (or set them aside); then rerun the same `lock` or `upgrade --accept` command",
        "from that checkout. A lock never names code that is not in a commit.",
    ),
    "LCK003": _info(
        "The locked release is missing and cannot be rebuilt here",
        "Run the same command from a git checkout that contains the commit in the lock (ask the user",
        "before fetching it: `git fetch`), or copy PROJECT/.workflow/releases/ID from the machine",
        "that has it. Moving to this checkout instead is a method change: show the user",
        "`python scripts/pipeline.py upgrade --config CONFIG` and accept only with their agreement.",
    ),
    "LCK004": _info(
        "A rebuilt release differs from the lock",
        "Keep the lock. Ask the user: the commit no longer freezes to the locked content (rewritten",
        "history, export attributes, or a different release format). Compare the two release.json",
        "files named in the message; do not delete either release.",
    ),
    "LCK005": _info(
        "The hand-over to the locked release looped",
        "Run the locked release directly: `python PROJECT/.workflow/releases/ID/scripts/pipeline.py`",
        "with the same arguments, and report the loop with the message above.",
    ),
    "LCK006": _info(
        "The project already has a lock",
        "Keep it. See what a move to this checkout would change with",
        "`python scripts/pipeline.py upgrade --config CONFIG`, and add `--accept` only with the user's",
        "agreement.",
    ),
    "LCK007": _info(
        "The project has no lock",
        "Pin it first with `python scripts/pipeline.py lock --config CONFIG` (or `lock --from-run RUN`",
        "to keep the release an earlier run used).",
    ),
    "LCK008": _info(
        "The run's release cannot be pinned",
        f"Run `{STATUS}`: it shows the release the run recorded. Pass `--project DIR` when the release",
        "is not under PROJECT/.workflow/releases, or lock the current checkout with",
        "`python scripts/pipeline.py lock --config CONFIG` instead.",
    ),
    "LCK009": _info(
        "The configuration is outside its project root",
        "Move CONFIG under the directory named by project.root (for example PROJECT/configs/NAME/),",
        "or correct project.root, so the lock can be found from the configuration; then rerun.",
    ),
    "LCK010": _info(
        "These lock options do not go together",
        "Use `lock --config CONFIG` alone, or `lock --from-run RUN [--project DIR] [--commit SHA]`.",
    ),
    # Frozen configuration and external sources
    "SNP001": _info(
        "External source script or directory is missing",
        "Fix the script/directory path in CONFIG (tool settings) so it points to an existing file,",
        f"then rerun `{CHECK}`.",
    ),
    "SNP002": _info(
        "External source directory layout is unsafe",
        "Put the script in its own dedicated directory containing only needed regular files (no",
        "symlinks, not the project, run or repo root) and update CONFIG.",
    ),
    "SNP003": _info(
        "Frozen configuration is missing, invalid or changed",
        "Do not edit frozen files. Create a fresh one with `python scripts/pipeline.py snapshot",
        "--config CONFIG` or start via `python scripts/pipeline.py run --config CONFIG`.",
    ),
    "SNP004": _info(
        "External source files changed since the configuration was frozen",
        f"Do not resume. {NEW_RUN} and start a new run so the changed sources are frozen again.",
    ),
    # Execution profiles
    "PRF001": _info(
        "Execution profile cannot be read",
        "Pass an existing profile directory or config.yaml with `--profile PATH`; see profiles/README.md.",
    ),
    "PRF003": _info(
        "Cluster-generic profile is not bound to this release",
        "Generate a profile for this exact release with profiles/slurm-generic/configure.py (see",
        "profiles/README.md) and pass it as `--profile`; do not hand-edit profile-binding.json.",
    ),
    # Project creation and recipes
    "PRJ001": _info(
        "Refusing to overwrite existing files",
        "Choose a new --project directory, or review and edit the existing files by hand; nothing was",
        "written.",
    ),
    "PRJ002": _info(
        "Project directory overlaps the source repository",
        "Choose a `--project DIR` outside the checkout, for example a sibling directory.",
    ),
    "PRJ003": _info(
        "Unknown recipe",
        "Use one of the recipe names listed in the message with `init --project DIR --recipe NAME`, or",
        "give the path to a recipe file (`--recipe PATH.yaml`).",
    ),
    "PRJ004": _info(
        "Recipe file is malformed",
        "For a built-in recipe, restore config/recipes/ from the checkout (`git checkout --",
        "config/recipes`); ask the user if it was edited on purpose. For a recipe file given by path,",
        "fix the field the message names (the files in config/recipes/ show the format). Nothing was",
        "written.",
    ),
    "PRJ005": _info(
        "No folder to adopt",
        "`adopt --project DIR` takes an existing analysis folder outside the checkout; for a new project",
        "use `init --project DIR`.",
    ),
    "PRJ006": _info(
        "Recipe file not found",
        "Check the path given to `--recipe`: it names an existing .yaml file (a relative path is read",
        "from the current directory), or use a recipe name from config/recipes/. Nothing was written.",
    ),
    # Continuing an earlier workflow's run (init --import-layout LAYOUT --from-run DIR --from-stage NAME);
    # nothing is written on error
    "IMP001": _info(
        "The earlier run has not finished the requested stage",
        "Check that --from-run names the run directory the layout describes and that the stage finished",
        "there: its marker file (the message names it) records the pass value. Finish the stage in the",
        "earlier workflow, or import a stage that finished (the message may name one); never write a",
        "marker by hand. Nothing was written.",
    ),
    "IMP002": _info(
        "A file of the earlier run is missing or empty",
        "The message names each file. Ask the user whether the run is complete and still in its original",
        "place (a moved run breaks links inside it), and whether the layout's path templates fit this",
        "run. Do not create, touch or copy files in the run. Nothing was written.",
    ),
    "IMP003": _info(
        "Samples or tables of the earlier run do not agree",
        "The run is inconsistent: the message names the samples, ids or files that differ (a partial",
        "rerun, a removed sample or a table from another run). Ask the user which run is the finished one;",
        "do not edit files of the run to make them agree. Nothing was written.",
    ),
    "IMP004": _info(
        "These import options do not go together",
        "Use `init --project DIR --import-layout LAYOUT.yaml --from-run DIR --from-stage NAME` with",
        "optional `--recipe NAME|PATH`, `--pilot-samples K`, `--pilot-votus N` (a stage that imports the",
        "catalog) and `--no-mags`; keep --project outside the run and leave out --catalog and the matrix",
        "flags.",
    ),
    "IMP005": _info(
        "The import layout file is invalid",
        "Fix the key the message names in the layout file (schema: docs/usage/import-layouts.md): unknown",
        "keys, a missing key, a path template that is not relative or uses a placeholder other than",
        "{sample}, or an unknown module or stage. Nothing was written.",
    ),
    "IMP006": _info(
        "The configuration the import would write does not load",
        "The message gives the problem and its code (often a recipe module that needs an input the stage",
        "does not import, CFG015). Choose another --recipe or --from-stage, or correct the layout's",
        "sample_products or replaces; nothing was written.",
    ),
    # Appending modules to a finished run
    "APP001": _info(
        "The run cannot take appended modules now",
        "Only a finished run (latest attempt succeeded, no writer guard) takes appended modules. Run",
        f"`{STATUS}` and follow its NEXT line; resume a failed run with its original modules first.",
    ),
    "APP002": _info(
        "Not a pure addition of modules",
        "Something besides newly enabled modules differs (settings, samples, inputs or databases; see",
        "the message). Keep this run as it is and start a new one that reuses its products:",
        "`python scripts/pipeline.py extend --from-run RUN --config CONFIG --output NEW.yaml --run",
        "NEW_RUN`.",
    ),
    "APP003": _info(
        "The release differs from the run's",
        "Code changed since the run, so appended results would come from different code. Start a",
        "new run that reuses the finished products: `python scripts/pipeline.py extend --from-run RUN",
        "--config CONFIG --output NEW.yaml --run NEW_RUN`.",
    ),
    "APP004": _info(
        "An existing product would be or was changed by the append",
        "Do not reuse this run's products as they are. Ask the user; start a new run with",
        "`python scripts/pipeline.py extend --from-run RUN ...` or a new run.directory, and report",
        "the rule or file named in the message.",
    ),
    "APP005": _info(
        "Nothing to append",
        "CONFIG enables no module the run lacks. Enable the module to add in CONFIG, or use",
        f"`{STATUS}` to see what the run already has.",
    ),
    # Stage acceptance (scripts/acceptance.py --run RUN --stage STAGE)
    "STG001": _info(
        "The run is running or did not finish its latest attempt",
        f"A stage is accepted only when nothing runs. Run `{STATUS}`: wait while it says running or",
        "failing; if it says interrupted, offer the user its `resume` command and accept once status",
        "says stage_complete, succeeded or failed. Never remove the writer guard by hand.",
    ),
    "STG002": _info(
        "The stage is not complete, or has nothing to check",
        "Read the problems printed above: a module of this stage or an earlier one has a status.json",
        "state that is not a finished one, or a declared output is missing, changed or not recorded as",
        f"a completed product. Continue or repair the run as `{STATUS}` says, then rerun",
        "`python scripts/acceptance.py --run RUN --stage STAGE`. Never write or edit outputs by hand.",
        "When the stage and those before it have no enabled module, accept a later stage instead.",
    ),
    "STG003": _info(
        "The stage was already accepted",
        "The record RUN/stages/STAGE.accepted.json is kept; records are never overwritten. `status`",
        "lists accepted stages, and `python scripts/acceptance.py --run RUN --stage STAGE --dry-run`",
        "checks the stage again without writing anything.",
    ),
    "STG004": _info(
        "The run did not record what its stages deliver",
        "Its latest attempt was started by a release older than stage acceptance, so the declared",
        "outputs of its modules are unknown and no record can be written. Check the run read-only with",
        "`python scripts/acceptance.py --run RUN` and `status`; runs started by this release or later",
        "record their stage targets.",
    ),
    # Extending a finished run (explicit reuse of completed products)
    "REU001": _info(
        "Unknown module, or a module whose products cannot be reused",
        "Pass `--reuse` module names from the list in the message, or omit",
        "`--reuse` to let extend choose and report what it cannot reuse.",
    ),
    "REU002": _info(
        "The source run has a writer guard",
        "Do not reuse a run that may still be writing. Check it with",
        "`python scripts/pipeline.py status --run SOURCE_RUN`, wait for it or `resume` it if that",
        "report says the guard is stale, then rerun extend.",
    ),
    "REU003": _info(
        "The source run is not a usable, completed source",
        "Run `python scripts/pipeline.py status --run SOURCE_RUN`. Reuse needs an owned run with a",
        "recorded attempt, a product receipt and the module in state `completed`; finish or resume the",
        "source run first, or enable the module in the new run instead of reusing it.",
    ),
    "REU004": _info(
        "A product no longer matches its receipt",
        "The file is missing, changed or not recorded in the source run's `provenance/products.json`.",
        "Do not repair it by hand. Restore the source run, or enable the producing module in the new run.",
    ),
    "REU005": _info(
        "Output or new run is in a forbidden place",
        "Pass `--output` as a new file outside the repository and outside both runs, and `--run` as a",
        "directory that neither contains nor sits inside the source run.",
    ),
    "REU006": _info(
        "An output file already exists",
        "Nothing was written. Choose another `--output` name; extend never overwrites a file.",
    ),
    "REU007": _info(
        "Reuse cannot be shown to be equivalent for the new run",
        "A setting, input, database, source script or code file of the module or its upstream modules",
        "differs from the source run (see the reasons above). Change the new configuration back, or",
        "drop `--reuse` for that module and let the new run recompute it.",
    ),
    "REU008": _info(
        "A product cannot be bound to a consumer",
        "The consumer already names a different file, or no module in the new configuration reads the",
        "product. Edit the new configuration so the consumer is empty or enabled, then rerun extend.",
    ),
    "REU009": _info(
        "Nothing could be reused",
        "Read the reasons printed above for each module. Fix the cause, or run the new analysis as an",
        "ordinary new run with `python scripts/pipeline.py run --config CONFIG`.",
    ),
    "REU010": _info(
        "Reuse table or reuse record is malformed",
        "Check the reuse declaration named in the message against its release. For a reuse record,",
        "regenerate the configuration with `python scripts/pipeline.py extend`.",
    ),
    # Read intake and disk preflight
    "INT001": _info(
        "A read file is corrupt, truncated or not FASTQ",
        "Re-copy or re-download the file named in the message from the original source and compare it",
        "with the provider's md5; keep the damaged copy. Do not trim it by hand. Then rerun",
        f"`{CHECK}`.",
    ),
    "INT002": _info(
        "Read 1 and read 2 have different numbers of records",
        "One file lost reads. Re-copy both files from the original source (compare their md5); if the",
        "provider delivered them unequal, ask the user before repairing pairs with a pairing tool.",
    ),
    "INT003": _info(
        "Read names or mate markers of read 1 and read 2 do not pair up",
        "Check the read1/read2 columns of the samples table for swapped, repeated or mismatched files",
        f"of different samples, then rerun `{CHECK}`.",
    ),
    "INT005": _info(
        "The intake proposal or units table cannot be used as given",
        "Read the message: an existing proposal or sample table is never overwritten (choose a new",
        "`--batch`, or pass `--replace` for the sample table), every read file must exist, sample IDs",
        "use letters, digits, `_`, `.` and `-`, and merged units must all be gzip files.",
    ),
    "INT004": _info(
        "A read file does not match the md5 in the samples table",
        "The file is damaged or is not the one the md5 was made for. Re-copy it from the source, or",
        "correct the read1_md5/read2_md5 column if the listed value is wrong.",
    ),
    "DSK001": _info(
        "Not enough free disk space for the run",
        "Free space on the filesystem named in the message, or choose a run.directory on a larger one",
        "(jobs write to RUN/work/tmp). To adjust the estimate set VIROME_MIN_FREE_GB or",
        "VIROME_DISK_FACTOR for this command; the default only refuses an obviously too-small disk.",
    ),
    # Execution entrypoint
    "RUN008": _info(
        "This Snakemake flag is not passed through",
        "Remove the flag named in the message and use the alternative it gives. Other native flags",
        "work after `--`; see skills/virome-use/references/snakemake-native.md.",
    ),
    "RUN001": _info(
        "Snakemake could not load the workflow",
        "Read the Snakemake message above; it names the field or file at fault. Fix CONFIG and rerun",
        f"`{CHECK}`.",
    ),
    "RUN002": _info(
        "--cores must be a positive integer",
        "Rerun with `--cores N` (N >= 1), or omit it to use the profile's setting.",
    ),
    "RUN003": _info(
        "There is no owned run to resume",
        "Use `python scripts/pipeline.py run --config CONFIG` for a new run directory, or check the",
        "run.directory in CONFIG with `python scripts/pipeline.py status --run RUN`.",
    ),
    "RUN004": _info(
        "Scientific execution needs Linux x86_64",
        "Use `check` and `plan` on this machine, and run or prepare environments on a Linux x86_64 host.",
    ),
    "RUN005": _info(
        "A controller already holds this run",
        f"Do not start another controller. Run `{STATUS}` and follow its NEXT line; follow the",
        "running controller through its log (the path is printed by `status`).",
    ),
    "RUN006": _info(
        "The detached controller exited right after starting",
        "Read the controller log named in the message for the Snakemake error, fix the cause, then",
        f"rerun the same command. `{STATUS}` shows whether an attempt was recorded.",
    ),
    "RUN007": _info(
        "A rehearsal cannot be built from this configuration",
        "Read the message: a rehearsal subsamples the read columns of the samples table, so it needs",
        "readable FASTQ files (plain or .gz) for at least one sample. Run the real command without",
        "`--rehearse` if the project has no reads.",
    ),
    # Environment smoke test
    "ENV001": _info(
        "An environment was created but a tool in it does not start",
        "If a package is reported missing, first activate the controller environment with",
        "`conda activate` (a changed PATH is not enough) and rerun `prepare --execute`. Otherwise the",
        "message names the environment and the command: fix the environment YAML (pin the failing",
        "dependency; see workflow/envs/README.md) or the command in workflow/envs/smoke.yaml,",
        "recreate with a fresh `--conda-prefix NEW_DIR` and rerun `prepare --execute`.",
    ),
    "ENV003": _info(
        "An environment cannot be pinned exactly",
        "Lock environments built on the target platform (Linux x86_64) by Conda from conda-forge or",
        "bioconda; packages installed by pip or built elsewhere have no exact record. Rebuild with",
        "`python scripts/pipeline.py prepare --config CONFIG --execute --conda-prefix NEW_DIR`.",
    ),
    "ENV002": _info(
        "A created environment cannot be located for the smoke test",
        "Pass the same `--conda-prefix` used for environment creation, or rerun",
        "`python scripts/pipeline.py prepare --config CONFIG --execute` to create it again.",
    ),
    "ENV004": _info(
        "An environment name is defined twice, or a module uses a reserved name",
        "Environment names are unique across workflow/envs and modules/*/envs. Rename one of the two",
        "files named in the message (and its pin files and CTX.env calls), then rerun",
        "`python scripts/module_conformance.py`.",
    ),
}


_CODE = re.compile(r"[A-Z]{3}[0-9]{3}")
_REQUIRED_ERROR_FIELDS = {"code", "title", "next_step"}


def _is_code(value: object) -> bool:
    return isinstance(value, str) and _CODE.fullmatch(value) is not None


def _module_errors(module: dict) -> Iterator[tuple[str, ErrorInfo, str | None]]:
    source = module["dir"] / "module.yaml"
    declarations = module.get("errors", [])
    if not isinstance(declarations, list):
        raise ValueError(f"{source}: errors must be a list")
    for index, item in enumerate(declarations, 1):
        location = f"{source}: errors entry {index}"
        if (
            not isinstance(item, dict)
            or not _REQUIRED_ERROR_FIELDS <= item.keys()
            or item.keys() - (_REQUIRED_ERROR_FIELDS | {"after"})
        ):
            raise ValueError(f"{location} needs code, title and next_step, with optional after")
        code, after = item["code"], item.get("after")
        if not _is_code(code) or ("after" in item and not _is_code(after)):
            raise ValueError(f"{location}: code and after must use three capital letters and three digits")
        title, next_step = item["title"], item["next_step"]
        if any(
            not isinstance(value, str) or value != value.strip() or len(value.splitlines()) != 1
            for value in (title, next_step)
        ):
            raise ValueError(f"{location}: title and next_step must each contain one nonempty line")
        yield code, ErrorInfo(title, next_step), after


def load_registry(repo: Path) -> dict[str, ErrorInfo]:
    """Collect core and module codes, preserving the historical documentation order."""
    from control.modules import discover

    errors = dict(_CORE_REGISTRY)
    origins = dict.fromkeys(errors, Path(__file__))
    followers: dict[str, list[str]] = defaultdict(list)
    order = deque(errors)
    for module in discover(repo):
        source = module["dir"] / "module.yaml"
        for code, info, after in _module_errors(module):
            if code in errors:
                raise ValueError(f"{source}: error code {code} is already declared in {origins[code]}")
            errors[code] = info
            origins[code] = source
            if after is None:
                order.append(code)
            else:
                followers[after].append(code)
    for anchor, codes in followers.items():
        if anchor not in errors:
            raise ValueError(f"{origins[codes[0]]}: unknown error order anchor {anchor}")
    ordered = {}
    while order:
        code = order.popleft()
        ordered[code] = errors[code]
        order.extendleft(reversed(followers.get(code, ())))
    if omitted := errors.keys() - ordered.keys():
        raise ValueError(f"Cyclic error order anchors: {', '.join(sorted(omitted))}")
    return ordered


@cache
def _runtime_registry() -> dict[str, ErrorInfo]:
    return load_registry(Path(__file__).resolve().parents[3])


class _Registry(Mapping[str, ErrorInfo]):
    """Keep core diagnostics available before the project lock dispatches to its release."""

    def __getitem__(self, code: str) -> ErrorInfo:
        if code in _CORE_REGISTRY:
            return _CORE_REGISTRY[code]
        return _runtime_registry()[code]

    def __iter__(self) -> Iterator[str]:
        return iter(_runtime_registry())

    def __len__(self) -> int:
        return len(_runtime_registry())


REGISTRY: Mapping[str, ErrorInfo] = _Registry()


class ControlError(ValueError):
    """Base of ConfigError and IdentityError; ``code`` indexes REGISTRY."""

    def __init__(self, message: str = "", *, code: str | None = None, next_step: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.next_step = next_step


class ConfigError(ControlError):
    """An actionable configuration or input-contract error."""


class IdentityError(ControlError):
    """A run, release, snapshot or profile identity violation."""


def substitute(text: str, config: object = None, run: object = None) -> str:
    """Fill the CONFIG and RUN placeholders when the actual paths are known."""
    if config is not None:
        text = re.sub(r"\bCONFIG\b", lambda _: str(config), text)
    if run is not None:
        text = re.sub(r"\bRUN\b", lambda _: str(run), text)
    return text


def render_error(exc: BaseException, config: object = None, run: object = None) -> list[str]:
    """The lines pipeline.py prints for an error: ERROR, NEXT and DOCS."""
    code = getattr(exc, "code", None)
    info = REGISTRY.get(code) if code is not None else None
    if info is None:
        return [f"ERROR: {exc}", "NEXT: " + substitute(FALLBACK_NEXT, config, run), f"DOCS: {DOCS_PATH}"]
    next_step = getattr(exc, "next_step", None) or info.next_step
    return [
        f"ERROR [{code}]: {exc}",
        "NEXT: " + substitute(next_step, config, run),
        f"DOCS: {DOCS_PATH}#{code.lower()}",
    ]


def render_markdown(repo: Path | None = None) -> str:
    """The checked-in docs/usage/errors.md, generated from REGISTRY."""
    lines = [
        "# Error codes",
        "",
        "Generated by `python scripts/generate_error_docs.py` from `workflow/scripts/control/errors.py`;",
        "do not edit by hand. Every control-plane error prints `ERROR [CODE]`, a `NEXT:` line and a link",
        "here. `CONFIG` and `RUN` stand for the configuration file and run directory in question; the",
        "command-line output substitutes them when they are known.",
        "",
    ]
    registry = REGISTRY if repo is None else load_registry(repo)
    for code, info in registry.items():
        heading = f"## {code}: {info.title}"
        lines += [f'<a id="{code.lower()}"></a>', heading, "", f"NEXT: {info.next_step}", ""]
    return "\n".join(lines)
