#!/usr/bin/env python3
"""Execution-plan fingerprints: prove that a refactoring did not change what the workflow would run.

For a fixed set of scenarios (each module alone, plus a few combinations) this builds a throw-away
fixture project, asks Snakemake for a dry run with the shell commands, and reduces the result to a
canonical record that does not depend on the machine, the checkout location or the Snakemake job order:

* every job: rule, wildcards, inputs, outputs, logs, resources (without ``tmpdir``) and the full command,
  with the fixture and checkout paths replaced by ``<PROJECT>`` and ``<REPO>``; job ids and
  ``reason:`` lines are dropped (Snakemake lists the files in a reason in set order);
* the content hash of every repository file the commands name and of the local helpers those scripts
  import (``scripts/module_map.py`` rules), so a changed script changes the fingerprint even when the
  command text is identical;
* the environments of every job, read from its rule's ``conda:`` directive (a directive that picks the
  environment by a wildcard is resolved per job), the environments the workflow requested while it
  was parsed (its inspection file), and the content hash of each of their environment and pin files.

Usage::

    python scripts/plan_fingerprint.py update          # write the baseline for this Snakemake version
    python scripts/plan_fingerprint.py check           # compare with the baseline; exit 1 on a difference
    python scripts/plan_fingerprint.py check --scenario SCENARIO
    python scripts/plan_fingerprint.py list

The baseline lives in ``tests/fingerprints`` and records the Snakemake version that made it; the check
prints a note when the installed version differs from the baseline's. ``scripts/check.py`` runs ``check``.
A scenario whose only difference is that files moved (every moved file has the same content, every job
the same command apart from the path, the same environments) passes ``check`` and lists the moves, with a
warning for a moved script that uses ``__file__``; ``update`` then records the new paths. This is what
lets a module move into ``modules/<name>/`` with proof that nothing it runs changed.
``module_digest`` reduces one module's jobs in one record to the short digest that the evidence table's
``Execution content`` column records (``scripts/evidence_digest.py``). See
``docs/development/roadmap/design-notes.md`` for what this does and does not prove.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "workflow/scripts"))

import module_map  # noqa: E402
import yaml  # noqa: E402
from control.config import BUILTIN_ORDER, MODULES  # noqa: E402
from control.modules import environment_index, environment_path  # noqa: E402

BASELINES = REPO / "tests/fingerprints"
RECIPES = REPO / "config/recipes"
WIRING = REPO / "tests/fixtures/wiring-scenarios.yaml"
SAMPLES = ("S1", "S2")
FORMAT = 2
TIMEOUT = 600

# Module parameters needed for a module to produce a plan on its own (taken from the structural tests).
ALONE_PARAMETERS = {
    "viral_detection": {"tools": {"virsorter2": True}},
    "viral_catalog": {"anicalc_script": "anicalc.py", "aniclust_script": "aniclust.py"},
    "viral_annotation": {"tools": {"dramv": True, "eggnog": True}, "dramv_context": True},
    "mag_catalog": {"genomes": "mags", "quality_table": "quality.tsv"},
    "mag_annotation": {"quality_table": "quality.tsv"},
    "functional_annotation": {"diamond_databases": ["custom"], "hmm_profiles": ["hmm"]},
    "microbial_profiles": {
        "tools": {"kraken2": True, "metaphlan": True, "humann": True},
        "metaphlan_index": "fixture",
    },
    "host_filter": {"reference": "contigs.fa"},
    "mag_collection": {"manifest": "collection.tsv"},
    "crispr_host_prediction": {"cli": "CL_Interface.py"},
    "functional_summary": {"mge": {"enabled": True, "annotations": "table.tsv", "abundance": "table.tsv"}},
    "amg_evidence": {"annotations": "table.tsv", "abundance": "table.tsv", "quality_summary": "table.tsv"},
    "contamination_flags": {"genomad_classification": "table.tsv"},
    "mag_virus_integration": {
        "metadata": "table.tsv",
        "taxonomy": "table.tsv",
        "virus_abundance": "table.tsv",
        "host_evidence": "table.tsv",
        "mag_function": "table.tsv",
        "mag_abundance": ["table.tsv"],
    },
    "marker_tree": {
        "quality_summary": "quality.tsv",
        "families": [
            {"family": "fam", "references": "refs.fa", "mapping": "mapping.tsv", "reference_version": "v1"}
        ],
    },
    "reference_annotation": {"refseq_viral": {"enabled": True}},
    "reference_comparison": {"catalogs": [{"id": "public", "version": "v1", "fasta": "public.fa"}]},
    "viral_diversity": {"abundance": "table.tsv"},
    "taxonomy_consensus": {"_fixture_feature": {"class": "genomad_class"}},
    "lifestyle_summary": {"annotation": "saved_annotation.tsv", "abundance": "saved_abundance.tsv"},
    "host_summary": {"annotation": "saved_annotation.tsv", "abundance": "saved_abundance.tsv"},
    "taxonomy_composition": {
        "annotation": "saved_annotation.tsv",
        "abundance": "saved_abundance.tsv",
        "summary_status": "saved_summary_status.json",
        "sources": "saved_sources.tsv",
    },
    "reference_novelty": {
        "annotation": "saved_annotation.tsv",
        "abundance": "saved_abundance.tsv",
        "summary_status": "saved_summary_status.json",
        "sources": "saved_sources.tsv",
    },
    "phabox": {"table": "table.tsv"},
    "amg_summary": {
        "annotation": "saved_annotation.tsv",
        "abundance": "saved_abundance.tsv",
        "summary_status": "saved_summary_status.json",
        "sources": "saved_sources.tsv",
        "amg": "saved_gene_evidence.tsv",
    },
}


def wiring_scenarios() -> dict[str, dict]:
    """Scenarios in which the modules read each other instead of saved files (``WIRING``)."""
    if not WIRING.is_file():  # absent in partial copies of the checkout made by tests
        return {}
    wiring = yaml.safe_load(WIRING.read_text())
    result = {}
    for label, scenario in wiring["scenarios"].items():
        parameters = {**ALONE_PARAMETERS, **wiring["parameters"], **scenario.get("parameters", {})}
        names = scenario.get("only") or [name for name in MODULES if name not in scenario["all_except"]]
        result[f"wiring/{label}"] = {
            name: {"enabled": True, **({"parameters": parameters[name]} if parameters.get(name) else {})}
            for name in names
        }
    return result


def wiring_without_inputs() -> tuple[str, ...]:
    return tuple(yaml.safe_load(WIRING.read_text())["without_inputs"])


def alone_scenarios() -> dict[str, dict]:
    """Each module enabled by itself, with the parameters it needs to produce a plan."""
    result = {}
    for name in MODULES:
        block = {"enabled": True}
        if name in ALONE_PARAMETERS:
            block["parameters"] = ALONE_PARAMETERS[name]
        result[f"alone/{name}"] = {name: block}
    return result


def combination_scenarios() -> dict[str, dict]:
    """Modules that read each other's products, up to every module at once."""
    result: dict[str, dict] = {}
    core = {
        name: {"enabled": True}
        for name in [
            "qc",
            "assembly",
            "viral_detection",
            "viral_quality",
            "viral_catalog",
            "viral_abundance",
            "viral_annotation",
        ]
    }
    core["viral_detection"]["parameters"] = ALONE_PARAMETERS["viral_detection"]
    core["viral_catalog"]["parameters"] = ALONE_PARAMETERS["viral_catalog"]
    core["viral_annotation"]["parameters"] = ALONE_PARAMETERS["viral_annotation"]
    result["combo/core_viral"] = core
    everything = {
        name: {
            "enabled": True,
            **({"parameters": ALONE_PARAMETERS[name]} if name in ALONE_PARAMETERS else {}),
        }
        for name in BUILTIN_ORDER
    }
    # mag_collection and externally supplied MAG genomes are alternative sources of mag_catalog.
    del everything["mag_collection"]
    # result_summary's old host report is a copy of host_summary's products (CFG025); it reads them typed.
    everything["host_summary"] = {"enabled": True}
    result["combo/all_modules"] = everything
    result["combo/abundance_coverm"] = {
        "viral_abundance": {"enabled": True, "parameters": {"coverm_policies": ["primary", "strict"]}}
    }
    result["combo/abundance_summary"] = {
        "viral_abundance": {"enabled": True},
        "result_summary": {"enabled": True},
    }
    # mag_binning's optional RefineM audit, which mag_quality's selection waits for (risk R18).
    result["combo/mag_refinem_audit"] = {
        "mag_binning": {"enabled": True, "parameters": {"refinem_audit": True}},
        "mag_quality": {"enabled": True},
    }
    return result


def verified_scenarios() -> dict[str, dict]:
    """The configurations that records in docs/development/evidence.md describe."""
    return {
        # Of the three callers, only DeepVirFinder has run on data.
        "verified/viral_detection_dvf": {
            "viral_detection": {"enabled": True, "parameters": {"tools": {"deepvirfinder": True}}}
        },
        # HPC end-to-end run 86599 (commit f01a6ed): module selection and non-default settings from that
        # run's recorded methods (hpc_evidence/e2e-86599/methods/methods.md of the migration work folder);
        # file settings point at fixture stand-ins (host reference, the external CheckV ANI scripts it used).
        "verified/e2e_86599": {
            "qc": {"enabled": True},
            "host_filter": {"enabled": True, "parameters": {"reference": "contigs.fa"}},
            "assembly": {"enabled": True},
            "viral_detection": {"enabled": True, "parameters": {"tools": {"deepvirfinder": True}}},
            "viral_quality": {"enabled": True},
            "viral_catalog": {"enabled": True, "parameters": ALONE_PARAMETERS["viral_catalog"]},
            "viral_abundance": {"enabled": True},
        },
    }


def scenarios() -> dict[str, dict]:
    """Scenario name -> {module: {"enabled": True, "parameters": {...}}}."""
    result = {**alone_scenarios(), **combination_scenarios(), **verified_scenarios(), **recipe_scenarios()}
    mock15 = REPO / "examples/mock15/template/configs/mock15/config.yaml"
    if mock15.is_file():  # absent in partial copies of the checkout made by tests
        result["paper/mock15"] = paper_modules(mock15)
    result.update(wiring_scenarios())
    return result


def paper_modules(config: Path) -> dict:
    """Module selection of a paper validation template (only enabled modules, with their parameters)."""
    modules = yaml.safe_load(config.read_text())["modules"]
    return {name: block for name, block in modules.items() if block.get("enabled")}


def recipe_scenarios() -> dict[str, dict]:
    """One scenario per recipe in config/recipes: the module selection a new project starts from."""
    result: dict[str, dict] = {}
    for path in sorted(RECIPES.glob("*.yaml")):
        recipe = yaml.safe_load(path.read_text())
        modules = {}
        for item in recipe["modules"]:
            if item["enabled"]:
                modules[item["name"]] = {"enabled": True}
                if item.get("parameters"):
                    modules[item["name"]]["parameters"] = item["parameters"]
        result[f"recipe/{recipe['name']}"] = modules
    return result


# ---------------------------------------------------------------- fixture


def fixture_inputs(root: Path, modules: dict[str, dict]) -> tuple[dict[str, dict], dict[str, dict]]:
    """Materialize the saved table fixtures without passing setup keys to the workflow."""
    sections = {name: dict(block) for name, block in modules.items()}
    products = {}
    saved_tables = {
        "saved_annotation.tsv": "votu\tlength\tconsensus_family\tconsensus_genus\n",
        "saved_abundance.tsv": "sample_id\tsample\tvotu\tcount\ttpm\trpkm\tmean_depth\n",
        "saved_summary_status.json": '{"state":"empty_candidates"}\n',
        "saved_sources.tsv": "source\tstate\tpath\torigin\n",
        "saved_gene_evidence.tsv": "scaffold\tevidence_tier\tamg_flags\n",
    }
    for name, section in sections.items():
        if not isinstance(section.get("parameters"), dict):
            continue
        parameters = dict(section["parameters"])
        feature = parameters.pop("_fixture_feature", None)
        section["parameters"] = parameters
        for path in parameters.values():
            if isinstance(path, str) and path in saved_tables and not (root / path).exists():
                (root / path).write_text(saved_tables[path])
        if feature:
            table, status = root / f"features_{name}.tsv", root / f"features_{name}.json"
            table.write_text(
                "\t".join(["votu", *feature]) + "\n" + "\t".join(["v1", *(["Fixture"] * len(feature))]) + "\n"
            )
            status.write_text(
                json.dumps(
                    {
                        "output_schema_version": 1,
                        "state": "completed",
                        "catalog_sha256": sha256(root / "catalog.fna"),
                        "table_sha256": sha256(table),
                    }
                )
                + "\n"
            )
            products["fixture_" + name] = {
                "type": "votu_features@1",
                "table": table.name,
                "status": status.name,
                "fields": {
                    column: {"type": "string", "unit": "label", "compatibility_name": alias}
                    for column, alias in feature.items()
                },
            }
    return sections, products


def write_input_files(root: Path, fixture: dict) -> None:
    """The small sequence files and tables that the fixture's project inputs and parameters name."""
    # Two samples, so rules that combine samples (matrices, catalogs, summaries) see more than one.
    (root / "samples.tsv").write_text(
        "sample\tread1\tread2\tcontigs\tviral_candidates\n"
        + "".join(
            f"{name}\t{name}_r1.fq\t{name}_r2.fq\t{name}_{fixture['contig_suffix']}\t{name}_candidates.fna\n"
            for name in SAMPLES
        )
    )
    for name in ("catalog.fna", "contigs.fa", "viruses.fa"):
        (root / name).write_text(">v1\nACGTACGT\n")
    for sample in SAMPLES:
        for name in (f"{sample}_{fixture['contig_suffix']}", f"{sample}_candidates.fna"):
            (root / name).write_text(f">{sample}_v1\nACGTACGT\n")
        for name in (f"{sample}_r1.fq", f"{sample}_r2.fq"):
            (root / name).write_text("@read\nACGT\n+\nIIII\n")
    (root / "proteins.faa").write_text(">v_1\nMAA\n")
    for name in fixture["stub_scripts"]:
        (root / name).write_text("# structural fixture only\n")
    for name in ("refs.fa", "public.fa"):
        (root / name).write_text(">r1\nACGTACGT\n")
    (root / "table.tsv").write_text("id\tvalue\nx\t1\n")
    (root / "mapping.tsv").write_text("id\tfamily\nr1\tfam\n")
    (root / "collection.tsv").write_text("focus_sample\tgenomes_dir\tquality_table\nS1\tmags\tquality.tsv\n")
    (root / "candidate_collection.tsv").write_text(
        "focus_sample\tgenomes_dir\tcontig_map\nS1\tmags\tcontig_map.tsv\n"
    )
    (root / "contig_map.tsv").write_text("contig\tbin\nc\tg\n")
    (root / "mags").mkdir()
    (root / "mags/g.fa").write_text(">c\nACGT\n")
    (root / "quality.tsv").write_text(
        "mag_id\tcompleteness\tcontamination\tselected\thq_marker_candidate\tgenome_sha256\n"
    )


def write_databases(root: Path, fixture: dict) -> None:
    """databases.yaml with every registered resource pointing at one stub directory."""
    from databases.manage import load_registry  # with the recipes of module directories

    registry = load_registry(REPO / "resources/databases/registry.yaml")
    names = sorted(set(registry) | set(fixture["additional_databases"]))
    (root / "db/v232").mkdir(parents=True)
    (root / "db/v232/RefSeq.232.g2g.parquet").write_bytes(b"fixture")
    for layer in ("pathway", "module", "brite"):
        for name in (f"ko_to_{layer}.tsv", f"{layer}_list.tsv"):
            (root / "db" / name).write_text("id\tvalue\n")
    (root / "databases.yaml").write_text(
        yaml.safe_dump(
            {
                name: {
                    "path": "db",
                    "version": fixture["fixture_versions"].get(name, "fixture-not-a-real-db"),
                    **({"manifest": "table.tsv"} if name in fixture["with_manifest"] else {}),
                }
                for name in names
            }
        )
    )


def make_project(root: Path, modules: dict, without_inputs: tuple[str, ...] = ()) -> Path:
    """A small project with every kind of input the structural tests use; nothing is executed.

    ``without_inputs`` names the project inputs to leave out, so that a module's product is read."""
    fixture = json.loads((REPO / "tests/fixtures/plan-inputs.json").read_text())
    root.mkdir(parents=True, exist_ok=True)
    write_input_files(root, fixture)
    write_databases(root, fixture)
    modules, products = fixture_inputs(root, modules)
    inputs = {key: value for key, value in fixture["project_inputs"].items() if key not in without_inputs}
    if products:
        inputs["products"] = products
    config = {
        "schema_version": 1,
        "project": {"id": "fixture", "root": str(root)},
        "assay": "metagenome",
        "samples": "samples.tsv",
        "run": {"directory": "runs/a"},
        "databases": "databases.yaml",
        "inputs": inputs,
        "modules": modules,
    }
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def dry_run(config: Path, project: Path) -> subprocess.CompletedProcess:
    """Dry run with shell commands; the workflow also writes its inspection file (requested resources)."""
    executable = shutil.which("snakemake")
    if not executable:
        raise SystemExit("snakemake is not on PATH; use the controller environment")
    return subprocess.run(
        [
            executable,
            "-s",
            str(REPO / "workflow/Snakefile"),
            "--configfile",
            str(config),
            "--directory",
            str(project / "runs/a"),
            "--runtime-source-cache-path",
            str(project / "cache"),
            "--cores",
            "1",
            "--rerun-triggers",
            "mtime",
            "--dry-run",
            "--printshellcmds",
        ],
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        env=dict(os.environ, VIROME_INSPECT_FILE=str(project / "inspection.json")),
    )


# ---------------------------------------------------------------- normalisation


def path_forms(path: Path) -> list[str]:
    forms = {str(path), str(path.resolve())}
    for form in list(forms):
        if form.startswith("/private/"):
            forms.add(form[len("/private") :])
        else:
            forms.add("/private" + form)
    # A rule that passes its settings as JSON (json.dumps) writes a non-ASCII path as \uXXXX escapes.
    forms |= {json.dumps(form)[1:-1] for form in forms}
    return sorted(forms, key=len, reverse=True)


INTERPRETER = re.compile(r"'?(?<![\w/<])/[^\s'\"]*/bin/python[\d.]*'?")
QUOTED_PLACEHOLDER = re.compile(r"'(<(?:REPO|PROJECT)>[^']*)'")


def normaliser(project: Path) -> Callable[[str], str]:
    pairs = [(form, "<PROJECT>") for form in path_forms(project)] + [
        (form, "<REPO>") for form in path_forms(REPO)
    ]
    pairs.sort(key=lambda item: len(item[0]), reverse=True)

    def normalise(text: str) -> str:
        for form, token in pairs:
            text = text.replace(form, token)
        # An absolute interpreter path (a rule that builds its command from sys.executable) depends on
        # the environment that runs Snakemake.
        text = INTERPRETER.sub("<PYTHON>", text)
        # Snakemake quotes a path only when it needs quoting (non-ASCII or special characters), so the
        # quotes depend on where the checkout lives; drop them around placeholder paths.
        return QUOTED_PLACEHOLDER.sub(r"\1", text)

    return normalise


RULE_HEADER = re.compile(r"^(?:local)?rule (\S+):$")
FIELD = re.compile(r"^    ([a-z_]+): ?(.*)$")
LISTED = {"input", "output", "log", "benchmark"}
DROPPED = {"jobid", "reason"}
# Lines Snakemake prints after the last job; a command continuation line never starts with these.
END_OF_JOBS = ("Job stats:", "Reasons:", "This was a dry-run")
TIMESTAMP = re.compile(r"^\[\w{3} \w{3} +\d+ [\d:]+ \d{4}\]$")


def ends_command(line: str) -> bool:
    return line.startswith(END_OF_JOBS) or bool(TIMESTAMP.match(line))


def split_list(value: str) -> list[str]:
    return sorted(item for item in value.split(", ") if item)


def parse_resources(value: str) -> dict[str, str]:
    result = {}
    for item in value.split(", "):
        if "=" in item:
            key, _, val = item.partition("=")
            if key != "tmpdir":
                result[key] = val
    return result


def set_field(job: dict, key: str, value: str) -> None:
    """Store one ``    key: value`` line of a job block in its canonical form."""
    if key in DROPPED:
        return
    if key in LISTED:
        job[key] = split_list(value)
    elif key == "wildcards":
        job["wildcards"] = dict(sorted(item.split("=", 1) for item in value.split(", ") if "=" in item))
    elif key == "resources":
        job["resources"] = parse_resources(value)
    else:
        job[key] = value


def parse_jobs(stdout: str, normalise: Callable[[str], str]) -> list[dict]:
    """Jobs of a Snakemake dry run in canonical form, sorted."""
    jobs: list[dict] = []
    command: list[str] | None = None  # the shell command being read, one entry per line
    for raw in stdout.splitlines():
        line = normalise(raw)
        match = RULE_HEADER.match(line)
        if match:
            jobs.append({"rule": match.group(1), "wildcards": {}, "resources": {}})
            command = None
            continue
        if not jobs:
            continue
        if line.startswith("Shell command:"):
            text = line[len("Shell command:") :].strip()
            if text != "None":
                command = jobs[-1]["command"] = [text]
            continue
        if command is not None and line.strip() and not ends_command(line):
            command.append(line)
            continue
        command = None
        field = FIELD.match(line)
        if field:
            set_field(jobs[-1], *field.groups())
    for job in jobs:
        if "command" in job:
            job["command"] = "\n".join(job["command"])
    jobs.sort(key=lambda job: json.dumps([job["rule"], job["wildcards"], job.get("output", [])]))
    return jobs


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


REPO_PATH = re.compile(r"<REPO>/([A-Za-z0-9_./\-]+)")
# Python files whose local imports are followed, wherever a module keeps them.
LOCAL_CODE = ("workflow/scripts/", "modules/")


def local_scripts(paths: set[str]) -> set[str]:
    return {path for path in paths if path.startswith(LOCAL_CODE) and path.endswith(".py")}


def execution_file_hash(relative: str) -> str:
    path = REPO / relative
    if not Path(relative).match("modules/*/module.yaml"):
        return sha256(path)
    manifest = yaml.safe_load(path.read_text())
    if "evidence" not in manifest:
        return sha256(path)
    # Verification notes record this digest. They do not configure execution.
    recorded = {key: value for key, value in manifest.items() if key != "evidence"}
    return hashlib.sha256(yaml.safe_dump(recorded, sort_keys=True).encode()).hexdigest()


def code_closure(jobs: list[dict]) -> dict[str, str]:
    """Hash of every repository file a command names, plus the local helpers of its Python scripts."""
    named: set[str] = set()
    for job in jobs:
        for text in (job.get("command", ""), *job.get("input", [])):
            for relative in REPO_PATH.findall(text):
                if (REPO / relative).is_file():
                    named.add(relative)
    named |= module_map.repo_helper_closure(local_scripts(named))
    return {relative: execution_file_hash(relative) for relative in sorted(named)}


_RULE_ENVIRONMENTS: dict[str, dict] | None = None


def rule_environments() -> dict[str, dict]:
    global _RULE_ENVIRONMENTS
    if _RULE_ENVIRONMENTS is None:
        _RULE_ENVIRONMENTS = module_map.rule_environments()
    return _RULE_ENVIRONMENTS


def job_environments(job: dict) -> list[str]:
    """Environments of one job, read from its rule's ``conda:`` directive.

    A directive that picks the environment from a literal dict by a wildcard
    (``CTX.env(_call_envs[wc.tool])``) is resolved with the job's wildcard value; anything that cannot
    be read is kept as an ``<unresolved ...>`` entry so it shows up instead of being skipped.
    """
    entry = rule_environments().get(job["rule"])
    if entry is None:
        return []
    names = set(entry["names"])
    for mapping in entry["mappings"]:
        key = mapping["wildcard"]
        if key and key in job["wildcards"]:
            value = job["wildcards"][key]
            names.add(mapping["values"].get(value, f"<unresolved {key}={value}>"))
        else:
            names.update(mapping["values"].values())
    names.update(f"<unresolved {item}>" for item in entry.get("unresolved", []))
    return sorted(names)


def environment_closure(jobs: list[dict], requested: list[str]) -> dict[str, str]:
    """Hash of the environment file, pin files and post-deployment script of every environment the
    jobs use or the workflow requested while building the plan."""
    names = {name for job in jobs for name in job.get("environments", []) if not name.startswith("<")}
    index = environment_index(REPO)
    result = {}
    for name in sorted(names | set(requested)):
        path = environment_path(REPO, name, index)
        if path.is_file():
            result[str(path.relative_to(REPO))] = sha256(path)
            for pin in sorted(path.parent.glob(path.stem + ".*.pin.txt")):
                result[str(pin.relative_to(REPO))] = sha256(pin)
            # Snakemake runs NAME.post-deploy.sh after creating the environment; it can change
            # what is installed (some environments install patched tools), so it is part of the environment's identity.
            deploy = path.with_name(path.stem + ".post-deploy.sh")
            if deploy.is_file():
                result[str(deploy.relative_to(REPO))] = sha256(deploy)
    return result


def requested_environments(inspection: Path) -> list[str]:
    """Environments the workflow asked for (``CTX.env``) while it was parsed, from its inspection file."""
    if not inspection.is_file():
        return []
    data = json.loads(inspection.read_text())
    return sorted({item["name"] for item in data.get("requirements", []) if item["kind"] == "environment"})


def error_message(text: str) -> str:
    """The first error header and the message line under it, with paths already normalised."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for index, line in enumerate(lines):
        if re.search(r"\b\w*(Error|Exception)\b", line):
            return " | ".join(lines[index : index + 2])[:400]
    return " | ".join(lines[-2:])[:400]


def fingerprint(name: str, modules: dict) -> dict:
    with tempfile.TemporaryDirectory(prefix="plan-fp-") as tmp:
        project = Path(tmp) / "project"
        wiring = name.startswith("wiring/")
        config = make_project(project, modules, wiring_without_inputs() if wiring else ())
        completed = dry_run(config, project)
        normalise = normaliser(project)
        if completed.returncode != 0:
            text = normalise(completed.stdout + completed.stderr)
            return {"scenario": name, "status": "error", "error": error_message(text)}
        jobs = parse_jobs(completed.stdout, normalise)
        for job in jobs:
            environments = job_environments(job)
            if environments:
                job["environments"] = environments
        requested = requested_environments(project / "inspection.json")
        counts: dict[str, int] = {}
        for job in jobs:
            counts[job["rule"]] = counts.get(job["rule"], 0) + 1
        return {
            "scenario": name,
            "status": "ok",
            "job_counts": dict(sorted(counts.items())),
            "jobs": jobs,
            "code": code_closure(jobs),
            "requested_environments": requested,
            "environments": environment_closure(jobs, requested),
        }


# ---------------------------------------------------------------- per-module execution content

# The digest of one module's jobs in one scenario, written into the evidence table
# (docs/development/evidence.md, "Execution content"; checked by scripts/evidence_digest.py).
DIGEST_FORMAT = "module-execution-content/1"
DIGEST_LENGTH = 12

_MODULE_RULES: dict[str, set[str]] | None = None


def module_rules() -> dict[str, set[str]]:
    """Module -> the rules defined inside its ``if CTX.enabled('module'):`` block (the module map).

    Shared rules (gated by several modules, such as ``predict_viral_genes``) belong to no module and
    are not part of any module's digest.
    """
    global _MODULE_RULES
    if _MODULE_RULES is None:
        entries = module_map.analyse()[0]
        _MODULE_RULES = {
            name: {rule for names in entry.rules.values() for rule in names}
            for name, entry in entries.items()
        }
    return _MODULE_RULES


def module_jobs(record: dict, module: str) -> list[dict]:
    """The jobs of the module's own rules in a scenario that planned."""
    if record.get("status") != "ok":
        raise ValueError(f"{record.get('scenario')}: the plan failed: {record.get('error')}")
    rules = module_rules().get(module)
    if rules is None:
        raise ValueError(f"unknown module {module}")
    jobs = [job for job in record["jobs"] if job["rule"] in rules]
    if not jobs:
        raise ValueError(f"{module} has no jobs in scenario {record['scenario']}")
    return jobs


def module_code(record: dict, module: str, jobs: list[dict]) -> tuple[set[str], set[str]]:
    """(files the jobs name, those plus the helpers they import), all in the record's code."""
    code = record["code"]
    named: set[str] = set()
    for job in jobs:
        for text in (job.get("command", ""), *job.get("input", [])):
            named.update(path for path in REPO_PATH.findall(text) if path in code)
    helpers = module_map.repo_helper_closure(local_scripts(named))
    for path in helpers:
        if path not in code:
            raise ValueError(f"{record['scenario']}: helper {path} of {module} is not in the record")
    return named, named | helpers


def environment_id(environments: dict[str, str], name: str) -> str:
    """An environment by the hashes of its files, so one that moves keeps its identity."""
    if name.startswith("<"):
        return name
    parts = environment_files(environments, name)
    if ".yaml" not in parts:
        return f"<missing {name}>"
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def module_content(record: dict, module: str) -> dict:
    """What one module executes in one scenario record, in two forms.

    ``canonical`` is what the digest is computed over: per job its rule, wildcards, command and
    environments, plus the set of code files. A repository file is represented by its content hash,
    not its path, and an environment by the hashes of its environment and pin files, so moving or
    renaming a file without changing what runs keeps the digest. ``listing`` is the same with
    names, for explaining a difference. Resources, inputs and outputs are left out (they are in the
    full fingerprint); input paths a command uses appear in its command text.
    """
    jobs = module_jobs(record, module)
    code, environments = record["code"], record["environments"]
    named, files = module_code(record, module, jobs)

    def by_content(match: re.Match) -> str:
        path = match.group(1)
        return f"<FILE {code[path]}>" if path in named else match.group(0)

    canonical_jobs, listed_jobs = [], []
    for job in jobs:
        names = job.get("environments", [])
        command = job.get("command", "")
        shared = {"rule": job["rule"], "wildcards": job["wildcards"]}
        canonical_jobs.append(
            {
                **shared,
                "command": REPO_PATH.sub(by_content, command),
                "environments": sorted(environment_id(environments, name) for name in names),
            }
        )
        listed_jobs.append({**shared, "command": command, "environments": names})
    canonical_jobs.sort(key=lambda job: json.dumps(job, sort_keys=True))
    listed_jobs.sort(key=lambda job: json.dumps([job["rule"], job["wildcards"]], sort_keys=True))
    used = {name for job in jobs for name in job.get("environments", []) if not name.startswith("<")}
    return {
        "canonical": {
            "format": DIGEST_FORMAT,
            "module": module,
            "jobs": canonical_jobs,
            "code": sorted({code[path] for path in files}),
        },
        "listing": {
            "scenario": record["scenario"],
            "module": module,
            "jobs": listed_jobs,
            "code": {path: code[path] for path in sorted(files)},
            "environments": {name: environment_files(environments, name) for name in sorted(used)},
        },
    }


def environment_files(environments: dict[str, str], name: str) -> dict[str, str]:
    """Suffix (``.yaml``, ``.PLATFORM.pin.txt``, ``.post-deploy.sh``) -> hash of environment
    ``name``'s files.

    Found wherever they live, by file name.
    """
    found = {}
    for key, value in environments.items():
        base = key.rsplit("/", 1)[-1]
        if base in (f"{name}.yaml", f"{name}.post-deploy.sh") or (
            base.startswith(f"{name}.") and base.endswith(".pin.txt")
        ):
            found[base[len(name) :]] = value
    return found


def module_digest(record: dict, module: str) -> str:
    """Short digest of what ``module`` executes in the scenario ``record`` (see module_content)."""
    canonical = module_content(record, module)["canonical"]
    text = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:DIGEST_LENGTH]


def job_set_difference(old_jobs: dict[str, dict], new_jobs: dict[str, dict]) -> list[str]:
    return [
        *("job removed: " + key for key in sorted(old_jobs.keys() - new_jobs.keys())),
        *("job added: " + key for key in sorted(new_jobs.keys() - old_jobs.keys())),
    ]


def file_difference(old: dict[str, object], new: dict[str, object], label: str) -> list[str]:
    """One line per file (or environment) that only one side has, or whose content differs."""
    lines = []
    for name in sorted(set(old) | set(new)):
        if old.get(name) != new.get(name):
            state = "added" if name not in old else "removed" if name not in new else "content changed"
            lines.append(f"{label} {state}: {name}")
    return lines


def describe_content_difference(old: dict, new: dict) -> list[str]:
    """What differs between two ``listing`` forms of module_content (old -> new)."""
    old_jobs = {json.dumps([j["rule"], j["wildcards"]], sort_keys=True): j for j in old["jobs"]}
    new_jobs = {json.dumps([j["rule"], j["wildcards"]], sort_keys=True): j for j in new["jobs"]}
    lines = job_set_difference(old_jobs, new_jobs)
    for key in sorted(old_jobs.keys() & new_jobs.keys()):
        for field in ("command", "environments"):
            if old_jobs[key][field] != new_jobs[key][field]:
                lines.append(f"job {field} changed: {key}")
    lines += file_difference(old["code"], new["code"], "code file")
    return lines + file_difference(old["environments"], new["environments"], "environment")


# ---------------------------------------------------------------- baseline and comparison


def snakemake_version() -> str:
    result = subprocess.run(["snakemake", "--version"], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def baseline_version(directory: Path) -> str | None:
    meta = directory / "_meta.json"
    return json.loads(meta.read_text()).get("snakemake") if meta.is_file() else None


def file_for(name: str, directory: Path) -> Path:
    return directory / (name.replace("/", "__") + ".json")


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


def job_key(job: dict) -> str:
    return json.dumps([job["rule"], job["wildcards"], job.get("output", [])], sort_keys=True)


def describe_difference(old: dict, new: dict) -> list[str]:
    if old["status"] != new["status"]:
        return [f"status {old['status']} -> {new['status']}: {new.get('error', old.get('error', ''))}"]
    if old["status"] == "error":
        same = old["error"] == new["error"]
        return [] if same else [f"error text changed: {old['error']!r} -> {new['error']!r}"]
    old_jobs = {job_key(j): j for j in old["jobs"]}
    new_jobs = {job_key(j): j for j in new["jobs"]}
    lines = job_set_difference(old_jobs, new_jobs)
    for key in sorted(old_jobs.keys() & new_jobs.keys()):
        before, after = old_jobs[key], new_jobs[key]
        if before != after:
            changed = [f for f in sorted(set(before) | set(after)) if before.get(f) != after.get(f)]
            lines.append(f"job changed ({', '.join(changed)}): {key}")
    lines += file_difference(old["code"], new["code"], "code")
    lines += file_difference(old["environments"], new["environments"], "environment")
    old_requested = old.get("requested_environments", [])
    new_requested = new.get("requested_environments", [])
    if old_requested != new_requested:
        lines.append(f"requested environments changed: {old_requested} -> {new_requested}")
    return lines


def by_content(record: dict) -> dict:
    """The record with every repository file named by its content hash instead of its path.

    Commands and file lists name ``<FILE hash>`` for files in the record's code; code becomes the sorted
    list of hashes and environment files are keyed by file name only. Two records that differ only
    because files moved (same content, same jobs, same environments) are equal in this form.
    """
    code = record["code"]

    def sub(text: str) -> str:
        return REPO_PATH.sub(
            lambda m: f"<FILE {code[m.group(1)]}>" if m.group(1) in code else m.group(0), text
        )

    jobs = []
    for job in record["jobs"]:
        item = dict(job)
        if "command" in item:
            item["command"] = sub(item["command"])
        for field in LISTED:
            if field in item:
                item[field] = sorted(sub(value) for value in item[field])
        jobs.append(item)
    jobs.sort(key=lambda job: json.dumps(job, sort_keys=True))
    return {
        "status": record["status"],
        "job_counts": record["job_counts"],
        "jobs": jobs,
        "code": sorted(code.values()),
        "requested_environments": record.get("requested_environments", []),
        "environments": {key.rsplit("/", 1)[-1]: value for key, value in record["environments"].items()},
    }


def moved_files(old: dict, new: dict) -> list[tuple[str, str]]:
    """(old path, new path) of files that left one place and arrived, unchanged, at another."""
    moves = []
    for section in ("code", "environments"):
        arrived: dict[str, list[str]] = {}
        for path, digest in sorted(new[section].items()):
            if path not in old[section]:
                arrived.setdefault(digest, []).append(path)
        for path, digest in sorted(old[section].items()):
            if path not in new[section] and arrived.get(digest):
                moves.append((path, arrived[digest].pop(0)))
    return moves


def location_warnings(moves: list[tuple[str, str]], repo: Path = REPO) -> list[str]:
    """Moved scripts that find files relative to themselves: same content can still behave differently."""
    warnings = []
    for _, new in moves:
        path = repo / new
        if new.endswith(".py") and path.is_file() and "__file__" in path.read_text(errors="replace"):
            warnings.append(f"{new} uses __file__: check that it still finds its files from the new place")
    return warnings


def moved_only(old: dict, new: dict) -> bool:
    return old.get("status") == new.get("status") == "ok" and by_content(old) == by_content(new)


def compute(selected: dict[str, dict], workers: int) -> dict[str, dict]:
    results: dict[str, dict] = {}
    rule_environments()  # parse the rule files once, before the threads start
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fingerprint, name, modules): name for name, modules in selected.items()}
        for future in concurrent.futures.as_completed(futures):
            results[futures[future]] = future.result()
    return results


def write_baseline(results: dict[str, dict], version: str, every_scenario: list[str], complete: bool) -> None:
    """`update`: one file per scenario; the baseline's metadata only when every scenario ran."""
    BASELINES.mkdir(parents=True, exist_ok=True)
    for name, data in sorted(results.items()):
        write_json(file_for(name, BASELINES), data)
    if complete:
        meta = {
            "format": FORMAT,
            "snakemake": version,
            "platform": f"{platform.system()} {platform.machine()}",
            "scenarios": sorted(every_scenario),
        }
        write_json(BASELINES / "_meta.json", meta)
    ok = sum(1 for d in results.values() if d["status"] == "ok")
    print(
        f"wrote {len(results)} fingerprints ({ok} ok, {len(results) - ok} error) to {BASELINES.relative_to(REPO)}"
    )


def compare_scenario(name: str, new: dict) -> str:
    """Print how one scenario differs from its baseline; "identical", "moved" or "different"."""
    path = file_for(name, BASELINES)
    if not path.is_file():
        print(f"{name}: no baseline file")
        return "different"
    old = json.loads(path.read_text())
    lines = describe_difference(old, new)
    if not lines:
        return "identical"
    if moved_only(old, new):
        moves = moved_files(old, new)
        print(f"{name}: same content, files moved")
        for before, after in moves[:20]:
            print(f"   moved: {before} -> {after}")
        for warning in location_warnings(moves):
            print("   warning: " + warning)
        return "moved"
    print(f"{name}: DIFFERENT")
    for line in lines[:20]:
        print("   " + line)
    if len(lines) > 20:
        print(f"   ... {len(lines) - 20} more")
    return "different"


def check_baseline(results: dict[str, dict], version: str) -> int:
    """`check`: exit 0 when every scenario matches (moved files count as a match), 1 otherwise."""
    made_with = baseline_version(BASELINES)
    if made_with is None:
        print("no baseline; run `update` first")
        return 2
    if made_with != version:
        print(
            f"note: the baseline was made with Snakemake {made_with}, this is {version}; "
            "a difference may come from the Snakemake version rather than from the repository"
        )
    outcomes = [compare_scenario(name, results[name]) for name in sorted(results)]
    differences, moved = outcomes.count("different"), outcomes.count("moved")
    note = f"; {moved} only because files moved (run `update` to record the new paths)" if moved else ""
    print(
        f"{len(results) - differences} of {len(results)} scenarios identical to the baseline "
        f"(Snakemake {version}){note}"
    )
    return 1 if differences else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["update", "check", "list"])
    parser.add_argument("--scenario", action="append", help="limit to this scenario (repeatable)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    everything = scenarios()
    if args.command == "list":
        print("\n".join(everything))
        return 0
    unknown = set(args.scenario or []) - set(everything)
    if unknown:
        parser.error("unknown scenario: " + ", ".join(sorted(unknown)))
    selected = {k: v for k, v in everything.items() if not args.scenario or k in args.scenario}
    version = snakemake_version()
    results = compute(selected, args.workers)
    if args.command == "update":
        write_baseline(results, version, list(everything), complete=not args.scenario)
        return 0
    return check_baseline(results, version)


if __name__ == "__main__":
    raise SystemExit(main())
