"""RO-Crate of a finished run (``pipeline.py crate --run RUN``), written from the run's own records.

The crate is a directory with ``ro-crate-metadata.json`` (RO-Crate 1.1, JSON-LD) describing:

* the workflow: the frozen release the latest attempt used (``ComputationalWorkflow``, identified by its
  release id);
* the run: one ``CreateAction`` per attempt (start, end, state), with the latest one's inputs and results;
* the products: every file in ``provenance/products.json`` with its SHA-256 (referenced in place, relative
  to the run directory; nothing is copied, so the crate lives inside the run's sibling directory and
  refers back to the run);
* software: the packages recorded for every Conda environment (``SoftwareApplication``);
* databases: name, version and content identity of every database receipt (``Dataset``);
* the run identity and effective configuration (``PropertyValue`` entries).

Raw reads are named by their content identity only. A crate of the test fixture passes the required
checks of the official validator (``rocrate-validator`` 0.14.0, profiles ``ro-crate-1.1`` and
``workflow-run-crate-0.5``; CHANGELOG). No crate of a real run has been checked.
The main workflow is the frozen release's ``workflow/Snakefile``, referenced in place like the products;
when that file is not there the workflow is a contextual entity and the workflow profiles do not hold.
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

from control.config import ConfigError

# ``sha256`` is not a term of the RO-Crate 1.1 context; the Workflow Run Crate terms define it.
CONTEXT = [
    "https://w3id.org/ro/crate/1.1/context",
    {"sha256": "https://w3id.org/ro/terms/workflow-run#sha256"},
]
# A Workflow Run Crate also conforms to the Process Run Crate and Workflow RO-Crate profiles.
PROFILES = {
    "https://w3id.org/ro/wfrun/process/0.5": ("Process Run Crate", "0.5"),
    "https://w3id.org/ro/wfrun/workflow/0.5": ("Workflow Run Crate", "0.5"),
    "https://w3id.org/workflowhub/workflow-ro-crate/1.0": ("Workflow RO-Crate", "1.0"),
}
NO_LICENCE = "Not stated. The depositor names the licence of these results before publication."


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def attempts(run: Path) -> list[dict]:
    found = []
    for record_path in sorted((run / "provenance/attempts").glob("*/record.json")):
        record = read_json(record_path) or {}
        found.append({"id": record_path.parent.name, **record})
    return sorted(found, key=lambda item: item.get("started") or "")


def software_entities(identity: dict) -> list[dict]:
    entities = {}
    for environment, data in sorted((identity.get("environments") or {}).items()):
        for package in [*(data.get("conda") or []), *(data.get("python_distributions") or [])]:
            key = f"#software/{package['name']}@{package.get('version', '')}"
            entity = entities.setdefault(
                key,
                {
                    "@id": key,
                    "@type": "SoftwareApplication",
                    "name": package["name"],
                    "softwareVersion": package.get("version", ""),
                    "description": [],
                },
            )
            entity["description"].append(environment)
    for entity in entities.values():
        entity["description"] = "Conda environments: " + ", ".join(sorted(set(entity["description"])))
    return list(entities.values())


def file_entities(products: dict, to_run: Path) -> list[dict]:
    return [
        {
            "@id": str(to_run / relative),
            "@type": "File",
            "name": relative,
            "sha256": entry.get("sha256", ""),
            **({"contentSize": entry["size"]} if "size" in entry else {}),
        }
        for relative, entry in sorted(products.items())
    ]


def database_entities(identity: dict) -> list[dict]:
    return [
        {
            "@id": f"#database/{name}",
            "@type": "Dataset",
            "name": name,
            "version": entry.get("version", ""),
            "identifier": entry.get("content_identity", ""),
        }
        for name, entry in sorted((identity.get("databases") or {}).items())
    ]


def input_entities(identity: dict) -> list[dict]:
    return [
        {"@id": f"#input/{content}", "@type": "File", "name": "input content", "identifier": content}
        for content in identity.get("input_contents") or []
    ]


def workflow_entity(release: Path, crate_dir: Path) -> dict:
    """The frozen release's Snakefile, referenced in place when it is still there."""
    snakefile = release / "workflow/Snakefile"
    in_place = snakefile.is_file()
    return {
        "@id": os.path.relpath(snakefile, crate_dir) if in_place else f"#workflow/{release.name}",
        "@type": [*(["File"] if in_place else []), "SoftwareSourceCode", "ComputationalWorkflow"],
        "name": "ViroStack frozen release",
        "identifier": release.name,
        "version": release.name,
        "programmingLanguage": {"@id": "#snakemake"},
    }


def attempt_actions(history: list[dict], workflow: dict) -> list[dict]:
    return [
        {
            "@id": f"#attempt/{item['id']}",
            "@type": "CreateAction",
            "name": f"attempt {item['id'][:12]}",
            "startTime": item.get("started", ""),
            **({"endTime": item["ended"]} if item.get("ended") else {}),
            "actionStatus": {
                "@id": "http://schema.org/"
                + ("CompletedActionStatus" if item.get("state") == "succeeded" else "FailedActionStatus")
            },
            "instrument": {"@id": workflow["@id"]},
        }
        for item in history
    ]


def references(entities: list[dict]) -> list[dict]:
    return [{"@id": item["@id"]} for item in entities]


def descriptor_entity() -> dict:
    return {
        "@id": "ro-crate-metadata.json",
        "@type": "CreativeWork",
        "conformsTo": [
            {"@id": "https://w3id.org/ro/crate/1.1"},
            {"@id": "https://w3id.org/workflowhub/workflow-ro-crate/1.0"},
        ],
        "about": {"@id": "./"},
    }


def standard_entities() -> list[dict]:
    """Snakemake and the profiles this crate conforms to."""
    snakemake = {
        "@id": "#snakemake",
        "@type": "ComputerLanguage",
        "name": "Snakemake",
        "url": {"@id": "https://snakemake.github.io/"},
    }
    return [snakemake] + [
        {"@id": profile, "@type": "CreativeWork", "name": name, "version": version}
        for profile, (name, version) in PROFILES.items()
    ]


def build_crate(run: Path, crate_dir: Path, licence: str | None = None) -> dict:
    run = Path(run).resolve()
    record = read_json(run / "provenance/run.json")
    if record is None:
        raise ConfigError(f"{run} has no recorded run identity", code="RUN003")
    identity = record.get("scientific_identity", {})
    history = attempts(run)
    latest = history[-1] if history else {}
    release = Path(latest.get("release") or "unknown-release")
    products = (read_json(run / "provenance/products.json") or {}).get("files", {})
    files = file_entities(products, Path(os.path.relpath(run, crate_dir)))
    software = software_entities(identity)
    databases = database_entities(identity)
    inputs = input_entities(identity)
    workflow = workflow_entity(release, crate_dir)
    actions = attempt_actions(history, workflow)
    if actions:
        actions[-1]["object"] = references(inputs + databases)
        actions[-1]["result"] = references(files)
    root = {
        "@id": "./",
        "@type": "Dataset",
        "name": f"ViroStack run {run.name}",
        "description": (
            f"Records of ViroStack run {run.name} (release {release.name}): {len(history)} attempt(s), "
            f"{len(files)} product file(s), {len(databases)} database(s), {len(software)} software package(s)."
        ),
        "license": licence or NO_LICENCE,
        "datePublished": str(latest.get("ended") or latest.get("started") or date.today().isoformat()),
        "conformsTo": [{"@id": profile} for profile in PROFILES],
        "mainEntity": {"@id": workflow["@id"]},
        "mentions": references(actions),
        "hasPart": references(([workflow] if "File" in workflow["@type"] else []) + files),
        "identifier": record.get("identity", ""),
    }
    graph = [descriptor_entity(), root, workflow, *standard_entities()]
    graph += [*actions, *files, *software, *databases, *inputs]
    return {"@context": CONTEXT, "@graph": graph}


def write_crate(run: Path, out: Path, repo: Path, licence: str | None = None) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    crate = build_crate(run, out.resolve(), licence)
    path = out / "ro-crate-metadata.json"
    path.write_text(json.dumps(crate, indent=2) + "\n")
    return [path]
