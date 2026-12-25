"""Continue an unfinished run with newer code (``pipeline.py resume --adopt-release``).

A run's identity binds the code it started with, so ``resume`` from a changed checkout is refused
(``IDN002``). Adoption is the narrow exception: the run continues under the code ``resume`` would use now
when every changed release file belongs to modules that have produced nothing yet in this run, no
environment or pin file changed, and nothing but the code part of the identity differs. Changes to shared
code (the Snakefile, control code, files no module owns) are refused; so is any change touching a module
with products. Everything else goes to ``extend --from-run`` (a new run that reuses what still applies).

``request_adoption`` writes ``provenance/adopt-request.json``; Snakemake's ``onstart`` then accepts the new
identity through ``accept_change`` (``accept_any``), which records the adoption in ``run.json`` and in the
attempt, and protects recorded products like an append does.
"""

from __future__ import annotations

from pathlib import Path

from control.identity import ADOPT_RECORD, ADOPT_REQUEST, IdentityError, atomic_json, now
from control.modules import is_environment_file, module_template
from control.release import EXECUTION_ROOTS, moved_files
from control.run_records import read_json

EXTEND = "python scripts/pipeline.py extend --from-run RUN --config CONFIG --output NEW.yaml --run NEW_RUN"


def release_files(release: Path) -> dict[str, str]:
    record = read_json(Path(release) / "release.json")
    if not record or not isinstance(record.get("files"), dict):
        raise IdentityError(f"No readable release manifest in {release}", code="ADP001")
    return record["files"]


def produced_modules(run: Path) -> set[str]:
    """Modules with any recorded product (provenance/products.json) or any result directory."""
    produced = set()
    products = (read_json(Path(run) / "provenance/products.json") or {}).get("files", {})
    for relative in products:
        parts = Path(relative).parts
        if len(parts) > 1 and parts[0] == "results":
            produced.add(parts[1])
    results = Path(run) / "results"
    if results.is_dir():
        produced |= {path.name for path in results.iterdir() if path.is_dir() and any(path.iterdir())}
    return produced


def file_owners(repo: Path, modules: list[str]) -> dict[str, set[str]]:
    from control.reuse_equiv import code_files

    owners: dict[str, set[str]] = {}
    for name in modules:
        # Imported helpers stay unowned: a change to one refuses adoption (ADP003), as before.
        template = module_template(repo, name).relative_to(repo).as_posix()
        for item in code_files(repo, [name], helpers_too=False)[0] | {template}:
            owners.setdefault(item, set()).add(name)
    return owners


def latest_release(run: Path) -> Path:
    latest = read_json(Path(run) / "provenance/latest-attempt.json")
    record = (
        read_json(Path(run) / "provenance/attempts" / latest["attempt"] / "record.json") if latest else None
    )
    if not record or not record.get("release"):
        raise IdentityError(f"{run} records no release for its latest attempt", code="ADP001")
    return Path(record["release"])


def adoption_plan(run: Path, new_release: Path, modules: list[str], repo: Path) -> dict:
    """What adopting ``new_release`` changes; raises with the reason when it is not allowed."""
    run = Path(run)
    latest = read_json(run / "provenance/latest-attempt.json") or {}
    if latest.get("state") == "succeeded":
        raise IdentityError(
            "The run is finished; adoption only continues an unfinished run",
            code="ADP001",
            next_step=f"Start a new run that reuses this one: `{EXTEND}`.",
        )
    old_release = latest_release(run)
    old, new = release_files(old_release), release_files(new_release)
    roots = tuple(f"{root}/" for root in EXECUTION_ROOTS)
    # A file that only moved (same content, old path gone) is unchanged code.
    moves = {path: before for path, before in moved_files(old, new).items() if path.startswith(roots)}
    same = set(moves) | set(moves.values())
    changed = sorted(
        path
        for path in set(old) | set(new)
        if old.get(path) != new.get(path) and path.startswith(roots) and path not in same
    )
    if not changed and not moves:
        raise IdentityError("The release has the same execution code; resume normally", code="ADP001")
    environment = [path for path in changed if is_environment_file(path)]
    if environment:
        raise IdentityError(
            "Environment files changed: " + ", ".join(environment[:5]),
            code="ADP002",
            next_step=f"Environments are part of what a product means; use a new run: `{EXTEND}`.",
        )
    owners = file_owners(Path(repo), modules)
    shared = [path for path in changed if path not in owners]
    if shared:
        raise IdentityError(
            "Changed files belong to no single module (shared code): " + ", ".join(shared[:5]),
            code="ADP003",
            next_step=f"Shared code can change any product; use a new run: `{EXTEND}`.",
        )
    affected = sorted({name for path in changed for name in owners[path]})
    touched = sorted(set(affected) & produced_modules(run))
    if touched:
        raise IdentityError(
            "Changed code belongs to modules that already have products in this run: " + ", ".join(touched),
            code="ADP004",
            next_step=f"Their products would mix two code versions; use a new run: `{EXTEND}`.",
        )
    return {
        "from_release": str(old_release),
        "to_release": str(new_release),
        "changed_files": changed,
        "moved_files": [{"from": before, "to": path} for path, before in sorted(moves.items())],
        "affected_modules": affected,
    }


def request_adoption(run: Path, new_release: Path, modules: list[str], repo: Path) -> dict:
    record = read_json(Path(run) / "provenance/run.json")
    if record is None:
        raise IdentityError(f"No owned run to adopt a release into: {run}", code="ADP001")
    plan = adoption_plan(run, new_release, modules, repo)
    request = {"schema_version": 1, "base_identity": record["identity"], "created": now(), **plan}
    atomic_json(Path(run) / ADOPT_REQUEST, request)
    return request


def accept_adoption(run: Path, record: dict, identity: dict) -> dict | None:
    """The adoption this changed identity is authorised as, or None when no request exists."""
    request = read_json(Path(run) / ADOPT_REQUEST)
    if request is None:
        return None
    if request.get("base_identity") != record.get("identity"):
        raise IdentityError(
            "The adoption request is stale: the run changed since it was written", code="ADP005"
        )
    old = dict(record.get("scientific_identity") or {})
    new = dict(identity)
    differing = sorted(key for key in set(old) | set(new) if key != "code" and old.get(key) != new.get(key))
    if differing:
        raise IdentityError(
            "Adoption may change only the code; the identity also differs in: " + ", ".join(differing),
            code="ADP005",
        )
    return {"kind": "adoption", **request, "previous_identity": record["identity"]}


def accept_any(run: Path, record: dict, identity: dict) -> dict | None:
    """``begin_attempt``'s ``accept_change``: an authorised append, else an authorised adoption."""
    from control.append import accept_append

    return accept_append(run, record, identity) or accept_adoption(run, record, identity)


def is_adoption(run: Path, attempt: str) -> bool:
    return (Path(run) / "provenance/attempts" / attempt / ADOPT_RECORD).is_file()


# Snakemake's rerun triggers for a run that adopted a release. The adopted release lives at another path,
# so every rule whose params or inputs name a release file (scripts, tables) shows changed params and a
# changed input set, and Snakemake would rerun every finished product. Adoption already proved that only
# modules without products changed and that configuration, inputs, databases and environments did not
# (identity checks refuse the rest), so those two triggers add nothing; modification times,
# environments and rule code still count.
ADOPTED_RERUN_TRIGGERS = ("mtime", "software-env", "code")


def adopted(run: Path) -> bool:
    """Whether the run adopted a release, or this resume is about to."""
    record = read_json(Path(run) / "provenance/run.json") or {}
    history = record.get("identity_history") or []
    return (Path(run) / ADOPT_REQUEST).is_file() or any(item.get("adopted_release") for item in history)


def adopted_rerun_arguments(run: Path, native: list[str]) -> list[str]:
    """--rerun-triggers for an adopted run, unless the user passed their own after --."""
    if not adopted(run) or any(word.split("=")[0] == "--rerun-triggers" for word in native):
        return []
    return ["--rerun-triggers", *ADOPTED_RERUN_TRIGGERS]
