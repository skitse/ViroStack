"""Project lock: pin a project to one frozen release (``PROJECT/virostack.lock``).

``scripts/pipeline.py`` calls :func:`dispatch` before it imports any other control module, so a
locked project's commands run the release named in the lock, not the code pulled last. This
module therefore imports only the standard library and ``control.identity`` (itself standard
library only) at module level; everything else is imported inside the functions that need it.

The lock names a release id (a content digest), the git commit it was frozen from (so another
machine can rebuild it with ``git archive``), the Snakemake version, when it was written and the
upgrades the user accepted. It holds no configuration: every attempt records its own
``effective-config.json``, and running the locked release reproduces its defaults.
"""

from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from control.identity import IdentityError, atomic_json, digest, now
from control.modules import is_environment_file

LOCK_NAME = "virostack.lock"
SCHEMA_VERSION = 1
FIELDS = ("schema_version", "release_id", "git_commit", "snakemake_version", "created", "upgrades")
# Set in the environment of the release a checkout hands over to; a second hand-over is a loop.
GUARD = "VIROSTACK_DISPATCHED"
# Commands that run or plan the workflow. status, methods and diagnose read a run's own records.
DISPATCHED = ("check", "plan", "snapshot", "prepare", "run", "resume", "add", "extend")
# argparse accepts unambiguous prefixes; "--con" is ambiguous with --conda-prefix.
CONFIG_FLAGS = ("--conf", "--confi", "--config")
PIPELINE = "python scripts/pipeline.py"


def releases_of(project: Path) -> Path:
    return Path(project) / ".workflow/releases"


def config_argument(argv: list[str]) -> str | None:
    """The --config value of a command line, or None; flags after ``--`` belong to Snakemake."""
    for index, word in enumerate(argv):
        if word == "--":
            break
        name, equals, value = word.partition("=")
        if name in CONFIG_FLAGS:
            if equals:
                return value
            return argv[index + 1] if index + 1 < len(argv) else None
    return None


def find_lock(config: Path | str) -> Path | None:
    """The nearest virostack.lock in the configuration's directory or one of its parents."""
    start = Path(config).expanduser().resolve()
    directory = start if start.is_dir() else start.parent
    for candidate in (directory, *directory.parents):
        path = candidate / LOCK_NAME
        if path.is_file():
            return path
    return None


def valid_release_id(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def read_lock(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise IdentityError(f"Project lock is unreadable: {path} ({exc})", code="LCK001") from exc
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != SCHEMA_VERSION
        or set(FIELDS) - set(data)
        or not valid_release_id(data.get("release_id"))
        or not isinstance(data.get("upgrades"), list)
    ):
        raise IdentityError(
            f"Project lock is malformed: {path}; it needs schema_version 1 and the fields "
            + ", ".join(FIELDS),
            code="LCK001",
        )
    return data


def snakemake_version() -> str | None:
    from importlib import metadata

    try:
        return metadata.version("snakemake")
    except metadata.PackageNotFoundError:
        return None


def new_lock(release_id: str, commit: str | None) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "release_id": release_id,
        "git_commit": commit,
        "snakemake_version": snakemake_version(),
        "created": now(),
        "upgrades": [],
    }


def running_release(repo: Path) -> str | None:
    """The release id of a frozen release directory; None for a checkout."""
    try:
        return json.loads((Path(repo) / "release.json").read_text()).get("release_id")
    except (OSError, ValueError, AttributeError):
        return None


def git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def git_problem(repo: Path) -> str | None:
    """Why ``repo`` is not the top of a git checkout, or None."""
    repo = Path(repo).resolve()
    if (repo / "release.json").is_file():
        return f"{repo} is a frozen release, not a git checkout, so its commit is unknown"
    # A directory without its own .git would otherwise resolve to a parent repository.
    if not (repo / ".git").exists():
        return f"{repo} is not a git checkout"
    top = git(repo, "rev-parse", "--show-toplevel")
    if top.returncode or Path(top.stdout.strip()).resolve() != repo:
        return f"{repo} is not the top of a git checkout"
    return None


def checkout_problem(repo: Path) -> str | None:
    """Why a lock cannot be written from ``repo``, or None for a clean git checkout."""
    problem = git_problem(repo)
    if problem:
        return problem
    from control.release import PUBLIC_FILES, PUBLIC_ROOTS

    status = git(repo, "status", "--porcelain", "--untracked-files=all", "--", *PUBLIC_ROOTS, *PUBLIC_FILES)
    if status.returncode:
        return f"git status failed in {repo}: {status.stderr.strip()}"
    changed = status.stdout.splitlines()
    if changed:
        shown = ", ".join(line[3:] for line in changed[:5]) + (" ..." if len(changed) > 5 else "")
        return f"{repo} has uncommitted changes under the release roots ({len(changed)}: {shown})"
    return None


def head_commit(repo: Path) -> str:
    return git(repo, "rev-parse", "HEAD").stdout.strip()


def checkout_files(repo: Path) -> dict[str, str]:
    """The release manifest a frozen copy of ``repo`` would have (relative path -> sha256)."""
    repo = Path(repo).resolve()
    recorded = repo / "release.json"
    if recorded.is_file():
        return json.loads(recorded.read_text())["files"]
    from control.release import release_inventory

    return release_inventory(repo)[0]


def release_id_of(repo: Path) -> str:
    """The id ``create_release`` gives a copy of ``repo``, without copying it."""
    return digest(checkout_files(repo))


def build_from_commit(repo: Path, commit: str, destination: Path, executable: str = sys.executable) -> Path:
    """Freeze ``commit`` of the checkout ``repo`` into ``destination`` with that commit's own code."""
    archive = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", commit], capture_output=True)
    if archive.returncode:
        raise IdentityError(
            f"git archive {commit} failed in {repo}: {archive.stderr.decode(errors='replace').strip()}",
            code="LCK003",
        )
    with tempfile.TemporaryDirectory(prefix="virostack-rebuild-") as tmp:
        source = Path(tmp) / "source"
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as bundle:
            if hasattr(tarfile, "data_filter"):
                bundle.extractall(source, filter="data")
            else:  # Python without extraction filters; the archive is our own commit
                bundle.extractall(source)  # noqa: S202
        built = subprocess.run(
            [executable, str(source / "scripts/pipeline.py"), "release", "--output", str(destination)],
            capture_output=True,
            text=True,
        )
        if built.returncode or not built.stdout.strip():
            raise IdentityError(
                f"Freezing commit {commit} failed: {(built.stderr or built.stdout).strip()[-2000:]}",
                code="LCK003",
            )
        return Path(built.stdout.strip().splitlines()[-1])


def ensure_release(project: Path, lock: dict, repo: Path, executable: str = sys.executable) -> Path:
    """The locked release directory; rebuilt from the lock's commit when it is missing."""
    expected = lock["release_id"]
    target = releases_of(project) / expected
    if (target / "release.json").is_file():
        found = running_release(target)
        if found != expected:
            raise IdentityError(
                f"{target} holds release {found}, not the locked release {expected}", code="LCK004"
            )
        return target
    commit = lock.get("git_commit")
    if not commit:
        raise IdentityError(
            f"The locked release {expected} is missing from {releases_of(project)} and the lock records "
            "no git commit to rebuild it from",
            code="LCK003",
        )
    problem = git_problem(repo)
    if problem:
        raise IdentityError(
            f"The locked release {expected} is missing and cannot be rebuilt here: {problem}", code="LCK003"
        )
    if git(repo, "cat-file", "-e", f"{commit}^{{commit}}").returncode:
        raise IdentityError(
            f"The locked release {expected} is missing, and its commit {commit} is not in the checkout "
            f"at {repo}",
            code="LCK003",
        )
    built = build_from_commit(repo, commit, releases_of(project), executable)
    if built.name != expected:
        raise IdentityError(
            f"Commit {commit} froze to release {built.name}, but the lock names {expected}; the rebuilt "
            f"release is left at {built}",
            code="LCK004",
        )
    print(f"Rebuilt the locked release {expected[:12]} from commit {commit[:12]}: {built}", file=sys.stderr)
    return built


def warn_snakemake(lock: dict, path: Path) -> None:
    locked, running = lock.get("snakemake_version"), snakemake_version()
    if locked and running and locked != running:
        print(
            f"WARNING: Snakemake {running} is running, but the project lock {path} was written with "
            f"Snakemake {locked}. Scheduling and rule behaviour can differ between versions; use the "
            "locked version for results you will compare or publish.",
            file=sys.stderr,
        )


def dispatch(
    repo: Path,
    argv: list[str],
    executable: str = sys.executable,
    execv: Callable[[str, list[str]], Any] = os.execv,
) -> Path | None:
    """Hand a locked project's command to its locked release; return when this process goes on.

    Returns the lock file in force (None without one). A checkout is replaced by the locked
    release with ``execv``. A frozen release that is not the locked one was chosen explicitly
    (for example to resume a run with the release it started with), so it runs with a notice.
    """
    if not argv or argv[0] not in DISPATCHED:
        return None
    config = config_argument(argv)
    if not config:
        return None
    path = find_lock(config)
    if path is None:
        return None
    lock = read_lock(path)
    repo = Path(repo).resolve()
    current = running_release(repo)
    if current == lock["release_id"]:
        warn_snakemake(lock, path)
        return path
    if current is not None:
        print(
            f"NOTICE: running the frozen release {current[:12]} as asked; the project lock {path} names "
            f"release {lock['release_id'][:12]}.",
            file=sys.stderr,
        )
        return path
    if os.environ.get(GUARD):
        raise IdentityError(
            f"The locked release {os.environ[GUARD][:12]} handed this command back to the checkout {repo}",
            code="LCK005",
        )
    release = ensure_release(path.parent, lock, repo, executable)
    print(f"Project lock {path}: running release {lock['release_id'][:12]} ({release})", file=sys.stderr)
    os.environ[GUARD] = lock["release_id"]
    sys.stdout.flush()
    sys.stderr.flush()
    execv(executable, [executable, str(release / "scripts/pipeline.py"), *argv])
    return path  # reached only when execv is replaced in tests


def write_lock(project: Path, data: dict, replace: bool = False) -> Path:
    path = Path(project) / LOCK_NAME
    if path.exists() and not replace:
        raise IdentityError(f"The project already has a lock: {path}", code="LCK006")
    atomic_json(path, data)
    return path


def describe(path: Path, data: dict) -> str:
    commit = (data.get("git_commit") or "no commit")[:12]
    return f"Project lock {path}: release {data['release_id'][:12]} (commit {commit})"


def lock_checkout(repo: Path, project: Path) -> tuple[Path, dict]:
    """Freeze a clean checkout into the project and write a new lock naming it."""
    problem = checkout_problem(repo)
    if problem:
        raise IdentityError(f"Cannot write a project lock: {problem}", code="LCK002")
    if (Path(project) / LOCK_NAME).exists():
        raise IdentityError(f"The project already has a lock: {Path(project) / LOCK_NAME}", code="LCK006")
    from control.release import create_release

    release = create_release(repo, releases_of(project))
    data = new_lock(release.name, head_commit(repo))
    return write_lock(project, data), data


def lock_line_for_new_project(repo: Path, project: Path, config: Path) -> str:
    """The one line ``init`` prints: the lock it wrote, or why it wrote none."""
    problem = checkout_problem(repo)
    if problem is None:
        try:
            path, data = lock_checkout(repo, project)
        except IdentityError as exc:  # the project files are written; say why there is no lock
            problem = f"[{exc.code}] {exc}"
        else:
            return describe(path, data) + "; new runs use this release until `upgrade --accept`."
    return (
        f"No project lock written ({problem}); after committing, pin the project with "
        f"`{PIPELINE} lock --config {config}`."
    )


def has_history(project: Path, run: Path | None = None) -> bool:
    """Whether the project was run or prepared before (a frozen release or a run record exists)."""
    releases = releases_of(project)
    if releases.is_dir() and any(not item.name.startswith(".") for item in releases.iterdir()):
        return True
    records = [Path(run) / "provenance/run.json"] if run else []
    records += list((Path(project) / "runs").glob("*/provenance/run.json"))
    return any(record.is_file() for record in records)


def unlocked_notice(project: Path, config: Path, reason: str | None = None) -> str:
    why = f" Not written now: {reason}." if reason else ""
    return (
        f"NOTICE: no project lock ({Path(project) / LOCK_NAME}); this command uses the code in this "
        f"checkout, which changes when it is updated. Pin it with `{PIPELINE} lock --config {config}`, "
        f"or with `{PIPELINE} lock --from-run RUN` to keep the release an earlier run used.{why}"
    )


def project_of_config(config: Path) -> Path:
    """The project root a configuration names; the configuration must lie inside it."""
    from control.config import read_yaml, resolve

    config = Path(config).resolve()
    raw = read_yaml(config)
    root = raw.get("project", {}).get("root") if isinstance(raw, dict) else None
    project = resolve(root, config.parent) if isinstance(root, str) else None
    if project is None or project not in config.parents:
        raise IdentityError(
            f"The configuration {config} is not inside its project root ({project}); the lock is found "
            "by walking up from the configuration",
            code="LCK009",
        )
    return project


def run_release(run: Path) -> Path:
    """The frozen release of a run's most recent attempt, verified."""
    from control.release import verify_release

    attempts = []
    for record in (Path(run) / "provenance/attempts").glob("*/record.json"):
        try:
            data = json.loads(record.read_text())
        except (OSError, ValueError):
            continue
        if data.get("release"):
            attempts.append((data.get("started") or "", data["release"]))
    if not attempts:
        raise IdentityError(f"No attempt of {run} records the release it used", code="LCK008")
    release = Path(max(attempts)[1])
    if not (release / "release.json").is_file():
        raise IdentityError(f"The release {run} used is no longer at {release}", code="LCK008")
    verify_release(release)
    return release


def lock_from_run(repo: Path, run: Path, project: Path | None, commit: str | None) -> tuple[Path, dict, str]:
    """Pin the project to the release a run used; returns the lock, its data and a note."""
    run = Path(run).resolve()
    release = run_release(run)
    release_id = release.name if valid_release_id(release.name) else running_release(release)
    if project is None:
        if release.parent.name != "releases" or release.parent.parent.name != ".workflow":
            raise IdentityError(
                f"The run's release {release} is not under PROJECT/.workflow/releases; pass --project",
                code="LCK008",
            )
        project = release.parents[2]
    project = Path(project).resolve()
    if not (releases_of(project) / release_id / "release.json").is_file():
        raise IdentityError(
            f"The run's release {release} is not in {releases_of(project)}; a lock can only name a "
            "release kept in its own project",
            code="LCK008",
        )
    existing = project / LOCK_NAME
    previous = read_lock(existing) if existing.exists() else None
    if previous and not (previous["release_id"] == release_id and not previous["git_commit"] and commit):
        raise IdentityError(f"The project already has a lock: {existing}", code="LCK006")
    note = ""
    if commit:
        problem = git_problem(repo)
        resolved = git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}")
        if problem or resolved.returncode:
            raise IdentityError(
                f"Commit {commit} cannot be checked here: {problem or resolved.stderr.strip()}", code="LCK003"
            )
        commit = resolved.stdout.strip()
        with tempfile.TemporaryDirectory(prefix="virostack-check-") as tmp:
            built = build_from_commit(repo, commit, Path(tmp))
        if built.name != release_id:
            raise IdentityError(
                f"Commit {commit} freezes to release {built.name}, not the run's release {release_id}",
                code="LCK004",
            )
    elif checkout_problem(repo) is None and release_id_of(repo) == release_id:
        commit = head_commit(repo)
    else:
        note = (
            "The lock records no git commit, so the release cannot be rebuilt on another machine or "
            f"after .workflow/ is cleaned; add it with `{PIPELINE} lock --from-run {run} --commit SHA`."
        )
    data = dict(previous, git_commit=commit) if previous else new_lock(release_id, commit)
    return write_lock(project, data, replace=previous is not None), data, note


EFFECTIVE_CONFIG = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "sys.path.insert(0, str(Path(sys.argv[1]) / 'workflow/scripts'))\n"
    "from control.config import load_context\n"
    "ctx = load_context(Path(sys.argv[2]), Path(sys.argv[1]))\n"
    "print(json.dumps(ctx.config, sort_keys=True, default=str))\n"
)


def effective_config(repo: Path, config: Path, executable: str = sys.executable) -> dict | str:
    """The configuration as ``repo``'s own code expands it, or the error it raised."""
    result = subprocess.run(
        [executable, "-c", EFFECTIVE_CONFIG, str(repo), str(config)], capture_output=True, text=True
    )
    if result.returncode:
        lines = (result.stderr or result.stdout).strip().splitlines()
        return lines[-1] if lines else f"exit {result.returncode}"
    return json.loads(result.stdout)


def flatten(value: object, prefix: str = "") -> dict[str, object]:
    if isinstance(value, dict) and value:
        items: dict[str, object] = {}
        for key, item in value.items():
            items.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return items
    return {prefix: value}


def operational_parameters(repo: Path | None) -> set[str]:
    """``module.key`` parameters declared not to change results (config/operational_parameters.yaml)."""
    path = Path(repo) / "config/operational_parameters.yaml" if repo else None
    if path is None or not path.is_file():
        return set()
    import yaml  # not at module level: this module is imported before dispatch

    return set(yaml.safe_load(path.read_text()) or {})


def classify(key: str, operational: set[str]) -> str:
    """``[method]`` or ``[operational]`` for a module parameter, ``[setting]`` for anything else."""
    parts = key.split(".")
    if len(parts) > 3 and parts[0] == "modules" and parts[2] == "parameters":
        # Chunk counts split work without changing results (a module proves it before it may chunk).
        if parts[3] == "chunks":
            return "[operational]"
        return "[operational]" if ".".join([parts[1], *parts[3:]]) in operational else "[method]"
    return "[setting]"


def config_difference(old: dict, new: dict, repo: Path | None = None) -> list[str]:
    before, after = flatten(old), flatten(new)
    operational = operational_parameters(repo)
    lines = []
    for key in sorted(set(before) | set(after)):
        tag = classify(key, operational)
        if key not in after:
            lines.append(f"  - {key}: {json.dumps(before[key])} (removed) {tag}")
        elif key not in before:
            lines.append(f"  + {key}: {json.dumps(after[key])} (new) {tag}")
        elif before[key] != after[key]:
            lines.append(f"  ~ {key}: {json.dumps(before[key])} -> {json.dumps(after[key])} {tag}")
    return lines


def file_owners(repo: Path) -> dict[str, set[str]]:
    """Repository-relative file -> modules that use it (module map), empty when it cannot be read."""
    from control.modules import builtin_names, discover, module_template
    from control.reuse_equiv import code_files

    owners: dict[str, set[str]] = {}
    try:
        builtin = builtin_names(repo)
    except ValueError:
        return owners
    try:
        added = discover(repo, builtin)
    except ValueError:
        added = []
    modules = builtin + tuple(module["name"] for module in added)
    for name in modules:
        try:
            files = code_files(repo, [name])[0]
        except Exception:  # an older release's module map may not load with this code
            files = set()
        template = module_template(repo, name).relative_to(repo).as_posix()
        for item in files | {template}:
            owners.setdefault(item, set()).add(name)
    for module in added:
        for path in module["dir"].rglob("*"):
            if path.is_file():
                owners.setdefault(str(path.relative_to(repo)), set()).add(module["name"])
    return owners


def changed_files(old: dict[str, str], new: dict[str, str], owners: dict[str, set[str]]) -> list[str]:
    """Changed files grouped by owning module: ``+`` added, ``-`` removed, ``~`` changed, ``=`` moved
    with the same content (``old -> new``, listed once under the new path's owners)."""
    from control.release import moved_files

    moves = moved_files(old, new)
    moved_away = set(moves.values())
    groups: dict[str, list[str]] = {}
    for relative in sorted(set(old) | set(new)):
        if old.get(relative) == new.get(relative) or relative in moved_away:
            continue
        if relative in moves:
            for group in sorted(owners.get(relative) or {"(not owned by one module)"}):
                groups.setdefault(group, []).append(
                    f"    = {moves[relative]} -> {relative} (moved, same content)"
                )
            continue
        mark = "+" if relative not in old else "-" if relative not in new else "~"
        if is_environment_file(relative):
            mark += " [environment: method]"
        for group in sorted(owners.get(relative) or {"(not owned by one module)"}):
            groups.setdefault(group, []).append(f"    {mark} {relative}")
    lines = []
    for group in sorted(groups, key=lambda name: (name.startswith("("), name)):
        lines += [f"  {group}:", *groups[group]]
    return lines


def upgrade_report(
    repo: Path, config: Path, lock_path: Path, lock: dict, locked: Path, *, require_compatible: bool = False
) -> list[str]:
    """What changes for new runs when the project moves from its locked release to ``repo``."""
    repo, config = Path(repo).resolve(), Path(config).resolve()
    current = checkout_files(repo)
    current_id = digest(current)
    packaged = (repo / "release.json").is_file()
    target = "selected release package" if packaged else "this checkout"
    description = (
        f"The selected package ({repo}) is frozen as release {current_id[:12]}."
        if packaged
        else f"This checkout ({repo}) would freeze to release {current_id[:12]}."
    )
    if current_id == lock["release_id"]:
        return [f"{describe(lock_path, lock)} already selects {target}; nothing to upgrade."]
    old_files = json.loads((locked / "release.json").read_text())["files"]
    lines = [
        f"{describe(lock_path, lock)}",
        description,
        "",
        f"Effective configuration of {config} (locked -> {target}):",
    ]
    old_config, new_config = effective_config(locked, config), effective_config(repo, config)
    if require_compatible and isinstance(new_config, str):
        raise IdentityError(f"The selected package cannot load {config}: {new_config}", code="CFG006")
    if isinstance(old_config, str) or isinstance(new_config, str):
        for label, value in (("locked release", old_config), (target, new_config)):
            if isinstance(value, str):
                lines.append(f"  the {label} cannot load the configuration: {value}")
    else:
        lines += config_difference(old_config, new_config, repo) or ["  no difference"]
        lines.append(
            "  [method] changes results (report it as a method change); [operational] is declared not to "
            "(config/operational_parameters.yaml); [setting] is project-level."
        )
    owners = file_owners(locked)
    for item, names in file_owners(repo).items():
        owners.setdefault(item, set()).update(names)
    lines += ["", "Changed release files, grouped by module (+ new, - removed, ~ changed, = moved):"]
    lines += changed_files(old_files, current, owners) or ["  none"]
    command = f"{PIPELINE} upgrade --config {shlex.quote(str(config))}"
    if packaged:
        command += f" --module-release {shlex.quote(str(repo))}"
    lines += [
        "",
        "Code changes are fixes or method changes; CHANGELOG.md says which. Accepting moves new runs (and "
        f"resumes started from a checkout) to {target}; an unfinished run can then continue "
        "with `resume --adopt-release` when only modules without products changed. Accept with "
        f"`{command} --accept`.",
    ]
    return lines


def accept_upgrade(
    repo: Path, lock_path: Path, lock: dict, *, package_id: str | None = None
) -> tuple[Path, dict]:
    """Pin a clean checkout or the exact verified package selected for an upgrade."""
    if package_id is None:
        problem = checkout_problem(repo)
        if problem:
            raise IdentityError(f"Cannot accept the upgrade: {problem}", code="LCK002")
    from control.release import create_release

    project = lock_path.parent
    release = create_release(repo, releases_of(project))
    if package_id is not None and release.name != package_id:
        raise IdentityError(f"Selected package changed while copying: expected {package_id}", code="REL004")
    if read_lock(lock_path) != lock:
        raise IdentityError(
            f"The project lock {lock_path} changed during the upgrade; preview again", code="LCK006"
        )
    commit = head_commit(repo) if package_id is None else None
    entry = {
        "accepted": now(),
        "from_release": lock["release_id"],
        "from_commit": lock["git_commit"],
        "to_release": release.name,
        "to_commit": commit,
    }
    data = dict(
        lock,
        release_id=release.name,
        git_commit=commit,
        snakemake_version=snakemake_version(),
        upgrades=[*lock["upgrades"], entry],
    )
    return write_lock(project, data, replace=True), data
