"""Decide which modules can run on what was found, run them, and remember what need not run again.

Nothing here names a module. A folder in ``modules/`` says in its module.yaml which inputs it reads; an input
is matched by name. Five settings are filled in from the groups table when a module declares them:
``group``, ``block``, ``variables`` (numeric soil properties), ``latitude`` and ``longitude``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import yaml

import check as checker

from .intake import CONFIG, RESULTS, ROLE_NAMES, Intake, prepare, some, write

ROOT = Path(__file__).resolve().parents[1]
ROLE_SETTINGS = ("group", "block", "variables", "latitude", "longitude")
STATE = "state.json"


@dataclass
class Task:
    name: str
    folder: Path
    spec: dict = field(default_factory=dict)
    blocked: str = ""  # why it cannot run, for the user; empty when it can
    skipped: bool = False
    inputs: dict[str, str] = field(default_factory=dict)  # input name: role in the intake
    settings: dict = field(default_factory=dict)

    @property
    def title(self) -> str:
        return (self.spec.get("title") or {}).get("zh") or self.name


def load_modules(modules: Path) -> list[Task]:
    tasks = []
    for folder in sorted(p for p in modules.iterdir() if p.is_dir() and (p / "module.yaml").is_file()):
        task = Task(folder.name, folder)
        try:
            spec = yaml.safe_load((folder / "module.yaml").read_text(encoding="utf-8"))
            if missing := checker.KEYS - set(spec):
                raise ValueError(f"缺少 {some(sorted(missing))}")
            if spec["name"] != folder.name:
                # Two folders of the same name write over each other's results and read as one analysis
                raise ValueError(f"里面写的 name 是 {spec['name']}，但文件夹叫 {folder.name}，两者要一致")
            task.spec = spec
        except (yaml.YAMLError, ValueError, TypeError) as error:
            task.blocked = f"这个模块自己的 module.yaml 有问题：{error}"
        tasks.append(task)
    return tasks


def plan(folder: Path, modules: Path) -> tuple[Intake, list[Task]]:
    tasks = load_modules(modules)
    intake = prepare(folder, {name.casefold() for t in tasks for name in t.spec.get("inputs") or {}})
    names = [t.name for t in tasks]
    for key in ("skip", "settings"):
        unknown = [n for n in intake.config.get(key, []) if n not in names]
        if unknown:
            intake.problems.append(
                f"{CONFIG} 的 {key} 里没有叫 {some(unknown)} 的模块；有的是 {some(names, 30)}。"
            )
    available = set(intake.tables) | set(intake.paths)
    for task in tasks:
        if task.blocked:
            continue
        if task.name in intake.config.get("skip", []):
            task.skipped, task.blocked = True, f"在 {CONFIG} 里写了跳过。"
            continue
        lacking = []
        for name, item in task.spec["inputs"].items():
            if name.casefold() in available:
                task.inputs[name] = name.casefold()
            elif item["required"]:
                lacking.append(
                    f"{ROLE_NAMES.get(name, name)}（{item['zh']}；文件名用 {name}，或在 {CONFIG} 的 files 里写明）"
                )
        if lacking:
            task.blocked = f"缺 {'、'.join(lacking)}。"
            continue
        declared = task.spec["settings"] or {}
        for name in ROLE_SETTINGS:
            if name in declared and intake.roles.get(name):
                task.settings[name] = intake.roles[name]
        given = (intake.config.get("settings") or {}).get(task.name) or {}
        unknown = [n for n in given if n not in declared]
        if unknown:
            intake.problems.append(
                f"{CONFIG} 里 {task.name} 没有参数 {some(unknown)}；有的是 {some(declared, 30)}。"
            )
        task.settings |= given
        if "groups" in task.inputs and not task.settings.get("group"):
            # A default such as "group" asks for a column; an empty default means it can do without.
            if declared.get("group", {}).get("default"):
                task.blocked = "分组表里没有能用来分组的列；请补一列分组，或在 soil.yaml 里写 group: 列名。"
    return intake, tasks


# --- what a run depends on ---------------------------------------------------------------------------------


def digest(paths: list[Path], extra: str = "") -> str:
    total = hashlib.sha256(extra.encode())
    for path in paths:
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for item in files:
            name = item.name if path.is_file() else item.relative_to(path)
            total.update(f"\0{name}\0{item.stat().st_size}\0".encode())
            with item.open("rb") as handle:
                while block := handle.read(1 << 20):
                    total.update(block)
    return total.hexdigest()


def code_files(folder: Path) -> list[Path]:
    keep = [
        p
        for p in sorted(folder.rglob("*"))
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.relative_to(folder).parts[0] != "tests"
        and p.suffix not in (".md", ".pyc")
    ]
    # Every shared helper counts as this module's code: a change in any of them can change its results
    shared = sorted(p for p in (ROOT / "community").rglob("*.py") if "__pycache__" not in p.parts)
    return [*keep, *shared, ROOT / "envs/python.yaml"]


def user_files(folder: Path) -> str:
    """A fingerprint of the user's own files, to tell later that they were edited after the run."""
    keep = [p for p in sorted(folder.iterdir()) if p.name != RESULTS and not p.name.startswith((".", "~$"))]
    return digest(keep)


def usable(record_path: Path, name: str) -> bool:
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        files = [i["file"] for i in (*record["tables"], *record["figures"])]
        return record["module"] == name and all((record_path.parent / f).is_file() for f in files)
    except (OSError, ValueError, KeyError, TypeError):
        return False


# --- running ------------------------------------------------------------------------------------------------


def run_one(task: Task, paths: dict[str, Path], results: Path, before: dict, minutes: float) -> dict:
    settings = json.dumps(task.settings, sort_keys=True, ensure_ascii=False)
    names = json.dumps(sorted(task.inputs.items()))
    key = digest(
        [*code_files(task.folder), *(paths[role] for _, role in sorted(task.inputs.items()))],
        settings + names,
    )
    final = results / "modules" / task.name
    if (
        before.get("key") == key
        and before.get("status") == "done"
        and usable(final / "summary.json", task.name)
    ):
        return {**before, "reused": True}
    # Written aside and moved when complete, so that a stopped run never looks finished.
    part = results / "modules" / f".{task.name}.part"
    for old in (part, final):
        shutil.rmtree(old, ignore_errors=True)
    part.mkdir(parents=True)
    log = results / "logs" / f"{task.name}.txt"
    log.parent.mkdir(exist_ok=True)
    began = time.monotonic()
    result = {"key": key, "status": "failed", "reused": False, "settings": task.settings}
    try:
        python, env = checker.environment(task.folder)
        command = [python, str(task.folder / "run.py"), "--out", str(part)]
        for name, role in task.inputs.items():
            command += ["--input", f"{name}={paths[role].resolve()}"]
        for name, value in task.settings.items():
            command += ["--set", f"{name}={json.dumps(value, ensure_ascii=False)}"]
        with log.open("w", encoding="utf-8") as handle:
            done = subprocess.run(
                command,
                cwd=ROOT,
                env={**env, "PYTHONIOENCODING": "utf-8"},
                stdout=handle,
                stderr=handle,
                timeout=minutes * 60,
            )
        if done.returncode:
            lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            result["error"] = lines[-1][:600] if lines else f"退出码 {done.returncode}"
        elif not usable(part / "summary.json", task.name):
            result["error"] = "跑完了，但没有写出完整的结果记录 summary.json"
        else:
            part.rename(final)
            result["status"] = "done"
    except subprocess.TimeoutExpired:
        result["error"] = f"超过 {minutes:g} 分钟没有跑完，已停止（可用 --minutes 放宽）"
    except (OSError, subprocess.CalledProcessError, SystemExit) as error:
        result["error"] = f"没能启动：{error}"
    finally:
        shutil.rmtree(part, ignore_errors=True)
    result["seconds"] = round(time.monotonic() - began, 1)
    return result


def read_state(results: Path) -> dict:
    try:
        return json.loads((results / STATE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(results: Path, state: dict) -> None:
    temporary = results / f"{STATE}.part"
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, results / STATE)


def run_all(folder: Path, intake: Intake, tasks: list[Task], jobs: int, minutes: float, say) -> dict:
    results = folder / RESULTS
    results.mkdir(exist_ok=True)
    before = read_state(results).get("modules", {})
    paths = write(intake, results / "tables")
    ready = [t for t in tasks if not t.blocked]
    state = {
        "schema_version": 1,
        "finished": time.strftime("%Y-%m-%d %H:%M"),
        "files": user_files(folder),
        "found": intake.found,
        "roles": intake.roles,
        "guesses": intake.guesses,
        "changes": intake.changes,
        "notes": intake.notes,
        "samples": len(intake.tables["groups"]) if "groups" in intake.tables else None,
        "modules": {},
    }

    def work(task):
        say(f"  开始 {task.title}")
        result = run_one(task, paths, results, before.get(task.name, {}), minutes)
        if result["status"] == "failed":
            text = f"失败：{result['error']}"
        else:
            text = "没有变化，用上次的结果" if result["reused"] else f"完成（{result['seconds']:.0f} 秒）"
        say(f"  {task.title}：{text}")
        return result

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        done = dict(zip([t.name for t in ready], pool.map(work, ready)))
    for task in tasks:
        entry = done.get(task.name) or {
            "status": "skipped" if task.skipped else "blocked",
            "error": task.blocked,
        }
        state["modules"][task.name] = {
            **entry,
            "title": task.title,
            "question": (task.spec.get("question") or {}).get("zh", ""),
            "tools": task.spec.get("tools") or [],
        }
    # Results of a module that no longer runs would be mistaken for current ones.
    for old in (results / "modules").glob("*") if (results / "modules").is_dir() else []:
        if done.get(old.name, {}).get("status") != "done":
            shutil.rmtree(old, ignore_errors=True)
    state["finished"] = time.strftime("%Y-%m-%d %H:%M")
    save_state(results, state)
    return state
