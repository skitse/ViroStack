"""From a folder of tables to figures and a report in Chinese.

python soil.py check FOLDER    what is there, what is wrong, which analyses are possible
python soil.py run FOLDER      run everything possible; a second time only what changed
python soil.py report FOLDER   write the report again
"""

import os
import sys
from pathlib import Path

HOME = Path.home() / ".soil"
os.environ["PATH"] = os.pathsep.join([str(HOME / "env/bin"), str(HOME / "bin"), os.environ.get("PATH", "")])
os.environ.setdefault("MAMBA_ROOT_PREFIX", str(HOME / "mamba"))
try:
    import matplotlib  # noqa: F401
    import openpyxl  # noqa: F401
    import pandas  # noqa: F401
    import yaml  # noqa: F401
except ImportError:
    prepared = HOME / "env/bin/python"
    if not prepared.is_file() or Path(sys.executable) == prepared:
        raise SystemExit("还没有装好需要的软件，请先运行：bash setup.sh") from None
    os.execv(prepared, [str(prepared), *sys.argv])

import argparse  # noqa: E402
import platform  # noqa: E402
from importlib.metadata import version  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import intake, report, runner  # noqa: E402

MODULES = Path(__file__).resolve().parent / "modules"


def show(found: intake.Intake, tasks: list[runner.Task]) -> None:
    def block(title, items):
        if items:
            print(f"\n{title}", *(f"  - {i}" for i in items), sep="\n")

    names = intake.ROLE_NAMES
    block("找到的表", [f"{names.get(role, role)}：{name}" for role, name in found.found.items()])
    block("必须先解决的问题（改好再运行）", found.problems)
    block("读表时做的转换（原文件没有改）", found.changes)
    block("程序猜的，请核对；不对就写进 soil.yaml", found.guesses)
    block("注意", found.notes)
    if not found.problems:
        block("能做的分析", [f"{t.title}：{t.spec['question']['zh']}" for t in tasks if not t.blocked])
        block("做不了的分析", [f"{t.title}：{t.blocked}" for t in tasks if t.blocked])
        print("\n样品够不够、数据合不合要求，由每项分析自己再判断；不适合的会在报告里写明原因。")


def software() -> str:
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "scikit-bio", "statsmodels", "matplotlib")
    return f"Python {platform.python_version()}；" + "、".join(f"{p} {version(p)}" for p in packages) + "。"


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="把土壤群落的表格变成图和中文报告")
    parser.add_argument("action", choices=("check", "run", "report"), help="检查 / 运行 / 重写报告")
    parser.add_argument("folder", type=Path, metavar="目录", help="放表格的目录")
    parser.add_argument("--jobs", type=int, default=2, help="同时跑几项分析（默认 2）")
    parser.add_argument("--minutes", type=float, default=180, help="一项分析最多跑多少分钟（默认 180）")
    parser.add_argument("--modules", type=Path, default=MODULES, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    folder = args.folder
    if not folder.is_dir():
        print(f"没有这个目录：{folder}")
        return 1
    if args.action == "report":
        state = runner.read_state(folder / intake.RESULTS)
        if not state:
            print("还没有结果，请先运行：python soil.py run 目录")
            return 1
        print(f"报告：{report.build(folder, state, state['files'] != runner.user_files(folder))}")
        return 0
    found, tasks = runner.plan(folder, args.modules)
    if not found.found and not found.problems:
        found.problems.append("目录里没有找到表格。至少要一张丰度表和一张分组表，样子见 使用说明.md。")
    show(found, tasks)
    if found.problems:
        print("\n还没有运行任何分析。")
        return 1
    if args.action == "check":
        return 0
    if all(t.blocked for t in tasks):
        print("\n没有一项分析能做，缺的东西见上面。")
        return 1
    print("\n开始分析")
    state = runner.run_all(
        folder, found, tasks, args.jobs, args.minutes, lambda text: print(text, flush=True)
    )
    state["software"] = software()
    runner.save_state(folder / intake.RESULTS, state)
    print(f"\n报告：{report.build(folder, state)}")
    failed = [m["title"] for m in state["modules"].values() if m["status"] == "failed"]
    if failed:
        print(f"出错的分析：{'、'.join(failed)}（原因在报告里，其他分析不受影响）")
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
