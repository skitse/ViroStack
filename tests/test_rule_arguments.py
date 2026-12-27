"""Every option a script's parser requires appears in the shell command of each rule that calls it.

DAG dry-runs never execute commands, so a rule that omits a required argument only fails on a real
run (found by the end-to-end HPC test: --settings became required while three steps never passed it).
"""

import argparse
import ast
import re
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow/scripts"))
from control.modules import all_rule_files  # noqa: E402

SCRIPTS = ROOT / "workflow/scripts"
RULE = re.compile(r"^\s*rule (\w+):", re.MULTILINE)
SCRIPT_PATH = r'(?:CTX\.script\("([^"]+)"\)|str\((\w+(?:\.repo)?) / "([^"]+\.py)"\))'
SCRIPT = re.compile(rf"^\s*script\s*=\s*(?:{SCRIPT_PATH}|(\w+))\s*,", re.MULTILINE)
ASSIGNED = re.compile(rf"^\s*(\w+)\s*=\s*{SCRIPT_PATH}\s*$", re.MULTILINE)
DIRECTORIES = re.compile(r'^\s*(\w+)\s*=\s*(?:CTX\.repo|REPO) / "([^"]+)"\s*$', re.MULTILINE)
FLAGS = re.compile(r"--[a-z][\w-]*")


class Captured(Exception):
    def __init__(self, parser):
        self.parser = parser


def reads_positional_arguments(path: Path) -> bool:
    """True when the script indexes sys.argv itself (sys.argv[1]), so it has no parser to ask."""
    return any(
        isinstance(node, ast.Subscript)
        and ast.unparse(node.value) == "sys.argv"
        and isinstance(node.slice, ast.Constant)
        and node.slice.value != 0
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
    )


def required_options(relative: str, flags: set[str]):
    """Option strings argparse marks required at the script's command-line entry point."""
    path = ROOT / relative
    if reads_positional_arguments(path):
        return None
    original_path = sys.path[:]
    sys.path[:0] = [str(path.parent), str(SCRIPTS)]
    parse_args = argparse.ArgumentParser.parse_args
    parse_known_args = argparse.ArgumentParser.parse_known_args
    argv = sys.argv

    def stop(self, args=None, namespace=None):
        raise Captured(self)

    argparse.ArgumentParser.parse_args = stop
    argparse.ArgumentParser.parse_known_args = stop
    sys.argv = [str(path), *sorted(flags)]
    try:
        runpy.run_path(str(path), run_name="__main__")
    except Captured as captured:
        return {a.option_strings[0] for a in captured.parser._actions if a.required and a.option_strings}
    except (ImportError, SystemExit, AttributeError, TypeError):
        return None
    finally:
        argparse.ArgumentParser.parse_args = parse_args
        argparse.ArgumentParser.parse_known_args = parse_known_args
        sys.argv = argv
        sys.path[:] = original_path
    return None


def script_path(legacy, base, relative, directories):
    if legacy:
        return f"workflow/scripts/{legacy}"
    if base in {"CTX.repo", "REPO"}:
        return relative
    if base in directories:
        return f"{directories[base]}/{relative}"
    return None


def shell_flags(text, block, shell):
    flags = set(FLAGS.findall(shell))
    for param in re.findall(r"{params\.(\w+)(?::\w+)?}", shell):
        binding = re.search(rf"^\s*{param}\s*=\s*(\w+)\s*,", block, re.MULTILINE)
        if binding:
            variable = binding.group(1)
            # A rule can interpolate a string of options through a shell parameter.
            for value in re.findall(
                rf'^\s*{variable}\s*=\s*(\(\n(?:[ \t]+f?"[^"\n]*"\n)+[ \t]+\)|f?"[^"\n]*")',
                text,
                re.MULTILINE,
            ):
                flags.update(FLAGS.findall(value))
    return flags


def rule_calls():
    """(rule file, rule name, script, flags used in its shell command)."""
    for smk in all_rule_files(ROOT):
        text = smk.read_text()
        directories = dict(DIRECTORIES.findall(text))
        variables = {}
        for variable, legacy, base, relative in ASSIGNED.findall(text):
            script = script_path(legacy, base, relative, directories)
            if script:
                variables.setdefault(variable, set()).add(script)
        starts = [m.start() for m in RULE.finditer(text)] + [len(text)]
        for start, end in zip(starts, starts[1:]):
            block = text[start:end]
            found = SCRIPT.search(block)
            if not found or "shell:" not in block:
                continue
            legacy, base, relative, variable = found.groups()
            direct = script_path(legacy, base, relative, directories)
            scripts = {direct} if direct else variables.get(variable, ())
            shell = block[block.index("shell:") :]
            flags = shell_flags(text, block, shell)
            for script in sorted(scripts):
                yield str(smk.relative_to(ROOT)), RULE.match(block).group(1), script, flags


def test_rules_pass_every_required_option():
    checked, unloadable, missing = 0, set(), []
    for smk, rule, script, flags in rule_calls():
        required = required_options(script, flags)
        if required is None:
            unloadable.add(script)
            continue
        checked += 1
        missing += [f"{smk} rule {rule}: {script} needs {option}" for option in sorted(required - flags)]
    assert missing == []
    assert checked >= 20, f"only {checked} rule commands checked; unloadable scripts: {sorted(unloadable)}"


def test_a_script_that_reads_positional_arguments_is_not_run(tmp_path):
    """Such a script has no parser to stop it: running it would do its work, or fail on the missing arguments."""
    marker = tmp_path / "ran"
    script = tmp_path / "positional.py"
    script.write_text(f"import sys\nopen({str(marker)!r}, 'w').close()\nsource = sys.argv[1]\n")
    assert required_options(str(script), set()) is None
    assert not marker.exists()
