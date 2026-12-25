"""`extend` compares the inputs each side actually read (goal audit-batch5 R5: audit V46, V47, V53).

V46: which candidate file each sample reads (its samples column, else ``inputs.viral_candidates``).
V47: the code of the shared input routing a module's rules call (``Context`` methods, rule-file functions).
V53: module parameters that name files, by the content the source run recorded, not by path.

The source runs here record the real ``scientific_identity`` of their configuration, after the input
routing their rules evaluate, so the comparison reads the identity material real runs record.
"""

import ast
import json
import shutil
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from test_extend import CATALOG_FILES, ROOT, World, file_hash, refusal, release  # noqa: F401  (sets sys.path)

from control.config import load_context  # noqa: E402
from control.identity import begin_attempt, finish_attempt  # noqa: E402
from control.run_identity import scientific_identity  # noqa: E402
from control.module_hooks import hook_paths  # noqa: E402
from control.products import record_products  # noqa: E402
from control.reuse_routing import read_code, routing_differences  # noqa: E402
import control.reuse_equiv as equiv  # noqa: E402
from lib.states import write_status  # noqa: E402

FILES = {
    "global.fna": ">G1\nGGGGCCCCAA\n",
    "S1.candidates.fna": ">S1\nACGTACGTAC\n",
    "S2.candidates.fna": ">S2\nTTGCAACGTA\n",
}
# The source run of the audit: both samples read inputs.viral_candidates (no samples column).
GLOBAL = "sample\nS1\nS2\n"
SPLIT = "sample\tviral_candidates\nS1\tS1.candidates.fna\nS2\tS2.candidates.fna\n"
CATALOG = {"viral_catalog": {"enabled": True}}
REUSED = "viral_catalog: results/viral_catalog/representatives.fna"


class RecordedWorld(World):
    """A finished viral_catalog run whose identity is the real one of its configuration."""

    modules = CATALOG
    statuses = ("viral_catalog",)

    def __init__(self, tmp_path, release, table=SPLIT, inputs=None):
        self.root, self.release = tmp_path, release
        self.project = tmp_path / "project"
        self.project.mkdir()
        for name, text in self.files().items():
            (self.project / name).write_text(text)
        (self.project / "db").mkdir()
        (self.project / "databases.yaml").write_text(
            yaml.safe_dump({"imgvr": {"path": "db", "version": "fixture"}})
        )
        self.old_config = self.config("old.yaml", table, inputs, self.modules, run="runs/old")
        self.run = self.project / "runs/old"
        self.build_source("succeeded", "completed")

    def files(self):
        return FILES

    def config(self, name, table, inputs=None, modules=None, run="runs/new"):
        """A configuration with its own samples table (``table`` is the TSV text)."""
        samples = Path(name).stem + ".samples.tsv"
        (self.project / samples).write_text(table)
        return self.write_config(name, run, modules or self.modules, inputs, samples)

    def write_config(self, name, run, modules, inputs=None, samples="samples.tsv"):
        config = {
            "schema_version": 1,
            "project": {"id": "fixture", "root": ".."},
            "assay": "metagenome",
            "samples": samples,
            "run": {"directory": run},
            "databases": "../databases.yaml",
            "inputs": inputs or {},
            "modules": modules,
        }
        path = self.project / "configs" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(yaml.safe_dump(config))
        return path

    def route(self, ctx):
        """What viral_catalog's rules evaluate: CTX.candidates for every sample."""
        for sample in ctx.samples:
            ctx.candidates(sample)

    def identity(self, ctx):
        self.route(ctx)
        return scientific_identity(ctx)

    def products(self):
        return {f"results/viral_catalog/{name}": text for name, text in CATALOG_FILES.items()}

    def build_source(self, state, catalog_state):
        ctx = load_context(self.old_config, ROOT)
        attempt = begin_attempt(self.run, self.identity(ctx), ctx.config, self.release)
        outputs = []
        for relative, text in self.products().items():
            path = self.run / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            outputs.append(path)
        for module in self.statuses:
            status = self.run / "results" / module / "status.json"
            write_status(status, catalog_state)
            outputs.append(status)
        record_products(ctx, outputs)
        finish_attempt(self.run, attempt, state)

    def recorded(self):
        return json.loads((self.run / "provenance/run.json").read_text())["scientific_identity"]


def accepted(world, config, module="viral_catalog", line=REUSED):
    lines = world.extend([module], dry_run=True, config=config, detail=True)
    assert any(line in item for item in lines), "\n".join(lines)
    return lines


# V46: the candidates each sample reads ---------------------------------------------------------


def test_per_sample_files_that_replace_the_global_candidates_are_not_reused(tmp_path, release):
    # The audit's case: same global path and sample names; per-sample files now take precedence.
    world = RecordedWorld(tmp_path, release, GLOBAL, {"viral_candidates": "global.fna"})
    assert world.recorded()["input_roles"]["viral_candidates"]["content_identity"]
    assert world.recorded()["samples"] == {"S1": {}, "S2": {}}
    config = world.config("new.yaml", SPLIT, {"viral_candidates": "global.fna"})
    new = load_context(config, ROOT)
    assert new.candidates("S1") == str(world.project / "S1.candidates.fna")
    message = refusal(world, "REU007", ["viral_catalog"], config=config, dry_run=True)
    for sample in ("S1", "S2"):
        assert f"sample {sample}: the viral_candidates it reads differ from the source run" in message
    assert "source: inputs.viral_candidates, new: its viral_candidates column" in message
    refusal(world, "REU009", config=config, dry_run=True)


def test_global_candidates_that_replace_per_sample_files_are_not_reused(tmp_path, release):
    world = RecordedWorld(tmp_path, release, SPLIT)
    config = world.config("new.yaml", GLOBAL, {"viral_candidates": "global.fna"})
    message = refusal(world, "REU007", ["viral_catalog"], config=config, dry_run=True)
    assert "source: its viral_candidates column, new: inputs.viral_candidates" in message


def test_one_sample_switching_to_its_own_file_is_not_reused(tmp_path, release):
    # S1 had its own file, S2 read the global one; now S2 has its own file too.
    mixed = "sample\tviral_candidates\nS1\tS1.candidates.fna\nS2\t\n"
    world = RecordedWorld(tmp_path, release, mixed, {"viral_candidates": "global.fna"})
    config = world.config("new.yaml", SPLIT, {"viral_candidates": "global.fna"})
    message = refusal(world, "REU007", ["viral_catalog"], config=config, dry_run=True)
    assert "sample S2: the viral_candidates it reads differ" in message
    assert "sample S1" not in message


def test_candidate_files_that_only_moved_are_reused(tmp_path, release):
    world = RecordedWorld(tmp_path, release, SPLIT)
    (world.project / "moved").mkdir()
    for name in ("S1", "S2"):
        shutil.copy(world.project / f"{name}.candidates.fna", world.project / f"moved/{name}.fna")
    table = "sample\tviral_candidates\nS1\tmoved/S1.fna\nS2\tmoved/S2.fna\n"
    accepted(world, world.config("new.yaml", table))


def test_a_global_candidate_file_that_only_moved_is_reused(tmp_path, release):
    world = RecordedWorld(tmp_path, release, GLOBAL, {"viral_candidates": "global.fna"})
    shutil.copy(world.project / "global.fna", world.project / "global.copy.fna")
    accepted(world, world.config("new.yaml", GLOBAL, {"viral_candidates": "global.copy.fna"}))


def test_per_sample_copies_of_the_global_file_reject_changed_attribution(tmp_path, release):
    # Equal bytes do not preserve catalog member attribution across these input roles.
    world = RecordedWorld(tmp_path, release, GLOBAL, {"viral_candidates": "global.fna"})
    for name in ("S1", "S2"):
        shutil.copy(world.project / "global.fna", world.project / f"{name}.global.fna")
    table = "sample\tviral_candidates\nS1\tS1.global.fna\nS2\tS2.global.fna\n"
    config = world.config("new.yaml", table, {"viral_candidates": "global.fna"})
    message = refusal(world, "REU007", ["viral_catalog"], config=config, dry_run=True)
    for sample in ("S1", "S2"):
        assert f"sample {sample}: the viral_candidates it reads differ" in message


def test_a_sample_column_no_module_reads_does_not_block_reuse(tmp_path, release):
    world = RecordedWorld(tmp_path, release, SPLIT)
    table = (
        "sample\tviral_candidates\tread1\tread2\tcontigs\tnotes\n"
        "S1\tS1.candidates.fna\tS1_1.fq.gz\tS1_2.fq.gz\tS1.contigs.fna\tsoil\n"
        "S2\tS2.candidates.fna\tS2_1.fq.gz\tS2_2.fq.gz\tS2.contigs.fna\tlake\n"
    )
    accepted(world, world.config("new.yaml", table))


def test_sample_fallbacks_match_the_routing_of_context(tmp_path, release):
    # Every Context method that, for one sample, reads both a samples-table column and a global input is
    # listed (the constructor only builds them; a query over all samples such as
    # candidate_fallback_samples routes nothing), and chooses the sample's own file first, the global
    # input otherwise.
    code = read_code(str(ROOT))
    assert code.problem is None
    both = set()
    for method in code.methods.values():
        attributes = {
            item.attr
            for item in ast.walk(method)
            if isinstance(item, ast.Attribute)
            and isinstance(item.value, ast.Name)
            and item.value.id == "self"
        }
        takes_sample = isinstance(method, ast.FunctionDef) and "sample" in [a.arg for a in method.args.args]
        if takes_sample and {"sample_rows", "_inputs"} <= attributes:
            both.add(method.name)
    both.discard("__init__")
    assert both == set(equiv.SAMPLE_FALLBACKS)
    mixed = "sample\tviral_candidates\nS1\tS1.candidates.fna\nS2\t\n"
    world = RecordedWorld(tmp_path, release, mixed, {"viral_candidates": "global.fna"})
    ctx = load_context(world.old_config, ROOT)
    for helper, (column, key) in equiv.SAMPLE_FALLBACKS.items():
        assert getattr(ctx, helper)("S1") == ctx.sample_rows["S1"][column]
        assert getattr(ctx, helper)("S2") == ctx.config["inputs"][key]


# V47: the code of the shared input routing ------------------------------------------------------

CONFIG_PY = "workflow/scripts/control/config.py"
ROUTE = 'self.sample_rows[sample].get("viral_candidates") or self._inputs.get("viral_candidates")'
SWAPPED = 'self._inputs.get("viral_candidates") or self.sample_rows[sample].get("viral_candidates")'


def edited_release(tmp_path, release, edit):
    """A copy of the frozen release with ``edit(copy)`` applied; edited files get their new hash."""
    copy = tmp_path / "edited-release"
    shutil.copytree(release, copy)
    for path in [copy, *copy.rglob("*")]:  # a frozen release is read-only; this copy is edited
        path.chmod(path.stat().st_mode | 0o200)
    before = {path: file_hash(path) for path in copy.rglob("*") if path.is_file()}
    edit(copy)
    record = json.loads((copy / "release.json").read_text())
    for path in copy.rglob("*"):
        relative = str(path.relative_to(copy))
        if path.is_file() and relative != "release.json" and before.get(path) != file_hash(path):
            record["files"][relative] = file_hash(path)
    record["files"] = {key: sha for key, sha in record["files"].items() if (copy / key).is_file()}
    (copy / "release.json").write_text(json.dumps(record))
    return copy


def replace_in(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new))


def swap_routing(copy):
    replace_in(hook_paths(copy)["candidates"], ROUTE, SWAPPED)


def world_with(tmp_path, release, edit, kind=World, **kwargs):
    copy = edited_release(tmp_path, release, edit)
    (tmp_path / "w").mkdir()
    return kind(tmp_path / "w", copy, **kwargs)


def test_changed_candidate_routing_is_not_reused(tmp_path, release):
    # The source release read inputs.viral_candidates before a sample's own file: a routing change the
    # module's own files do not show (the same edit in its rule file gives REU007 too).
    changed = world_with(tmp_path, release, swap_routing)
    message = refusal(changed, "REU007", ["viral_catalog"], dry_run=True)
    assert "shared input routing differs from the source run's release" in message
    assert "Context.candidates" in message


def test_the_audit_routing_swap_with_both_inputs_set_is_not_reused(tmp_path, release):
    # Source release with the swapped priority, global and per-sample files both configured: the source
    # read the global file, this release reads the per-sample files.
    class SwappedWorld(RecordedWorld):
        def route(self, ctx):
            # what the source release's routing selected for every sample
            ctx.data_path(ctx.config["inputs"]["viral_candidates"])

    inputs = {"viral_candidates": "global.fna"}
    world = world_with(tmp_path, release, swap_routing, SwappedWorld, table=SPLIT, inputs=inputs)
    assert world.recorded()["samples"] == {"S1": {}, "S2": {}}
    config = world.config("new.yaml", SPLIT, {"viral_candidates": "global.fna"})
    message = refusal(world, "REU007", ["viral_catalog"], config=config, dry_run=True)
    assert "Context.candidates" in message
    assert "sample S1: the viral_candidates it reads differ" in message


def test_a_method_the_routing_calls_is_compared_too(tmp_path, release):
    def edit(copy):
        old = "        path = resolve(value, self.project)\n"
        replace_in(copy / CONFIG_PY, old, old + "        path = path.parent / path.name\n")

    changed = world_with(tmp_path, release, edit)
    assert "Context._external" in refusal(changed, "REU007", ["viral_catalog"], dry_run=True)


def move_context(copy):
    """A pure move: place Context and its former owner hook together in another control file."""
    source = copy / CONFIG_PY
    text = source.read_text()
    tree = ast.parse(text)
    imports = [
        ast.get_source_segment(text, node)
        for node in tree.body
        if isinstance(node, ast.Import | ast.ImportFrom)
    ]
    names = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name != "Context":
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            names += [target.id for target in node.targets if isinstance(target, ast.Name)]
    start, end = text.index("class Context:"), text.index("\ndef load_context(")
    body = text[start:end].rstrip() + "\n"
    owner = hook_paths(copy)["candidates"]
    owner_text = owner.read_text()
    method = next(
        node
        for node in ast.parse(owner_text).body
        if isinstance(node, ast.FunctionDef) and node.name == "candidates"
    )
    method_text = ast.get_source_segment(owner_text, method).replace(
        "def candidates(self, sample):\n",
        'def candidates(self, sample):\n    """Moved."""\n    # the samples column first\n',
        1,
    )
    owner_lines = owner_text.splitlines(keepends=True)
    owner.write_text("".join(owner_lines[: method.lineno - 1] + owner_lines[method.end_lineno :]))
    manifest = owner.parent / "module.yaml"
    declaration = yaml.safe_load(manifest.read_text())
    declaration["compatibility_exports"]["context"]["names"].remove(method.name)
    manifest.write_text(yaml.safe_dump(declaration, sort_keys=False))
    body += "\n" + textwrap.indent(method_text, "    ") + "\n"
    source.write_text(text[:start] + text[end:])
    header = "\n".join(imports) + f"\nfrom control.config import ({', '.join(names)})\n\n\n"
    (copy / "workflow/scripts/control/context.py").write_text(header + body)


def test_routing_that_moved_to_another_file_is_reused(tmp_path, release):
    world = world_with(tmp_path, release, move_context)
    assert "class Context" not in (world.release / CONFIG_PY).read_text()
    accepted(world, None)


def test_an_unrelated_change_in_the_control_code_is_reused(tmp_path, release):
    def edit(copy):
        old = '    installed = installed if installed is not None else version("snakemake")\n'
        replace_in(copy / CONFIG_PY, old, old + "    installed = installed.strip()\n")

    accepted(world_with(tmp_path, release, edit), None)


# V53: parameter files, by recorded content ------------------------------------------------------

CLASSIFICATION = "seq_name\tchromosome_score\tplasmid_score\tvirus_score\n"
# The audit's pair: likely_bacterial unresolved before (virus wins), true after (chromosome wins).
VIRAL = CLASSIFICATION + "v1\t0.1\t0.1\t0.8\n"
BACTERIAL = CLASSIFICATION + "v1\t0.8\t0.1\t0.1\n"
FLAGS = "votu\tlikely_bacterial\tplasmid_like\tflags\treason\nv1\tunresolved\tfalse\t\tx\n"
FLAGGED = {
    "viral_catalog": {"enabled": True},
    "contamination_flags": {"enabled": True, "parameters": {"genomad_classification": "genomad.tsv"}},
}


class FlaggedWorld(RecordedWorld):
    """The source run also finished contamination_flags with an explicit geNomAD classification."""

    modules = FLAGGED
    statuses = ("viral_catalog", "contamination_flags")

    def files(self):
        return FILES | {"genomad.tsv": VIRAL}

    def route(self, ctx):
        super().route(ctx)
        ctx.data_path(ctx.module("contamination_flags")["genomad_classification"])  # contamination_genomad

    def products(self):
        return super().products() | {"results/contamination_flags/votu_flags.tsv": FLAGS}

    def summary(self, genomad="genomad.tsv"):
        flags = {"enabled": True, "parameters": {"genomad_classification": genomad}}
        modules = {"viral_catalog": {"enabled": True}, "contamination_flags": flags}
        return self.config("new.yaml", SPLIT, modules=modules | {"result_summary": {"enabled": True}})


FLAGS_LINE = "contamination_flags: results/contamination_flags/votu_flags.tsv"


def test_parameter_file_changed_at_the_same_path_is_not_reused(tmp_path, release):
    world = FlaggedWorld(tmp_path, release)
    recorded = world.recorded()["modules"]["contamination_flags"]["parameters"]["genomad_classification"]
    assert recorded == {"content_identity": file_hash(world.project / "genomad.tsv")}
    (world.project / "genomad.tsv").write_text(BACTERIAL)
    message = refusal(world, "REU007", ["contamination_flags"], config=world.summary(), dry_run=True)
    assert (
        "contamination_flags: content of parameter genomad_classification differs from the source run"
        in message
    )


def test_unchanged_parameter_file_is_reused(tmp_path, release):
    world = FlaggedWorld(tmp_path, release)
    accepted(world, world.summary(), "contamination_flags", FLAGS_LINE)


def test_parameter_file_that_only_moved_is_reused(tmp_path, release):
    world = FlaggedWorld(tmp_path, release)
    (world.project / "annotation").mkdir()
    shutil.move(world.project / "genomad.tsv", world.project / "annotation/genomad.tsv")
    accepted(world, world.summary("annotation/genomad.tsv"), "contamination_flags", FLAGS_LINE)


def test_a_missing_parameter_file_is_not_reused(tmp_path, release):
    world = FlaggedWorld(tmp_path, release)
    (world.project / "genomad.tsv").unlink()
    message = refusal(world, "REU007", ["contamination_flags"], config=world.summary(), dry_run=True)
    assert "parameter genomad_classification names a file that does not exist" in message


def test_parameter_comparison_follows_nested_settings_and_lists(tmp_path):
    (tmp_path / "a.tsv").write_text("a\n")
    (tmp_path / "b.tsv").write_text("b\n")
    recorded = {
        "imports": {"tpm": {"content_identity": file_hash(tmp_path / "a.tsv")}, "name": "x"},
        "panels": [{"content_identity": file_hash(tmp_path / "b.tsv")}],
        "threshold": 3,
    }
    same = {"imports": {"tpm": "a.tsv", "name": "x"}, "panels": [str(tmp_path / "b.tsv")], "threshold": 3}
    assert equiv.setting_differences(recorded, same, tmp_path) == []
    other = {"imports": {"tpm": "b.tsv", "name": "y"}, "panels": [None], "threshold": 3}
    assert equiv.setting_differences(recorded, other, tmp_path) == [
        "parameters differ from the source run (imports.name)",
        "content of parameter imports.tpm differs from the source run",
        "parameter panels.0 no longer names a file (the source run read one)",
    ]


def test_changed_owned_input_hook_is_not_reused(tmp_path, release):
    # Changing the source selection in the owner hook invalidates reuse.
    def edit(copy):
        old = '    if settings["genomad_classification"]:\n'
        new = '    if settings["genomad_classification"] and not self.enabled("viral_annotation"):\n'
        replace_in(hook_paths(copy)["contamination_genomad"], old, new)

    world = world_with(tmp_path, release, edit, FlaggedWorld)
    message = refusal(world, "REU007", ["contamination_flags"], config=world.summary(), dry_run=True)
    assert "shared input routing differs from the source run's release" in message
    assert "Context.contamination_genomad" in message


def test_declared_input_dispatch_tracks_its_owner_helper(tmp_path, release):
    def edit(copy):
        path = hook_paths(copy)["contigs"]
        old = '    if self.enabled("assembly"):\n'
        replace_in(path, old, '    if self.enabled("assembly") and sample in self.sample_rows:\n')

    changed = edited_release(tmp_path, release, edit)
    reasons = routing_differences(changed, ROOT, 'CTX.input_product("sample_assembly", sample)')
    assert "Context.contigs" in reasons


def test_changed_read_declaration_is_not_reused(tmp_path, release):
    def edit(copy):
        path = copy / "modules/host_filter/legacy-routing.json"
        declaration = json.loads(path.read_text())
        declaration["reads"]["files"][0] = "another.fq.gz"
        path.write_text(json.dumps(declaration))

    changed = edited_release(tmp_path, release, edit)
    assert "Context.reads" in routing_differences(changed, ROOT, "CTX.reads(sample)")


def test_legacy_shared_rule_helper_remains_in_the_routing_closure(tmp_path, release):
    earlier, revised = tmp_path / "earlier", tmp_path / "revised"
    earlier.mkdir()
    revised.mkdir()

    def record(copy, expression):
        (copy / "workflow/rules/reuse_fixture.smk").write_text(
            f"def saved_input(value):\n    return {expression}\n"
        )

    original = edited_release(earlier, release, lambda copy: record(copy, "value"))
    changed = edited_release(revised, release, lambda copy: record(copy, "value.strip()"))
    callers = "saved_input(path)"
    assert routing_differences(original, original, callers) == []
    assert routing_differences(original, changed, callers) == ["saved_input (rule files)"]


def test_routing_reasons_without_a_source_release_leave_it_to_the_code_check():
    assert (
        equiv.routing_reasons(SimpleNamespace(release_dir=None, release_id=None), ROOT, ["viral_catalog"])
        == []
    )


@pytest.mark.parametrize("module", ["viral_catalog", "contamination_flags", "result_summary"])
def test_the_checkout_routing_equals_itself(module):
    source = SimpleNamespace(release_dir=ROOT, release_id="checkout")
    assert equiv.routing_reasons(source, ROOT, [module]) == []
