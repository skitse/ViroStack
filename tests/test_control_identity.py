import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workflow/scripts"))
from control.identity import IdentityError, identify_path, begin_attempt, finish_attempt
from control.release import RELEASE_MTIME, create_release, verify_release


def test_release_is_byte_verified_and_independent(tmp_path):
    repo = tmp_path / "repo"
    (repo / "workflow/scripts").mkdir(parents=True)
    (repo / "workflow/Snakefile").write_text("# fixture\n")
    (repo / "scripts").mkdir()
    (repo / "scripts/pipeline.py").write_text("# fixture\n")
    source = repo / "workflow/scripts/run.py"
    source.write_text("print('one')\n")
    release = create_release(repo, tmp_path / "releases")
    # Every release file has the same fixed time, so a release unpacked later never looks newer than
    # the products made from its files.
    assert {p.stat().st_mtime for p in release.rglob("*") if p.is_file()} == {RELEASE_MTIME}
    source.write_text("print('two')\n")
    assert (release / "workflow/scripts/run.py").read_text() == "print('one')\n"
    verify_release(release)
    target = release / "workflow/scripts/run.py"
    target.chmod(0o644)
    target.write_text("print('modified')\n")
    with pytest.raises(IdentityError, match="modified"):
        verify_release(release)


def test_identity_changes_when_same_name_sequence_changes(tmp_path):
    file = tmp_path / "a.fa"
    file.write_text(">a\nAAAA\n")
    one = identify_path(file)
    file.write_text(">a\nTTTT\n")
    assert one["content_identity"] != identify_path(file)["content_identity"]


def test_new_attempt_requires_same_identity_and_keeps_history(tmp_path):
    run = tmp_path / "run"
    one = begin_attempt(run, {"method": "a"}, {"config": "one"}, "release-a")
    with pytest.raises(IdentityError, match="writer"):
        begin_attempt(run, {"method": "a"}, {}, "release-a")
    finish_attempt(run, one, "failed")
    two = begin_attempt(run, {"method": "a"}, {"config": "two"}, "release-a")
    finish_attempt(run, two, "succeeded")
    assert one != two
    attempts = list((run / "provenance/attempts").glob("*/record.json"))
    assert len(attempts) == 2
    assert json.loads(attempts[0].read_text())["state"] in {"failed", "succeeded"}
    with pytest.raises(IdentityError, match="new run"):
        begin_attempt(run, {"method": "changed"}, {}, "release-b")


def test_two_runs_have_independent_writer_guards(tmp_path):
    a = begin_attempt(tmp_path / "a", {"method": "a"}, {}, "r")
    b = begin_attempt(tmp_path / "b", {"method": "a"}, {}, "r")
    finish_attempt(tmp_path / "a", a, "failed")
    finish_attempt(tmp_path / "b", b, "failed")


def test_unknown_existing_results_are_not_adopted(tmp_path):
    run = tmp_path / "run"
    (run / "results").mkdir(parents=True)
    (run / "results/old.tsv").write_text("unknown\n")
    with pytest.raises(IdentityError, match="unowned"):
        begin_attempt(run, {"method": "a"}, {}, "r")


def test_failed_run_import_requires_complete_declared_directory_and_no_writer(tmp_path):
    from types import SimpleNamespace
    from control.products import record_products, verify_import

    run = tmp_path / "run"
    attempt = begin_attempt(run, {"method": "x"}, {}, "release")
    output = run / "results/module"
    output.mkdir(parents=True)
    (output / "a").write_text("a")
    (output / "b").write_text("b")
    record_products(SimpleNamespace(run=run), [output])
    with pytest.raises(IdentityError, match="writer"):
        verify_import(output)
    finish_attempt(run, attempt, "failed")
    assert verify_import(output)["run_identity"]
    (output / "b").unlink()
    with pytest.raises(IdentityError, match="membership"):
        verify_import(output)
    with pytest.raises(IdentityError, match="incomplete"):
        verify_import(output / "unrecorded")


def test_receipt_checks_schema_resource_and_aggregate(tmp_path):
    from types import SimpleNamespace
    from control.identity import digest, file_hash
    from control.run_identity import scientific_identity
    from control.config import ConfigError

    database = tmp_path / "db"
    database.mkdir()
    (database / "data").write_text("a")
    manifest = tmp_path / "receipt.json"
    files = {"data": {"size": 1, "sha256": file_hash(database / "data")}}
    payload = {"files": files, "directories": []}
    receipt = {
        "schema_version": 2,
        "resource": "db",
        "path": str(database),
        "version": "1",
        "identity_scope": "complete_directory",
        "validation_level": "content_verified",
        **payload,
        "content_identity": digest(payload),
    }
    ctx = SimpleNamespace(
        repo=ROOT,
        input_paths=set(),
        config={"samples": "unused", "modules": {}, "assay": "virome", "project": {"id": "x"}, "inputs": {}},
        project=tmp_path,
        sample_rows={},
        requirements=[{"kind": "database", "name": "db"}],
        databases={"db": {"path": str(database), "version": "1", "manifest": str(manifest)}},
    )
    manifest.write_text(json.dumps(receipt))
    scientific_identity(ctx)
    for changed in ({"schema_version": 1}, {"resource": "other"}, {"content_identity": "0" * 64}):
        manifest.write_text(json.dumps({**receipt, **changed}))
        with pytest.raises(ConfigError):
            scientific_identity(ctx)
    (database / "data").write_text("b")
    manifest.write_text(json.dumps(receipt))
    with pytest.raises(ConfigError, match="content changed"):
        scientific_identity(ctx)


def test_script_and_local_dependency_verified_after_snapshot(tmp_path):
    from control.config import load_context
    from control.snapshot import freeze_configuration, verify_configuration
    import yaml

    project = tmp_path / "project"
    project.mkdir()
    (project / "samples.tsv").write_text("sample\tviral_candidates\nS1\tcandidates.fa\n")
    (project / "candidates.fa").write_text(">x\nACGT\n")
    scripts = project / "checkv-source"
    scripts.mkdir()
    for name in ("anicalc.py", "aniclust.py", "helper.py"):
        (scripts / name).write_text("x = 1\n")
    config = {
        "schema_version": 1,
        "project": {"id": "test", "root": str(project)},
        "assay": "virome",
        "samples": "samples.tsv",
        "run": {"directory": "runs/one"},
        "modules": {
            "viral_catalog": {
                "enabled": True,
                "parameters": {
                    "anicalc_script": str(scripts / "anicalc.py"),
                    "aniclust_script": str(scripts / "aniclust.py"),
                },
            }
        },
    }
    source = project / "config.yaml"
    source.write_text(yaml.safe_dump(config))
    frozen = freeze_configuration(load_context(source, ROOT))
    verify_configuration(frozen)
    (scripts / "helper.py").write_text("x = 2\n")
    with pytest.raises(IdentityError, match="assets changed"):
        verify_configuration(frozen)
    (scripts / "aniclust.py").unlink()
    with pytest.raises(IdentityError, match="missing"):
        freeze_configuration(load_context(source, ROOT))


def test_retry_environment_subset_must_match_original():
    from control.identity import reconcile_environments

    original = {"a": [{"name": "x", "version": "1"}], "b": [{"name": "y", "version": "2"}]}
    assert reconcile_environments({"b": original["b"]}, original) == original
    with pytest.raises(IdentityError, match="environment changed"):
        reconcile_environments({"b": [{"name": "y", "version": "3"}]}, original)
    with pytest.raises(IdentityError, match="original run"):
        reconcile_environments({"new": []}, original)


def test_scientific_identity_ignores_location_but_keeps_sample_roles(tmp_path):
    from types import SimpleNamespace
    from control.run_identity import scientific_identity

    def context(name, swap=False):
        root = tmp_path / name
        root.mkdir()
        paths = [root / "a.fa", root / "b.fa"]
        for path, content in zip(paths, ("AAAA", "CCCC")):
            path.write_text(content)
        if swap:
            paths.reverse()
        samples = {
            "S1": {"sample": "S1", "contigs": str(paths[0])},
            "S2": {"sample": "S2", "contigs": str(paths[1])},
        }
        table = root / "samples.tsv"
        table.write_text("snapshot\n")
        return SimpleNamespace(
            repo=ROOT,
            project=root,
            input_paths={table, *paths},
            sample_rows=samples,
            requirements=[],
            databases={},
            config={
                "samples": str(table),
                "modules": {},
                "assay": "virome",
                "project": {"id": "same"},
                "inputs": {},
            },
        )

    first = scientific_identity(context("one"))
    assert first == scientific_identity(context("relocated"))
    assert first != scientific_identity(context("swapped", swap=True))


def test_retry_invalidates_only_outputs_with_pending_writers(tmp_path):
    from types import SimpleNamespace
    from control.products import record_products, invalidate_products, verify_import

    run = tmp_path / "run"
    attempt = begin_attempt(run, {"method": "a"}, {}, "r")
    a = run / "results/a"
    b = run / "results/b"
    a.write_text("a")
    b.write_text("b")
    ctx = SimpleNamespace(run=run)
    record_products(ctx, [a, b])
    finish_attempt(run, attempt, "failed")
    invalidate_products(ctx, [a])
    with pytest.raises(IdentityError, match="incomplete"):
        verify_import(a)
    assert verify_import(b)


def test_guard_owner_cannot_be_released_by_other_attempt(tmp_path):
    run = tmp_path / "run"
    attempt = begin_attempt(run, {"x": 1}, {}, "r")
    owner = run / ".writer/owner.json"
    data = json.loads(owner.read_text())
    data["attempt"] = "other"
    owner.write_text(json.dumps(data))
    with pytest.raises(IdentityError, match="ownership"):
        finish_attempt(run, attempt, "failed")
    assert owner.exists()


def test_release_refuses_missing_mandatory_source(tmp_path):
    repo = tmp_path / "repo"
    (repo / "workflow").mkdir(parents=True)
    with pytest.raises(IdentityError, match="Required release source missing"):
        create_release(repo, tmp_path / "release")


def test_python_environment_identity_detects_pip_update_without_conda_change(tmp_path):
    from control.identity import identify_environment, reconcile_environments

    env = tmp_path / "env"
    metadata_dir = env / "conda-meta"
    metadata_dir.mkdir(parents=True)
    (metadata_dir / "interface-common.json").write_text(
        json.dumps({"name": "interface-common", "version": "1.23.1", "build": "py_0"})
    )
    dist = env / "lib/python3.11/site-packages/interface_common-1.23.1.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: interface-common\nVersion: 1.23.1\n")
    (dist / "RECORD").write_text("interface_common/__init__.py,sha256=first,1\n")
    secret_url = "https://user:password@example.org/private/archive.whl"
    (dist / "direct_url.json").write_text(json.dumps({"url": secret_url, "archive_info": {}}))
    original = identify_environment(env)
    assert original["conda"][0]["version"] == "1.23.1"
    assert original["python_distributions"][0]["version"] == "1.23.1"
    assert secret_url not in json.dumps(original)
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: interface-common\nVersion: 1.23.0\n")
    (dist / "RECORD").write_text("interface_common/__init__.py,sha256=second,1\n")
    updated = identify_environment(env)
    assert updated["conda"] == original["conda"]
    assert updated["python_distributions"][0]["version"] == "1.23.0"
    with pytest.raises(IdentityError, match="environment changed"):
        reconcile_environments({"rule": updated}, {"rule": original})


def test_python_environment_rejects_paths_outside_the_environment(tmp_path):
    from control.identity import identify_environment

    env = tmp_path / "env"
    metadata_dir = env / "conda-meta"
    metadata_dir.mkdir(parents=True)
    (metadata_dir / "python.json").write_text(json.dumps({"name": "python", "version": "3.11"}))
    site = env / "lib/python3.11/site-packages"
    site.mkdir(parents=True)
    (site / "external.pth").write_text("/private/source\n")
    with pytest.raises(IdentityError, match="External Python path"):
        identify_environment(env)


@pytest.mark.parametrize("state", ["pending", "submitting", "unknown", "preparing", "prepared"])
def test_resume_blocks_unresolved_submission_without_modifying_evidence(tmp_path, state):
    run = tmp_path / "run"
    first = begin_attempt(run, {"method": "a"}, {}, "release")
    finish_attempt(run, first, "failed")
    receipt = run / "provenance/submissions/one/receipt.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"schema_version": 1, "state": state}))
    original = receipt.read_bytes()
    with pytest.raises(IdentityError, match="check Slurm and preserve evidence"):
        begin_attempt(run, {"method": "a"}, {}, "release")
    assert receipt.read_bytes() == original
    assert not (run / ".writer").exists()
    assert len(list((run / "provenance/attempts").glob("*/record.json"))) == 1


@pytest.mark.parametrize(
    "receipt",
    [{"schema_version": 1, "state": "error"}, {"schema_version": 1, "state": "submitted", "job_id": "123"}],
)
def test_resume_allows_resolved_submission_receipts(tmp_path, receipt):
    run = tmp_path / "run"
    first = begin_attempt(run, {"method": "a"}, {}, "release")
    finish_attempt(run, first, "failed")
    path = run / "provenance/submissions/one/receipt.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(receipt))
    second = begin_attempt(run, {"method": "a"}, {}, "release")
    finish_attempt(run, second, "failed")


def test_resume_refuses_unreadable_submission_receipt(tmp_path):
    run = tmp_path / "run"
    attempt = begin_attempt(run, {"method": "a"}, {}, "release")
    finish_attempt(run, attempt, "failed")
    receipt = run / "provenance/submissions/interrupted/receipt.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("{incomplete")
    with pytest.raises(IdentityError, match="cannot be verified"):
        begin_attempt(run, {"method": "a"}, {}, "release")
    assert receipt.read_text() == "{incomplete"


def minimal_source_repo(tmp_path):
    repo = tmp_path / "source"
    for relative in ("workflow/Snakefile", "scripts/pipeline.py"):
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# source\n")
    return repo


@pytest.mark.parametrize(
    "relative",
    [
        "runs/private/result.tsv",
        "models/checkpoint.bin",
        "workflow/runs/private/result.tsv",
        "docs/support/case/private.md",
        "scripts/.workflow/configurations/secret.yaml",
        "workflow/data/raw_1.fastq.gz",
        "workflow/data/reads.fasta",
        "workflow/data/alignment.bam",
    ],
)
def test_release_refuses_user_artifacts_and_raw_data_before_creating_destination(tmp_path, relative):
    repo = minimal_source_repo(tmp_path)
    unsafe = repo / relative
    unsafe.parent.mkdir(parents=True, exist_ok=True)
    unsafe.write_text("not public")
    destination = tmp_path / "releases"
    with pytest.raises(IdentityError, match="cannot be packaged") as exc:
        create_release(repo, destination)
    parts = Path(relative).parts
    reported = next(
        (
            repo.joinpath(*parts[: index + 1])
            for index, part in enumerate(parts)
            if part in {"runs", "support", ".workflow", ".aws"} or (index == 0 and part == "models")
        ),
        unsafe,
    )
    assert str(reported) in str(exc.value)
    assert not destination.exists()
    assert unsafe.read_text() == "not public"


def test_release_keeps_untracked_vendor_code_and_templates_but_ignores_finder_metadata(tmp_path):
    repo = minimal_source_repo(tmp_path)
    model_code = repo / "workflow/scripts/vendor/models/layers.py"
    model_code.parent.mkdir(parents=True)
    model_code.write_text("class Layer: pass\n")
    template = repo / "config/.env.example"
    template.parent.mkdir()
    template.write_text("TOKEN=example\n")
    metadata = repo / "workflow/.DS_Store"
    metadata.write_text("desktop state")
    release = create_release(repo, tmp_path / "releases")
    assert (release / "workflow/scripts/vendor/models/layers.py").read_text() == model_code.read_text()
    assert (release / "config/.env.example").is_file()
    assert not (release / "workflow/.DS_Store").exists()
    verify_release(release)


def test_release_refuses_root_public_file_symlink_outside_repo(tmp_path):
    repo = minimal_source_repo(tmp_path)
    secret = tmp_path / "outside.md"
    secret.write_text("private content")
    (repo / "README.md").symlink_to(secret)
    destination = tmp_path / "releases"
    with pytest.raises(IdentityError, match="Source symlink") as error:
        create_release(repo, destination)
    assert str(repo / "README.md") in str(error.value)
    assert not destination.exists()
    assert secret.read_text() == "private content"


@pytest.mark.parametrize("root", ["docs", "workflow"])
def test_release_refuses_symlinked_source_root(tmp_path, root):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "scripts").mkdir()
    (repo / "scripts/pipeline.py").write_text("# source\n")
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "private.txt").write_text("outside source")
    if root == "workflow":
        (outside / "Snakefile").write_text("# external\n")
    else:
        (repo / "workflow").mkdir()
        (repo / "workflow/Snakefile").write_text("# source\n")
    (repo / root).symlink_to(outside, target_is_directory=True)
    destination = tmp_path / "releases"
    with pytest.raises(IdentityError, match="Source symlink") as error:
        create_release(repo, destination)
    assert str(repo / root) in str(error.value)
    assert not destination.exists()
    assert (outside / "private.txt").read_text() == "outside source"


@pytest.mark.parametrize("root", ["docs", "workflow"])
def test_release_refuses_dangling_source_root_symlink(tmp_path, root):
    import shutil

    repo = minimal_source_repo(tmp_path)
    if (repo / root).is_dir():
        shutil.rmtree(repo / root)
    (repo / root).symlink_to(tmp_path / "missing", target_is_directory=True)
    with pytest.raises(IdentityError, match="Source symlink") as error:
        create_release(repo, tmp_path / "releases")
    assert str(repo / root) in str(error.value)


def test_release_skips_git_ignored_local_secrets(tmp_path):
    import shutil
    import subprocess

    from control.release import source_files

    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "workflow", repo / "workflow", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "config", repo / "config")
    (repo / ".gitignore").write_text(".env\n")
    (repo / "config" / ".env").write_text("TOKEN=secret\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    files = {path.relative_to(repo).as_posix() for path in source_files(repo, execution_only=True)}
    assert "config/.env" not in files
    assert any(name.startswith("workflow/") for name in files)
