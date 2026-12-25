import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import threading

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow/scripts"))


spec = importlib.util.spec_from_file_location(
    "database_manager", Path(__file__).parents[1] / "workflow/scripts/databases/manage.py"
)
manager = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manager)


def resource():
    return {"version": "1.0", "expected": ["genes.faa"], "validator": "fasta"}


def test_registration_is_read_only_and_content_changes_identity(tmp_path):
    source = tmp_path / "db"
    source.mkdir()
    fasta = source / "genes.faa"
    fasta.write_text(">a\nMKW\n")
    before = sorted(source.iterdir())
    first = manager.validate_resource(source, resource(), "test")
    manager.write_receipt(first, tmp_path / "receipts/test.json")
    assert sorted(source.iterdir()) == before
    fasta.write_text(">a\nMKK\n")
    second = manager.validate_resource(source, resource(), "test")
    assert first["content_identity"] != second["content_identity"]
    assert first["scientific_smoke"] == "not_run"


def test_receipt_cannot_be_written_into_resource(tmp_path):
    (tmp_path / "genes.faa").write_text(">a\nMKW\n")
    receipt = manager.validate_resource(tmp_path, resource(), "test")
    with pytest.raises(manager.ResourceError, match="outside"):
        manager.write_receipt(receipt, tmp_path / "receipt.json")


def test_empty_and_wrong_format_resources_fail(tmp_path):
    (tmp_path / "genes.faa").touch()
    with pytest.raises(manager.ResourceError, match="empty"):
        manager.validate_resource(tmp_path, resource(), "test")
    (tmp_path / "genes.faa").write_text("<html>error</html>")
    with pytest.raises(manager.ResourceError, match="FASTA"):
        manager.validate_resource(tmp_path, resource(), "test")


def test_structure_check_cannot_claim_content_identity(tmp_path):
    (tmp_path / "genes.faa").write_text(">a\nMKW\n")
    receipt = manager.validate_resource(tmp_path, resource(), "test", hash_files=False)
    assert receipt["content_identity"] is None
    assert receipt["validation_level"] == "structure_checked"


def test_lock_does_not_steal_existing_owner(tmp_path):
    with manager.resource_lock(tmp_path, "test", "1.0"):
        with pytest.raises(manager.ResourceError, match="locked"):
            with manager.resource_lock(tmp_path, "test", "1.0"):
                pass
    assert not (tmp_path / ".locks/test-1.0.lock").exists()


@pytest.mark.parametrize("name,kind", [("../escaped", "file"), ("/absolute", "file"), ("link", "symlink")])
def test_archive_traversal_and_links_rejected(tmp_path, name, kind):
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo(name)
        if kind == "symlink":
            info.type = tarfile.SYMTYPE
            info.linkname = "../escaped"
            tar.addfile(info)
        else:
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(manager.ResourceError):
        manager.extract(archive, tmp_path / "out", "tar.gz")
    assert not (tmp_path / "escaped").exists()


def test_atomic_preparation_and_existing_identity(tmp_path, monkeypatch):
    raw = tmp_path / "raw.tar.gz"
    with tarfile.open(raw, "w:gz") as tar:
        data = b">a\nMKW\n"
        info = tarfile.TarInfo("db/genes.faa")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    definition = dict(
        resource(),
        access="automatic",
        source_url="https://example.invalid/archive",
        archive="tar.gz",
        strip_components=1,
    )
    monkeypatch.setattr(manager, "_fetch", lambda url, path, sha: path.write_bytes(raw.read_bytes()))
    root = tmp_path / "resources"
    receipt = manager.prepare_resource(root, definition, "test")
    assert receipt["path"] == str(root / "test/1.0/data")
    assert (root / "test/1.0/manifest.json").exists()
    assert not (root / ".staging/test-1.0").exists()
    assert (
        manager.prepare_resource(root, definition, "test")["content_identity"] == receipt["content_identity"]
    )
    (root / "test/1.0/data/genes.faa").write_text(">a\nMKA\n")
    with pytest.raises(manager.ResourceError, match="changed"):
        manager.prepare_resource(root, definition, "test")


def test_failed_preparation_is_not_published(tmp_path, monkeypatch):
    definition = dict(
        resource(),
        access="automatic",
        source_url="https://example.invalid/archive",
        archive="none",
        archive_name="genes.faa",
    )
    monkeypatch.setattr(manager, "_fetch", lambda url, path, sha: path.write_text("<html>error</html>"))
    with pytest.raises(manager.ResourceError):
        manager.prepare_resource(tmp_path, definition, "test")
    assert not (tmp_path / "test/1.0").exists()
    assert (tmp_path / ".staging/test-1.0/data/genes.faa").exists()


def test_registry_rejects_path_escape(tmp_path):
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        "schema_version: 1\nresources:\n  test:\n    version: v1\n    expected: [../outside]\n"
    )
    with pytest.raises(manager.ResourceError):
        manager.load_registry(registry)


def test_manual_resource_never_downloads(tmp_path):
    with pytest.raises(manager.ResourceError, match="manual"):
        manager.prepare_resource(tmp_path, dict(resource(), access="manual"), "test")


class FakeResponse(io.BytesIO):
    def __init__(self, data, *, status=200, headers=None):
        super().__init__(data)
        self.status = status
        self.headers = headers or {}

    def geturl(self):
        return "https://example.invalid/resource"


def test_http_resume_checks_validator_and_range(tmp_path, monkeypatch):
    archive = tmp_path / "archive.tar.gz"
    part = tmp_path / "archive.tar.gz.part"
    part.write_bytes(b"ABC")
    part.with_name(part.name + ".json").write_text(
        json.dumps({"url": "https://example.invalid/resource", "validator": '"v1"'})
    )
    seen = []

    def open_response(request, timeout):
        seen.append(request)
        return FakeResponse(
            b"DEF",
            status=206,
            headers={"Content-Range": "bytes 3-5/6", "Content-Length": "3", "ETag": '"v1"'},
        )

    monkeypatch.setattr(manager.urllib.request, "urlopen", open_response)
    manager._fetch("https://example.invalid/resource", archive, hashlib.sha256(b"ABCDEF").hexdigest())
    assert archive.read_bytes() == b"ABCDEF"
    assert seen[0].get_header("Range") == "bytes=3-"
    assert seen[0].get_header("If-range") == '"v1"'


def test_http_incomplete_and_wrong_checksum_are_not_published(tmp_path, monkeypatch):
    archive = tmp_path / "archive.tar.gz"
    monkeypatch.setattr(
        manager.urllib.request,
        "urlopen",
        lambda *a, **k: FakeResponse(b"abc", headers={"Content-Length": "6"}),
    )
    with pytest.raises(manager.ResourceError, match="Incomplete"):
        manager._fetch("https://example.invalid/resource", archive, None)
    assert not archive.exists()
    monkeypatch.setattr(
        manager.urllib.request,
        "urlopen",
        lambda *a, **k: FakeResponse(b"abc", headers={"Content-Length": "3"}),
    )
    with pytest.raises(manager.ResourceError, match="checksum"):
        manager._fetch("https://example.invalid/resource", archive, "0" * 64)
    assert not archive.exists()


def test_http_same_archive_cannot_silently_change_source(tmp_path, monkeypatch):
    archive = tmp_path / "archive.tar.gz"
    monkeypatch.setattr(
        manager.urllib.request,
        "urlopen",
        lambda *a, **k: FakeResponse(b"abc", headers={"Content-Length": "3"}),
    )
    manager._fetch("https://example.invalid/resource", archive, None)
    with pytest.raises(manager.ResourceError, match="source/checksum"):
        manager._fetch("https://another.invalid/resource", archive, None)


def test_database_builder_environment_matches_tools_and_yaml():
    import yaml

    root = Path(__file__).resolve().parents[1]
    for builder, env, tool in [
        ("none", "core-python", None),
        ("diamond_protein", "diamond", "diamond"),
        ("blast_nucleotide", "blast", "blast"),
        ("hmmpress", "hmmer", "hmmer"),
    ]:
        assert manager.builder_environment({"builder": builder}) == env
        config = yaml.safe_load((root / "workflow/envs" / f"{env}.yaml").read_text())
        deps = config["dependencies"]
        assert any(str(x).startswith("pyyaml=") for x in deps)
        if tool:
            assert any(str(x).startswith(tool + "=") for x in deps)
    with pytest.raises(manager.ResourceError, match="Unsupported"):
        manager.builder_environment({"builder": "unknown"})


def dvf_fixture(path):
    path.mkdir()
    for size in ("0.15", "0.3", "0.5", "1"):
        name = f"model_siamese_varlen_{size}k_fl10_fn1000_dn1000_ep30.pth"
        (path / name).write_bytes(b"model bytes are not loaded")
        (path / (name + "_after_Y_pred.txt")).write_text("0.1\n0.3\n0.9\n")
        (path / (name + "_after_Y_true.txt")).write_text("0\n0\n1\n")
    return path


def dvf_spec():
    registry = Path(__file__).resolve().parents[1] / "resources/databases/registry.yaml"
    return manager.load_registry(registry)["dvf_models"]


def test_dvf_resource_requires_paired_calibration_and_records_identity(tmp_path):
    db = dvf_fixture(tmp_path / "dvf")
    spec = dvf_spec()
    first = manager.validate_resource(db, spec, "dvf_models")
    assert len(first["files"]) == 12 and all("/" not in key for key in first["files"])
    pred = next(db.glob("*0.15k*Y_pred*"))
    pred.write_text("0.2\n0.3\n0.9\n")
    second = manager.validate_resource(db, spec, "dvf_models")
    assert second["content_identity"] != first["content_identity"]
    pred.unlink()
    with pytest.raises(manager.ResourceError):
        manager.validate_resource(db, spec, "dvf_models")


def test_dvf_rejects_duplicates_mismatch_and_nested_models(tmp_path):
    db = dvf_fixture(tmp_path / "dvf")
    spec = dvf_spec()
    original = next(db.glob("*0.3k*.pth"))
    duplicate = db / original.name.replace("_ep30", "_ep31")
    duplicate.write_bytes(b"x")
    with pytest.raises(manager.ResourceError, match="exactly one"):
        manager.validate_resource(db, spec, "dvf_models")
    duplicate.unlink()
    pred = next(db.glob("*0.3k*Y_pred*"))
    pred.rename(db / pred.name.replace("_ep30", "_ep99"))
    with pytest.raises(manager.ResourceError, match="do not match"):
        manager.validate_resource(db, spec, "dvf_models")
    for x in list(db.iterdir()):
        x.unlink()
    nested = dvf_fixture(db / "nested")
    with pytest.raises(manager.ResourceError, match="missing or empty"):
        manager.validate_resource(db, spec, "dvf_models")


def test_dvf_rejects_invalid_calibration(tmp_path):
    db = dvf_fixture(tmp_path / "dvf")
    spec = dvf_spec()
    pred = next(db.glob("*1k*Y_pred*"))
    for content in ("0.1\nNaN\n", "invalid\n", ""):
        pred.write_text(content)
        with pytest.raises(manager.ResourceError):
            manager.validate_resource(db, spec, "dvf_models")
    pred.write_text("0.1\n0.3\n0.9\n")
    labels = next(db.glob("*1k*Y_true*"))
    labels.write_text("1\n0\n1\n")
    with pytest.raises(manager.ResourceError, match="empty null distribution"):
        manager.validate_resource(db, spec, "dvf_models")


def test_faprotax_and_vibrant_registry_contracts(tmp_path):
    registry = manager.load_registry(
        Path(__file__).resolve().parents[1] / "resources/databases/registry.yaml"
    )
    fap = tmp_path / "fap"
    fap.mkdir()
    (fap / "FAPROTAX.txt").write_text("fixture")
    assert manager.validate_resource(fap, registry["faprotax"], "faprotax")["files"]
    vib = tmp_path / "vib"
    vib.mkdir()
    spec = registry["vibrant"]
    for gate in ("KEGG_profiles_prokaryotes.HMM", "Pfam-A_v32.HMM", "VOGDB94_phage.HMM"):
        for suffix in ("", ".h3f", ".h3i", ".h3m", ".h3p"):
            (vib / (gate + suffix)).write_text("x" if suffix else "HMMER3/f fixture\n")
    assert len(manager.validate_resource(vib, spec, "vibrant")["files"]) == 15
    (vib / "VOGDB94_phage.HMM.h3i").unlink()
    with pytest.raises(manager.ResourceError):
        manager.validate_resource(vib, spec, "vibrant")


def test_dvf_scientific_identity_rechecks_membership_and_calibration(tmp_path):
    import sys
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "workflow/scripts"))
    from control.run_identity import scientific_identity
    from control.config import ConfigError

    db = dvf_fixture(tmp_path / "dvf")
    receipt = manager.validate_resource(db, dvf_spec(), "dvf_models")
    manifest = tmp_path / "receipt.json"
    manifest.write_text(json.dumps(receipt))
    ctx = SimpleNamespace(
        repo=root,
        input_paths=set(),
        config={"samples": "unused", "modules": {}, "assay": "virome", "project": {"id": "x"}, "inputs": {}},
        project=tmp_path,
        sample_rows={},
        requirements=[{"kind": "database", "name": "dvf_models"}],
        databases={"dvf_models": {"path": str(db), "version": "pytorch-protocol", "manifest": str(manifest)}},
    )
    scientific_identity(ctx)
    model = next(db.glob("*0.15k*.pth"))
    extra = db / model.name.replace("_ep30", "_ep31")
    extra.write_bytes(b"x")
    with pytest.raises(ConfigError, match="exactly one"):
        scientific_identity(ctx)
    extra.unlink()
    next(db.glob("*0.15k*Y_pred*")).write_text("0.2\n0.3\n0.9\n")
    with pytest.raises(ConfigError, match="content changed"):
        scientific_identity(ctx)


def test_preparation_rejects_source_tree_and_symlink_before_writing(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.setattr(manager, "SOURCE_CHECKOUT", checkout)
    nested = checkout / "resources" / "external-data"
    fetched = []
    monkeypatch.setattr(manager, "_fetch", lambda *args: fetched.append(args))
    definition = dict(resource(), access="automatic", source_url="https://example.invalid/file")
    alias = tmp_path / "source-link"
    alias.symlink_to(checkout, target_is_directory=True)
    for root in (checkout, nested, alias / "other"):
        with pytest.raises(manager.ResourceError, match="outside the source checkout|symlink"):
            manager.prepare_resource(root, definition, "test")
    assert not nested.exists() and not (checkout / ".locks").exists() and not fetched
    # A parent directory is allowed, but not a selected resource whose path enters the checkout.
    with pytest.raises(manager.ResourceError, match="outside the source checkout"):
        manager.prepare_resource(tmp_path, definition, "checkout")
    assert not (tmp_path / ".locks").exists()


def test_readonly_resource_in_checkout_and_external_receipt_allowed(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    db = checkout / "db"
    db.mkdir(parents=True)
    monkeypatch.setattr(manager, "SOURCE_CHECKOUT", checkout)
    (db / "genes.faa").write_text(">a\nMKW\n")
    receipt = manager.validate_resource(db, resource(), "test")
    alias = tmp_path / "source-link"
    alias.symlink_to(checkout, target_is_directory=True)
    for output in (checkout / "result.json", alias / "new" / "result.json"):
        with pytest.raises(manager.ResourceError, match="outside the source checkout"):
            manager.write_receipt(receipt, output)
    assert not (checkout / "result.json").exists() and not (checkout / "new").exists()
    outside = tmp_path / "project" / "receipts" / "result.json"
    manager.write_receipt(receipt, outside)
    assert json.loads(outside.read_text())["content_identity"] == receipt["content_identity"]
    assert (db / "genes.faa").read_text() == ">a\nMKW\n"


def test_database_snakefile_rejects_source_output_before_logs(tmp_path):
    import shutil, subprocess
    import yaml

    snakemake = shutil.which("snakemake")
    if not snakemake:
        pytest.skip("Snakemake unavailable")
    root = Path(__file__).resolve().parents[1]
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "resources": {
                    "fixture": {"version": "v1", "access": "automatic", "expected": ["a"], "builder": "none"}
                },
            }
        )
    )
    forbidden = root / "work" / ("database-boundary-fixture-" + tmp_path.name)
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "registry": str(registry),
                "resource_root": str(forbidden),
                "operation_root": str(tmp_path / "operations"),
                "resources": ["fixture"],
            }
        )
    )
    r = subprocess.run(
        [
            snakemake,
            "-s",
            str(root / "workflow/DatabaseSnakefile"),
            "--configfile",
            str(config),
            "--directory",
            str(tmp_path),
            "--runtime-source-cache-path",
            str(tmp_path / "cache"),
            "--cores",
            "1",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode != 0 and "outside the source checkout" in r.stdout + r.stderr
    assert not forbidden.exists()


@pytest.mark.parametrize("symlink_name", ["source.tar.gz.part", "source.tar.gz.part.json", "nested/link"])
def test_staging_symlink_is_rejected_without_touching_original(tmp_path, monkeypatch, symlink_name):
    root = tmp_path / "resources"
    stage = root / ".staging" / "test-1.0"
    stage.mkdir(parents=True)
    target = tmp_path / "protected"
    target.write_text("preserve me")
    link = stage / symlink_name
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    marker = stage / "failed.log"
    marker.write_text("prior failure")
    calls = []
    monkeypatch.setattr(manager, "_fetch", lambda *a: calls.append(a))
    spec = dict(resource(), access="automatic", source_url="https://example.invalid/data")
    with pytest.raises(manager.ResourceError, match="Staging contains a symlink"):
        manager.prepare_resource(root, spec, "test")
    assert link.is_symlink() and marker.read_text() == "prior failure" and target.read_text() == "preserve me"
    assert calls == [] and not (root / ".locks").exists()


def test_staging_parent_symlink_is_rejected(tmp_path):
    root = tmp_path / "resources"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / ".staging").symlink_to(outside, target_is_directory=True)
    with pytest.raises(manager.ResourceError, match="Staging directory must not be a symlink"):
        manager.prepare_resource(
            root, dict(resource(), access="automatic", source_url="https://example.invalid/data"), "test"
        )
    assert not (root / ".locks").exists() and not list(outside.iterdir())


@pytest.mark.parametrize("link_kind", ["directory", "file"])
def test_log_symlink_into_checkout_is_rejected(tmp_path, monkeypatch, link_kind):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.setattr(manager, "SOURCE_CHECKOUT", checkout)
    root = tmp_path / "resources"
    root.mkdir()
    if link_kind == "directory":
        (root / ".logs").symlink_to(checkout, target_is_directory=True)
    else:
        (root / ".logs").mkdir()
        (root / ".logs" / "test-1.0.log").symlink_to(checkout / "existing.log")
    with pytest.raises(manager.ResourceError, match="outside the source checkout"):
        manager.validate_prepare_root(root, "test", "1.0")
    assert not (checkout / "existing.log").exists() and not (root / ".locks").exists()


def test_database_snakefile_rejects_log_symlink_to_checkout(tmp_path):
    import shutil, subprocess
    import yaml

    snakemake = shutil.which("snakemake")
    if not snakemake:
        pytest.skip("Snakemake unavailable")
    checkout = Path(__file__).resolve().parents[1]
    root = tmp_path / "resources"
    root.mkdir()
    (root / ".logs").symlink_to(checkout, target_is_directory=True)
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "resources": {
                    "fixture": {"version": "v1", "access": "automatic", "expected": ["a"], "builder": "none"}
                },
            }
        )
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "registry": str(registry),
                "resource_root": str(root),
                "operation_root": str(tmp_path / "operations"),
                "resources": ["fixture"],
            }
        )
    )
    r = subprocess.run(
        [
            snakemake,
            "-s",
            str(checkout / "workflow/DatabaseSnakefile"),
            "--configfile",
            str(config),
            "--directory",
            str(tmp_path),
            "--runtime-source-cache-path",
            str(tmp_path / "cache"),
            "--cores",
            "1",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode != 0 and "outside the source checkout" in r.stdout + r.stderr
    assert not (checkout / "fixture-v1.log").exists()
    preflight = subprocess.run(
        [
            __import__("sys").executable,
            str(checkout / "workflow/scripts/databases/manage.py"),
            "check-output-root",
            "--registry",
            str(registry),
            "--resource",
            "fixture",
            "--root",
            str(root),
        ],
        capture_output=True,
        text=True,
    )
    assert preflight.returncode != 0 and "outside the source checkout" in preflight.stderr
    assert not (checkout / "fixture-v1.log").exists()


def _database_context(tmp_path, db, receipt):
    import sys
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "workflow/scripts"))
    return SimpleNamespace(
        repo=root,
        input_paths=set(),
        config={"samples": "unused", "modules": {}, "assay": "virome", "project": {"id": "x"}, "inputs": {}},
        project=tmp_path,
        sample_rows={},
        requirements=[{"kind": "database", "name": "test"}],
        databases={"test": {"path": str(db), "version": "1.0", "manifest": str(receipt)}},
    )


@pytest.mark.parametrize("change", ["add", "remove", "modify", "empty_directory"])
def test_complete_directory_identity_rejects_unlisted_payload_change(tmp_path, change):
    from control.run_identity import scientific_identity
    from control.config import ConfigError

    db = tmp_path / "db"
    db.mkdir()
    (db / "genes.faa").write_text(">a\nMKW\n")
    other = db / "nested"
    other.mkdir()
    (other / "unlisted.dat").write_text("old")
    receipt = manager.validate_resource(db, resource(), "test")
    receipt_path = tmp_path / "old.json"
    manager.write_receipt(receipt, receipt_path)
    receipt_bytes = receipt_path.read_bytes()
    assert receipt["schema_version"] == 2 and receipt["identity_scope"] == "complete_directory"
    assert set(receipt["files"]) == {"genes.faa", "nested/unlisted.dat"} and receipt["directories"] == [
        "nested"
    ]
    ctx = _database_context(tmp_path, db, receipt_path)
    scientific_identity(ctx)
    if change == "add":
        (other / "new.dat").write_text("new")
    elif change == "remove":
        (other / "unlisted.dat").unlink()
    elif change == "modify":
        (other / "unlisted.dat").write_text("new")
    else:
        (db / "new-empty").mkdir()
    with pytest.raises(ConfigError, match="content changed"):
        scientific_identity(ctx)
    with pytest.raises(manager.ResourceError, match="already exists"):
        manager.write_receipt(manager.validate_resource(db, resource(), "test"), receipt_path)
    assert receipt_path.read_bytes() == receipt_bytes and (db / "genes.faa").read_text() == ">a\nMKW\n"


def test_old_receipt_requires_reregistration_and_new_receipt_preserves_old(tmp_path):
    from control.run_identity import scientific_identity
    from control.config import ConfigError

    db = tmp_path / "db"
    db.mkdir()
    (db / "genes.faa").write_text(">a\nMKW\n")
    old = tmp_path / "old.json"
    old.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "resource": "test",
                "version": "1.0",
                "path": str(db),
                "files": {"genes.faa": {"size": 7, "sha256": "0" * 64}},
                "content_identity": "0" * 64,
            }
        )
    )
    old_bytes = old.read_bytes()
    ctx = _database_context(tmp_path, db, old)
    with pytest.raises(ConfigError, match="schema 2"):
        scientific_identity(ctx)
    new = tmp_path / "new.json"
    manager.write_receipt(manager.validate_resource(db, resource(), "test"), new)
    ctx.databases["test"]["manifest"] = str(new)
    scientific_identity(ctx)
    assert old.read_bytes() == old_bytes and (db / "genes.faa").read_text() == ">a\nMKW\n"


@pytest.mark.parametrize("kind", ["symlink", "fifo"])
def test_resource_payload_rejects_undeclared_unsafe_members(tmp_path, kind):
    import os

    db = tmp_path / "db"
    db.mkdir()
    (db / "genes.faa").write_text(">a\nMKW\n")
    unsafe = db / "undeclared"
    if kind == "symlink":
        unsafe.symlink_to(db / "genes.faa")
    else:
        os.mkfifo(unsafe)
    with pytest.raises(manager.ResourceError, match="symlink or special"):
        manager.validate_resource(db, resource(), "test")


def test_file_resource_receipt_is_single_file(tmp_path):
    item = tmp_path / "reference.fa"
    item.write_text(">a\nACG\n")
    receipt = manager.validate_resource(
        item, {"version": "1", "expected": ["*"], "validator": "fasta"}, "test"
    )
    assert receipt["schema_version"] == 2 and receipt["identity_scope"] == "single_file"
    assert list(receipt["files"]) == ["reference.fa"] and receipt["directories"] == []


def automatic_small_resource():
    return dict(
        resource(),
        access="automatic",
        source_url="https://example.invalid/toy.faa",
        archive="none",
        archive_name="genes.faa",
        builder="none",
    )


@pytest.mark.parametrize("kind", ["empty", "unknown", "file", "symlink"])
def test_preexisting_canonical_destination_is_preserved_not_mistaken_for_ready(tmp_path, monkeypatch, kind):
    root = tmp_path / "resources"
    final = root / "test/1.0"
    final.parent.mkdir(parents=True)
    protected = tmp_path / "protected"
    protected.mkdir()
    (protected / "marker").write_text("untouched")
    if kind == "empty":
        final.mkdir()
    elif kind == "unknown":
        final.mkdir()
        (final / "unknown").write_text("preserve")
    elif kind == "file":
        final.write_text("preserve")
    else:
        final.symlink_to(protected, target_is_directory=True)
    original = (
        {p.name: p.read_bytes() for p in final.iterdir()}
        if final.is_dir() and not final.is_symlink()
        else None
    )
    called = []
    monkeypatch.setattr(manager, "_fetch", lambda *args: called.append(args))
    operation = tmp_path / "operations/test/1.0/operation.json"
    with pytest.raises(manager.ResourceError):
        manager.prepare_resource(root, automatic_small_resource(), "test", operation_receipt=operation)
    assert not called and not operation.exists()
    assert final.exists() or final.is_symlink()
    if original is not None:
        assert {p.name: p.read_bytes() for p in final.iterdir()} == original
    assert (protected / "marker").read_text() == "untouched"


def test_canonical_publish_and_complete_reuse_write_separate_operation_receipts(tmp_path, monkeypatch):
    root = tmp_path / "resources"
    spec = automatic_small_resource()
    calls = []

    def fetch(url, path, sha):
        calls.append(url)
        path.write_text(">a\nMKW\n")

    monkeypatch.setattr(manager, "_fetch", fetch)
    first_operation = tmp_path / "first/test/1.0/operation.json"
    first = manager.prepare_resource(root, spec, "test", operation_receipt=first_operation)
    final = root / "test/1.0"
    manifest = final / "manifest.json"
    assert first["schema_version"] == 2 and first["path"] == str(final / "data")
    assert json.loads(first_operation.read_text())["content_identity"] == first["content_identity"]
    manifest_bytes = manifest.read_bytes()
    data_bytes = (final / "data/genes.faa").read_bytes()
    second_operation = tmp_path / "second/test/1.0/operation.json"
    second = manager.prepare_resource(root, spec, "test", operation_receipt=second_operation)
    assert calls == [spec["source_url"]]
    assert first["content_identity"] == second["content_identity"]
    assert json.loads(second_operation.read_text())["canonical_manifest_sha256"] == manager.digest(manifest)
    assert manifest.read_bytes() == manifest_bytes and (final / "data/genes.faa").read_bytes() == data_bytes
    with pytest.raises(manager.ResourceError, match="already exists"):
        manager.prepare_resource(root, spec, "test", operation_receipt=second_operation)
    assert second_operation.is_file() and manifest.read_bytes() == manifest_bytes


def test_failed_builder_keeps_staging_and_publishes_no_canonical_or_operation(tmp_path, monkeypatch):
    root = tmp_path / "resources"
    spec = automatic_small_resource()
    monkeypatch.setattr(manager, "_fetch", lambda url, path, sha: path.write_text(">a\nMKW\n"))
    monkeypatch.setattr(
        manager, "build_index", lambda *args: (_ for _ in ()).throw(RuntimeError("synthetic build failure"))
    )
    operation = tmp_path / "operations/test/1.0/operation.json"
    with pytest.raises(RuntimeError, match="synthetic build failure"):
        manager.prepare_resource(root, spec, "test", operation_receipt=operation)
    assert not (root / "test/1.0").exists() and not operation.exists()
    assert (root / ".staging/test-1.0/data/genes.faa").is_file()


def test_operation_root_is_separate_from_canonical_and_source(tmp_path):
    root = tmp_path / "resources"
    for path in (root, root / "operations", tmp_path):
        with pytest.raises(manager.ResourceError, match="separate"):
            manager.validate_operation_root(path, root)
    manager.validate_operation_root(tmp_path / "operations", root)
    outside = tmp_path / "outside"
    outside.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(outside, target_is_directory=True)
    with pytest.raises(manager.ResourceError, match="symlink"):
        manager.validate_operation_root(alias / "nested", root)


def test_native_preparation_output_is_private_and_failed_job_preserves_canonical(tmp_path):
    import shutil, subprocess, yaml

    snakemake = shutil.which("snakemake")
    if not snakemake:
        pytest.skip("Snakemake unavailable")
    checkout = Path(__file__).resolve().parents[1]
    root = tmp_path / "resources"
    spec = automatic_small_resource()
    stage = root / ".staging/test-1.0"
    stage.mkdir(parents=True)
    archive = stage / "genes.faa"
    archive.write_text(">a\nMKW\n")
    (stage / "genes.faa.download.json").write_text(
        json.dumps({"url": spec["source_url"], "sha256": manager.digest(archive)})
    )
    canonical = root / "test/1.0/manifest.json"
    assert not canonical.exists()
    registry = tmp_path / "registry.yaml"
    registry.write_text(yaml.safe_dump({"schema_version": 1, "resources": {"test": spec}}))

    def native(operation_root):
        config = tmp_path / (operation_root.name + ".yaml")
        config.write_text(
            yaml.safe_dump(
                {
                    "registry": str(registry),
                    "resource_root": str(root),
                    "operation_root": str(operation_root),
                    "resources": ["test"],
                }
            )
        )
        return subprocess.run(
            [
                snakemake,
                "-s",
                str(checkout / "workflow/DatabaseSnakefile"),
                "--configfile",
                str(config),
                "--directory",
                str(tmp_path),
                "--runtime-source-cache-path",
                str(tmp_path / "source-cache"),
                "--cores",
                "1",
            ],
            capture_output=True,
            text=True,
            timeout=90,
            env={
                **os.environ,
                "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
            },
        )

    first = tmp_path / "operation-one"
    result = native(first)
    assert result.returncode == 0, result.stdout + result.stderr
    assert canonical.is_file()
    original = canonical.read_bytes()
    receipt = first / "test/1.0/operation.json"
    assert json.loads(receipt.read_text())["content_identity"] == json.loads(original)["content_identity"]
    assert canonical.read_bytes() == original
    first_log = (first / "logs/test-1.0.log").read_bytes()
    reused = tmp_path / "operation-reuse"
    reuse_result = native(reused)
    assert reuse_result.returncode == 0, reuse_result.stdout + reuse_result.stderr
    assert (reused / "test/1.0/operation.json").is_file() and canonical.read_bytes() == original
    assert (reused / "logs/test-1.0.log").is_file() and (
        first / "logs/test-1.0.log"
    ).read_bytes() == first_log
    # A second native invocation blocked by the manager's lock may clean only its own output.
    second = tmp_path / "operation-locked"
    with manager.resource_lock(root, "test", "1.0"):
        loser = native(second)
    assert (
        loser.returncode != 0
        and "locked" in loser.stdout + loser.stderr + (second / "logs/test-1.0.log").read_text()
    )
    assert canonical.read_bytes() == original and receipt.is_file()
    assert (first / "logs/test-1.0.log").read_bytes() == first_log
    assert not (second / "test/1.0/operation.json").exists()
    with pytest.raises(manager.ResourceError, match="separate"):
        manager.validate_operation_root(root / "nested", root)
    rerun = native(first)
    assert rerun.returncode != 0 and "Operation receipt already exists" in rerun.stdout + rerun.stderr


def test_native_precreated_empty_canonical_directory_fails_closed(tmp_path):
    import shutil, subprocess, yaml

    snakemake = shutil.which("snakemake")
    if not snakemake:
        pytest.skip("Snakemake unavailable")
    checkout = Path(__file__).resolve().parents[1]
    root = tmp_path / "resources"
    final = root / "test/1.0"
    final.mkdir(parents=True)
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        yaml.safe_dump({"schema_version": 1, "resources": {"test": automatic_small_resource()}})
    )
    operation = tmp_path / "new-operation"
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "registry": str(registry),
                "resource_root": str(root),
                "operation_root": str(operation),
                "resources": ["test"],
            }
        )
    )
    result = subprocess.run(
        [
            snakemake,
            "-s",
            str(checkout / "workflow/DatabaseSnakefile"),
            "--configfile",
            str(config),
            "--directory",
            str(tmp_path),
            "--runtime-source-cache-path",
            str(tmp_path / "source-cache"),
            "--cores",
            "1",
        ],
        capture_output=True,
        text=True,
        timeout=90,
        env={
            **os.environ,
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
        },
    )
    assert result.returncode != 0 and final.is_dir() and not list(final.iterdir())
    assert not (operation / "test/1.0/operation.json").exists()
    assert "incomplete or unknown" in (operation / "logs/test-1.0.log").read_text()


@pytest.mark.parametrize("component", ["test", "logs"])
def test_native_operation_symlink_component_rejected_before_output_parent_write(tmp_path, component):
    import shutil, subprocess, yaml

    snakemake = shutil.which("snakemake")
    if not snakemake:
        pytest.skip("Snakemake unavailable")
    checkout = Path(__file__).resolve().parents[1]
    root = tmp_path / "resources"
    protected = tmp_path / "protected"
    protected.mkdir()
    (protected / "marker").write_text("unchanged")
    operation = tmp_path / "operation"
    operation.mkdir()
    (operation / component).symlink_to(protected, target_is_directory=True)
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        yaml.safe_dump({"schema_version": 1, "resources": {"test": automatic_small_resource()}})
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "registry": str(registry),
                "resource_root": str(root),
                "operation_root": str(operation),
                "resources": ["test"],
            }
        )
    )
    result = subprocess.run(
        [
            snakemake,
            "-s",
            str(checkout / "workflow/DatabaseSnakefile"),
            "--configfile",
            str(config),
            "--directory",
            str(tmp_path),
            "--runtime-source-cache-path",
            str(tmp_path / "source-cache"),
            "--cores",
            "1",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode != 0 and "Operation path contains a symlink" in result.stdout + result.stderr
    assert sorted(p.name for p in protected.iterdir()) == ["marker"]
    assert (protected / "marker").read_text() == "unchanged"
    assert not root.exists()


@pytest.mark.parametrize("nested", [False, True])
def test_native_canonical_root_symlink_rejected_before_target_write(tmp_path, nested):
    import shutil, subprocess, yaml

    snakemake = shutil.which("snakemake")
    if not snakemake:
        pytest.skip("Snakemake unavailable")
    checkout = Path(__file__).resolve().parents[1]
    protected = tmp_path / "protected"
    protected.mkdir()
    (protected / "marker").write_text("unchanged")
    alias = tmp_path / "root-alias"
    alias.symlink_to(protected, target_is_directory=True)
    root = alias / "child" if nested else alias
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        yaml.safe_dump({"schema_version": 1, "resources": {"test": automatic_small_resource()}})
    )
    operation = tmp_path / "operation"
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "registry": str(registry),
                "resource_root": str(root),
                "operation_root": str(operation),
                "resources": ["test"],
            }
        )
    )
    result = subprocess.run(
        [
            snakemake,
            "-s",
            str(checkout / "workflow/DatabaseSnakefile"),
            "--configfile",
            str(config),
            "--directory",
            str(tmp_path),
            "--runtime-source-cache-path",
            str(tmp_path / "source-cache"),
            "--cores",
            "1",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode != 0 and "Resource root path contains a symlink" in result.stdout + result.stderr
    assert sorted(p.name for p in protected.iterdir()) == ["marker"]
    assert (protected / "marker").read_text() == "unchanged"


def test_native_lock_loser_cleanup_does_not_remove_concurrent_winner(tmp_path, monkeypatch):
    import shutil, subprocess, yaml

    snakemake = shutil.which("snakemake")
    if not snakemake:
        pytest.skip("Snakemake unavailable")
    checkout = Path(__file__).resolve().parents[1]
    root = tmp_path / "resources"
    spec = automatic_small_resource()
    entered = threading.Event()
    release = threading.Event()
    errors = []

    def gated_fetch(url, path, sha):
        entered.set()
        if not release.wait(20):
            raise RuntimeError("test fetch gate timed out")
        path.write_text(">a\nMKW\n")

    monkeypatch.setattr(manager, "_fetch", gated_fetch)
    winner_receipt = tmp_path / "winner-operation/test/1.0/operation.json"

    def winner():
        try:
            manager.prepare_resource(root, spec, "test", operation_receipt=winner_receipt)
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=winner)
    worker.start()
    try:
        assert entered.wait(10), "winner never entered the locked download window"
        registry = tmp_path / "registry.yaml"
        registry.write_text(yaml.safe_dump({"schema_version": 1, "resources": {"test": spec}}))
        loser_root = tmp_path / "loser-operation"
        config = tmp_path / "config.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "registry": str(registry),
                    "resource_root": str(root),
                    "operation_root": str(loser_root),
                    "resources": ["test"],
                }
            )
        )
        loser = subprocess.run(
            [
                snakemake,
                "-s",
                str(checkout / "workflow/DatabaseSnakefile"),
                "--configfile",
                str(config),
                "--directory",
                str(tmp_path),
                "--runtime-source-cache-path",
                str(tmp_path / "source-cache"),
                "--cores",
                "1",
            ],
            capture_output=True,
            text=True,
            timeout=90,
            env={
                **os.environ,
                "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
            },
        )
        assert (
            loser.returncode != 0 and "Resource is locked" in (loser_root / "logs/test-1.0.log").read_text()
        )
        assert not (loser_root / "test/1.0/operation.json").exists()
    finally:
        release.set()
        worker.join(timeout=20)
    assert not worker.is_alive() and not errors
    canonical = root / "test/1.0/manifest.json"
    assert canonical.is_file() and winner_receipt.is_file()
    assert (
        json.loads(canonical.read_text())["content_identity"]
        == json.loads(winner_receipt.read_text())["content_identity"]
    )


def test_crispropendb_registry_entry_and_structure_check(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = manager.load_registry(root / "resources/databases/registry.yaml")["crispropendb"]
    assert spec["access"] == "manual" and spec["environment"] == "crispropendb"
    assert (root / "modules/crispr_host_prediction/envs/crispropendb.yaml").is_file()
    assert manager.plan(spec, "crispropendb", tmp_path)["builder"] == "none"
    for name in ["CrisprOpenDB.sqlite", "SpacersDB.00.nhr", "SpacersDB.00.nin", "SpacersDB.00.nsq"]:
        (tmp_path / name).write_bytes(b"x")
    assert manager.validate_resource(tmp_path, spec, "crispropendb")["resource"] == "crispropendb"
    (tmp_path / "CrisprOpenDB.sqlite").unlink()
    with pytest.raises(manager.ResourceError, match="CrisprOpenDB.sqlite"):
        manager.validate_resource(tmp_path, spec, "crispropendb")


def _dram_database(root, channels):
    """A DRAM 1.4.6-shaped database: CONFIG with the given search channels and a description database."""
    import sqlite3

    root.mkdir()
    search = {}
    for key, value in channels.items():
        if value is None:
            search[key] = None
        else:
            (root / value).write_text("x\n")
            search[key] = str(root / value)
    (root / "CONFIG").write_text(json.dumps({"search_databases": search, "dram_version": "1.4.6"}))
    # Like DRAM: one description table per channel, empty for a channel that was not set up.
    with sqlite3.connect(root / "description_db.sqlite") as db:
        for table in DRAM_DESCRIPTION_TABLES:
            db.execute(f"CREATE TABLE {table}_description (id TEXT, description TEXT)")
            if channels.get(table) is not None:
                db.execute(f"INSERT INTO {table}_description VALUES ('x1', 'a description')")
    return root


DRAM_DESCRIPTION_TABLES = ("kegg", "uniref", "pfam", "dbcan", "viral", "peptidase", "vogdb")


DRAM_SET_UP = {
    "kegg": "kegg.mmsdb",
    "kofam_hmm": "kofam_profiles.hmm",
    "kofam_ko_list": "kofam_ko_list.tsv",
    "uniref": "uniref90.mmsdb",
    "pfam": "pfam.mmspro",
    "dbcan": "dbCAN-HMMdb-V11.txt",
    "viral": "refseq_viral.mmsdb",
    "peptidase": "peptidases.mmsdb",
    "vogdb": "vog_latest_hmms.txt",
}


def dram_spec():
    root = Path(__file__).resolve().parents[1]
    return manager.load_registry(root / "resources/databases/registry.yaml")["dramv"]


def test_dram_without_kegg_licence_or_uniref_is_accepted_and_recorded(tmp_path):
    # DRAM 1.4.6 set up without a KEGG licence and with --skip_uniref writes kegg: null and uniref: null.
    source = _dram_database(tmp_path / "dram", dict(DRAM_SET_UP, kegg=None, uniref=None))
    for structure_only in (True, False):
        receipt = manager.validate_resource(source, dram_spec(), "dramv", hash_files=not structure_only)
        assert receipt["dram_config"] == {
            "dram_version": "1.4.6",
            "channels_set_up": ["dbcan", "kofam_hmm", "kofam_ko_list", "peptidase", "pfam", "viral", "vogdb"],
            "channels_absent": ["kegg", "uniref"],
            "ko_source": "kofam",
        }
    full = manager.validate_resource(_dram_database(tmp_path / "full", DRAM_SET_UP), dram_spec(), "dramv")
    assert full["dram_config"]["channels_absent"] == [] and full["dram_config"]["ko_source"] == "kegg"


def test_dram_description_table_may_be_empty_only_for_an_absent_channel(tmp_path):
    import sqlite3

    source = _dram_database(tmp_path / "dram", dict(DRAM_SET_UP, uniref=None))
    with sqlite3.connect(source / "description_db.sqlite") as db:
        db.execute("DELETE FROM kegg_description")  # kegg is set up, so its descriptions must exist
    with pytest.raises(manager.ResourceError, match="kegg_description is empty"):
        manager.validate_resource(source, dram_spec(), "dramv", hash_files=False)


@pytest.mark.parametrize(
    "channels, message",
    [
        (dict(DRAM_SET_UP, pfam=None), "null search database channels: pfam"),
        (dict(DRAM_SET_UP, viral=None, vogdb=None, kegg=None), "null search database channels: viral, vogdb"),
        (
            {key: value for key, value in DRAM_SET_UP.items() if key != "kofam_ko_list"} | {"kegg": None},
            "no KO source",
        ),
        ({}, "no search database channels"),
    ],
)
def test_dram_still_refuses_other_null_channels_and_no_ko_source(tmp_path, channels, message):
    source = _dram_database(tmp_path / "dram", channels)
    with pytest.raises(manager.ResourceError, match=message):
        manager.validate_resource(source, dram_spec(), "dramv", hash_files=False)


def test_prepare_reports_a_root_that_is_a_symlink_loop(tmp_path, capsys):
    root = tmp_path / "loop"
    root.symlink_to("loop")
    with pytest.raises(SystemExit) as stopped:
        manager.main(["fetch", "--resource", "checkv", "--root", str(root)])
    assert stopped.value.code == 2
    assert "contains a symlink" in capsys.readouterr().err
