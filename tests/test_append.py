"""Appending modules to a finished run, and resume refusing a changed effective configuration."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow/scripts"))
from control.append import (
    REQUEST,
    accept_append,
    protect_products,
    refuse_changed_resume,
    request_append,
    verify_protected,
)
from control.config import load_context
from control.identity import IdentityError, begin_attempt, file_hash, finish_attempt
from control.run_identity import scientific_identity
from control.products import record_products
from control.release import create_release
from control.snapshot import freeze_configuration
from control.status import build_report, render_text

CATALOG = {"representatives.fna": ">v1\nACGTACGT\n", "members.tsv": "member\trep\nv1\tv1\n"}


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    return create_release(ROOT, tmp_path_factory.mktemp("releases"))


class Study:
    """A completed viral_catalog run built with the real snapshot, identity and receipt functions."""

    def __init__(self, root, release, state="succeeded"):
        self.project = root / "project"
        self.project.mkdir(parents=True)
        self.release = release
        (self.project / "S1.candidates.fna").write_text(">S1\nACGTACGTAC\n")
        (self.project / "samples.tsv").write_text("sample\tviral_candidates\nS1\tS1.candidates.fna\n")
        self.config = self.project / "configs/config.yaml"
        self.write({"viral_catalog": {"enabled": True}})
        self.run = self.project / "runs/one"
        attempt = self.attempt(load_context(self.config, ROOT))
        outputs = []
        for name, text in CATALOG.items():
            path = self.run / "results/viral_catalog" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            outputs.append(path)
        record_products(load_context(self.config, ROOT), outputs)
        finish_attempt(self.run, attempt, state)

    def write(self, modules):
        config = {
            "schema_version": 1,
            "project": {"id": "study", "root": ".."},
            "assay": "metagenome",
            "samples": "samples.tsv",
            "run": {"directory": "runs/one"},
            "modules": modules,
        }
        self.config.parent.mkdir(exist_ok=True)
        self.config.write_text(yaml.safe_dump(config))

    def attempt(self, ctx):
        """What the Snakefile does at onstart: freeze, reload the frozen config, begin an attempt."""
        frozen = load_context(freeze_configuration(ctx), ctx.repo)
        for sample in frozen.samples:
            frozen.candidates(sample)  # what the catalog rules resolve while the DAG is built
        identity = scientific_identity(frozen)
        return begin_attempt(frozen.run, identity, frozen.config, self.release, accept_change=accept_append)

    def append(self, modules=None):
        self.write(modules or {"viral_catalog": {"enabled": True}, "sample_summary": {"enabled": True}})
        return load_context(self.config, ROOT)

    def hashes(self):
        return {name: file_hash(self.run / "results/viral_catalog" / name) for name in CATALOG}


@pytest.fixture
def study(tmp_path, release):
    return Study(tmp_path, release)


def test_append_downstream_module_is_a_new_attempt_of_the_same_run(study):
    before = study.hashes()
    old_record = json.loads((study.run / "provenance/run.json").read_text())
    ctx = study.append()
    assert request_append(ctx, study.release) == ["sample_summary"]
    attempt = study.attempt(ctx)
    pending = [study.run / "results/sample_summary/samples.tsv"]
    protected = protect_products(study.run, attempt, pending)
    assert set(protected) == {f"results/viral_catalog/{name}" for name in CATALOG}
    output = pending[0]
    output.parent.mkdir(parents=True)
    output.write_text("sample\nS1\n")
    verify_protected(study.run, attempt)
    record_products(ctx, pending)
    finish_attempt(study.run, attempt, "succeeded")

    assert study.hashes() == before
    record = json.loads((study.run / "provenance/run.json").read_text())
    assert record["identity"] != old_record["identity"]
    assert set(record["scientific_identity"]["modules"]) == {"viral_catalog", "sample_summary"}
    history = record["identity_history"]
    assert [item["identity"] for item in history] == [old_record["identity"]]
    assert history[0]["appended_modules"] == ["sample_summary"]
    assert not (study.run / REQUEST).exists()
    report = build_report(study.run, study.config, ROOT)
    assert [item["appended_modules"] for item in report["attempts"]["all"]] == [[], ["sample_summary"]]
    assert "appended: sample_summary" in render_text(report)
    assert set(report["modules"]) == {"viral_catalog", "sample_summary"}
    assert report["next"]["rule"] == "succeeded"


def test_status_recommends_add_for_a_pure_addition(study):
    study.append()
    report = build_report(study.run, study.config, ROOT)
    assert report["next"]["rule"] == "modules_added"
    assert report["next"]["command"].endswith(f"add --config {study.config}")


def refused(code, call, *args):
    with pytest.raises(IdentityError) as caught:
        call(*args)
    assert caught.value.code == code, str(caught.value)
    return str(caught.value)


def test_changed_setting_of_an_existing_module_is_refused(study):
    modules = {
        "viral_catalog": {"enabled": True, "parameters": {"ani_percent": 90}},
        "sample_summary": {"enabled": True},
    }
    message = refused("APP002", request_append, study.append(modules), study.release)
    assert "viral_catalog: effective settings differ" in message
    assert not (study.run / REQUEST).exists()


def test_changed_release_is_refused(study, tmp_path):
    other = tmp_path / "other-release"
    other.mkdir()
    refused("APP003", request_append, study.append(), other)


def test_unfinished_run_and_empty_addition_are_refused(tmp_path, release, study):
    refused("APP005", request_append, load_context(study.config, ROOT), study.release)
    failed = Study(tmp_path / "failed", release, state="failed")
    refused("APP001", request_append, failed.append(), release)


def test_identity_change_beyond_the_request_is_refused_at_attempt_start(study):
    ctx = study.append()
    request_append(ctx, study.release)
    (study.project / "S1.candidates.fna").write_text(">S1\nTTTTTTTTTT\n")
    refused("APP002", study.attempt, load_context(study.config, ROOT))
    assert not (study.run / ".writer").exists()


def test_scheduled_rewrite_of_an_existing_product_is_refused(study):
    ctx = study.append()
    request_append(ctx, study.release)
    attempt = study.attempt(ctx)
    pending = [study.run / "results/viral_catalog"]
    assert "rewrite an existing product" in refused("APP004", protect_products, study.run, attempt, pending)


def test_product_changed_during_the_append_attempt_fails_it(study):
    ctx = study.append()
    request_append(ctx, study.release)
    attempt = study.attempt(ctx)
    protect_products(study.run, attempt, [])
    target = study.run / "results/viral_catalog/members.tsv"
    target.write_text("member\trep\nv2\tv2\n")
    assert "members.tsv" in refused("APP004", verify_protected, study.run, attempt)


def test_without_a_request_an_addition_is_still_an_identity_change(study):
    refused("IDN002", study.attempt, study.append())


def load_pipeline():
    spec = importlib.util.spec_from_file_location("pipeline_append_test", ROOT / "scripts/pipeline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resume_refuses_after_an_upgrade_changed_a_template_default(study, tmp_path, monkeypatch, capsys):
    upgraded = tmp_path / "upgraded"
    shutil.copytree(ROOT / "config", upgraded / "config")
    shutil.copytree(ROOT / "modules", upgraded / "modules", ignore=shutil.ignore_patterns("__pycache__"))
    template = upgraded / "modules/viral_catalog/config.yaml"
    defaults = yaml.safe_load(template.read_text())
    template.write_text(yaml.safe_dump({**defaults, "ani_percent": defaults["ani_percent"] - 1}))
    same_user_config = load_context(study.config, upgraded)
    assert (
        same_user_config.config["modules"]["viral_catalog"]["parameters"]["ani_percent"]
        != defaults["ani_percent"]
    )
    message = refused("IDN002", refuse_changed_resume, study.run, same_user_config)
    assert "viral_catalog: effective settings differ" in message

    pipeline = load_pipeline()
    monkeypatch.setattr(
        pipeline, "inspect_configuration", lambda source, args: (same_user_config, {"missing_paths": []})
    )
    assert pipeline.main(["resume", "--config", str(study.config)]) == 2
    err = capsys.readouterr().err.splitlines()
    assert err[0].startswith("ERROR [IDN002]")
    next_line = next(line for line in err if line.startswith("NEXT: "))
    assert "new run.directory" in next_line and f"extend --from-run {study.run}" in next_line


def test_run_with_identical_configuration_is_not_refused(study):
    refuse_changed_resume(study.run, load_context(study.config, ROOT))


def test_resume_with_added_module_points_to_add(study, monkeypatch, capsys):
    ctx = study.append()
    pipeline = load_pipeline()
    monkeypatch.setattr(pipeline, "inspect_configuration", lambda source, args: (ctx, {"missing_paths": []}))
    assert pipeline.main(["resume", "--config", str(study.config)]) == 2
    err = capsys.readouterr().err
    assert "ERROR [IDN002]" in err and f"add --config {study.config.resolve()}" in err
